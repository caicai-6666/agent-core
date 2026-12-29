"""主助手只提交自然语言检索需求；祖先范围及参考时间由宿主绑定，结果集通过 CachePool 原子发布。"""
import asyncio
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import replace
import logging
import re
from textwrap import dedent
from uuid import uuid4
from langgraph.errors import NodeCancelledError
from pydantic import Field, model_validator
from ...memory import ActionTracePublicField, action_trace_policy_tag, normalize_action_trace_fields
from ..json_codec import ModelActionRejected
from ..subgraph.memory_retrieval import (
    DEFAULT_MEMORY_CACHE_POOL,
    MemoryQueryEntry,
    build_memory_retrieval_subgraph,
    validate_memory_result,
)
from ..subgraph.memory_retrieval.pool import MAX_MEMORY_QUERY_ITEMS
from ..subgraph.memory_retrieval.schema import (
    MemoryRetrievalRequest,
    MemoryRetrievalResult,
    RetrievalModel,
    RetrievalPlan,
)
from .cache import CachePool, current_tool_cache
from .hooks import FeedbackOnlyHook
from .progress import ToolProgress
from .registry import RegisteredTool
from .result import OrdinaryToolContent, ToolExecutionResult

logger = logging.getLogger(__name__)
_TASK_ID_PATTERN = re.compile(r'^[0-9a-f]{32}$')


def render_memory_search_feedback(arguments, execution, context):
    result = execution.result.tool_result
    if execution.result.status == 'failed':
        if 'message' in result:
            text = dedent("""
                ### 记忆检索

                状态：查询失败，未生成可查看的结果集。
                原因及处理方向：{message}
            """).strip().format(message=result['message'])
        else:
            text = dedent("""
                ### 记忆检索

                状态：查询失败，未生成可查看的结果集。
                原因：{reason}
                下一步：{required_action}
            """).strip().format(**result)
    elif result['total'] == 0:
        text = dedent("""
            ### 记忆检索

            状态：查询完成，未找到匹配任务。
            匹配任务：0 条
            未生成查询 ID，无需调用 view_memory_query。
        """).strip()
    else:
        text = dedent("""
            ### 记忆检索

            状态：查询成功
            查询 ID：{query_id}
            匹配任务：{total} 条
            总页数：{total_pages} 页
            下一步：使用此查询 ID 调用 view_memory_query 查看。
        """).strip().format(**result)
    return replace(
        execution,
        result=execution.result.model_copy(update={'content': OrdinaryToolContent(text=text)}),
    )


class SearchMemoryArguments(RetrievalModel):
    """当你需要找回先前讨论的问题、处理进展或结论时，使用这个工具。描述希望找回的历史内容和明确限制，补充当前上下文中缺失的信息。成功有结果时返回query_id，再用view_memory_query查看；空结果不生成ID，无需翻页。"""
    query: str = Field(
        strict=True,
        min_length=1,
        max_length=4096,
        description='自然语言检索需求，说明想找回的问题、公开进展或结论，可包含明确日期和任务结束状态；保留已知对象与条件，不猜测历史事实，不编写SQL或节点标识。',
    )


def build_memory_search_registration(
    *,
    search,
    reference_time,
    core,
    journal,
    thinking_effort: str = 'none',
    cache_pool: CachePool[MemoryQueryEntry] = DEFAULT_MEMORY_CACHE_POOL,
    page_size: int = 3,
) -> RegisteredTool:
    """构建记忆检索工具；结果集写入共享 CachePool，随主循环 journal.commit 原子生效。"""
    if not isinstance(cache_pool, CachePool):
        raise TypeError('cache_pool 必须为 CachePool 实例')
    if type(page_size) is not int or page_size < 1:
        raise ValueError('每页条数必须为正整数')

    async def execute(args: SearchMemoryArguments):
        async with AsyncExitStack() as stack:
            from agent_core.infrastructure.mllm import MLLMClient
            client = core.client if core.client is not None else await stack.enter_async_context(MLLMClient(core.settings))

            async def generate(messages, tools, generation):
                return await core._invoke(client, journal(), messages, tools, generation, 'memory_retrieval')

            graph = build_memory_retrieval_subgraph(
                search=search,
                generate=generate,
                counter=core.counter,
                generation=core.generation(thinking_effort),
                context_window=core.settings.context_window_tokens,
                tool_template=core.tool_call_template,
            )
            try:
                result = (await graph.ainvoke({'request': MemoryRetrievalRequest(
                    query=args.query,
                    reference_time=int(reference_time().timestamp() * 1000),
                )}))['result']
            except NodeCancelledError:
                # LangGraph 会将节点内部取消包装为普通异常；还原取消，避免 Core 误记为失败。
                raise asyncio.CancelledError() from None
        if result.status == 'error':
            return ToolExecutionResult(
                status='failed',
                failure_mode='failed',
                tool_result={'code': result.error_code, 'message': result.error},
            )
        if not result.tasks:
            return ToolExecutionResult(
                status='succeeded',
                tool_result={
                    'total': 0,
                    'total_pages': 0,
                    'message': '未召回任务，未生成查询ID，无需翻页。',
                },
            )
        items = validate_memory_result(result)
        query_id = str(uuid4())
        entry = MemoryQueryEntry(query_id=query_id, items=items)
        # 写入由 CachePool 事务暂存，仅在主循环 journal.commit 成功后原子落入作用域 LRU。
        current_tool_cache(cache_pool).put(query_id, entry)
        return ToolExecutionResult(
            status='succeeded',
            tool_result={
                'query_id': query_id,
                'total': len(items),
                'total_pages': (len(items) + page_size - 1) // page_size,
                'message': '查询已完成，请调用view_memory_query查看。',
            },
        )

    return RegisteredTool(
        'search_memory',
        SearchMemoryArguments.__doc__,
        SearchMemoryArguments,
        lambda name, raw, workspace, args: workspace,
        executor=execute,
        progress=ToolProgress(type='thinking', message='正在检索历史记忆'),
        hooks=(FeedbackOnlyHook(render_memory_search_feedback),),
        write_pools=(cache_pool,),
        memory_indexable=False,
    )


def _validate_self_history_result(result: MemoryRetrievalResult, *, max_items: int = MAX_MEMORY_QUERY_ITEMS) -> tuple[str, ...]:
    """校验自身历史言行回溯结果并提取有序任务引用；上限支持按 recent_turns 拉取至 50 条。"""
    if result.status != 'success' or not result.tasks:
        raise ValueError('失败或空结果不能建立查询')
    rankings = tuple((task.node_id, task.score) for task in result.tasks)
    if (len(rankings) > max_items
            or any(not isinstance(identifier, str) or not _TASK_ID_PATTERN.fullmatch(identifier) for identifier, _ in rankings)
            or len({identifier for identifier, _ in rankings}) != len(rankings)
            or any(a[1] < b[1] for a, b in zip(rankings, rankings[1:]))):
        raise ValueError('历史言行查询结果数量、格式、唯一性或排序不合法')
    return tuple(identifier for identifier, _ in rankings)


def render_self_history_search_feedback(arguments, execution, context):
    """渲染自身历史言行回溯反馈，明确引导调用 view_self_history 查看结果。"""
    result = execution.result.tool_result
    if execution.result.status == 'failed':
        if 'message' in result:
            text = dedent("""
                ### 历史言行回溯

                状态：回溯失败，未生成可查看的结果集。
                原因及处理方向：{message}
            """).strip().format(message=result['message'])
        else:
            text = dedent("""
                ### 历史言行回溯

                状态：回溯失败，未生成可查看的结果集。
                原因：{reason}
                下一步：{required_action}
            """).strip().format(**result)
    elif result['total'] == 0:
        text = dedent("""
            ### 历史言行回溯

            状态：回溯完成，未找到匹配的历史记录。
            匹配记录：0 条
            未生成查询 ID，无需调用 view_self_history。
        """).strip()
    else:
        text = dedent("""
            ### 历史言行回溯

            状态：回溯成功
            查询 ID：{query_id}
            匹配记录：{total} 条
            总页数：{total_pages} 页
            下一步：使用此查询 ID 调用 view_self_history 查看。
        """).strip().format(**result)
    return replace(
        execution,
        result=execution.result.model_copy(update={'content': OrdinaryToolContent(text=text)}),
    )


class SearchSelfHistoryArguments(RetrievalModel):
    """检索与回看我（助手）过往说过的话、阶段汇报与执行过的公开动作；支持按语义关键词检索、按时间范围回看或直接按 recent_turns 回看最近 N 轮。查询用户画像、长期偏好或沉淀规则请改用长期记忆工具。成功有结果时返回查询 ID，再用 view_self_history 查看；无匹配记录时不生成查询 ID，无需翻页。"""
    query: str | None = Field(
        default=None,
        strict=True,
        min_length=1,
        max_length=4096,
        description='希望回溯的过往言行、阶段汇报、最终答复或公开动作摘要；若只需按最近轮数顺序回看，可留空不填并设置 recent_turns。',
    )
    recent_turns: int | None = Field(
        default=None,
        strict=True,
        ge=1,
        le=50,
        description='可选直接按时间倒序回看最近 N 轮历史记录（范围 1~50）；仅传此参数时直接按时间列出，无需填写 query。',
    )

    @model_validator(mode='after')
    def require_query_or_recent_turns(self):
        if self.query is None and self.recent_turns is None:
            raise ModelActionRejected(
                '未提供检索内容 query，也未指定 recent_turns，未执行历史言行回溯。',
                '请填写希望回溯的过往言行或动作说明（query），或指定要按时间倒序回看的最近轮数（recent_turns，范围 1~50），两者至少填写一项。',
            )
        return self


def build_self_history_search_registration(
    *,
    search,
    reference_time,
    core,
    journal,
    thinking_effort: str = 'none',
    cache_pool: CachePool[MemoryQueryEntry] = DEFAULT_MEMORY_CACHE_POOL,
    page_size: int = 3,
    action_trace_fields: Mapping[str, Sequence[ActionTracePublicField]] | None = None,
) -> RegisteredTool:
    """构建助手自身历史言行回溯工具；仅传 recent_turns 时免子图直通按时间倒序读取。"""
    if not isinstance(cache_pool, CachePool):
        raise TypeError('cache_pool 必须为 CachePool 实例')
    if type(page_size) is not int or page_size < 1:
        raise ValueError('每页条数必须为正整数')
    normalized_action_trace_fields = normalize_action_trace_fields(action_trace_fields)
    policy_tag = action_trace_policy_tag(normalized_action_trace_fields)

    async def execute(args: SearchSelfHistoryArguments):
        if args.query is None and args.recent_turns is not None:
            # 免词直通快路径：直接按时间倒序拉取最近 N 轮，避免额外规划调用与向量计算。
            plan = RetrievalPlan(queries=(), recent_limit=args.recent_turns)
            try:
                tasks = await search(plan)
                result = MemoryRetrievalResult(status='success', tasks=tuple(tasks))
            except PermissionError:
                raise
            except Exception as error:
                logger.warning('历史言行直通回溯失败：error_type=%s', type(error).__name__)
                result = MemoryRetrievalResult(
                    status='error',
                    error_code='query_execution_failed',
                    error='历史言行记录读取未完成，未生成可查看的结果集；可稍后重试，不能据此判断没有历史记录。',
                )
        else:
            request_query = (
                args.query
                if args.recent_turns is None
                else f'{args.query}\n（仅返回最近 {args.recent_turns} 轮匹配记录）'
            )
            async with AsyncExitStack() as stack:
                from agent_core.infrastructure.mllm import MLLMClient
                client = core.client if core.client is not None else await stack.enter_async_context(MLLMClient(core.settings))

                async def generate(messages, tools, generation):
                    return await core._invoke(client, journal(), messages, tools, generation, 'memory_retrieval')

                graph = build_memory_retrieval_subgraph(
                    search=search,
                    generate=generate,
                    counter=core.counter,
                    generation=core.generation(thinking_effort),
                    context_window=core.settings.context_window_tokens,
                    tool_template=core.tool_call_template,
                    scope='agent_only',
                )
                try:
                    result = (await graph.ainvoke({'request': MemoryRetrievalRequest(
                        query=request_query,
                        reference_time=int(reference_time().timestamp() * 1000),
                    )}))['result']
                except NodeCancelledError:
                    # LangGraph 会将节点内部取消包装为普通异常；还原取消，避免 Core 误记为失败。
                    raise asyncio.CancelledError() from None
        if result.status == 'error':
            return ToolExecutionResult(
                status='failed',
                failure_mode='failed',
                tool_result={
                    'code': result.error_code or 'self_history_query_failed',
                    'message': result.error or '历史言行回溯未完成，未生成可查看的结果集；可稍后重试，不能据此判断没有历史记录。',
                },
            )
        if not result.tasks:
            return ToolExecutionResult(
                status='succeeded',
                tool_result={
                    'total': 0,
                    'total_pages': 0,
                    'message': '未找到匹配的历史记录，未生成查询 ID，无需调用 view_self_history。',
                },
            )
        validated_items = _validate_self_history_result(result, max_items=MAX_MEMORY_QUERY_ITEMS)
        items = validated_items[:args.recent_turns] if args.recent_turns is not None else validated_items
        query_id = str(uuid4())
        # 结果集记录当前公开动作摘要策略指纹，供 view_self_history 拒绝旧策略缓存条目。
        entry = MemoryQueryEntry(query_id=query_id, items=items, policy_tag=policy_tag)
        # 写入由 CachePool 事务暂存，仅在主循环 journal.commit 成功后原子落入作用域 LRU。
        current_tool_cache(cache_pool).put(query_id, entry)
        return ToolExecutionResult(
            status='succeeded',
            tool_result={
                'query_id': query_id,
                'total': len(items),
                'total_pages': (len(items) + page_size - 1) // page_size,
                'message': '回溯已完成，请调用 view_self_history 查看。',
            },
        )

    return RegisteredTool(
        'search_self_history',
        SearchSelfHistoryArguments.__doc__,
        SearchSelfHistoryArguments,
        lambda name, raw, workspace, args: workspace,
        executor=execute,
        progress=ToolProgress(type='recall', message='正在回溯历史言行'),
        hooks=(FeedbackOnlyHook(render_self_history_search_feedback),),
        write_pools=(cache_pool,),
        memory_indexable=False,
    )
