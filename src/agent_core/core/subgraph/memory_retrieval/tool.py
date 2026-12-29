"""检索子Agent的条件设置与最终查询工具；参数、描述和执行映射共用同一份定义。"""
from datetime import date as calendar_date, timedelta
from dataclasses import replace
from functools import partial
from textwrap import dedent
from typing import Annotated, Literal, TYPE_CHECKING

from pydantic import Field, StringConstraints, ValidationError, model_validator

from ...json_codec import ModelActionRejected, load_model_json, validate_model_payload, model_validation_feedback
from ...context_rendering.block import metadata_block
from ...tool.hooks import FeedbackOnlyHook
from ...tool.registry import RegisteredTool, ToolRegistry
from ...tool.result import OrdinaryToolContent, ToolExecutionResult
from .schema import RetrievalModel
from .session import MemoryScope, RetrievalConditions, TaskEndStatus

if TYPE_CHECKING:
    from .session import MemoryRetrievalSession

QueryText = Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=4096)]


class SetTimeFilterArguments(RetrievalModel):
    """限定要查找的任务创建时间。可指定一个北京时间日期或时间范围；再次调用完整替换原时间条件，全部省略或传null可清除限制。"""
    date: str | None = Field(default=None, strict=True, pattern=r'^\d{4}-\d{2}-\d{2}$', description='单个北京时间自然日，格式YYYY-MM-DD，例如2026-09-15；覆盖当天零点至次日零点，不含次日。不能与时间范围同时设置。')
    created_from: int | None = Field(default=None, ge=0, strict=True, description='任务创建时间的UTC Unix毫秒下界，包含此时刻；null表示没有下界。使用范围时date必须为null。')
    created_before: int | None = Field(default=None, ge=0, strict=True, description='任务创建时间的UTC Unix毫秒上界，不含此时刻；null表示没有上界。有两个边界时必须大于created_from。')

    @model_validator(mode='after')
    def validate_time(self):
        if self.date is not None:
            if self.created_from is not None or self.created_before is not None:
                raise ModelActionRejected('date 与时间范围同时设置，时间条件未更新。',
                    '指定 date 时清除 created_from 和 created_before；使用时间范围时将 date 设为 null。')
            try:
                day = calendar_date.fromisoformat(self.date)
                day + timedelta(days=1)
            except (ValueError, OverflowError):
                raise ModelActionRejected('date 不是有效自然日或无法计算次日边界，时间条件未更新。',
                    '使用有效的 YYYY-MM-DD 日期；9999-12-31 无法计算次日边界，请调整日期或改用合法时间范围。') from None
        RetrievalConditions(created_from=self.created_from, created_before=self.created_before)
        return self


class SetStatusFilterArguments(RetrievalModel):
    """限定要查找的任务终态，可选择多个。再次调用完整替换原限制；省略或传null恢复不限终态。"""
    statuses: tuple[TaskEndStatus, ...] | None = Field(default=None, description='终态列表：complete正常完成、cancelled用户终止、superseded用户调整方向、failed执行失败。各项不能重复；null不限，空列表不合法。某类任务可能没有已加工的检索内容。')

    @model_validator(mode='after')
    def validate_statuses(self):
        RetrievalConditions(statuses=self.statuses)
        return self


class SetRecentLimitArguments(RetrievalModel):
    """限定最多返回的历史轮次数量。适合只按时间或最近几轮顺序回看；再次调用替换原值，省略或传null恢复默认上限。"""
    limit: int | None = Field(default=None, strict=True, ge=1, le=50, description='最多返回的历史轮次数量，取值1至50的整数；null表示恢复默认上限。')


class SetUserInputQueryArguments(RetrievalModel):
    """设置用户输入的检索文本，查找历史用户问题或随问题提供的文件。替换该字段原查询；null取消该字段，其他字段保持不变。"""
    query: QueryText | None = Field(description='查找历史问题时以用户口吻描述问题或要求；附件仅包含类型与文件ID，没有文件名或摘要检索字段；只写已知的用户原始描述，不虚构附件内容。非空文本启用该字段的关键词和语义召回，null取消。')


class SetIntermediateOutputQueryArguments(RetrievalModel):
    """设置中途输出的检索文本，查找助手曾向用户报告的阶段性发现、处理进展、待确认事项或下一步动作。替换原查询；null取消该字段。"""
    query: QueryText | None = Field(description='描述希望找回的公开阶段性发现、处理进展、待确认事项或下一步动作，可包含对象和限定条件；不检索内部思考或未公开记录。非空文本启用该字段的关键词和语义召回，null取消。')


class SetFinalOutputQueryArguments(RetrievalModel):
    """设置最终结论的检索文本，查找助手最终答复中的结论、事实、建议或未解决事项。替换原查询；null取消该字段。"""
    query: QueryText | None = Field(description='描述希望找回的最终答复内容，保留相关对象、条件以及否定或不确定性，不预设未经确认的结论。非空文本启用该字段的关键词和语义召回，null取消；无最终答复的任务不会出现在该路召回中。')


class SetActionTraceQueryArguments(RetrievalModel):
    """设置历史公开动作摘要的检索文本，仅查找助手曾调用过的公开工具名称、执行状态（成功或失败）及明确声明的有限公开字段；不包含任意参数正文、结果原文、错误原文、内部思考或被排除的辅助工具。替换原查询；null取消该字段。"""
    query: QueryText | None = Field(
        description='描述希望找回的历史公开工具名称、执行状态（成功或失败）及明确声明的有限公开字段；不检索任意参数正文、结果原文、错误原文、内部思考或被排除的辅助工具。非空文本启用该字段检索，null取消。',
    )


class ExecuteQueryArguments(RetrievalModel):
    """使用当前已设置的条件执行查询。可仅设置时间范围、终态或最近轮数后直接执行，也可启用一个或多个检索字段；成功包括无命中，成功即结束本次检索。"""

    @model_validator(mode='before')
    @classmethod
    def ignore_unused_fields(cls, value):
        # 与目录、时间工具一致：占位字段不参与查询，条件只能由条件工具设置。
        # 原始响应由宿主保留私有审计；成功执行直接结束子循环，不追加调用历史。
        return {} if isinstance(value, dict) else value


_ALL_TOOL_MODELS = {
    'execute_query': ExecuteQueryArguments,
    'set_time_filter': SetTimeFilterArguments,
    'set_status_filter': SetStatusFilterArguments,
    'set_recent_limit': SetRecentLimitArguments,
    'set_user_input_query': SetUserInputQueryArguments,
    'set_intermediate_output_query': SetIntermediateOutputQueryArguments,
    'set_final_output_query': SetFinalOutputQueryArguments,
}

_AGENT_ONLY_TOOL_MODELS = {
    'execute_query': ExecuteQueryArguments,
    'set_time_filter': SetTimeFilterArguments,
    'set_status_filter': SetStatusFilterArguments,
    'set_recent_limit': SetRecentLimitArguments,
    'set_action_trace_query': SetActionTraceQueryArguments,
    'set_intermediate_output_query': SetIntermediateOutputQueryArguments,
    'set_final_output_query': SetFinalOutputQueryArguments,
}


def _tool_models(scope: MemoryScope = 'all'):
    if scope == 'all':
        return _ALL_TOOL_MODELS
    if scope == 'agent_only':
        return _AGENT_ONLY_TOOL_MODELS
    raise ValueError(f"不支持的记忆范围：{scope!r}，仅支持 'all' 或 'agent_only'。")


def build_memory_retrieval_tools(scope: MemoryScope = 'all') -> list[dict]:
    """仅供检索子Agent注入，不注册到主助手；查询成功由外围结束子Agent。"""
    return [{'type': 'function', 'function': {
        'name': name, 'description': model.__doc__,
        'parameters': model.model_json_schema(), 'strict': False,
    }} for name, model in _tool_models(scope).items()]


async def execute_memory_retrieval_tool(session: 'MemoryRetrievalSession', name: str, arguments: dict | str) -> dict:
    """执行单个已解析调用；调用数、纠错轨迹清理和私有审计由检索 Agent 循环管理。"""
    model = _tool_models(session.scope).get(name)
    if model is None:
        return {'status': 'error', 'error_code': 'unknown_tool',
                'message': '工具名称不合法，请使用当前提供的检索工具。'}
    try:
        # 复用统一传输兼容层，例如把字符串形式的JSON数组转换回数组；不猜测正文。
        payload = load_model_json(arguments) if isinstance(arguments, str) else arguments
        # 无参数调用只接受 JSON 对象；不将字符串顶层二次解码为对象。
        args = model.model_validate(payload) if name == 'execute_query' else validate_model_payload(model, payload)
        if name == 'execute_query':
            result = await session.execute_query()
            return {'status': result.status, 'error_code': result.error_code, 'error': result.error}
        conditions = getattr(session, name)(**args.model_dump())
    except ModelActionRejected as exc:
        # 保留公共 JSON 校验提供的具体原因和修正动作，不能被下方 ValueError 泛化。
        return {'status': 'error', 'error_code': 'invalid_arguments',
                'message': exc.reason, 'required_action': exc.required_action}
    except ValidationError as exc:
        feedback = model_validation_feedback(exc, model)
        return {'status': 'error', 'error_code': 'invalid_arguments',
                'message': feedback.reason, 'required_action': feedback.required_action}
    except ValueError:
        return {'status': 'error', 'error_code': 'invalid_operation',
                'message': '条件不合法或查询已结束，请按字段说明修正；原条件保持不变。'}
    return {'status': 'success', 'message': '查询条件已更新，尚未执行检索。',
            'conditions': conditions.model_dump(mode='json')}


def render_memory_retrieval_feedback(arguments, execution, context, *, scope: Literal['all', 'agent_only'] = 'all'):
    feedback = execution.result.tool_result
    if execution.result.status == 'failed':
        # 原因与修正动作来自工具或会话的校验分支，不在渲染器按错误码推测。
        text = dedent("""
            ### 记忆检索工具

            状态：操作未完成
            原因及处理方向：{reason}
        """).strip().format(reason=feedback.get('message') or feedback['error'])
        if feedback.get('required_action'):
            text += '\n下一步：' + feedback['required_action']
    elif 'conditions' in feedback:
        conditions = feedback['conditions']
        data = {
            '创建时间下界（UTC Unix 毫秒，包含；空值不限）': conditions['created_from'],
            '创建时间上界（UTC Unix 毫秒，不包含；空值不限）': conditions['created_before'],
            '任务终态（空值不限）': conditions['statuses'],
            '最多返回最近轮数（空值使用默认上限）': conditions.get('recent_limit'),
        }
        if scope == 'agent_only':
            data['公开动作摘要检索（空值不启用）'] = conditions.get('action_trace')
        else:
            data['用户输入检索（空值不启用）'] = conditions.get('user_input')
        data['中途输出检索（空值不启用）'] = conditions.get('intermediate_output')
        data['最终结论检索（空值不启用）'] = conditions.get('final_output')
        text = dedent("""
            ### 记忆检索条件

            状态：条件已更新，尚未执行检索。
            当前完整条件：
            {conditions}
        """).strip().format(conditions=metadata_block(data))
    else:
        # execute_query 成功直接结束子循环，此正文不发送给下一轮子模型。
        text = dedent("""
            ### 记忆检索

            状态：查询完成。
        """).strip()
    return replace(
        execution,
        result=execution.result.model_copy(update={'content': OrdinaryToolContent(text=text)}),
    )


def build_memory_retrieval_registry(session):
    scope = session.scope
    renderer = FeedbackOnlyHook(partial(render_memory_retrieval_feedback, scope=scope))

    def executor_for(name):
        async def execute(arguments):
            feedback = await execute_memory_retrieval_tool(session, name, arguments.model_dump(mode='json'))
            return ToolExecutionResult(
                status='failed' if feedback['status'] == 'error' else 'succeeded',
                tool_result=feedback,
            )
        return execute

    return ToolRegistry([
        RegisteredTool(
            name,
            model.__doc__,
            model,
            lambda name, raw, workspace, arguments: workspace,
            executor=executor_for(name),
            hooks=(renderer,),
        )
        for name, model in _tool_models(scope).items()
    ])
