"""权威父链、统一公开记忆、向量索引刷新和召回回查。"""
from collections import defaultdict
from collections.abc import Collection
import hashlib
import json
import re
from typing import Literal
from .vectors import normalize_vector
from .storage import MemoryDocument
from .core.subgraph.memory_retrieval.schema import RankedTask
from .core.native_messages import history_native_messages, messages_from_exchanges

MemoryScope = Literal['all', 'agent_only']

BUILTIN_MEMORY_TOOL_NAMES: frozenset[str] = frozenset({'search_memory', 'view_memory_query'})
SELF_HISTORY_TOOL_NAMES: frozenset[str] = frozenset({'search_self_history', 'view_self_history'})
ALL_BUILTIN_MEMORY_TOOL_NAMES: frozenset[str] = BUILTIN_MEMORY_TOOL_NAMES | SELF_HISTORY_TOOL_NAMES
HY_MEMORY_TOOL_NAMES: frozenset[str] = frozenset({
    'read_memory_overview',
    'recall_memory',
    'list_memories',
    'save_memory',
    'update_memory',
    'delete_memory',
    'list_work_history',
    'archive_working_memory',
})
DEFAULT_ACTION_TRACE_EXCLUDED_TOOLS: frozenset[str] = frozenset({
    'finish_task',
    'emit_progress',
    'search_memory',
    'view_memory_query',
    'search_self_history',
    'view_self_history',
    'recall_memory',
    'read_memory_overview',
    'list_memories',
    'list_work_history',
    'workspace_add',
    'workspace_replace',
    'workspace_delete',
    'compact_context',
    'read_inbox_messages',
})

_ALL_QUERY_FIELDS: frozenset[str] = frozenset({'user_input', 'intermediate_output', 'final_output'})
_AGENT_ONLY_QUERY_FIELDS: frozenset[str] = frozenset({'intermediate_output', 'final_output', 'action_trace'})
_MAX_ACTION_TRACES_PER_TASK = 24
_MAX_ARG_KEYS = 6
_MAX_ARG_VALUE_LEN = 80
_MAX_ARG_SUMMARY_LEN = 200
_MAX_RESULT_SUMMARY_LEN = 240
_MAX_TRACE_SUMMARY_LEN = 500
_SENSITIVE_KEY_MARKERS: tuple[str, ...] = (
    'password',
    'passwd',
    'secret',
    'token',
    'api_key',
    'apikey',
    'authorization',
    'credential',
    'private_key',
    'access_key',
)
_CONTROL_CHAR_RE = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')
_WHITESPACE_RE = re.compile(r'\s+')
_DATA_URL_BASE64_RE = re.compile(r'data:[^;\s]+;base64,[A-Za-z0-9+/=]+', re.IGNORECASE)
_BASE64_BLOB_RE = re.compile(r'[A-Za-z0-9+/=_-]{80,}')


def validate_memory_scope(value: object) -> MemoryScope:
    """校验任务树记忆范围，仅允许 all 或 agent_only。"""
    if type(value) is str and value in ('all', 'agent_only'):
        return value  # type: ignore[return-value]
    raise ValueError(f"不支持的记忆范围：{value!r}，仅支持 'all' 或 'agent_only'。")


def extract_tool_names(tools) -> tuple[str, ...]:
    """从工具装配项（名称字符串、RegisteredTool 或 BaseTool）提取工具名称序列。"""
    names: list[str] = []
    for item in tools:
        if isinstance(item, str):
            names.append(item)
        else:
            name = getattr(item, 'name', None)
            if isinstance(name, str) and name:
                names.append(name)
    return tuple(names)


def validate_memory_tool_exclusivity(
    *,
    use_builtin_memory: bool,
    auto_index_memory: bool,
    tool_names,
    memory_scope: MemoryScope = 'all',
    use_self_history: bool = False,
) -> None:
    """校验旧任务树记忆、自身历史回溯与 hy-memory 长期记忆之间的合法组合。"""
    scope = validate_memory_scope(memory_scope)
    names = set(tool_names)
    matched_builtin = sorted(names & BUILTIN_MEMORY_TOOL_NAMES)
    matched_self = sorted(names & SELF_HISTORY_TOOL_NAMES)
    matched_hy = sorted(names & HY_MEMORY_TOOL_NAMES)
    has_builtin = use_builtin_memory or bool(matched_builtin)
    has_self = use_self_history or bool(matched_self)

    if has_builtin and has_self:
        conflict = ', '.join(sorted(set(matched_builtin) | set(matched_self)))
        suffix = f'（冲突工具：{conflict}）' if conflict else ''
        raise ValueError(
            f'旧任务树记忆工具（search_memory/view_memory_query）与自身历史回溯工具'
            f'（search_self_history/view_self_history）不能同时启用{suffix}。'
        )
    if scope == 'agent_only' and has_builtin:
        suffix = f"（冲突工具：{', '.join(matched_builtin)}）" if matched_builtin else ''
        raise ValueError(
            f"memory_scope='agent_only' 时禁止启用旧任务树记忆工具 search_memory/view_memory_query{suffix}；"
            '请改用自身历史回溯工具 search_self_history/view_self_history。'
        )
    if scope == 'all' and has_self:
        suffix = f"（冲突工具：{', '.join(matched_self)}）" if matched_self else ''
        raise ValueError(
            f"memory_scope='all' 时禁止启用自身历史回溯工具 search_self_history/view_self_history{suffix}；"
            "如需启用自身历史回溯，请设置 memory_scope='agent_only'。"
        )
    if not matched_hy:
        return
    # 放行仅 hy-memory 或 agent_only 自身历史回溯与 hy-memory 双轨共存；严拒与旧 scope='all' 混用。
    if has_builtin or (auto_index_memory and scope != 'agent_only'):
        raise ValueError(
            f"hy-memory 长期记忆工具不能与旧 scope='all' 任务树记忆混用（冲突工具：{', '.join(matched_hy)}）；"
            "如需仅使用 hy-memory，请关闭 memory_tools 与 auto_index_memory；"
            "如需双轨共存，请设置 memory_scope='agent_only' 并移除 search_memory/view_memory_query。"
        )


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(marker in lowered for marker in _SENSITIVE_KEY_MARKERS)


def _truncate_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit - 1] + '…'


def _sanitize_text(text: str) -> str:
    cleaned = _DATA_URL_BASE64_RE.sub('<已省略二进制内容>', text)
    cleaned = _BASE64_BLOB_RE.sub('<已省略二进制内容>', cleaned)
    cleaned = _CONTROL_CHAR_RE.sub('', cleaned)
    return _WHITESPACE_RE.sub(' ', cleaned).strip()


def _redact_json_value(value):
    if isinstance(value, dict):
        return {
            key: ('<已脱敏>' if isinstance(key, str) and _is_sensitive_key(key) else _redact_json_value(item))
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_json_value(item) for item in value]
    if isinstance(value, str):
        return _DATA_URL_BASE64_RE.sub('<已省略二进制内容>', value)
    return value


def _summarize_arguments(raw_arguments: str) -> str:
    try:
        parsed = json.loads(raw_arguments)
    except (TypeError, ValueError):
        return ''
    if not isinstance(parsed, dict) or not parsed:
        return ''
    parts: list[str] = []
    for key, value in list(parsed.items())[:_MAX_ARG_KEYS]:
        clean_key = _sanitize_text(str(key))
        if _is_sensitive_key(str(key)):
            value_text = '<已脱敏>'
        elif isinstance(value, str):
            value_text = _truncate_text(_sanitize_text(value), _MAX_ARG_VALUE_LEN)
        else:
            rendered = json.dumps(_redact_json_value(value), ensure_ascii=False)
            value_text = _truncate_text(_sanitize_text(rendered), _MAX_ARG_VALUE_LEN)
        parts.append(f'{clean_key}={value_text}')
    return _truncate_text(', '.join(parts), _MAX_ARG_SUMMARY_LEN)


def _is_failed_result(raw_result: str) -> bool:
    try:
        parsed = json.loads(raw_result)
    except (TypeError, ValueError):
        parsed = None
    if isinstance(parsed, dict) and parsed.get('status') == 'failed':
        return True
    stripped = raw_result.lstrip()
    if stripped.startswith('### '):
        lines = stripped.splitlines()
        first_line = lines[0]
        if '失败' in first_line or '未完成' in first_line:
            return True
        for line in lines[1:5]:
            candidate = line.strip()
            if candidate.startswith('状态：') and ('失败' in candidate or '未完成' in candidate):
                return True
    return False


def _summarize_result(raw_result: str) -> str:
    if not raw_result:
        return ''
    try:
        parsed = json.loads(raw_result)
    except (TypeError, ValueError):
        text = raw_result
    else:
        if isinstance(parsed, (dict, list)):
            text = json.dumps(_redact_json_value(parsed), ensure_ascii=False)
        else:
            text = raw_result
    return _truncate_text(_sanitize_text(text), _MAX_RESULT_SUMMARY_LEN)


def extract_action_traces(task, *, excluded_tools: Collection[str] = ()) -> list[tuple[str, str]]:
    """从权威工具交换记录安全提取脱敏后的公开动作摘要，单任务最多返回 24 条。"""
    exchanges = getattr(task, 'exchanges', None)
    if not exchanges:
        return []
    try:
        native = history_native_messages(messages_from_exchanges(exchanges), status=task.status)
    except Exception:
        return []
    excluded = DEFAULT_ACTION_TRACE_EXCLUDED_TOOLS | set(excluded_tools)
    traces: list[tuple[str, str]] = []
    pending: tuple[str, str, str] | None = None
    for message in native:
        role = message.get('role')
        if role == 'assistant':
            call = message['tool_calls'][0]
            function = call['function']
            pending = (call['id'], function['name'], function['arguments'])
        elif role == 'tool' and pending is not None and message['tool_call_id'] == pending[0]:
            call_id, tool_name, raw_args = pending
            pending = None
            if tool_name in excluded:
                continue
            raw_result = message['content']
            status_label = '失败' if _is_failed_result(raw_result) else '成功'
            clean_name = _sanitize_text(tool_name)
            parts = [f'调用工具 {clean_name}（状态：{status_label}）']
            arg_summary = _summarize_arguments(raw_args)
            if arg_summary:
                parts.append(f'参数：{arg_summary}')
            res_summary = _summarize_result(raw_result)
            if res_summary:
                parts.append(f'结果：{res_summary}')
            traces.append((f'action_trace:{call_id}', _truncate_text('；'.join(parts), _MAX_TRACE_SUMMARY_LEN)))
            if len(traces) >= _MAX_ACTION_TRACES_PER_TASK:
                break
    return traces


def public_fields(task):
    # 与当前项目一致：三路公开来源；模型思考与私有审计绝不进入记忆索引。
    return {'user_input': task.question if task.source == 'user' else '',
            'intermediate_output': '\n\n'.join(text for kind, text in task.outputs if kind == 'intermediate'),
            'final_output': '\n\n'.join(text for kind, text in task.outputs if kind == 'final') if task.status == 'complete' else ''}


def public_sources(task, *, scope: MemoryScope = 'all', excluded_tools: Collection[str] = ()):
    resolved_scope = validate_memory_scope(scope)
    if len(task.output_ids) != len(task.outputs):
        raise ValueError('公开消息缺少稳定来源 ID')
    sources = [('user_input', task.id, task.question)] if resolved_scope == 'all' and task.source == 'user' else []
    for identifier, (kind, text) in zip(task.output_ids, task.outputs):
        if kind == 'final' and task.status != 'complete':
            continue
        sources.append(('final_output' if kind == 'final' else 'intermediate_output', identifier, text))
    if resolved_scope == 'agent_only':
        # 自身历史模式不索引用户输入，仅补充经过脱敏与排除过滤的公开动作摘要。
        sources.extend(('action_trace', source_id, text) for source_id, text in extract_action_traces(task, excluded_tools=excluded_tools))
    return sources


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Memory:
    def __init__(self, repository, embedding, *, scope: MemoryScope = 'all', excluded_tools: Collection[str] = ()):
        if embedding is None:
            raise ValueError('启用内置记忆需要提供 Models.embedding')
        self.repository = repository
        self.embedding = embedding
        self.scope: MemoryScope = validate_memory_scope(scope)
        self.excluded_tools: frozenset[str] = frozenset(excluded_tools)

    def with_excluded_tools(self, excluded_tools: Collection[str]) -> 'Memory':
        """派生绑定新排除工具集合的记忆实例，不修改当前实例。"""
        return Memory(self.repository, self.embedding, scope=self.scope, excluded_tools=frozenset(excluded_tools))

    def _allowed_fields(self) -> frozenset[str]:
        return _AGENT_ONLY_QUERY_FIELDS if self.scope == 'agent_only' else _ALL_QUERY_FIELDS

    async def vectors(self, texts, purpose):
        values = await self.embedding.embed(texts, purpose=purpose)
        if len(values) != len(texts):
            raise ValueError('Embedding 数量不匹配')
        return [normalize_vector(value, self.embedding.dimensions) for value in values]

    async def index_task(self, task):
        if task.status == 'generating':
            return
        fields = [
            (field, source_id, text)
            for field, source_id, text in public_sources(task, scope=self.scope, excluded_tools=self.excluded_tools)
            if text.strip()
        ]
        # 默认 all 且无排除集合时沿用既有缓存键；否则隔离缓存键与标记，防止串用旧缓存。
        if self.scope == 'all' and not self.excluded_tools:
            key = 'embedding:' + task.id + ':' + digest(self.embedding.space_id)
            fingerprints = {source_id: digest(text) for _, source_id, text in fields}
            marker = {'fields': fingerprints, 'dimensions': self.embedding.dimensions}
        else:
            excluded_key = ','.join(sorted(self.excluded_tools))
            key = 'embedding:' + task.id + ':' + digest(f'{self.embedding.space_id}|scope={self.scope}|excl={excluded_key}')
            fingerprints = {source_id: digest(text) for _, source_id, text in fields}
            marker = {
                'fields': fingerprints,
                'dimensions': self.embedding.dimensions,
                'scope': self.scope,
                'excluded_hash': digest(excluded_key),
            }
        cached = await self.repository.storage.read(self.repository.scope, key)
        if cached and cached.value == marker:
            return
        vectors = await self.vectors([text for _, _, text in fields], 'document') if fields else []
        await self.repository.storage.index(self.repository.scope, space_id=self.embedding.space_id,
            dimensions=self.embedding.dimensions, documents=[MemoryDocument(task.id, field, source_id, text, tuple(vector), digest(text))
            for (field, source_id, text), vector in zip(fields, vectors)])
        from .storage import Write, StorageConflict
        try:
            await self.repository.storage.atomic(self.repository.scope, [Write(key, cached.version if cached else None, marker)])
        except StorageConflict:
            # 仅索引缓存标记允许并发刷新；权威任务或工具动作不重试。
            pass

    async def search(self, plan, *, parent_id):
        path = await self.repository.path(parent_id)
        eligible = []
        for chain_index, task in enumerate(path):
            if task.status == 'generating':
                continue
            stamp = int(task.created_at.timestamp() * 1000)
            if plan.statuses and task.status not in plan.statuses:
                continue
            if plan.created_from is not None and stamp < plan.created_from:
                continue
            if plan.created_before is not None and stamp >= plan.created_before:
                continue
            eligible.append((stamp, chain_index, task))
        limit = plan.recent_limit if plan.recent_limit is not None else 20
        # 路线 A 免词顺序回看：跳过索引刷新与向量调用，直接按时间与链序倒序返回。
        if not plan.queries:
            selected = sorted(eligible, key=lambda item: (item[0], item[1]), reverse=True)[:limit]
            return tuple(RankedTask(node_id=task.id, score=0.0) for _, _, task in selected)
        allowed_fields = self._allowed_fields()
        for query in plan.queries:
            if query.field not in allowed_fields:
                raise ValueError(f"字段 {query.field!r} 不属于当前记忆范围 {self.scope!r} 允许的检索字段。")
        if not eligible:
            return ()
        eligible_tasks = [task for _, _, task in eligible]
        for task in eligible_tasks:
            await self.index_task(task)
        scores = defaultdict(float)
        allowed = {task.id for task in eligible_tasks}
        task_ids = [task.id for task in eligible_tasks]
        for query in plan.queries:
            vector = (await self.vectors([query.query], 'query'))[0]
            rows = await self.repository.storage.search(self.repository.scope,
                space_id=self.embedding.space_id, dimensions=self.embedding.dimensions,
                task_ids=task_ids, field=query.field, query=query.query, vector=vector, limit=50)
            for task_id, source_id, source_hash, score in rows:
                if task_id not in allowed:
                    continue
                task, _ = await self.repository.load(task_id)
                source = next(
                    (
                        text
                        for field, identifier, text in public_sources(task, scope=self.scope, excluded_tools=self.excluded_tools)
                        if field == query.field and identifier == source_id
                    ),
                    None,
                )
                if task.status != 'generating' and source is not None and digest(source) == source_hash:
                    scores[task_id] += score
        return tuple(
            RankedTask(node_id=key, score=value)
            for key, value in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
        )

    def reader(self, *, parent_id):
        """构造绑定当前父链的权威任务回读函数；供 MemoryQueryViewer 按需校验并渲染页面。"""
        from types import SimpleNamespace
        from .model.question_file import AttachmentReference

        async def read(ids):
            allowed = {task.id for task in await self.repository.path(parent_id)}
            tasks = []
            for identifier in ids:
                if identifier not in allowed:
                    raise ValueError('资料不在当前父链范围')
                task, _ = await self.repository.load(identifier)
                fields = public_fields(task)
                question = task.question if task.source in ('user', 'business') else fields['user_input']
                content = SimpleNamespace(
                    question=question,
                    answer=fields['final_output'],
                    exchanges=task.exchanges,
                    attachments=[AttachmentReference.model_validate(a) for a in task.attachments],
                )
                messages = [SimpleNamespace(kind=kind, text=text) for kind, text in task.outputs]
                tasks.append(SimpleNamespace(write=SimpleNamespace(node=task, content=content), messages=messages))
            return tasks

        return read
