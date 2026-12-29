"""权威父链、统一公开记忆、向量索引刷新和召回回查。"""
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import re
from types import MappingProxyType
from typing import Literal
from .vectors import normalize_vector
from .storage import MemoryDocument
from .core.subgraph.memory_retrieval.schema import RankedTask
from .core.native_messages import history_native_messages, messages_from_exchanges

MemoryScope = Literal['all', 'agent_only']
ActionTraceFieldSource = Literal['argument', 'result']
ActionTraceFieldKind = Literal['enum', 'count', 'bool']

# 仅用于内部存储分区与索引缓存键隔离，严禁注入模型可见提示词、消息或工具反馈。
ACTION_TRACE_POLICY_ID = 'narrow_v1'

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
_MAX_TOOL_NAME_LEN = 128
_MAX_TRACE_SUMMARY_LEN = 500
_MAX_PUBLIC_FIELDS_PER_TOOL = 6
_MAX_FIELD_NAME_LEN = 64
_MAX_LABEL_LEN = 32
_MAX_ENUM_VALUES = 64
_MAX_ENUM_VALUE_LEN = 32
_CONTROL_CHAR_RE = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]')
_WHITESPACE_RE = re.compile(r'\s+')
_EMPTY_ACTION_TRACE_FIELDS: Mapping[str, tuple['ActionTracePublicField', ...]] = MappingProxyType({})


def _has_control_or_newline(text: str) -> bool:
    """检查字符串是否包含 ASCII/C1 控制字符或任意换行符。"""
    return any(
        ord(ch) < 0x20 or 0x7f <= ord(ch) <= 0x9f or ch in ('\u2028', '\u2029')
        for ch in text
    )


@dataclass(frozen=True)
class ActionTracePublicField:
    """公开动作摘要的显式有限字段声明；仅允许顶层受控标量类型，严禁自由文本。"""

    source: ActionTraceFieldSource
    field: str
    kind: ActionTraceFieldKind
    label: str | None = None
    allowed_values: frozenset[str] = frozenset()
    min_value: int = 0
    max_value: int = 1_000_000

    def __post_init__(self) -> None:
        if type(self.source) is not str or self.source not in ('argument', 'result'):
            raise ValueError(f"不支持的公开字段来源：{self.source!r}，仅支持 'argument' 或 'result'。")
        if (
            type(self.field) is not str
            or not (1 <= len(self.field) <= _MAX_FIELD_NAME_LEN)
            or _has_control_or_newline(self.field)
            or any(ch.isspace() for ch in self.field)
        ):
            raise ValueError('field 必须为 1~64 字符且不含空白与控制字符的非空字符串。')
        if type(self.kind) is not str or self.kind not in ('enum', 'count', 'bool'):
            raise ValueError(f"不支持的公开字段类型：{self.kind!r}，仅支持 'enum'、'count' 或 'bool'。")
        if self.label is not None:
            if (
                type(self.label) is not str
                or not (1 <= len(self.label) <= _MAX_LABEL_LEN)
                or not self.label.strip()
                or _has_control_or_newline(self.label)
            ):
                raise ValueError('label 必须为 1~32 字符的非空白字符串，且不得包含控制字符或换行。')
        if isinstance(self.allowed_values, (str, bytes, bytearray, Mapping)) or not isinstance(self.allowed_values, Collection):
            raise TypeError('allowed_values 必须为字符串集合，不能为裸字符串、字节串或映射。')
        validated_values: set[str] = set()
        for item in self.allowed_values:
            if type(item) is not str:
                raise ValueError('allowed_values 中的每一项都必须为字符串。')
            if (
                not (1 <= len(item) <= _MAX_ENUM_VALUE_LEN)
                or not item.strip()
                or _has_control_or_newline(item)
            ):
                raise ValueError('allowed_values 每一项须为 1~32 字符的非空白字符串，且不得包含控制字符或换行。')
            validated_values.add(item)
        normalized_values = frozenset(validated_values)
        object.__setattr__(self, 'allowed_values', normalized_values)
        if self.kind == 'enum':
            if not (1 <= len(normalized_values) <= _MAX_ENUM_VALUES):
                raise ValueError('enum 类型字段必须提供 1~64 项非空 allowed_values。')
        elif normalized_values:
            raise ValueError('仅 enum 类型字段允许提供 allowed_values。')
        if type(self.min_value) is not int or type(self.max_value) is not int:
            raise ValueError('min_value 与 max_value 必须为严格整数（不接受布尔值）。')
        if self.kind == 'count' and (self.min_value < 0 or self.min_value > self.max_value):
            raise ValueError('count 类型字段要求 0 <= min_value <= max_value。')


def normalize_action_trace_fields(
    action_trace_fields: Mapping[str, Sequence[ActionTracePublicField]] | None,
) -> Mapping[str, tuple[ActionTracePublicField, ...]]:
    """校验并规范化工具公开字段声明，返回按工具名排序的只读映射。"""
    if action_trace_fields is None:
        return _EMPTY_ACTION_TRACE_FIELDS
    if not isinstance(action_trace_fields, Mapping):
        raise TypeError('action_trace_fields 必须为工具名到公开字段声明序列的映射。')
    normalized: dict[str, tuple[ActionTracePublicField, ...]] = {}
    for tool_name, specs in action_trace_fields.items():
        if (
            type(tool_name) is not str
            or not (1 <= len(tool_name) <= _MAX_TOOL_NAME_LEN)
            or _has_control_or_newline(tool_name)
            or any(ch.isspace() for ch in tool_name)
        ):
            raise ValueError('action_trace_fields 的工具名必须为 1~128 字符且不含空白与控制字符的非空字符串。')
        if isinstance(specs, (str, bytes, bytearray)) or not isinstance(specs, Sequence):
            raise TypeError(f'工具 {tool_name!r} 的公开字段声明必须为序列，不能为裸字符串或字节串。')
        if len(specs) > _MAX_PUBLIC_FIELDS_PER_TOOL:
            raise ValueError(f'工具 {tool_name!r} 最多只能声明 {_MAX_PUBLIC_FIELDS_PER_TOOL} 个公开字段。')
        seen: set[tuple[str, str]] = set()
        validated_specs: list[ActionTracePublicField] = []
        for spec in specs:
            if not isinstance(spec, ActionTracePublicField):
                raise TypeError(f'工具 {tool_name!r} 的公开字段声明项必须为 ActionTracePublicField 实例。')
            key_pair = (spec.source, spec.field)
            if key_pair in seen:
                raise ValueError(f'工具 {tool_name!r} 存在重复的公开字段声明：{key_pair!r}。')
            seen.add(key_pair)
            validated_specs.append(spec)
        if validated_specs:
            normalized[tool_name] = tuple(validated_specs)
    if not normalized:
        return _EMPTY_ACTION_TRACE_FIELDS
    ordered = {name: normalized[name] for name in sorted(normalized)}
    return MappingProxyType(ordered)


def action_trace_policy_tag(
    action_trace_fields: Mapping[str, Sequence[ActionTracePublicField]] | None = None,
) -> str:
    """生成确定性的内部动作摘要策略指纹，用于分区、索引缓存与回看校验隔离。"""
    normalized = normalize_action_trace_fields(action_trace_fields)
    if not normalized:
        return f'{ACTION_TRACE_POLICY_ID}:default'
    canonical = [
        [
            tool_name,
            [
                {
                    'source': spec.source,
                    'field': spec.field,
                    'kind': spec.kind,
                    'label': spec.label,
                    'allowed_values': sorted(spec.allowed_values) if spec.kind == 'enum' else [],
                    'min_value': spec.min_value if spec.kind == 'count' else None,
                    'max_value': spec.max_value if spec.kind == 'count' else None,
                }
                for spec in specs
            ],
        ]
        for tool_name, specs in normalized.items()
    ]
    payload = json.dumps(canonical, ensure_ascii=False, separators=(',', ':'))
    return f'{ACTION_TRACE_POLICY_ID}:{digest(payload)[:12]}'


def task_non_indexable_tools(task) -> frozenset[str]:
    """读取权威任务持久化的执行期不可索引工具集合，兼容不含该字段的历史记录。"""
    raw = getattr(task, 'non_indexable_tools', None) or ()
    return frozenset(name for name in raw if isinstance(name, str) and name)


def effective_excluded_tools(task, excluded_tools: Collection[str] = ()) -> frozenset[str]:
    """合并默认排除工具、任务执行期不可索引工具与当前调用方排除集合。"""
    return DEFAULT_ACTION_TRACE_EXCLUDED_TOOLS | task_non_indexable_tools(task) | frozenset(excluded_tools)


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


def _truncate_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit - 1] + '…'


def _sanitize_tool_name(name: str) -> str:
    """清洗工具名称中的控制字符并折叠空白后安全截断，防止注入伪造摘要字段。"""
    cleaned = _CONTROL_CHAR_RE.sub('', name)
    cleaned = _WHITESPACE_RE.sub(' ', cleaned).strip()
    return _truncate_text(cleaned, _MAX_TOOL_NAME_LEN)


def _is_failed_result(raw_result: str) -> bool:
    if not isinstance(raw_result, str):
        return False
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


def _parse_top_level_object(raw: object) -> dict | None:
    """仅解析顶层 JSON 对象，不递归解包嵌套字符串，也不解析纯文本正文。"""
    if not isinstance(raw, str) or not raw:
        return None
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _extract_declared_public_fields(
    raw_args: str,
    raw_result: str,
    specs: Sequence[ActionTracePublicField],
) -> list[str]:
    """按显式声明的白名单从顶层 JSON 对象提取有限标量字段；缺失、类型不符或越界一律忽略。"""
    if not specs:
        return []
    args_obj = _parse_top_level_object(raw_args) if any(spec.source == 'argument' for spec in specs) else None
    result_obj = _parse_top_level_object(raw_result) if any(spec.source == 'result' for spec in specs) else None
    pairs: list[str] = []
    for spec in specs:
        container = args_obj if spec.source == 'argument' else result_obj
        if container is None or spec.field not in container:
            continue
        value = container[spec.field]
        if spec.kind == 'enum':
            if type(value) is str and value in spec.allowed_values:
                rendered = value
            else:
                continue
        elif spec.kind == 'count':
            # 严格校验 int 并排除 bool（Python 中 bool 是 int 子类）。
            if type(value) is int and spec.min_value <= value <= spec.max_value:
                rendered = str(value)
            else:
                continue
        elif spec.kind == 'bool':
            if type(value) is bool:
                rendered = '是' if value else '否'
            else:
                continue
        else:
            continue
        display_key = spec.label if spec.label is not None else spec.field
        pairs.append(f'{display_key}={rendered}')
    return pairs


def extract_action_traces(
    task,
    *,
    excluded_tools: Collection[str] = (),
    action_trace_fields: Mapping[str, Sequence[ActionTracePublicField]] | None = None,
) -> list[tuple[str, str]]:
    """从权威工具交换记录提取收窄后的公开动作摘要，单任务最多返回 24 条。

    默认仅输出工具名称与执行状态（成功/失败），不拼接任意参数、结果正文或错误原文；
    仅在调用方显式声明 ActionTracePublicField 时按白名单补充有限顶层公开字段。
    """
    normalized_fields = normalize_action_trace_fields(action_trace_fields)
    exchanges = getattr(task, 'exchanges', None)
    if not exchanges:
        return []
    try:
        native = history_native_messages(messages_from_exchanges(exchanges), status=task.status)
    except Exception:
        return []
    excluded = effective_excluded_tools(task, excluded_tools)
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
            clean_name = _sanitize_tool_name(tool_name)
            if tool_name in excluded or clean_name in excluded:
                continue
            raw_result = message['content']
            status_label = '失败' if _is_failed_result(raw_result) else '成功'
            summary = f'调用工具 {clean_name}（状态：{status_label}）'
            specs = normalized_fields.get(tool_name)
            if specs:
                public_pairs = _extract_declared_public_fields(raw_args, raw_result, specs)
                if public_pairs:
                    summary = f"{summary}；公开字段：{'，'.join(public_pairs)}"
            traces.append((f'action_trace:{call_id}', _truncate_text(summary, _MAX_TRACE_SUMMARY_LEN)))
            if len(traces) >= _MAX_ACTION_TRACES_PER_TASK:
                break
    return traces


def public_fields(task):
    # 与当前项目一致：三路公开来源；模型思考与私有审计绝不进入记忆索引。
    return {'user_input': task.question if task.source == 'user' else '',
            'intermediate_output': '\n\n'.join(text for kind, text in task.outputs if kind == 'intermediate'),
            'final_output': '\n\n'.join(text for kind, text in task.outputs if kind == 'final') if task.status == 'complete' else ''}


def public_sources(
    task,
    *,
    scope: MemoryScope = 'all',
    excluded_tools: Collection[str] = (),
    action_trace_fields: Mapping[str, Sequence[ActionTracePublicField]] | None = None,
):
    resolved_scope = validate_memory_scope(scope)
    normalized_fields = normalize_action_trace_fields(action_trace_fields)
    if len(task.output_ids) != len(task.outputs):
        raise ValueError('公开消息缺少稳定来源 ID')
    sources = [('user_input', task.id, task.question)] if resolved_scope == 'all' and task.source == 'user' else []
    for identifier, (kind, text) in zip(task.output_ids, task.outputs):
        if kind == 'final' and task.status != 'complete':
            continue
        sources.append(('final_output' if kind == 'final' else 'intermediate_output', identifier, text))
    if resolved_scope == 'agent_only':
        # 自身历史模式不索引用户输入，仅补充收窄与排除过滤后的公开动作摘要。
        sources.extend(
            ('action_trace', source_id, text)
            for source_id, text in extract_action_traces(
                task,
                excluded_tools=excluded_tools,
                action_trace_fields=normalized_fields,
            )
        )
    return sources


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Memory:
    def __init__(
        self,
        repository,
        embedding,
        *,
        scope: MemoryScope = 'all',
        excluded_tools: Collection[str] = (),
        action_trace_fields: Mapping[str, Sequence[ActionTracePublicField]] | None = None,
    ):
        if embedding is None:
            raise ValueError('启用内置记忆需要提供 Models.embedding')
        if isinstance(excluded_tools, (str, bytes, bytearray)):
            raise TypeError('excluded_tools 必须为工具名集合，不能为裸字符串或字节串。')
        self.repository = repository
        self.embedding = embedding
        self.scope: MemoryScope = validate_memory_scope(scope)
        self.excluded_tools: frozenset[str] = frozenset(excluded_tools)
        self.action_trace_fields = normalize_action_trace_fields(action_trace_fields)
        self._action_trace_policy_tag: str = action_trace_policy_tag(self.action_trace_fields)

    def with_excluded_tools(
        self,
        excluded_tools: Collection[str],
        *,
        action_trace_fields: Mapping[str, Sequence[ActionTracePublicField]] | None = None,
    ) -> 'Memory':
        """派生绑定新排除工具集合的记忆实例，不修改当前实例；未传 action_trace_fields 时保留原声明。"""
        resolved_fields = self.action_trace_fields if action_trace_fields is None else action_trace_fields
        return Memory(
            self.repository,
            self.embedding,
            scope=self.scope,
            excluded_tools=frozenset(excluded_tools),
            action_trace_fields=resolved_fields,
        )

    def _allowed_fields(self) -> frozenset[str]:
        return _AGENT_ONLY_QUERY_FIELDS if self.scope == 'agent_only' else _ALL_QUERY_FIELDS

    def _custom_excluded_tools(self) -> frozenset[str]:
        return self.excluded_tools - DEFAULT_ACTION_TRACE_EXCLUDED_TOOLS

    def _storage_field_for(self, field: str) -> str:
        # 新策略始终写入独立 p2 动作分区（固定 32 字符 ≤ VARCHAR(64)），彻底隔离旧版 action_trace 历史行。
        if field != 'action_trace':
            return field
        custom = self._custom_excluded_tools()
        partition_seed = f'policy={self._action_trace_policy_tag}|excl={",".join(sorted(custom))}'
        return f'action_trace:p2:{digest(partition_seed)[:16]}'

    def _storage_source_id_for(self, field: str, source_id: str) -> str:
        if field != 'action_trace':
            return source_id
        storage_field = self._storage_field_for(field)
        raw_suffix = source_id.removeprefix('action_trace:')
        candidate = f'{storage_field}:{raw_suffix}'
        if len(candidate.encode('utf-8')) > 255:
            return f'{storage_field}:{digest(raw_suffix)}'
        return candidate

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
            for field, source_id, text in public_sources(
                task,
                scope=self.scope,
                excluded_tools=self.excluded_tools,
                action_trace_fields=self.action_trace_fields,
            )
            if text.strip()
        ]
        stored_fields = [
            (
                self._storage_field_for(field),
                self._storage_source_id_for(field, source_id),
                text,
            )
            for field, source_id, text in fields
        ]
        fingerprints = {storage_source_id: digest(text) for _, storage_source_id, text in stored_fields}
        task_non_indexable = sorted(task_non_indexable_tools(task))
        # 默认 all、无排除集合且任务未记录执行期排除工具时沿用既有缓存键；agent_only 强制纳入动作摘要策略指纹。
        if self.scope == 'all' and not self.excluded_tools and not task_non_indexable:
            key = 'embedding:' + task.id + ':' + digest(self.embedding.space_id)
            marker = {'fields': fingerprints, 'dimensions': self.embedding.dimensions}
        elif self.scope == 'agent_only':
            excluded_key = ','.join(sorted(self.excluded_tools))
            if not task_non_indexable:
                key = 'embedding:' + task.id + ':' + digest(
                    f'{self.embedding.space_id}|scope={self.scope}|policy={self._action_trace_policy_tag}|excl={excluded_key}'
                )
                marker = {
                    'fields': fingerprints,
                    'dimensions': self.embedding.dimensions,
                    'scope': self.scope,
                    'action_trace_policy': self._action_trace_policy_tag,
                    'excluded_hash': digest(excluded_key),
                }
            else:
                task_excl_key = ','.join(task_non_indexable)
                key = 'embedding:' + task.id + ':' + digest(
                    f'{self.embedding.space_id}|scope={self.scope}|policy={self._action_trace_policy_tag}|excl={excluded_key}|task_excl={task_excl_key}'
                )
                marker = {
                    'fields': fingerprints,
                    'dimensions': self.embedding.dimensions,
                    'scope': self.scope,
                    'action_trace_policy': self._action_trace_policy_tag,
                    'excluded_hash': digest(excluded_key),
                    'task_excluded_hash': digest(task_excl_key),
                }
        elif not task_non_indexable:
            excluded_key = ','.join(sorted(self.excluded_tools))
            key = 'embedding:' + task.id + ':' + digest(f'{self.embedding.space_id}|scope={self.scope}|excl={excluded_key}')
            marker = {
                'fields': fingerprints,
                'dimensions': self.embedding.dimensions,
                'scope': self.scope,
                'excluded_hash': digest(excluded_key),
            }
        else:
            excluded_key = ','.join(sorted(self.excluded_tools))
            task_excl_key = ','.join(task_non_indexable)
            key = 'embedding:' + task.id + ':' + digest(
                f'{self.embedding.space_id}|scope={self.scope}|excl={excluded_key}|task_excl={task_excl_key}'
            )
            marker = {
                'fields': fingerprints,
                'dimensions': self.embedding.dimensions,
                'scope': self.scope,
                'excluded_hash': digest(excluded_key),
                'task_excluded_hash': digest(task_excl_key),
            }
        cached = await self.repository.storage.read(self.repository.scope, key)
        if cached and cached.value == marker:
            return
        vectors = await self.vectors([text for _, _, text in stored_fields], 'document') if stored_fields else []
        await self.repository.storage.index(self.repository.scope, space_id=self.embedding.space_id,
            dimensions=self.embedding.dimensions, documents=[MemoryDocument(task.id, storage_field, storage_source_id, text, tuple(vector), digest(text))
            for (storage_field, storage_source_id, text), vector in zip(stored_fields, vectors)])
        from .storage import Write, StorageConflict
        try:
            await self.repository.storage.atomic(self.repository.scope, [Write(key, cached.version if cached else None, marker)])
        except StorageConflict:
            # 仅索引缓存标记允许并发刷新；权威任务或工具动作不重试。
            pass

    async def search(
        self,
        plan,
        *,
        parent_id,
        action_trace_fields: Mapping[str, Sequence[ActionTracePublicField]] | None = None,
    ):
        if action_trace_fields is not None:
            scoped = self.with_excluded_tools(self.excluded_tools, action_trace_fields=action_trace_fields)
            return await scoped.search(plan, parent_id=parent_id)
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
                task_ids=task_ids, field=self._storage_field_for(query.field), query=query.query, vector=vector, limit=50)
            for task_id, source_id, source_hash, score in rows:
                if task_id not in allowed:
                    continue
                task, _ = await self.repository.load(task_id)
                source = next(
                    (
                        text
                        for field, identifier, text in public_sources(
                            task,
                            scope=self.scope,
                            excluded_tools=self.excluded_tools,
                            action_trace_fields=self.action_trace_fields,
                        )
                        if field == query.field and self._storage_source_id_for(field, identifier) == source_id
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
