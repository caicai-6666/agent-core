"""权威父链、统一公开记忆、向量索引刷新和召回回查。"""
import base64
import binascii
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
_REASONING_EXACT_KEYS: frozenset[str] = frozenset({
    'reasoning',
    'thinking',
    'reasoning_content',
    'thinking_content',
    'thought',
    'thoughts',
    'chain_of_thought',
    'internal_reasoning',
    'internal_thinking',
    'reasoning_trace',
    'thinking_trace',
    'scratchpad',
})
_REASONING_EXCLUDED_KEYS: frozenset[str] = frozenset({
    'enable_thinking',
    'thinking_effort',
})
_CAMEL_BOUNDARY_1_RE = re.compile(r'([A-Z]+)([A-Z][a-z])')
_CAMEL_BOUNDARY_2_RE = re.compile(r'([a-z0-9])([A-Z])')
_BASE64_KEY_RE = re.compile(r'(?:^|[^a-z0-9])b64(?:$|[^a-z0-9])|b64_?json')
_REASONING_KEY_RE = re.compile(r'(?:^|[_-])(?:reasoning|thinking)(?:$|[_-])')
_CONTROL_CHAR_RE = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')
_WHITESPACE_RE = re.compile(r'\s+')
_DATA_URL_BASE64_RE = re.compile(
    r'data:'
    r'(?:[A-Za-z0-9!#$&^_.+-]+/[A-Za-z0-9!#$&^_.+-]+)?'
    r'(?:;[ \t]*[A-Za-z0-9!#$&^_.+-]+=(?:[^;,\s"\']+|"[^"]*"))*'
    r';[ \t]*base64,'
    r'(?:[A-Za-z0-9+/=_-]|%[0-9A-Fa-f]{2})+'
    r'(?:(?:\r?\n|(?:\\r)?\\n)(?:[A-Za-z0-9+/=_-]|%[0-9A-Fa-f]{2})+)*',
    re.IGNORECASE,
)
_MIME_BASE64_RE = re.compile(
    r'(?<![A-Za-z0-9+/_-])(?:[A-Za-z0-9+/]{60,76}(?:\r?\n|(?:\\r)?\\n))+[A-Za-z0-9+/=]{1,76}(?:\r?\n|(?:\\r)?\\n)?(?![A-Za-z0-9+/=_-])'
)
_MIME_NEWLINE_RE = re.compile(r'(?:\\r)?\\n|\r?\n')
_SHORT_BINARY_BASE64_RE = re.compile(
    r'(?<![A-Za-z0-9])(?:iVBORw0KGgo|/9j/4AAQ|R0lGODlh|R0lGODdh|JVBERi0|UEsDB)[A-Za-z0-9+/=_-]{16,}'
)
_HEX_LIKE_RE = re.compile(r'^[0-9a-fA-F_-]+$')
_LOWER_RUN_RE = re.compile(r'[a-z]{4,}')
_PATH_SEG_RE = re.compile(r'^(?:[a-z][a-z0-9]*|[A-Z][a-z0-9]*|[0-9]+)$')
_WORD_DIGIT_ID_RE = re.compile(r'^[A-Za-z]{2,12}[0-9]{6,}[A-Za-z0-9]{0,6}$')
# 与 (?:[A-Z]{1,4}[a-z]{2,}|[a-z]{3,})+ 语义等价，避免长纯小写前缀在尾字不匹配时产生指数回溯。
_CAMEL_IDENT_RE = re.compile(
    r'^(?:[a-z]{3,}|[A-Z]{1,4}[a-z]{2,})(?:[A-Z]{1,4}[a-z]{2,})*(?:[0-9]{1,8}[a-zA-Z0-9]{0,4})?$'
)
_BINARY_KEY_RE = re.compile(r'(?:^|[_-])(?:bytes|binary|blob)(?:$|[_-])')
_URL_OR_B64_TOKEN_RE = re.compile(
    r'(?P<url>(?:https?|ftp|wss?|file)://[^\s<>"\'\]\)]+)'
    # 覆盖总长 ≥16 的填充型 10/11 字节 Base64（14+== 与 15+=），避免漏过 zeros_10_pad 等短二进制值。
    r'|(?P<b64>(?<![A-Za-z0-9+/_-])(?:[A-Za-z0-9+/]{16,}={0,2}|[A-Za-z0-9+/]{14}==|[A-Za-z0-9+/]{15}=|[A-Za-z0-9_-]{16,}={1,2}|[A-Za-z0-9_-]{14}==|[A-Za-z0-9_-]{15}=|[A-Za-z0-9_-]{24,})(?![A-Za-z0-9+/=_-]))'
)
_URL_QUERY_VAL_RE = re.compile(r'([?&][^=&#\s]+=)([^&#\s]+)')
_STD_B64_RE = re.compile(r'^[A-Za-z0-9+/]+={0,2}$')
_URLSAFE_B64_RE = re.compile(r'^[A-Za-z0-9_-]+={0,2}$')
_MAX_JSON_REDACT_DEPTH = 6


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


def _normalize_key(key: str) -> str:
    # 将驼峰键名统一为 snake_case，便于大小写无关地识别 reasoning/thinking 与 b64 字段。
    step = _CAMEL_BOUNDARY_1_RE.sub(r'\1_\2', key)
    return _CAMEL_BOUNDARY_2_RE.sub(r'\1_\2', step).lower()


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(marker in lowered for marker in _SENSITIVE_KEY_MARKERS)


def _is_base64_key(key: str) -> bool:
    lowered = _normalize_key(key)
    return 'base64' in lowered or bool(_BASE64_KEY_RE.search(lowered))


def _is_reasoning_key(key: str) -> bool:
    normalized = _normalize_key(key)
    if normalized in _REASONING_EXCLUDED_KEYS:
        return False
    if normalized in _REASONING_EXACT_KEYS:
        return True
    return bool(_REASONING_KEY_RE.search(normalized))


def _should_redact_base64_field(value) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list) and value and all(isinstance(item, str) for item in value):
        return any(item.strip() for item in value)
    return False


def _is_binary_bytes_key(key: str) -> bool:
    return bool(_BINARY_KEY_RE.search(_normalize_key(key)))


def _is_binary_bytes(raw: bytes) -> bool:
    if not raw:
        return False
    if b'\x00' in raw:
        return True
    ctrl_count = sum(1 for byte in raw if (byte < 0x20 and byte not in (0x09, 0x0a, 0x0d)) or byte == 0x7f)
    if ctrl_count >= 2 or (ctrl_count >= 1 and ctrl_count / len(raw) >= 0.05):
        return True
    try:
        decoded = raw.decode('utf-8')
    except UnicodeDecodeError:
        return True
    non_printable = sum(1 for ch in decoded if not ch.isprintable() and ch not in ('\t', '\r', '\n'))
    return non_printable >= 2


def _char_class(ch: str) -> int:
    if 'A' <= ch <= 'Z':
        return 1
    if 'a' <= ch <= 'z':
        return 2
    if '0' <= ch <= '9':
        return 3
    return 4


def _is_single_binary_bytes_b64(text: str) -> bool:
    candidate = text.strip()
    if len(candidate) < 8 or len(candidate) % 4 != 0:
        return False
    is_urlsafe = ('-' in candidate or '_' in candidate) and ('+' not in candidate and '/' not in candidate)
    if is_urlsafe:
        if not _URLSAFE_B64_RE.fullmatch(candidate):
            return False
    elif not _STD_B64_RE.fullmatch(candidate):
        return False
    try:
        if is_urlsafe:
            raw = base64.b64decode(candidate, altchars=b'-_', validate=True)
        else:
            raw = base64.b64decode(candidate, validate=True)
    except (binascii.Error, ValueError):
        return False
    return _is_binary_bytes(raw)


def _should_redact_binary_bytes_value(value) -> bool:
    if isinstance(value, str):
        return _is_single_binary_bytes_b64(value)
    if isinstance(value, list) and value and all(isinstance(item, str) for item in value):
        return any(_is_single_binary_bytes_b64(item) for item in value)
    return False


def _is_raw_binary_base64(tok: str) -> bool:
    """识别 <80 字符、无魔数头的原始二进制 Base64，同时排除常见 ID、路径与标识符误报。"""
    if len(tok) < 16:
        return False
    has_pad = '=' in tok
    if has_pad:
        if len(tok) % 4 != 0:
            return False
    else:
        if len(tok) % 4 == 1:
            return False
        if len(tok) % 4 != 0 and len(tok) < 22:
            return False
    core = tok.rstrip('=')
    if not core:
        return False
    is_urlsafe = ('-' in core or '_' in core) and ('+' not in core and '/' not in core)
    if is_urlsafe:
        if not _URLSAFE_B64_RE.fullmatch(tok):
            return False
    elif not _STD_B64_RE.fullmatch(tok):
        return False

    # 全 'A'（全零字节）或全 '/'（全 0xff 字节）直接进入解码校验，跳过结构排除。
    is_uniform_binary = len(set(core)) == 1 and core[0] in ('A', '/') and (has_pad or len(tok) >= 24)
    if not is_uniform_binary:
        if not has_pad and _HEX_LIKE_RE.fullmatch(tok):
            return False
        if not has_pad and _WORD_DIGIT_ID_RE.fullmatch(tok):
            return False
        if _CAMEL_IDENT_RE.fullmatch(tok):
            return False
        if not is_urlsafe and '/' in core and not has_pad and '+' not in core:
            if all(_PATH_SEG_RE.fullmatch(seg) for seg in core.split('/')):
                return False
        if is_urlsafe and ('-' in core or '_' in core) and not has_pad:
            if all(_PATH_SEG_RE.fullmatch(seg) or seg.isupper() for seg in re.split(r'[-_]', core)):
                return False

        has_upper = any('A' <= ch <= 'Z' for ch in core)
        has_lower = any('a' <= ch <= 'z' for ch in core)
        has_digit = any('0' <= ch <= '9' for ch in core)
        has_sym = any(ch in '+/_-' for ch in core)
        lower_run_chars = sum(len(m.group(0)) for m in _LOWER_RUN_RE.finditer(core))
        if not has_sym and lower_run_chars / len(core) >= 0.40:
            return False
        if has_sym and not has_pad and lower_run_chars / len(core) >= 0.50:
            return False

        classes = sum((has_upper, has_lower, has_digit, has_sym))
        transitions = sum(1 for prev, curr in zip(core, core[1:]) if _char_class(prev) != _char_class(curr))
        if has_pad:
            if not (has_sym or classes >= 3 or (classes >= 2 and transitions >= 4)):
                return False
        elif is_urlsafe:
            if not (len(tok) >= 24 and has_upper and has_lower and has_digit and has_sym and transitions >= 6):
                return False
        elif len(tok) < 24:
            if not (
                (has_sym and classes >= 3 and transitions >= 3)
                or (classes >= 3 and transitions >= 6)
                or (has_upper and has_lower and transitions >= 5 and lower_run_chars == 0)
            ):
                return False
        elif not ((has_sym and classes >= 2 and transitions >= 4) or (classes >= 3 and transitions >= 6)):
            return False

    padded = tok + ('=' * (-len(tok) % 4))
    try:
        if is_urlsafe:
            raw = base64.b64decode(padded, altchars=b'-_', validate=True)
        else:
            raw = base64.b64decode(padded, validate=True)
    except (binascii.Error, ValueError):
        return False
    if not _is_binary_bytes(raw):
        return False
    if not has_pad and len(tok) < 24 and tok.isalpha():
        ctrl_count = sum(1 for byte in raw if (byte < 0x20 and byte not in (0x09, 0x0a, 0x0d)) or byte == 0x7f)
        if b'\x00' not in raw and ctrl_count / len(raw) < 0.5:
            return False
    return True


def _replace_url_query_value(match: re.Match[str]) -> str:
    prefix, value = match.group(1), match.group(2)
    if len(value) >= 80 or _is_raw_binary_base64(value):
        return f'{prefix}<已省略二进制内容>'
    return match.group(0)


def _replace_url_or_b64(match: re.Match[str]) -> str:
    url = match.group('url')
    if url is not None:
        if '?' not in url:
            return url
        return _URL_QUERY_VAL_RE.sub(_replace_url_query_value, url)
    tok = match.group('b64')
    if len(tok) >= 80 or _is_raw_binary_base64(tok):
        return '<已省略二进制内容>'
    return tok


def _replace_mime_base64(match: re.Match[str]) -> str:
    candidate = match.group(0)
    compact = _MIME_NEWLINE_RE.sub('', candidate)
    # 校验长度与严格 Base64 解码，避免误伤普通多行路径或文本。
    if len(compact) < 64 or len(compact) % 4 != 0:
        return candidate
    try:
        base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError):
        return candidate
    return '<已省略二进制内容>'


def _redact_text_blobs(text: str) -> str:
    cleaned = _DATA_URL_BASE64_RE.sub('<已省略二进制内容>', text)
    cleaned = _MIME_BASE64_RE.sub(_replace_mime_base64, cleaned)
    cleaned = _SHORT_BINARY_BASE64_RE.sub('<已省略二进制内容>', cleaned)
    return _URL_OR_B64_TOKEN_RE.sub(_replace_url_or_b64, cleaned)


def _truncate_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit - 1] + '…'


def _sanitize_text(text: str) -> str:
    # 必须在压缩换行空白之前完成多行 MIME 与 data URL Base64 脱敏。
    cleaned = _redact_text_blobs(text)
    cleaned = _CONTROL_CHAR_RE.sub('', cleaned)
    return _WHITESPACE_RE.sub(' ', cleaned).strip()


def _redact_json_value(value, *, _json_depth: int = 0):
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            if isinstance(key, str) and _is_sensitive_key(key):
                redacted[key] = '<已脱敏>'
            elif isinstance(key, str) and _is_reasoning_key(key):
                redacted[key] = '<已省略思考内容>'
            elif isinstance(key, str) and _is_base64_key(key) and _should_redact_base64_field(item):
                redacted[key] = '<已省略二进制内容>'
            elif isinstance(key, str) and _is_binary_bytes_key(key) and _should_redact_binary_bytes_value(item):
                redacted[key] = '<已省略二进制内容>'
            else:
                redacted[key] = _redact_json_value(item, _json_depth=_json_depth)
        return redacted
    if isinstance(value, list):
        return [_redact_json_value(item, _json_depth=_json_depth) for item in value]
    if isinstance(value, str):
        stripped = value.strip()
        # 递归解码并脱敏双重编码 JSON 字符串（上限 6 层），覆盖嵌套推理与二进制字段。
        if _json_depth < _MAX_JSON_REDACT_DEPTH and stripped and stripped[0] in '{[':
            try:
                nested = json.loads(stripped)
            except (TypeError, ValueError):
                nested = None
            if isinstance(nested, (dict, list)):
                return json.dumps(_redact_json_value(nested, _json_depth=_json_depth + 1), ensure_ascii=False)
        # 在 json.dumps 转义换行之前脱敏多行与短魔数 Base64 内容。
        return _redact_text_blobs(value)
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
        raw_key = str(key)
        clean_key = _sanitize_text(raw_key)
        if _is_sensitive_key(raw_key):
            value_text = '<已脱敏>'
        elif _is_reasoning_key(raw_key):
            value_text = '<已省略思考内容>'
        elif _is_base64_key(raw_key) and _should_redact_base64_field(value):
            value_text = '<已省略二进制内容>'
        elif _is_binary_bytes_key(raw_key) and _should_redact_binary_bytes_value(value):
            value_text = '<已省略二进制内容>'
        elif isinstance(value, str):
            value_text = _truncate_text(_sanitize_text(_redact_json_value(value)), _MAX_ARG_VALUE_LEN)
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
        elif isinstance(parsed, str):
            text = _redact_json_value(parsed)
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

    def _custom_excluded_tools(self) -> frozenset[str]:
        return self.excluded_tools - DEFAULT_ACTION_TRACE_EXCLUDED_TOOLS

    def _storage_field_for(self, field: str) -> str:
        # 自定义排除集合切换时隔离 action_trace 存储分区，避免旧向量在 limit=50 截断前挤占名额。
        if field != 'action_trace':
            return field
        custom = self._custom_excluded_tools()
        if not custom:
            return 'action_trace'
        tag = digest(','.join(sorted(custom)))[:16]
        return f'action_trace:{tag}'

    def _storage_source_id_for(self, field: str, source_id: str) -> str:
        if field != 'action_trace':
            return source_id
        storage_field = self._storage_field_for(field)
        if storage_field == 'action_trace':
            return source_id
        raw_suffix = source_id.removeprefix('action_trace:')
        candidate = f'{storage_field}:{raw_suffix}'
        if len(candidate) > 255:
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
            for field, source_id, text in public_sources(task, scope=self.scope, excluded_tools=self.excluded_tools)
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
        # 默认 all、无排除集合且任务未记录执行期排除工具时沿用既有缓存键；否则隔离键与标记。
        if self.scope == 'all' and not self.excluded_tools and not task_non_indexable:
            key = 'embedding:' + task.id + ':' + digest(self.embedding.space_id)
            marker = {'fields': fingerprints, 'dimensions': self.embedding.dimensions}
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
                task_ids=task_ids, field=self._storage_field_for(query.field), query=query.query, vector=vector, limit=50)
            for task_id, source_id, source_hash, score in rows:
                if task_id not in allowed:
                    continue
                task, _ = await self.repository.load(task_id)
                source = next(
                    (
                        text
                        for field, identifier, text in public_sources(task, scope=self.scope, excluded_tools=self.excluded_tools)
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
