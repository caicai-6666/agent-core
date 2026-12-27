"""通用非 vLLM OpenAI-Compatible 协议 Profile、运行配置与显式通行证加载辅助。

说明：
- 本模块仅定义公开协议字段白名单，严禁硬编码任何私有网关域名或密钥；
- 不读取宿主 `.env` 或默认凭据路径，凭据仅在调用方显式传参时载入内存。
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import stat
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, SecretStr, field_validator, model_validator

from .mllm import MLLMGenerationSettings

SamplingField = Literal['temperature', 'top_p', 'presence_penalty', 'seed']
_ENTRANCE_ADDRESS_RE = re.compile(r'https://((?:[A-Za-z0-9-]{1,63}\.)+[A-Za-z][A-Za-z0-9-]{0,62})')
_ENTRANCE_PASS_RE = re.compile(r'aep_[A-Za-z0-9_\-]{43}')


def _validate_endpoint_path(value: str, *, field_name: str) -> str:
    if (
        not isinstance(value, str)
        or not value.startswith('/')
        or value != value.strip()
        or any(ch.isspace() or ch in ('?', '#', '\x00') for ch in value)
    ):
        raise ValueError(f'{field_name} 必须是以 / 开头且不含空白、查询参数或片段的路径')
    return value


class OpenAIChatProfile(BaseModel):
    """显式声明某 OpenAI-Compatible 网关或供应商支持的请求字段与错误码映射。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    name: str = Field(min_length=1, max_length=64)
    chat_completions_path: str = Field(default='/v1/chat/completions', min_length=1)
    tokenize_path: str | None = Field(default='/v1/tokenize')
    supports_batch_tokenize: bool = Field(default=True, strict=True)
    max_tokens_field: Literal['max_completion_tokens', 'max_tokens'] = 'max_completion_tokens'
    thinking_mode: Literal['none', 'enable_thinking', 'thinking_object'] = 'enable_thinking'
    allowed_sampling_fields: frozenset[SamplingField] = frozenset({'temperature', 'top_p'})
    supports_parallel_tool_calls: bool = Field(default=False, strict=True)
    supports_tool_strict: bool = Field(default=False, strict=True)
    supports_json_schema: bool = Field(default=False, strict=True)
    supports_stream_options_usage: bool = Field(default=True, strict=True)
    retryable_error_codes: frozenset[str] = frozenset()
    request_error_codes: frozenset[str] = frozenset()

    @field_validator('chat_completions_path')
    @classmethod
    def validate_chat_path(cls, value: str) -> str:
        return _validate_endpoint_path(value, field_name='chat_completions_path')

    @field_validator('tokenize_path')
    @classmethod
    def validate_tokenize_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_endpoint_path(value, field_name='tokenize_path')


# 公司 Entrance 网关协议预设：严格白名单字段，剥离 tools[*].function.strict，json_schema 走提示词降级。
ENTRANCE_PROFILE = OpenAIChatProfile(
    name='entrance',
    chat_completions_path='/v1/chat/completions',
    tokenize_path='/v1/tokenize',
    supports_batch_tokenize=True,
    max_tokens_field='max_completion_tokens',
    thinking_mode='enable_thinking',
    allowed_sampling_fields=frozenset({'temperature', 'top_p'}),
    supports_parallel_tool_calls=False,
    supports_tool_strict=False,
    supports_json_schema=False,
    supports_stream_options_usage=True,
    retryable_error_codes=frozenset({
        'too_many_at_once',
        'provider_busy',
        'book',
        'restarting',
        'provider_slow',
        'answer_cut',
        'waits',
    }),
    request_error_codes=frozenset({
        'model_unknown',
        'not_allowed',
        'missing',
        'wrong_value',
        'only_text',
        'not_json',
        'too_large',
        'not_found',
        'request_refused',
        'content_refused',
        'pass_unknown',
        'pass_stopped',
        'pass_ended',
        'person_stopped',
        'amount_used_up',
        'total_used_up',
        'model_closed',
        'provider_account',
    }),
)

DASHSCOPE_PROFILE = OpenAIChatProfile(
    name='dashscope',
    chat_completions_path='/compatible-mode/v1/chat/completions',
    tokenize_path=None,
    supports_batch_tokenize=False,
    max_tokens_field='max_completion_tokens',
    thinking_mode='enable_thinking',
    allowed_sampling_fields=frozenset({'temperature', 'top_p', 'presence_penalty', 'seed'}),
    supports_parallel_tool_calls=True,
    supports_tool_strict=False,
    supports_json_schema=True,
    supports_stream_options_usage=True,
)

DEEPSEEK_PROFILE = OpenAIChatProfile(
    name='deepseek',
    chat_completions_path='/chat/completions',
    tokenize_path=None,
    supports_batch_tokenize=False,
    max_tokens_field='max_tokens',
    thinking_mode='thinking_object',
    allowed_sampling_fields=frozenset({'temperature', 'top_p'}),
    supports_parallel_tool_calls=True,
    supports_tool_strict=False,
    supports_json_schema=False,
    supports_stream_options_usage=True,
)

SILICONFLOW_PROFILE = OpenAIChatProfile(
    name='siliconflow',
    chat_completions_path='/v1/chat/completions',
    tokenize_path=None,
    supports_batch_tokenize=False,
    max_tokens_field='max_tokens',
    thinking_mode='enable_thinking',
    allowed_sampling_fields=frozenset({'temperature', 'top_p'}),
    supports_parallel_tool_calls=True,
    supports_tool_strict=False,
    supports_json_schema=True,
    supports_stream_options_usage=True,
)

STANDARD_OPENAI_PROFILE = OpenAIChatProfile(
    name='standard_openai',
    chat_completions_path='/v1/chat/completions',
    tokenize_path=None,
    supports_batch_tokenize=False,
    max_tokens_field='max_completion_tokens',
    thinking_mode='none',
    allowed_sampling_fields=frozenset({'temperature', 'top_p', 'presence_penalty', 'seed'}),
    supports_parallel_tool_calls=True,
    supports_tool_strict=True,
    supports_json_schema=True,
    supports_stream_options_usage=True,
)


class OpenAIChatSettings(BaseModel):
    """通用非 vLLM OpenAI-Compatible 模型配置；与 MLLMSettings 平行且兼容 AgentCore。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    provider: Literal['openai_compatible'] = 'openai_compatible'
    base_url: HttpUrl
    model: str = Field(min_length=1, max_length=200)
    profile: OpenAIChatProfile = Field(default=STANDARD_OPENAI_PROFILE)
    api_key: SecretStr = Field(default_factory=lambda: SecretStr(''))
    tool_tag_enabled: Literal[False] = False
    timeout_seconds: float = Field(default=300.0, gt=0, allow_inf_nan=False)
    max_concurrent_requests: int = Field(default=20, gt=0)
    context_window_tokens: int = Field(default=131072, gt=0)
    generation: MLLMGenerationSettings = Field(default_factory=MLLMGenerationSettings)

    @field_validator('model')
    @classmethod
    def validate_model(cls, value: str) -> str:
        if not value.strip() or value != value.strip():
            raise ValueError('模型名称不能为空白或包含首尾空白')
        return value

    @model_validator(mode='after')
    def validate_connection(self) -> 'OpenAIChatSettings':
        if self.base_url.username or self.base_url.password or self.base_url.query or self.base_url.fragment:
            raise ValueError('模型地址不能包含凭据、查询参数或片段')
        if self.generation.max_completion_tokens >= self.context_window_tokens:
            raise ValueError('最大生成长度必须小于上下文窗口')
        return self


def join_endpoint_url(base_url: str, endpoint_path: str) -> str:
    """安全拼接基础地址与接口路径，自动消除末尾重叠前缀（如 /v1 + /v1/...）。"""
    _validate_endpoint_path(endpoint_path, field_name='endpoint_path')
    parts = urlsplit(str(base_url))
    if (
        parts.scheme not in {'http', 'https'}
        or not parts.netloc
        or parts.query
        or parts.fragment
        or parts.username
        or parts.password
    ):
        raise ValueError('模型地址必须是不含凭据、查询参数和片段的 HTTP(S) 地址')
    base_parts = [segment for segment in parts.path.split('/') if segment]
    end_parts = [segment for segment in endpoint_path.split('/') if segment]
    overlap = 0
    for size in range(min(len(base_parts), len(end_parts)), 0, -1):
        if base_parts[-size:] == end_parts[:size]:
            overlap = size
            break
    joined_path = '/' + '/'.join([*base_parts, *end_parts[overlap:]])
    return urlunsplit((parts.scheme, parts.netloc, joined_path, '', ''))


def load_entrance_pass_file(path: str | Path) -> tuple[str, SecretStr]:
    """显式读取调用方指定的 0600 私有通行证文件；不设默认路径且报错不含原文。"""
    target = Path(path)
    try:
        fd = os.open(str(target), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as error:
        raise ValueError('无法打开通行证文件，或路径为符号链接') from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError('通行证路径不是普通文件')
        if info.st_uid != os.getuid():
            raise ValueError('通行证文件属主与当前用户不一致')
        if stat.S_IMODE(info.st_mode) != 0o600:
            raise ValueError('通行证文件权限必须严格为 0600')
        with os.fdopen(fd, 'rb') as fp:
            fd = -1
            raw = fp.read(65537)
    finally:
        if fd != -1:
            os.close(fd)
    if len(raw) > 65536:
        raise ValueError('通行证文件体积超出安全上限')
    try:
        text = raw.decode('utf-8').removeprefix('\ufeff')
    except UnicodeDecodeError:
        raise ValueError('通行证文件不是合法 UTF-8 文本') from None

    pairs: list[tuple[str, str]] = []
    for line in text.splitlines():
        name, equals, value = (part.strip() for part in line.partition('='))
        if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
            value = value[1:-1]
        if equals and not name.startswith('#'):
            pairs.append((name, value))

    if any('aep_' in value and name != 'ENTRANCE_PASS' for name, value in pairs):
        raise ValueError('通行证只能出现在 ENTRANCE_PASS 配置项中')
    addresses = [value for name, value in pairs if name == 'ENTRANCE_ADDRESS']
    keys = [value for name, value in pairs if name == 'ENTRANCE_PASS']
    if len(addresses) != 1 or len(keys) != 1:
        raise ValueError('通行证文件必须各包含一行 ENTRANCE_ADDRESS 和 ENTRANCE_PASS')
    if not _ENTRANCE_ADDRESS_RE.fullmatch(addresses[0]):
        raise ValueError('ENTRANCE_ADDRESS 必须是纯 https 域名且不含端口或路径')
    if not _ENTRANCE_PASS_RE.fullmatch(keys[0]):
        raise ValueError('ENTRANCE_PASS 格式不符合预期')
    return addresses[0], SecretStr(keys[0])


__all__ = [
    'DASHSCOPE_PROFILE',
    'DEEPSEEK_PROFILE',
    'ENTRANCE_PROFILE',
    'OpenAIChatProfile',
    'OpenAIChatSettings',
    'SILICONFLOW_PROFILE',
    'STANDARD_OPENAI_PROFILE',
    'join_endpoint_url',
    'load_entrance_pass_file',
]
