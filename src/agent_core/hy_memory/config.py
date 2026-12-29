"""通用 `hy-memory` 长期认知记忆配置模型；不读取环境变量，全部由调用方显式传入。"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    SecretStr,
    StrictStr,
    TypeAdapter,
    field_validator,
    model_validator,
)

HyMemoryMode = Literal['lite', 'pro', 'ultra']
HyMemoryReasoningEffort = Literal['low', 'medium', 'high', 'xhigh']
HyMemoryLLMProtocol = Literal['vllm', 'entrance', 'openai_compatible']
HyMemoryOutputTokenParameter = Literal['max_tokens', 'max_completion_tokens']

_COLLECTION_NAME_RE = re.compile(r'^[A-Za-z0-9_-]{1,64}$')
_HTTP_URL_ADAPTER = TypeAdapter(HttpUrl)


def _empty_to_none(raw: object) -> object:
    if raw is None:
        return None
    if isinstance(raw, str):
        stripped = raw.strip()
        return stripped if stripped else None
    return raw


def _require_clean_identifier(value: str, *, label: str) -> str:
    if not value.strip() or value != value.strip():
        raise ValueError(f'{label} 不能为空白或含首尾空白')
    return value


class HyMemoryConfig(BaseModel):
    """通用 `hy-memory` 双轨长期记忆引擎配置（支持多作用域共享同一本地存储与模型客户端）。"""

    model_config = ConfigDict(frozen=True, extra='forbid', hide_input_in_errors=True)

    enabled: bool = Field(default=True, strict=True, description='是否启用双轨长期记忆引擎。')
    storage_dir: Path = Field(description='本地持久化目录（存放图库、向量库与同步状态）。')
    workspace_id: StrictStr | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description='默认长期记忆工作空间标识；多租户共享引擎时可省略并在派生作用域服务时传入。',
    )
    mode: HyMemoryMode = Field(default='ultra', description='hy-memory 深度模式：lite / pro / ultra。')
    language: StrictStr = Field(default='zh-Hans', min_length=2, max_length=16, description='抽取与归纳提示词语言码。')
    collection_name: StrictStr = Field(default='agent_memories', min_length=1, max_length=64, description='向量主集合名。')
    working_enabled: bool = Field(default=True, strict=True, description='是否启用生产力工作史记忆通道。')
    same_series_timeline_enabled: bool = Field(
        default=False,
        strict=True,
        description='是否在语义召回时合并同系列记忆为时间线（映射至 hy-memory recall.same_series_timeline_enabled）。',
    )

    llm_base_url: str | None = Field(default=None, description='记忆专用对话模型服务根地址。')
    llm_model: str | None = Field(default=None, description='记忆专用对话模型名称。')
    llm_api_key: SecretStr = Field(default_factory=lambda: SecretStr(''), description='记忆专用对话模型凭据。')
    llm_protocol: HyMemoryLLMProtocol = Field(
        default='vllm',
        description='记忆 LLM 协议形态：vllm / entrance / openai_compatible。',
    )
    llm_output_token_parameter: HyMemoryOutputTokenParameter | None = Field(
        default=None,
        description='记忆 LLM 输出上限参数名；留空时按 llm_protocol 自动推导。',
    )
    llm_enable_thinking: bool = Field(default=True, strict=True, description='记忆抽取与归纳时是否开启 thinking 模式（仅 vllm 与 entrance 协议透传）。')
    llm_reasoning_effort: HyMemoryReasoningEffort | None = Field(default='medium', description='thinking 推理强度。')
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0, allow_inf_nan=False, description='记忆抽取请求温度。')
    llm_max_tokens: int = Field(default=4096, ge=256, le=32768, strict=True, description='通用输出上限（预留 thinking 预算）。')
    llm_agent_max_tokens: int = Field(default=8192, ge=512, le=32768, strict=True, description='Extract/Reconcile/Evolve 输出上限。')
    llm_timeout_seconds: int = Field(default=180, ge=5, le=600, strict=True, description='记忆 LLM 请求超时时间（秒）。')
    llm_max_retries: int = Field(default=2, ge=1, le=5, strict=True, description='记忆 LLM 总尝试次数（至少 1）。')

    embedding_base_url: str | None = Field(default=None, description='记忆专用向量模型服务根地址。')
    embedding_model: str | None = Field(default=None, description='记忆专用向量模型名称。')
    embedding_api_key: SecretStr = Field(default_factory=lambda: SecretStr(''), description='记忆专用向量模型凭据。')
    embedding_dims: int | None = Field(default=None, ge=1, le=65536, strict=True, description='向量维度。')
    embedding_send_dimensions: bool = Field(default=False, strict=True, description='是否向 /v1/embeddings 发送 dimensions 参数。')
    embedding_timeout_seconds: int = Field(default=60, ge=5, le=300, strict=True, description='记忆向量请求超时时间（秒）。')
    embedding_batch_size: int = Field(default=32, ge=1, le=256, strict=True, description='批量向量化单批条数。')

    graph_buffer_pool_mb: int = Field(default=128, ge=32, le=4096, strict=True, description='Kuzu 图库缓冲池上限（MB）。')
    graph_max_threads: int = Field(default=2, ge=1, le=16, strict=True, description='Kuzu 图库最大线程数。')

    auto_evolve_every_n_writes: int = Field(default=10, ge=0, le=1000, strict=True, description='每 N 次写入触发后台 evolve；0 关闭。')
    auto_evolve_cooldown_seconds: int = Field(default=300, ge=0, le=86400, strict=True, description='后台 evolve 最小冷却时间（秒）。')
    working_tool_output_max_chars: int = Field(default=2000, ge=200, le=20000, strict=True, description='工作史归档单条工具输出截断上限。')

    @field_validator('llm_base_url', 'embedding_base_url', mode='before')
    @classmethod
    def _validate_optional_url(cls, value: object) -> str | None:
        normalized = _empty_to_none(value)
        if normalized is None:
            return None
        if not isinstance(normalized, str):
            raise ValueError('模型服务地址必须为字符串')
        parsed = _HTTP_URL_ADAPTER.validate_python(normalized)
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError('模型服务地址不能包含凭据、查询参数或片段')
        return normalized

    @field_validator('llm_model', 'embedding_model', 'llm_reasoning_effort', 'llm_output_token_parameter', mode='before')
    @classmethod
    def _normalize_optional_str(cls, value: object) -> object:
        return _empty_to_none(value)

    @field_validator('embedding_dims', mode='before')
    @classmethod
    def _normalize_optional_int(cls, value: object) -> object:
        return _empty_to_none(value)

    @field_validator('workspace_id', mode='before')
    @classmethod
    def _normalize_workspace_id(cls, value: object) -> object:
        return _empty_to_none(value)

    @field_validator('workspace_id')
    @classmethod
    def _validate_workspace_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_clean_identifier(value, label='workspace_id')

    @field_validator('language')
    @classmethod
    def _validate_language(cls, value: str) -> str:
        return _require_clean_identifier(value, label='language')

    @field_validator('collection_name')
    @classmethod
    def _validate_collection_name(cls, value: str) -> str:
        if not _COLLECTION_NAME_RE.match(value):
            raise ValueError('collection_name 仅允许 1-64 位字母、数字、下划线或短横线')
        return value

    @model_validator(mode='after')
    def _validate_llm_protocol(self) -> 'HyMemoryConfig':
        if self.llm_protocol == 'entrance' and self.llm_output_token_parameter == 'max_tokens':
            raise ValueError(
                'llm_protocol="entrance" 不允许使用 llm_output_token_parameter="max_tokens"，'
                '请保持留空或显式设为 "max_completion_tokens"'
            )
        return self

    @property
    def resolved_llm_output_token_parameter(self) -> HyMemoryOutputTokenParameter:
        """按显式配置或协议形态推导 `hy-memory` LLM 输出上限参数名。"""
        if self.llm_output_token_parameter is not None:
            return self.llm_output_token_parameter
        return 'max_tokens' if self.llm_protocol == 'vllm' else 'max_completion_tokens'


__all__ = [
    'HyMemoryConfig',
    'HyMemoryLLMProtocol',
    'HyMemoryMode',
    'HyMemoryOutputTokenParameter',
    'HyMemoryReasoningEffort',
    '_COLLECTION_NAME_RE',
    '_empty_to_none',
    '_require_clean_identifier',
]
