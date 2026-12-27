"""通用非 vLLM OpenAI-Compatible 向量模型（/v1/embeddings）Profile 与运行配置。

说明：
- 本模块仅定义公开协议字段白名单与预设，严禁硬编码任何私有网关域名、API Key 或默认通行证路径；
- 不读取宿主 `.env`，凭据与服务地址均由调用方显式传入。
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, SecretStr, field_validator, model_validator

from .openai_chat import ENTRANCE_PROFILE, _validate_endpoint_path

EmbeddingInputFormat = Literal['plain', 'qwen_instruct', 'vllm_chatml']
DEFAULT_QWEN_EMBEDDING_INSTRUCTION = (
    'Given a search query, retrieve relevant passages that answer the query'
)


def _require_non_blank_str(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f'{field_name} 不能为空白或包含首尾空白')
    return value


class OpenAIEmbeddingProfile(BaseModel):
    """显式声明某 OpenAI-Compatible 网关或供应商 `/v1/embeddings` 支持的字段与错误码映射。"""

    model_config = ConfigDict(frozen=True, extra='forbid', hide_input_in_errors=True)

    name: str = Field(min_length=1, max_length=64)
    embeddings_path: str = Field(default='/v1/embeddings', min_length=1)
    send_encoding_format: bool = Field(default=True, strict=True)
    supports_dimensions: bool = Field(default=False, strict=True)
    supports_user_field: bool = Field(default=True, strict=True)
    max_batch_size: int = Field(default=32, ge=1, le=2048, strict=True)
    retryable_error_codes: frozenset[str] = frozenset()
    request_error_codes: frozenset[str] = frozenset()

    @field_validator('embeddings_path')
    @classmethod
    def validate_embeddings_path(cls, value: str) -> str:
        return _validate_endpoint_path(value, field_name='embeddings_path')


# 公司 Entrance 网关向量模型预设：未确认开启 MRL 前默认不发送 dimensions，并复用网关错误码映射。
ENTRANCE_EMBEDDING_PROFILE = OpenAIEmbeddingProfile(
    name='entrance_embedding',
    embeddings_path='/v1/embeddings',
    send_encoding_format=True,
    supports_dimensions=False,
    supports_user_field=True,
    max_batch_size=32,
    retryable_error_codes=ENTRANCE_PROFILE.retryable_error_codes,
    request_error_codes=ENTRANCE_PROFILE.request_error_codes,
)

STANDARD_OPENAI_EMBEDDING_PROFILE = OpenAIEmbeddingProfile(
    name='standard_openai_embedding',
    embeddings_path='/v1/embeddings',
    send_encoding_format=True,
    supports_dimensions=True,
    supports_user_field=True,
    max_batch_size=64,
)

DASHSCOPE_EMBEDDING_PROFILE = OpenAIEmbeddingProfile(
    name='dashscope_embedding',
    embeddings_path='/compatible-mode/v1/embeddings',
    send_encoding_format=True,
    supports_dimensions=True,
    supports_user_field=False,
    max_batch_size=10,
)

SILICONFLOW_EMBEDDING_PROFILE = OpenAIEmbeddingProfile(
    name='siliconflow_embedding',
    embeddings_path='/v1/embeddings',
    send_encoding_format=True,
    supports_dimensions=False,
    supports_user_field=False,
    max_batch_size=32,
)


class OpenAIEmbeddingSettings(BaseModel):
    """通用 OpenAI-Compatible 向量模型配置；与 OpenAIChatSettings 平行且严格校验向量空间参数。"""

    model_config = ConfigDict(frozen=True, extra='forbid', hide_input_in_errors=True)

    provider: Literal['openai_compatible'] = 'openai_compatible'
    base_url: HttpUrl
    model: str = Field(min_length=1, max_length=200)
    space_id: str = Field(min_length=1, max_length=200)
    dimensions: int = Field(ge=1, le=65536, strict=True)
    profile: OpenAIEmbeddingProfile = Field(default=STANDARD_OPENAI_EMBEDDING_PROFILE)
    api_key: SecretStr = Field(default_factory=lambda: SecretStr(''))
    send_dimensions: bool = Field(default=False, strict=True)
    input_format: EmbeddingInputFormat = 'plain'
    query_prefix: str = ''
    document_prefix: str = ''
    query_instruction: str = DEFAULT_QWEN_EMBEDDING_INSTRUCTION
    batch_size: int | None = Field(default=None, ge=1, le=2048, strict=True)
    timeout_seconds: float = Field(default=60.0, gt=0, allow_inf_nan=False)
    max_retries: int = Field(default=3, ge=1, le=5, strict=True)
    max_concurrent_requests: int = Field(default=20, gt=0, strict=True)
    user: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator('model')
    @classmethod
    def validate_model(cls, value: str) -> str:
        return _require_non_blank_str(value, field_name='model')

    @field_validator('space_id')
    @classmethod
    def validate_space_id(cls, value: str) -> str:
        return _require_non_blank_str(value, field_name='space_id')

    @field_validator('user')
    @classmethod
    def validate_user(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_blank_str(value, field_name='user')

    @model_validator(mode='after')
    def validate_settings(self) -> 'OpenAIEmbeddingSettings':
        if (
            self.base_url.username
            or self.base_url.password
            or self.base_url.query
            or self.base_url.fragment
        ):
            raise ValueError('向量模型地址不能包含凭据、查询参数或片段')
        if self.send_dimensions and not self.profile.supports_dimensions:
            raise ValueError('当前向量模型 Profile 未启用 dimensions 参数支持')
        if self.user is not None and not self.profile.supports_user_field:
            raise ValueError('当前向量模型 Profile 不支持 user 字段')
        if self.batch_size is not None and self.batch_size > self.profile.max_batch_size:
            raise ValueError(
                f'batch_size（{self.batch_size}）不能超过当前 Profile 上限（{self.profile.max_batch_size}）'
            )
        if self.input_format == 'qwen_instruct':
            if self.query_prefix:
                raise ValueError('input_format="qwen_instruct" 时 query_prefix 必须为空')
            if not self.query_instruction.strip():
                raise ValueError('input_format="qwen_instruct" 时 query_instruction 不能为空白')
        elif self.input_format == 'vllm_chatml':
            if self.query_prefix or self.document_prefix:
                raise ValueError('input_format="vllm_chatml" 时 query_prefix 和 document_prefix 必须为空')
        return self

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size if self.batch_size is not None else self.profile.max_batch_size


__all__ = [
    'DASHSCOPE_EMBEDDING_PROFILE',
    'DEFAULT_QWEN_EMBEDDING_INSTRUCTION',
    'ENTRANCE_EMBEDDING_PROFILE',
    'EmbeddingInputFormat',
    'OpenAIEmbeddingProfile',
    'OpenAIEmbeddingSettings',
    'SILICONFLOW_EMBEDDING_PROFILE',
    'STANDARD_OPENAI_EMBEDDING_PROFILE',
]
