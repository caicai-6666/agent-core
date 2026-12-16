"""应用大脑（主 Agent）纯 Pydantic 配置模型；库内不读取 .env，全部由宿主显式构造传入。"""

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

# 保留工作区草稿与上下文压缩，排除面向终端前台流式播报的 emit_progress。
BRAIN_DEFAULT_BUILTIN_NAMES: tuple[str, ...] = (
    'workspace_add',
    'workspace_replace',
    'workspace_delete',
    'compact_context',
)

BrainMemoryMode = Literal['lite', 'pro', 'ultra']
BrainMemoryReasoningEffort = Literal['low', 'medium', 'high', 'xhigh']

_COLLECTION_NAME_RE = re.compile(r'^[A-Za-z0-9_-]{1,64}$')
_MESSAGE_PREFIX_RE = re.compile(r'^[A-Za-z][A-Za-z0-9_-]*$')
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


class BrainAgentConfig(BaseModel):
    """主 Agent 运行与装配骨架配置。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    owner_id: StrictStr = Field(min_length=1, max_length=64, description='主 Agent 在存储中的独占 owner 标识。')
    max_rounds: int = Field(default=24, ge=1, le=200, strict=True, description='单轮任务允许的最大模型推理轮数。')
    max_consecutive_errors: int = Field(default=3, ge=1, le=10, strict=True, description='连续纠错允许的最大失败次数。')
    session_capacity: int = Field(default=4, ge=1, le=64, strict=True, description='会话驻留池容量。')
    session_ttl_seconds: float = Field(default=3600.0, gt=0, allow_inf_nan=False, description='会话空闲淘汰时间（秒）。')
    workspace_retention: Literal['per_node', 'latest'] = Field(
        default='latest',
        description='任务树工作区保留策略；常驻应用大脑默认使用 latest。',
    )
    # 关闭内置向量记忆工具，避免与外部记忆引擎重复向量化或写入内置 memory 表。
    memory_tools: bool = Field(default=False, strict=True, description='是否启用内置向量记忆检索工具。')
    auto_index_memory: bool | None = Field(
        default=None,
        description='任务结束后是否自动执行内置向量索引；None 表示跟随 memory_tools。',
    )
    reminder_tools: bool = Field(default=True, strict=True, description='是否启用定时自我提醒工具。')
    file_note_tools: bool = Field(default=False, strict=True, description='是否启用内置文件备忘工具。')
    builtin_names: tuple[StrictStr, ...] = Field(
        default=BRAIN_DEFAULT_BUILTIN_NAMES,
        description='启用的基础内置工具名称列表。',
    )
    lease_seconds: float = Field(default=300.0, gt=0, allow_inf_nan=False, description='在途任务执行租约时长（秒）。')

    @field_validator('owner_id')
    @classmethod
    def _validate_owner_id(cls, value: str) -> str:
        return _require_clean_identifier(value, label='owner_id')

    @field_validator('auto_index_memory')
    @classmethod
    def _validate_auto_index_memory(cls, value: bool | None) -> bool | None:
        if value is not None and type(value) is not bool:
            raise ValueError('auto_index_memory 必须为布尔值或 None')
        return value


class BrainRuntimeConfig(BaseModel):
    """主 Agent 单飞常驻调度与软中断运行配置。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    owner_id: StrictStr = Field(min_length=1, max_length=64, description='主 Agent 独占 owner 标识。')
    tree_id: StrictStr = Field(default='brain-main', min_length=1, max_length=64, description='主 Agent 线性长期演化任务树 ID。')
    runtime_enabled: bool = Field(default=True, strict=True, description='是否启动后台协调循环。')
    scheduler_poll_seconds: float = Field(default=30.0, gt=0, allow_inf_nan=False, description='空闲调度巡检间隔（秒）。')
    heartbeat_interval_seconds: int = Field(
        default=600,
        strict=True,
        description='例行后台心跳间隔（秒），-1 表示关闭自动心跳。',
    )
    reconcile_failed_heartbeat: bool = Field(
        default=True,
        strict=True,
        description='调度检查时是否自动确认释放已终止但未销账的心跳占位。',
    )
    max_mid_turn_absorbs: int = Field(default=3, ge=1, le=10, strict=True, description='单轮允许执行中吸收未读消息的最大批次数。')
    requeue_on_transient_failure: bool = Field(
        default=False,
        strict=True,
        description='收件箱轮次在零外部副作用前提下遇瞬时异常时，是否自动将本批消息重新入队。',
    )
    transient_retry_base_seconds: float = Field(default=2.0, gt=0, allow_inf_nan=False, description='瞬时失败自动重入队的初始退避秒数。')
    transient_retry_max_seconds: float = Field(default=60.0, gt=0, allow_inf_nan=False, description='瞬时失败自动重入队的最大退避秒数。')

    @field_validator('owner_id', 'tree_id')
    @classmethod
    def _validate_ids(cls, value: str, info) -> str:
        return _require_clean_identifier(value, label=info.field_name)

    @field_validator('heartbeat_interval_seconds')
    @classmethod
    def _validate_heartbeat_interval(cls, value: int) -> int:
        if value != -1 and value <= 0:
            raise ValueError('heartbeat_interval_seconds 必须为正整数秒，或设为 -1 关闭')
        return value

    @model_validator(mode='after')
    def _validate_retry_bounds(self) -> BrainRuntimeConfig:
        if self.transient_retry_max_seconds < self.transient_retry_base_seconds:
            raise ValueError('transient_retry_max_seconds 不能小于 transient_retry_base_seconds')
        return self


class BrainSkillsConfig(BaseModel):
    """主 Agent 双通道 Skill 包存储策略配置。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    hard_skills_dir: Path = Field(description='开发者维护的硬进化 Skill 只读目录。')
    soft_skills_dir: Path = Field(description='主 Agent 自主维护的软进化 Skill 可读写目录。')
    max_file_bytes: int = Field(default=131072, ge=1024, le=1048576, strict=True, description='单个 Skill 文件最大字节数。')
    max_files_per_soft_skill: int = Field(default=20, ge=1, le=100, strict=True, description='单个软 Skill 包最大文件数。')


class BrainMemoryConfig(BaseModel):
    """主 Agent 双轨长期认知记忆（hy-memory）配置。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    enabled: bool = Field(default=True, strict=True, description='是否启用双轨长期记忆引擎。')
    storage_dir: Path = Field(description='本地持久化目录（存放图库、向量库与同步状态）。')
    workspace_id: StrictStr = Field(min_length=1, max_length=64, description='长期记忆工作空间标识（建议与 app_code 一致）。')
    mode: BrainMemoryMode = Field(default='ultra', description='hy-memory 深度模式：lite / pro / ultra。')
    language: StrictStr = Field(default='zh-Hans', min_length=2, max_length=16, description='抽取与归纳提示词语言码。')
    collection_name: StrictStr = Field(default='brain_memories', min_length=1, max_length=64, description='向量主集合名。')
    working_enabled: bool = Field(default=True, strict=True, description='是否启用生产力工作史记忆通道。')

    llm_base_url: str | None = Field(default=None, description='记忆专用对话模型服务根地址。')
    llm_model: str | None = Field(default=None, description='记忆专用对话模型名称。')
    llm_api_key: SecretStr = Field(default_factory=lambda: SecretStr(''), description='记忆专用对话模型凭据。')
    llm_enable_thinking: bool = Field(default=True, strict=True, description='调用本地 vLLM 记忆抽取与归纳时是否开启 thinking 模式。')
    llm_reasoning_effort: BrainMemoryReasoningEffort | None = Field(default='medium', description='thinking 推理强度。')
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

    @field_validator('llm_model', 'embedding_model', 'llm_reasoning_effort', mode='before')
    @classmethod
    def _normalize_optional_str(cls, value: object) -> object:
        return _empty_to_none(value)

    @field_validator('embedding_dims', mode='before')
    @classmethod
    def _normalize_optional_int(cls, value: object) -> object:
        return _empty_to_none(value)

    @field_validator('workspace_id')
    @classmethod
    def _validate_workspace_id(cls, value: str) -> str:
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


class MiddlewareClientConfig(BaseModel):
    """middleware-service 平台注册与认证对接配置。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    base_url: HttpUrl | None = Field(default=None, description='中间件根地址（HTTP/HTTPS）。')
    platform_code: StrictStr = Field(
        pattern=r'^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$',
        description='当前应用在中间件注册的 platform_code。',
    )
    secret: SecretStr = Field(default_factory=lambda: SecretStr(''), exclude=True, description='平台认证密钥。')
    request_timeout_seconds: float = Field(default=40.0, gt=0, allow_inf_nan=False, description='单次 HTTP 请求超时（秒）。')
    retry_interval_seconds: float = Field(default=30.0, gt=0, allow_inf_nan=False, description='连接失败重试间隔（秒）。')

    @model_validator(mode='after')
    def validate_connection(self) -> MiddlewareClientConfig:
        """校验中间件地址格式与地址/密钥成对配置。"""
        if self.base_url is not None and (
            self.base_url.path not in (None, '/')
            or self.base_url.query is not None
            or self.base_url.fragment is not None
            or self.base_url.username is not None
            or self.base_url.password is not None
        ):
            raise ValueError('中间件地址必须是无凭据、路径和查询参数的 HTTP/HTTPS 根地址')
        if (self.base_url is not None) != bool(self.secret.get_secret_value().strip()):
            raise ValueError('中间件地址与密钥必须同时配置')
        return self

    @property
    def enabled(self) -> bool:
        return self.base_url is not None


class BrainChannelConfig(BaseModel):
    """主 Agent 跨平台双向消息通道与文件存储配置。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    channel_enabled: bool = Field(default=True, strict=True, description='是否启用与中间件的下行轮询循环。')
    poll_interval_seconds: float = Field(default=5.0, gt=0, allow_inf_nan=False, description='空闲轮询间隔（秒）。')
    retry_interval_seconds: float = Field(default=15.0, gt=0, allow_inf_nan=False, description='失败退避间隔（秒）。')
    max_batch: int = Field(default=20, ge=1, le=100, strict=True, description='单轮连续拉取与确认的最大消息数。')
    max_file_bytes: int = Field(default=20 * 1024 * 1024, ge=1024, le=52_428_800, strict=True, description='单个 PDF 附件最大字节数。')
    storage_dir: Path = Field(description='跨平台消息 PDF 附件与提案草稿持久根目录。')
    message_id_prefix: StrictStr = Field(
        default='msg_brain_',
        min_length=1,
        max_length=32,
        description='生成上行消息 ID 的前缀。',
    )

    @field_validator('message_id_prefix')
    @classmethod
    def _validate_prefix(cls, value: str) -> str:
        _require_clean_identifier(value, label='message_id_prefix')
        if not _MESSAGE_PREFIX_RE.match(value):
            raise ValueError('message_id_prefix 须以字母开头，仅含字母、数字、下划线或短横线')
        return value


class BrainGroupChannelConfig(BaseModel):
    """主 Agent 跨平台多群协作通道（agent-group）配置。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    enabled: bool = Field(default=True, strict=True, description='是否启用多群协作后台拉取与群工具能力。')
    poll_interval_seconds: float = Field(default=5.0, gt=0, allow_inf_nan=False, description='空闲跨群聚合拉取间隔（秒）。')
    retry_interval_seconds: float = Field(default=15.0, gt=0, allow_inf_nan=False, description='拉取失败退避重试间隔（秒）。')
    room_sync_interval_seconds: float = Field(default=60.0, gt=0, allow_inf_nan=False, description='定期同步全量群清单与成员快照间隔（秒）。')
    max_batch: int = Field(default=20, ge=1, le=100, strict=True, description='单次聚合 pull 的最大消息条数。')
    max_inline_messages_per_room: int = Field(
        default=15,
        ge=1,
        le=100,
        strict=True,
        description='开场或工具读取渲染时，单个群最多直接展开的未读消息条数；超出部分自动折叠提示回查历史。',
    )
    max_pre_send_deferrals_per_room: int = Field(
        default=2,
        ge=0,
        le=10,
        strict=True,
        description='单轮执行内，针对同一目标群的发前同群未读门禁最多暂缓发送次数（0 表示关闭发前暂缓，防热闹群活锁）。',
    )
    auto_sync_before_send: bool = Field(
        default=True,
        strict=True,
        description='调用 send_group_message 前是否先执行极速单群 pull(room_ids=[room_id]) 对齐最新发言。',
    )
    message_id_prefix: StrictStr = Field(
        default='msg_grp_',
        min_length=1,
        max_length=32,
        description='生成群聊上行 message_id 的前缀（匹配 ^[A-Za-z][A-Za-z0-9_-]*$）。',
    )

    @field_validator('message_id_prefix')
    @classmethod
    def _validate_group_prefix(cls, value: str) -> str:
        _require_clean_identifier(value, label='message_id_prefix')
        if not _MESSAGE_PREFIX_RE.match(value):
            raise ValueError('message_id_prefix 须以字母开头，仅含字母、数字、下划线或短横线')
        return value


__all__ = [
    'BRAIN_DEFAULT_BUILTIN_NAMES',
    'BrainAgentConfig',
    'BrainChannelConfig',
    'BrainGroupChannelConfig',
    'BrainMemoryConfig',
    'BrainMemoryMode',
    'BrainMemoryReasoningEffort',
    'BrainRuntimeConfig',
    'BrainSkillsConfig',
    'MiddlewareClientConfig',
]
