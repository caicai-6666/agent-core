"""通用 `hy-memory` 长期认知记忆引擎封装：惰性加载重依赖、适配 vLLM 思考预算、Kuzu 资源上限与多作用域共享。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Collection
from contextlib import suppress
from datetime import datetime
import inspect
import logging
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..infrastructure.mllm import build_api_base_url
from .config import HyMemoryConfig, HyMemoryMode

if TYPE_CHECKING:
    from ..providers import EmbeddingProvider
    from ..tasks import TaskRepository
    from .service import HyMemoryService

logger = logging.getLogger(__name__)


class HyMemoryError(RuntimeError):
    """`hy-memory` 基础设施统一脱敏异常基类。"""

    def __init__(self, *, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f'[{code}] {detail}')


class HyMemoryNotConfiguredError(HyMemoryError):
    """记忆引擎未启用、缺少模型连接配置或未安装可选依赖 `hy-memory`。"""


class HyMemoryUnavailableError(HyMemoryError):
    """记忆引擎初始化失败、已关闭或底层模型/存储服务不可用。"""


class HyMemoryOperationError(HyMemoryError):
    """记忆读写、参数校验或模式约束触发的操作失败。"""


def _has_tool_trace(messages: list[dict[str, Any]]) -> bool:
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get('role') == 'tool':
            return True
        tool_calls = msg.get('tool_calls')
        if isinstance(tool_calls, list) and len(tool_calls) > 0:
            return True
    return False


def _build_llm_extra_body(config: HyMemoryConfig) -> dict[str, Any] | None:
    """按 LLM 协议形态构造 `extra_body`，严禁向非 vLLM 网关泄露私有模板字段。"""
    if config.llm_protocol == 'vllm':
        chat_template_kwargs: dict[str, Any] = {'enable_thinking': config.llm_enable_thinking}
        if config.llm_enable_thinking and config.llm_reasoning_effort:
            chat_template_kwargs['reasoning_effort'] = config.llm_reasoning_effort
        extra_body: dict[str, Any] = {'chat_template_kwargs': chat_template_kwargs}
        if config.llm_enable_thinking:
            # 覆盖 hy-memory 部分子模块写死的 256/512/1200 等小额度，防止思考 token 耗尽输出配额。
            extra_body[config.resolved_llm_output_token_parameter] = config.llm_agent_max_tokens
        return extra_body
    if config.llm_protocol == 'entrance':
        # Entrance 网关白名单拒绝 chat_template_kwargs、reasoning_effort 与 max_tokens。
        entrance_extra: dict[str, Any] = {'enable_thinking': config.llm_enable_thinking}
        if config.llm_enable_thinking:
            entrance_extra['max_completion_tokens'] = config.llm_agent_max_tokens
        return entrance_extra
    return None


def _validate_embedding_provider(provider: Any) -> None:
    """校验传入的共享 `EmbeddingProvider` 是否满足借用契约。"""
    if not callable(getattr(provider, 'embed', None)):
        raise TypeError('embedding_provider 必须提供可调用的 async embed(texts, purpose=...) 方法')
    space_id = getattr(provider, 'space_id', None)
    if not isinstance(space_id, str) or not space_id.strip():
        raise ValueError('embedding_provider.space_id 必须为非空字符串')
    dims = getattr(provider, 'dimensions', None)
    if type(dims) is not int or dims < 1:
        raise ValueError('embedding_provider.dimensions 必须为正整数')


def _accepts_embedding_service(factory: Callable[..., Any]) -> bool:
    """判断 `client_factory` 是否接受关键字参数 `embedding_service`（含 `**kwargs`）。"""
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return False
    for name, param in sig.parameters.items():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if name == 'embedding_service' and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


class CoreEmbeddingServiceAdapter:
    """将 `agent_core.providers.EmbeddingProvider` 适配为 `hy_memory` 的借用 `EmbeddingService`。

    `HyMemoryClient` 在独立后台写/查事件循环中调用本适配器，而 `OpenAIEmbeddingClient`
    等实现持有的 `httpx.AsyncClient` 绑定在调用方事件循环上；传入 `owner_loop` 后，
    跨循环调用会通过 `run_coroutine_threadsafe` 调度回 `owner_loop` 执行。
    本适配器不接管 `provider` 生命周期，`HyMemoryClient.close()` 与 `HyMemoryEngine.close()`
    均不会关闭底层 `provider`。
    """

    def __init__(
        self,
        provider: EmbeddingProvider,
        *,
        owner_loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        _validate_embedding_provider(provider)
        self._provider = provider
        self._owner_loop = owner_loop

    def _build_meta(self) -> dict[str, Any]:
        return {
            'cache_hit': False,
            'source': 'shared_embedding_provider',
            'space_id': self._provider.space_id,
        }

    async def _embed_texts(
        self,
        texts: list[str],
        *,
        purpose: Literal['query', 'document'],
    ) -> list[list[float]]:
        if not texts:
            return []
        owner_loop = self._owner_loop
        current_loop = asyncio.get_running_loop()
        if owner_loop is not None and current_loop is not owner_loop and owner_loop.is_running():
            raw_vectors = await asyncio.wrap_future(
                asyncio.run_coroutine_threadsafe(
                    self._provider.embed(texts, purpose=purpose),
                    owner_loop,
                )
            )
        else:
            raw_vectors = await self._provider.embed(texts, purpose=purpose)

        vectors = list(raw_vectors)
        if len(vectors) != len(texts):
            raise ValueError(
                f'共享 embedding_provider 返回向量数量不匹配：expected={len(texts)}, actual={len(vectors)}'
            )
        expected_dims = int(self._provider.dimensions)
        result: list[list[float]] = []
        for idx, raw_vec in enumerate(vectors):
            if isinstance(raw_vec, (str, bytes, dict)):
                raise TypeError(f'共享 embedding_provider 第 {idx} 条返回值不是数值向量序列')
            vec = [float(x) for x in raw_vec]
            if len(vec) != expected_dims:
                raise ValueError(
                    f'共享 embedding_provider 第 {idx} 条向量维度不匹配：'
                    f'expected={expected_dims}, actual={len(vec)}'
                )
            if not all(math.isfinite(x) for x in vec):
                raise ValueError(f'共享 embedding_provider 第 {idx} 条向量包含非有限浮点数')
            result.append(vec)
        return result

    async def embed(self, text: str, use_cache: bool = True) -> list[float]:
        del use_cache
        return (await self._embed_texts([text], purpose='query'))[0]

    async def embed_with_meta(
        self,
        text: str,
        use_cache: bool = True,
    ) -> tuple[list[float], dict[str, Any]]:
        return await self.embed(text, use_cache=use_cache), self._build_meta()

    async def embed_batch(self, texts: list[str], use_cache: bool = True) -> list[list[float]]:
        del use_cache
        if not texts:
            return []
        return await self._embed_texts(list(texts), purpose='document')

    async def embed_queued(self, text: str, use_cache: bool = True) -> list[float]:
        del use_cache
        return (await self._embed_texts([text], purpose='document'))[0]

    async def embed_queued_with_meta(
        self,
        text: str,
        use_cache: bool = True,
    ) -> tuple[list[float], dict[str, Any]]:
        return await self.embed_queued(text, use_cache=use_cache), self._build_meta()

    def get_embedding_dims(self) -> int:
        return int(self._provider.dimensions)


def build_hy_memory_config_dict(
    config: HyMemoryConfig,
    *,
    embedding_provider: EmbeddingProvider | None = None,
) -> dict[str, Any]:
    """根据 `HyMemoryConfig` 拼装 `hy-memory` 客户端配置字典（持久化目录统一收口至 `config.storage_dir`）。"""
    resolved_llm_base = (config.llm_base_url or '').strip()
    resolved_llm_model = (config.llm_model or '').strip()
    resolved_llm_key = config.llm_api_key.get_secret_value().strip() or 'EMPTY'
    if not resolved_llm_base or not resolved_llm_model:
        raise HyMemoryNotConfiguredError(
            code='MEMORY_LLM_NOT_CONFIGURED',
            detail='未配置记忆模型服务地址或模型名称（HyMemoryConfig.llm_base_url / llm_model）',
        )

    resolved_emb_base = (config.embedding_base_url or '').strip()
    resolved_emb_model = (config.embedding_model or '').strip()
    resolved_emb_key = config.embedding_api_key.get_secret_value().strip() or 'EMPTY'
    if embedding_provider is not None:
        _validate_embedding_provider(embedding_provider)
        if config.embedding_dims is not None and config.embedding_dims != embedding_provider.dimensions:
            raise HyMemoryNotConfiguredError(
                code='MEMORY_EMBEDDING_DIMS_MISMATCH',
                detail=(
                    f'HyMemoryConfig.embedding_dims（{config.embedding_dims}）与共享 '
                    f'embedding_provider.dimensions（{embedding_provider.dimensions}）不一致'
                ),
            )
        resolved_emb_dims = embedding_provider.dimensions
        embedder_config = {
            'provider': 'openai',
            'model': resolved_emb_model or embedding_provider.space_id,
            'api_key': resolved_emb_key if resolved_emb_base else 'BORROWED',
            'base_url': build_api_base_url(resolved_emb_base) if resolved_emb_base else 'http://127.0.0.1:0/v1',
            # 借用模式下向量化由 CoreEmbeddingServiceAdapter 委托共享 EmbeddingProvider 执行，此处仅占位元数据。
            'embedding_dims': resolved_emb_dims,
            'timeout': config.embedding_timeout_seconds,
            'batch_size': config.embedding_batch_size,
        }
    else:
        resolved_emb_dims = config.embedding_dims
        if not resolved_emb_base or not resolved_emb_model or not resolved_emb_dims:
            raise HyMemoryNotConfiguredError(
                code='MEMORY_EMBEDDING_NOT_CONFIGURED',
                detail='未配置记忆向量模型地址、模型名称或维度（HyMemoryConfig.embedding_*）',
            )
        embedder_config = {
            'provider': 'openai',
            'model': resolved_emb_model,
            'api_key': resolved_emb_key,
            'base_url': build_api_base_url(resolved_emb_base),
            # 非 Matryoshka 模型（如 qwen3-vl-embedding-8b）传 dimensions 会报错，关闭时置 0。
            'embedding_dims': resolved_emb_dims if config.embedding_send_dimensions else 0,
            'timeout': config.embedding_timeout_seconds,
            'batch_size': config.embedding_batch_size,
        }

    base_path = Path(config.storage_dir).resolve()
    return {
        'mode': config.mode,
        'language': config.language,
        'enable_graph': config.mode == 'ultra',
        'metrics_enabled': False,
        'llm': {
            'provider': 'openai',
            'model': resolved_llm_model,
            'api_key': resolved_llm_key,
            'base_url': build_api_base_url(resolved_llm_base),
            'temperature': config.llm_temperature,
            'max_tokens': config.llm_max_tokens,
            'agent_max_tokens': config.llm_agent_max_tokens,
            'timeout': config.llm_timeout_seconds,
            'max_retries': config.llm_max_retries,
            'output_token_parameter': config.resolved_llm_output_token_parameter,
            'extra_body': _build_llm_extra_body(config),
        },
        'embedder': embedder_config,
        'vector_store': {
            'provider': 'chroma',
            'collection_name': config.collection_name,
            'persist_directory': str(base_path / 'vector_db'),
            'embedding_dims': resolved_emb_dims,
        },
        'graph_store': {
            'provider': 'kuzu',
            'db_path': str(base_path / 'kuzu_db'),
            'buffer_pool_mb': config.graph_buffer_pool_mb,
            'max_threads': config.graph_max_threads,
        },
        'cache': {
            'backend': 'sqlite',
            'db_path': str(base_path / 'cache.db'),
        },
        'history': {
            'enable': True,
            'db_path': str(base_path / 'history.db'),
        },
        'coding': {
            'enable': config.working_enabled,
            'db_path': str(base_path / 'coding_memory.db'),
        },
        'recall': {
            'same_series_timeline_enabled': config.same_series_timeline_enabled,
        },
    }


def _default_hy_memory_client_factory(
    config_dict: dict[str, Any],
    mode: str,
    *,
    embedding_service: Any = None,
) -> Any:
    try:
        from hy_memory import HyMemoryClient  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        raise HyMemoryNotConfiguredError(
            code='MEMORY_EXTRA_NOT_INSTALLED',
            detail='未安装可选依赖 `hy-memory`，请先安装 `agent-core[hy-memory]`（或 `agent-core[brain-memory]` / `agent-core[brain]`）后重试。',
        ) from None
    return HyMemoryClient.from_config(config_dict, mode=mode, embedding_service=embedding_service)


def _extract_failure_code(result: dict[str, Any]) -> str:
    for key in ('agent_error_code', 'reconcile_error_code', 'error_code'):
        val = result.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return 'HY_MEMORY_OP_FAILED'


def _assert_result_success(op_name: str, result: Any) -> Any:
    if isinstance(result, dict) and result.get('success') is False:
        code = _extract_failure_code(result)
        logger.warning('hy-memory 操作返回失败: op=%s code=%s request_id=%s', op_name, code, result.get('request_id'))
        raise HyMemoryOperationError(
            code=code,
            detail=f'记忆操作 {op_name} 执行未成功（错误码：{code}）',
        )
    return result


class HyMemoryEngine:
    """`hy-memory` 客户端异步适配器：惰性加载可选依赖、线程安全关闭与多作用域共享派生。"""

    def __init__(
        self,
        config: HyMemoryConfig,
        *,
        embedding_provider: EmbeddingProvider | None = None,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        if embedding_provider is not None:
            _validate_embedding_provider(embedding_provider)
            if config.embedding_dims is not None and config.embedding_dims != embedding_provider.dimensions:
                raise ValueError(
                    f'HyMemoryConfig.embedding_dims（{config.embedding_dims}）与共享 '
                    f'embedding_provider.dimensions（{embedding_provider.dimensions}）不一致'
                )
        self._config = config
        self._embedding_provider = embedding_provider
        self._data_dir = Path(config.storage_dir).resolve()
        self._client_factory = client_factory or _default_hy_memory_client_factory

        self._client: Any = None
        self._init_lock = asyncio.Lock()
        self._closed = False

    @property
    def config(self) -> HyMemoryConfig:
        return self._config

    @property
    def settings(self) -> HyMemoryConfig:
        return self._config

    @property
    def embedding_provider(self) -> EmbeddingProvider | None:
        return self._embedding_provider

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    @property
    def enabled(self) -> bool:
        return self._config.enabled

    @property
    def mode(self) -> HyMemoryMode:
        return self._config.mode

    @property
    def is_initialized(self) -> bool:
        return self._client is not None and not self._closed

    def scope(
        self,
        *,
        user_id: str,
        workspace_id: str | None = None,
        agent_id: str = 'default_agent',
        tree_id: str | None = None,
        repository_provider: Callable[[], TaskRepository] | None = None,
        work_archive_source: str = 'agent_work_archive',
        session_prefix: str = 'agent',
        state_path: Path | None = None,
        extra_excluded_working_tools: Collection[str] = (),
    ) -> HyMemoryService:
        """在共享同一 `HyMemoryEngine` 的前提下，按 `(user_id, workspace_id, agent_id)` 派生独立作用域记忆服务。"""
        resolved_workspace = (workspace_id if workspace_id is not None else self._config.workspace_id) or ''
        resolved_workspace = resolved_workspace.strip()
        if not resolved_workspace:
            raise ValueError('派生作用域服务时必须提供非空 workspace_id，或在 HyMemoryConfig.workspace_id 中声明默认值')
        from .service import HyMemoryService

        return HyMemoryService(
            engine=self,
            user_id=user_id,
            workspace_id=resolved_workspace,
            agent_id=agent_id,
            tree_id=tree_id,
            repository_provider=repository_provider,
            work_archive_source=work_archive_source,
            session_prefix=session_prefix,
            state_path=state_path,
            extra_excluded_working_tools=extra_excluded_working_tools,
            owns_engine=False,
        )

    def build_config_dict(self) -> dict[str, Any]:
        """生成并校验 `hy-memory` 运行配置字典。"""
        return build_hy_memory_config_dict(self._config, embedding_provider=self._embedding_provider)

    def can_initialize(self) -> bool:
        """检查功能开关与模型参数是否完备（不触发网络或数据库创建）。"""
        if not self._config.enabled or self._closed:
            return False
        try:
            self.build_config_dict()
        except HyMemoryNotConfiguredError:
            return False
        return True

    def _create_client_sync(
        self,
        config_dict: dict[str, Any],
        *,
        embedding_service: Any = None,
    ) -> Any:
        self._data_dir.mkdir(parents=True, exist_ok=True)
        # hy_memory 内部日志与默认派生路径读取 MEMORY_DATA_DIR，强制收敛到受控目录。
        os.environ['MEMORY_DATA_DIR'] = str(self._data_dir)
        if embedding_service is None:
            return self._client_factory(config_dict, self._config.mode)
        if not _accepts_embedding_service(self._client_factory):
            raise TypeError(
                '自定义 client_factory 不接受 embedding_service 关键字参数，'
                '无法传入共享 EmbeddingProvider；请补充 embedding_service 参数或 **kwargs。'
            )
        return self._client_factory(config_dict, self._config.mode, embedding_service=embedding_service)

    async def _ensure_client(self) -> Any:
        if not self._config.enabled:
            raise HyMemoryNotConfiguredError(
                code='MEMORY_DISABLED',
                detail='长期记忆引擎已禁用（enabled=False）',
            )
        if self._closed:
            raise HyMemoryUnavailableError(
                code='MEMORY_CLOSED',
                detail='记忆引擎已关闭，不可继续调用',
            )
        if self._client is not None:
            return self._client

        async with self._init_lock:
            if self._closed:
                raise HyMemoryUnavailableError(
                    code='MEMORY_CLOSED',
                    detail='记忆引擎已关闭，不可继续调用',
                )
            if self._client is not None:
                return self._client
            config_dict = self.build_config_dict()
            embedding_service: CoreEmbeddingServiceAdapter | None = None
            if self._embedding_provider is not None:
                if not _accepts_embedding_service(self._client_factory):
                    raise TypeError(
                        '自定义 client_factory 不接受 embedding_service 关键字参数，'
                        '无法传入共享 EmbeddingProvider；请补充 embedding_service 参数或 **kwargs。'
                    )
                # 绑定调用方事件循环，保证后台写/查线程可安全复用共享 httpx 客户端。
                owner_loop = asyncio.get_running_loop()
                embedding_service = CoreEmbeddingServiceAdapter(
                    self._embedding_provider,
                    owner_loop=owner_loop,
                )
            try:
                client = await asyncio.to_thread(
                    self._create_client_sync,
                    config_dict,
                    embedding_service=embedding_service,
                )
            except HyMemoryError:
                raise
            except Exception as exc:
                logger.warning('hy-memory 客户端初始化失败: type=%s', type(exc).__name__)
                raise HyMemoryUnavailableError(
                    code='MEMORY_INIT_FAILED',
                    detail=f'记忆引擎初始化失败（{type(exc).__name__}）',
                ) from None
            self._client = client
            return client

    async def initialize(self) -> None:
        """显式预热记忆客户端；已初始化时幂等返回。"""
        await self._ensure_client()

    async def close(self) -> None:
        """幂等关闭记忆客户端并短暂等待后台异步追踪落盘。"""
        if self._closed:
            return
        self._closed = True
        client = self._client
        self._client = None
        if client is None:
            return
        with suppress(Exception):
            await asyncio.sleep(0.05)
        try:
            await asyncio.to_thread(client.close)
        except Exception as exc:
            logger.warning('关闭 hy-memory 客户端时发生非致命异常: type=%s', type(exc).__name__)

    async def _invoke(self, op_name: str, coro_factory: Callable[[Any], Any]) -> Any:
        client = await self._ensure_client()
        try:
            result = await coro_factory(client)
        except HyMemoryError:
            raise
        except (ValueError, TypeError) as exc:
            logger.warning('hy-memory 参数校验失败: op=%s type=%s', op_name, type(exc).__name__)
            raise HyMemoryOperationError(
                code='MEMORY_INVALID_ARGUMENT',
                detail=f'记忆操作 {op_name} 参数不合法',
            ) from None
        except Exception as exc:
            logger.warning('hy-memory 调用异常: op=%s type=%s', op_name, type(exc).__name__)
            raise HyMemoryUnavailableError(
                code='MEMORY_BACKEND_ERROR',
                detail=f'记忆操作 {op_name} 底层调用异常（{type(exc).__name__}）',
            ) from None
        return _assert_result_success(op_name, result)

    async def add_chat(
        self,
        data: str | list[dict[str, Any]],
        *,
        user_id: str,
        agent_id: str = 'default_agent',
        session_id: str = 'default_session',
        source: str = 'default',
        meta: dict[str, Any] | None = None,
        memory_at: datetime | None = None,
        request_id: str | None = None,
        language: str | None = None,
    ) -> dict[str, Any]:
        """写入 `chat` 场景认知记忆。"""
        if isinstance(data, str) and not data.strip():
            raise HyMemoryOperationError(code='EMPTY_INPUT', detail='chat 记忆文本不能为空')
        if isinstance(data, list) and not data:
            raise HyMemoryOperationError(code='EMPTY_INPUT', detail='chat 记忆消息列表不能为空')
        if not user_id or not user_id.strip():
            raise HyMemoryOperationError(code='MISSING_USER_ID', detail='写入记忆必须提供非空 user_id')

        return await self._invoke(
            'add_chat',
            lambda c: c.async_add(
                data,
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                source=source,
                scene='chat',
                memory_at=memory_at,
                request_id=request_id,
                meta=meta,
                language=language or self._config.language,
            ),
        )

    async def add_working(
        self,
        messages: list[dict[str, Any]],
        *,
        user_id: str,
        agent_id: str = 'default_agent',
        session_id: str = 'default_session',
        workspace_id: str | None = None,
        branch: str | None = None,
        source: str = 'default',
        meta: dict[str, Any] | None = None,
        memory_at: datetime | None = None,
        request_id: str | None = None,
        language: str | None = None,
    ) -> dict[str, Any]:
        """写入 `working` 生产力轨迹记忆；强制校验包含工具调用轨迹以防静默回退 `chat`。"""
        if not self._config.working_enabled:
            raise HyMemoryOperationError(
                code='WORKING_DISABLED',
                detail='working 记忆通道已禁用（working_enabled=False）',
            )
        if not user_id or not user_id.strip():
            raise HyMemoryOperationError(code='MISSING_USER_ID', detail='写入记忆必须提供非空 user_id')
        if not isinstance(messages, list) or not messages or not _has_tool_trace(messages):
            raise HyMemoryOperationError(
                code='MISSING_TOOL_TRACE',
                detail='working 记忆写入要求消息序列至少包含一条 tool_calls 或 role=tool 记录',
            )

        return await self._invoke(
            'add_working',
            lambda c: c.async_add(
                messages,
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                source=source,
                scene='working',
                workspace_id=workspace_id,
                branch=branch,
                memory_at=memory_at,
                request_id=request_id,
                meta=meta,
                language=language or self._config.language,
            ),
        )

    async def search(
        self,
        query: str,
        *,
        scene: Literal['chat', 'working', 'all'] = 'chat',
        user_ids: list[str],
        agent_ids: list[str] | None = None,
        session_ids: list[str] | None = None,
        workspace_id: str | None = None,
        branch: str | None = None,
        include_sources: list[str] | None = None,
        exclude_sources: list[str] | None = None,
        limit: int = 10,
        min_score: float = 0.4,
        working_fact_min_score: float | None = None,
        working_experience_min_score: float | None = None,
        schema_limit: int = 10,
        schema_min_score: float = 0.4,
        intention_limit: int = 0,
        created_after: float | None = None,
        rerank: bool = True,
    ) -> dict[str, Any]:
        """检索长期记忆（`chat`、`working` 或 `all`）。"""
        if not query or not query.strip():
            raise HyMemoryOperationError(code='EMPTY_QUERY', detail='检索 query 不能为空')
        if not user_ids or any(not uid or not uid.strip() for uid in user_ids):
            raise HyMemoryOperationError(code='MISSING_USER_ID', detail='检索必须提供非空 user_ids 列表')

        return await self._invoke(
            'search',
            lambda c: c.async_search(
                query,
                scene=scene,
                user_ids=user_ids,
                agent_ids=agent_ids,
                session_ids=session_ids,
                workspace_id=workspace_id,
                branch=branch,
                include_sources=include_sources,
                exclude_sources=exclude_sources,
                limit=limit,
                min_score=min_score,
                working_fact_min_score=working_fact_min_score,
                working_experience_min_score=working_experience_min_score,
                schema_limit=schema_limit,
                schema_min_score=schema_min_score,
                intention_limit=intention_limit,
                created_after=created_after,
                rerank=rerank,
            ),
        )

    async def evolve(
        self,
        *,
        user_id: str,
        agent_id: str = 'default_agent',
        max_batches: int | None = None,
        language: str | None = None,
    ) -> dict[str, Any]:
        """显式触发 System 2 全量认知归纳（仅 `ultra` 模式可用）。"""
        if self._config.mode != 'ultra':
            raise HyMemoryOperationError(
                code='EVOLVE_REQUIRES_ULTRA',
                detail=f'evolve 仅在 ultra 模式下可用，当前模式为 {self._config.mode}',
            )
        if not user_id or not user_id.strip():
            raise HyMemoryOperationError(code='MISSING_USER_ID', detail='evolve 必须提供非空 user_id')

        return await self._invoke(
            'evolve',
            lambda c: c.async_evolve(
                user_id=user_id,
                agent_id=agent_id,
                max_batches=max_batches,
                language=language or self._config.language,
            ),
        )

    async def get_user_profile(self, *, user_id: str) -> dict[str, Any]:
        """读取用户 L0 认知画像与归纳摘要。"""
        if not user_id or not user_id.strip():
            raise HyMemoryOperationError(code='MISSING_USER_ID', detail='get_user_profile 必须提供非空 user_id')
        return await self._invoke('get_user_profile', lambda c: c.async_get_user_profile(user_id=user_id))

    async def finalize_session(
        self,
        *,
        user_id: str,
        session_id: str,
        agent_id: str = 'default_agent',
        language: str | None = None,
    ) -> dict[str, Any]:
        """将单个会话归档固化为叙事节点。"""
        if not user_id or not user_id.strip() or not session_id or not session_id.strip():
            raise HyMemoryOperationError(code='MISSING_SCOPE', detail='finalize_session 需要非空 user_id 与 session_id')
        return await self._invoke(
            'finalize_session',
            lambda c: c.async_finalize_session(
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
                language=language or self._config.language,
            ),
        )

    async def get(
        self,
        memory_id: str,
        *,
        kind: Literal['chat', 'experience', 'fact'] | None = None,
        variant: Literal['working', 'coding'] | None = None,
    ) -> dict[str, Any] | None:
        """按 ID 读取单条记忆详情。"""
        if not memory_id or not memory_id.strip():
            raise HyMemoryOperationError(code='MISSING_MEMORY_ID', detail='memory_id 不能为空')
        return await self._invoke('get', lambda c: c.async_get(memory_id, kind=kind, variant=variant))

    async def update(
        self,
        memory_id: str,
        content: str,
        *,
        kind: Literal['chat', 'experience', 'fact'] | None = None,
        variant: Literal['working', 'coding'] | None = None,
        task: str | None = None,
    ) -> dict[str, Any]:
        """更新指定记忆正文。"""
        if not memory_id or not memory_id.strip() or not content or not content.strip():
            raise HyMemoryOperationError(code='INVALID_UPDATE', detail='memory_id 与 content 均不能为空')
        return await self._invoke(
            'update',
            lambda c: c.async_update(memory_id, content, kind=kind, variant=variant, task=task),
        )

    async def delete(
        self,
        memory_id: str,
        *,
        kind: Literal['chat', 'experience', 'fact'] | None = None,
        variant: Literal['working', 'coding'] | None = None,
    ) -> dict[str, Any]:
        """删除单条记忆。"""
        if not memory_id or not memory_id.strip():
            raise HyMemoryOperationError(code='MISSING_MEMORY_ID', detail='memory_id 不能为空')
        return await self._invoke('delete', lambda c: c.async_delete(memory_id, kind=kind, variant=variant))

    async def list_memories(
        self,
        *,
        user_id: str,
        agent_id: str | None = None,
        scene: Literal['chat', 'working', 'all'] = 'chat',
        workspace_id: str | None = None,
        branch: str | None = None,
        limit: int = 50,
        offset: int = 0,
        order: Literal['asc', 'desc'] = 'desc',
    ) -> dict[str, Any]:
        """列举指定用户的记忆条目。"""
        if not user_id or not user_id.strip():
            raise HyMemoryOperationError(code='MISSING_USER_ID', detail='list_memories 必须提供非空 user_id')
        return await self._invoke(
            'list_memories',
            lambda c: c.async_list_memories(
                user_id=user_id,
                agent_id=agent_id,
                scene=scene,
                workspace_id=workspace_id,
                branch=branch,
                limit=limit,
                offset=offset,
                order=order,
            ),
        )

    async def memory_stats(self, *, user_id: str) -> dict[str, Any]:
        """查询用户各场景记忆计数统计。"""
        if not user_id or not user_id.strip():
            raise HyMemoryOperationError(code='MISSING_USER_ID', detail='memory_stats 必须提供非空 user_id')
        return await self._invoke('memory_stats', lambda c: c.async_memory_stats(user_id=user_id))


__all__ = [
    'CoreEmbeddingServiceAdapter',
    'HyMemoryEngine',
    'HyMemoryError',
    'HyMemoryNotConfiguredError',
    'HyMemoryOperationError',
    'HyMemoryUnavailableError',
    'build_hy_memory_config_dict',
]
