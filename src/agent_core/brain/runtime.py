"""应用大脑（主 Agent）单飞常驻调度协调器：收件箱优先、定时器兜底、软打断门禁与优雅停机。"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from contextlib import suppress
import inspect
import logging
from typing import TYPE_CHECKING, Any

from ..adapters.sqlite import SQLiteStorage
from ..agent import Agent
from ..core.prompt import PromptOptions
from ..core.tool import RegisteredTool
from ..providers import Models, RuntimeSettings
from ..scheduler import SchedulerSettings
from .agent import create_brain_agent
from .config import (
    BrainAgentConfig,
    BrainChannelConfig,
    BrainMemoryConfig,
    BrainRuntimeConfig,
    BrainSkillsConfig,
    MiddlewareClientConfig,
)
from .context import build_background_wakeup_turn_inputs, build_ops_message_turn_inputs
from .guard import BrainInboxGuard, InboxSource
from .prompt import (
    BRAIN_HEARTBEAT_MESSAGE,
    BrainPromptSpec,
    BrainTurnContext,
    BrainWakeupReason,
)
from .skills import BrainSkillStore, HardSkillToolRegistry, HardSkillToolSpec

if TYPE_CHECKING:
    from .memory import BrainMemoryService

logger = logging.getLogger(__name__)


class BrainRuntime:
    """管理常驻应用大脑 `Agent`、收件箱软中断守卫与单飞后台协调循环。"""

    def __init__(
        self,
        *,
        models: Models | None = None,
        storage: Any = None,
        storage_factory: Callable[[], Any | Awaitable[Any]] | None = None,
        agent_config: BrainAgentConfig,
        runtime_config: BrainRuntimeConfig,
        prompt_spec: BrainPromptSpec | None = None,
        role: str | None = None,
        settings: RuntimeSettings | None = None,
        prompt_options: PromptOptions | None = None,
        tools: Sequence[RegisteredTool] = (),
        tool_factory: Callable[..., Sequence[RegisteredTool]] | None = None,
        extra_tools_loader: Callable[[], Sequence[RegisteredTool] | Awaitable[Sequence[RegisteredTool]]] | None = None,
        tool_hooks: Any = None,
        dynamic_context_provider: Callable[[], str | None | Awaitable[str | None]] | None = None,
        models_factory: Callable[[], tuple[Models, Sequence[Callable[[], Any]]]] | None = None,
        get_models_and_settings: Callable[[], Awaitable[tuple[Models, RuntimeSettings]]] | None = None,
        inbox: InboxSource | None = None,
        skills: BrainSkillsConfig | None = None,
        skill_store: BrainSkillStore | None = None,
        hard_skill_tools: HardSkillToolRegistry | Sequence[HardSkillToolSpec] | None = None,
        memory: BrainMemoryConfig | None = None,
        memory_service: BrainMemoryService | None = None,
        memory_client_factory: Callable[[dict[str, Any], str], Any] | None = None,
        channel: BrainChannelConfig | None = None,
        middleware: MiddlewareClientConfig | None = None,
        middleware_session: Any = None,
        channel_repository: Any = None,
        middleware_client: Any = None,
        extra_capabilities: Sequence[str] = (),
        has_external_side_effect: Callable[[], bool] | None = None,
        on_idle: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        if agent_config.owner_id != runtime_config.owner_id:
            raise ValueError('agent_config.owner_id 与 runtime_config.owner_id 必须一致')
        if storage is not None and storage_factory is not None:
            raise ValueError('storage 与 storage_factory 不能同时传入')
        if models is None and models_factory is None and get_models_and_settings is None:
            raise ValueError('必须提供 models、models_factory 或 get_models_and_settings')
        if role is None and prompt_spec is None:
            raise ValueError('必须提供 prompt_spec 或显式 role')

        self._injected_models = models
        self._storage = storage
        self._storage_factory = storage_factory
        self._agent_config = agent_config
        self._runtime_config = runtime_config
        self._prompt_spec = prompt_spec
        self._role = role
        self._runtime_settings = settings
        self._prompt_options = prompt_options
        self._tools = tuple(tools)
        self._tool_factory = tool_factory
        self._extra_tools_loader = extra_tools_loader
        self._tool_hooks = tool_hooks
        self._dynamic_context_provider = dynamic_context_provider
        self._models_factory = models_factory
        self._get_models_and_settings = get_models_and_settings
        self._inbox = inbox
        self._skill_store: BrainSkillStore | None = None
        if skill_store is not None:
            if skills is not None:
                raise ValueError('skill_store 与 skills 不能同时传入')
            if hard_skill_tools is not None:
                raise ValueError('传入外部 skill_store 时不能同时配置 hard_skill_tools，请直接在 skill_store 内注册硬技能工具')
            self._skill_store = skill_store
        elif skills is not None:
            if isinstance(hard_skill_tools, HardSkillToolRegistry):
                hard_registry = hard_skill_tools
            else:
                hard_registry = HardSkillToolRegistry()
                if hard_skill_tools is not None:
                    for spec in hard_skill_tools:
                        hard_registry.register(spec)
            self._skill_store = BrainSkillStore.from_config(skills, hard_tool_registry=hard_registry)
        elif hard_skill_tools is not None:
            raise ValueError('提供 hard_skill_tools 时必须同时配置 skills=BrainSkillsConfig(...)')
        self._memory_service: Any = None
        self._owns_memory_service = False
        if memory_service is not None:
            if memory is not None:
                raise ValueError('memory_service 与 memory 不能同时传入')
            if memory_client_factory is not None:
                raise ValueError('传入外部 memory_service 时不能同时配置 memory_client_factory')
            self._memory_service = memory_service
            self._owns_memory_service = False
        elif memory is not None and memory.enabled:
            from .memory import BrainMemoryService, HyMemoryEngine

            engine = HyMemoryEngine(memory, client_factory=memory_client_factory)
            self._memory_service = BrainMemoryService(
                engine=engine,
                owner_id=runtime_config.owner_id,
                tree_id=runtime_config.tree_id,
                workspace_id=memory.workspace_id,
                owns_engine=True,
            )
            self._owns_memory_service = True
        self._ops_channel: Any = None
        self._middleware_session: Any = None
        self._owns_middleware_session = False
        if channel is not None:
            if middleware is None:
                raise ValueError('启用 channel=BrainChannelConfig(...) 时必须同时提供 middleware=MiddlewareClientConfig(...)')
            if inbox is not None:
                raise ValueError('启用 channel=BrainChannelConfig(...) 时将自动托管持久化收件箱，不能同时传入自定义 inbox')
            from .channel import (
                BrainChannelFileStore,
                BrainOpsChannelService,
                InMemoryBrainChannelRepository,
                MiddlewareSessionService,
                MySQLBrainChannelRepository,
                SQLiteBrainChannelRepository,
            )

            if channel_repository is not None:
                repo = channel_repository
            elif isinstance(storage, SQLiteStorage):
                repo = SQLiteBrainChannelRepository(storage)
            elif storage is not None and hasattr(storage, 'pool'):
                repo = MySQLBrainChannelRepository(storage)
            elif storage_factory is not None:
                raise ValueError('使用 storage_factory 懒连接存储并启用 channel 时，必须显式提供 channel_repository')
            else:
                repo = InMemoryBrainChannelRepository()

            if middleware_session is not None:
                session_svc = middleware_session
                self._owns_middleware_session = False
            else:
                session_svc = MiddlewareSessionService(middleware, client=middleware_client)
                self._owns_middleware_session = True
            self._middleware_session = session_svc

            file_store = BrainChannelFileStore(channel.storage_dir)
            self._ops_channel = BrainOpsChannelService(
                repository=repo,
                file_store=file_store,
                session=session_svc,
                middleware_config=middleware,
                channel_config=channel,
                client=middleware_client,
                on_new_inbound=self.notify_new_messages,
            )
            self._inbox = self._ops_channel.inbox
        elif middleware is not None:
            raise ValueError('提供 middleware=MiddlewareClientConfig(...) 时必须同时配置 channel=BrainChannelConfig(...)')
        self._extra_capabilities = tuple(extra_capabilities)
        self._has_external_side_effect = has_external_side_effect
        self._on_idle = on_idle

        # 统一基于最终解析后的 self._inbox（含 channel 自动托管的 PersistentOpsInbox）构造守卫，避免被空入参覆盖。
        self._inbox_guard: BrainInboxGuard | None = (
            BrainInboxGuard(self._inbox, max_mid_turn_absorbs=runtime_config.max_mid_turn_absorbs)
            if self._inbox is not None
            else None
        )
        self._agent: Agent | None = None
        self._scheduler: Any = None
        self._model_cleanups: list[Callable[[], Any]] = []
        self._build_lock = asyncio.Lock()
        self._turn_lock = asyncio.Lock()
        self._wake_event = asyncio.Event()
        self._close_event = asyncio.Event()
        self._loop_task: asyncio.Task[None] | None = None
        self._consecutive_transient_failures = 0
        self._closed = False

    @property
    def inbox_guard(self) -> BrainInboxGuard | None:
        return self._inbox_guard

    @property
    def skill_store(self) -> BrainSkillStore | None:
        return self._skill_store

    @property
    def memory_service(self) -> Any:
        return self._memory_service

    @property
    def ops_channel(self) -> Any:
        return self._ops_channel

    @property
    def middleware_session(self) -> Any:
        return self._middleware_session

    @property
    def closed(self) -> bool:
        return self._closed

    def notify_new_messages(self) -> None:
        """收到新下行消息时立即唤醒后台协调循环。"""
        self._wake_event.set()

    def _has_unread_inbox(self) -> bool:
        return bool(self._inbox is not None and self._inbox.peek_unread())

    def _describe_capabilities(self) -> tuple[str, ...]:
        caps = ['工作区与自我定时提醒']
        if self._skill_store is not None:
            caps.append('双通道 Skill 包管理（硬 Skill 只读 / 软 Skill 读写）')
        if self._memory_service is not None:
            caps.append('长期认知与经验记忆（全局认知画像、认知沉淀、工作轨迹归档与语义召回）')
        if self._ops_channel is not None:
            caps.append('ops-platform 双向消息/提案发送与 PDF 阅览')
        for item in self._extra_capabilities:
            stripped = item.strip()
            if stripped and stripped not in caps:
                caps.append(stripped)
        return tuple(caps)

    def _build_turn_context(self, *, wakeup_reason: BrainWakeupReason, message_count: int = 0) -> BrainTurnContext:
        summary = (
            f'本次新拉取 {message_count} 条来自 ops-platform 开发者的未读消息'
            if wakeup_reason == 'ops_message' and message_count > 0
            else ''
        )
        return BrainTurnContext(
            wakeup_reason=wakeup_reason,
            wakeup_summary=summary,
            available_capabilities=self._describe_capabilities(),
        )

    async def _ensure_agent(self) -> tuple[Agent, Any]:
        if self._closed:
            raise RuntimeError('BrainRuntime 已关闭')
        if self._agent is not None and self._scheduler is not None:
            return self._agent, self._scheduler

        async with self._build_lock:
            if self._closed:
                raise RuntimeError('BrainRuntime 已关闭')
            if self._agent is not None and self._scheduler is not None:
                return self._agent, self._scheduler
            if self._storage is None:
                if self._storage_factory is None:
                    raise RuntimeError('未提供 Storage 适配器，无法初始化 BrainRuntime')
                resolved_storage = self._storage_factory()
                if inspect.isawaitable(resolved_storage):
                    resolved_storage = await resolved_storage
                if resolved_storage is None:
                    raise RuntimeError('storage_factory 返回了 None，无法初始化 BrainRuntime')
                self._storage = resolved_storage

            if self._injected_models is not None:
                models = self._injected_models
                runtime_settings = self._runtime_settings
            elif self._get_models_and_settings is not None:
                models, runtime_settings = await self._get_models_and_settings()
            else:
                assert self._models_factory is not None
                models, cleanups = self._models_factory()
                self._model_cleanups.extend(cleanups)
                runtime_settings = self._runtime_settings

            agent = await create_brain_agent(
                models,
                config=self._agent_config,
                storage=self._storage,
                settings=runtime_settings,
                prompt_spec=self._prompt_spec,
                role=self._role,
                prompt_options=self._prompt_options,
                tools=self._tools,
                tool_factory=self._tool_factory,
                extra_tools_loader=self._extra_tools_loader,
                inbox_guard=self._inbox_guard,
                skill_store=self._skill_store,
                memory_store=self._memory_service,
                ops_channel=self._ops_channel,
                tool_hooks=self._tool_hooks,
                dynamic_context_provider=self._dynamic_context_provider,
                has_skills=self._skill_store is not None,
                has_memory=self._memory_service is not None,
                has_channel=self._ops_channel is not None,
            )
            if self._memory_service is not None and callable(getattr(self._memory_service, 'bind_repository_provider', None)):
                # 严格通过 agent.repository(...) 绑定任务树仓库，复用 workspace_retention='latest' 单一事实来源。
                self._memory_service.bind_repository_provider(
                    lambda: agent.repository(self._runtime_config.owner_id, self._runtime_config.tree_id)
                )
            sched_settings = SchedulerSettings(
                heartbeat_interval_seconds=self._runtime_config.heartbeat_interval_seconds,
                heartbeat_message=BRAIN_HEARTBEAT_MESSAGE,
                poll_seconds=self._runtime_config.scheduler_poll_seconds,
                reconcile_failed_heartbeat=self._runtime_config.reconcile_failed_heartbeat,
            )
            scheduler = agent.scheduler(
                owner=self._runtime_config.owner_id,
                tree_id=self._runtime_config.tree_id,
                settings=sched_settings,
            )
            self._agent = agent
            self._scheduler = scheduler
            return agent, scheduler

    async def _requeue_batch_if_supported(self, batch: Sequence[Any]) -> None:
        requeue_fn = getattr(self._inbox, 'requeue', None)
        if not callable(requeue_fn) or not batch:
            return
        ids = [item.message_id for item in batch]
        res = requeue_fn(ids)
        if inspect.isawaitable(res):
            await res

    def _compute_transient_backoff(self) -> float:
        exponent = max(0, self._consecutive_transient_failures - 1)
        delay = self._runtime_config.transient_retry_base_seconds * (2 ** exponent)
        return min(self._runtime_config.transient_retry_max_seconds, delay)

    async def run_inbox_turn_once(self) -> bool:
        """单飞消费当前收件箱未读消息并驱动主 Agent 完成一轮处理；无消息返回 False。"""
        if self._closed or self._inbox is None:
            return False
        async with self._turn_lock:
            if self._closed or not self._inbox.peek_unread():
                return False

            agent, _ = await self._ensure_agent()
            batch = await self._inbox.consume_unread()
            if not batch:
                return False

            question, supplemental = build_ops_message_turn_inputs(
                batch,
                context=self._build_turn_context(wakeup_reason='ops_message', message_count=len(batch)),
            )
            sent_before = self._ops_channel.outbound_sent_count if self._ops_channel is not None else 0
            try:
                await agent.run(
                    question,
                    owner=self._runtime_config.owner_id,
                    tree_id=self._runtime_config.tree_id,
                    supplemental=supplemental,
                )
            except asyncio.CancelledError:
                await self._requeue_batch_if_supported(batch)
                raise
            except Exception:
                # 仅在调用方开启重试且本轮尚无不可回滚外部副作用时重入队并退避。
                if self._runtime_config.requeue_on_transient_failure:
                    sent_in_turn = (
                        self._ops_channel is not None and self._ops_channel.outbound_sent_count > sent_before
                    )
                    has_side_effect = sent_in_turn or bool(
                        self._has_external_side_effect is not None and self._has_external_side_effect()
                    )
                    if not has_side_effect:
                        await self._requeue_batch_if_supported(batch)
                        self._consecutive_transient_failures += 1
                raise

            self._consecutive_transient_failures = 0
            await self._flush_memory_post_turn()
            return True

    async def _flush_memory_post_turn(self) -> None:
        if self._memory_service is not None:
            with suppress(Exception):
                await self._memory_service.flush_pending_working_archives()

    async def _maybe_run_background_evolve(self) -> None:
        if self._memory_service is not None:
            with suppress(Exception):
                await self._memory_service.maybe_run_background_evolve()

    async def run_scheduler_tick_once(self) -> None:
        """单飞检查一次到期定时提醒或例行心跳任务（与收件箱轮次严格互斥）。"""
        if self._closed:
            return
        async with self._turn_lock:
            if self._closed:
                return
            _, scheduler = await self._ensure_agent()
            await scheduler.tick()
            await self._flush_memory_post_turn()

    async def run_manual_wakeup_once(self, *, prompt: str = BRAIN_HEARTBEAT_MESSAGE) -> None:
        """按手动指令单飞唤醒主 Agent 执行一轮审视任务。"""
        if self._closed:
            raise RuntimeError('BrainRuntime 已关闭')
        async with self._turn_lock:
            if self._closed:
                raise RuntimeError('BrainRuntime 已关闭')
            agent, _ = await self._ensure_agent()
            question, supplemental = build_background_wakeup_turn_inputs(
                prompt=prompt,
                context=self._build_turn_context(wakeup_reason='manual'),
            )
            await agent.run(
                question,
                owner=self._runtime_config.owner_id,
                tree_id=self._runtime_config.tree_id,
                supplemental=supplemental,
            )
            await self._flush_memory_post_turn()

    async def start(self) -> None:
        """恢复持久化未读收件箱并启动单飞后台协调循环。"""
        if self._closed:
            raise RuntimeError('BrainRuntime 已关闭')
        if self._loop_task is not None:
            return
        if not self._runtime_config.runtime_enabled:
            logger.info('BrainRuntime 后台协调循环已禁用（runtime_enabled=False）')
            return

        if self._owns_middleware_session and self._middleware_session is not None:
            await self._middleware_session.start()
        if self._ops_channel is not None:
            await self._ops_channel.start()

        sync_fn = getattr(self._inbox, 'sync_from_repository', None)
        if callable(sync_fn):
            unread_count = await sync_fn()
            if unread_count:
                self.notify_new_messages()
        elif self._has_unread_inbox():
            self.notify_new_messages()

        self._loop_task = asyncio.create_task(self._run_loop(), name='brain-runtime-coordinator')

    async def _run_loop(self) -> None:
        while not self._closed:
            self._wake_event.clear()
            transient_backoff = 0.0
            try:
                while not self._closed and self._has_unread_inbox():
                    processed = await self.run_inbox_turn_once()
                    if not processed:
                        break
                if not self._closed:
                    await self.run_scheduler_tick_once()
                if not self._closed and not self._has_unread_inbox():
                    await self._maybe_run_background_evolve()
                    if self._on_idle is not None:
                        await self._on_idle()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning('BrainRuntime 协调循环执行异常：error_type=%s', type(exc).__name__)
                if self._consecutive_transient_failures > 0:
                    transient_backoff = self._compute_transient_backoff()

            if self._closed:
                return
            if transient_backoff > 0:
                with suppress(TimeoutError):
                    await asyncio.wait_for(self._close_event.wait(), timeout=transient_backoff)
                continue
            if self._has_unread_inbox():
                continue

            with suppress(TimeoutError):
                await asyncio.wait_for(
                    self._wake_event.wait(),
                    timeout=self._runtime_config.scheduler_poll_seconds,
                )

    async def close(self, *, timeout: float = 15.0) -> None:
        """优雅停止协调循环、调度器与驻留 `Agent` 并清理自建模型客户端。"""
        if self._closed:
            return
        self._closed = True
        self._close_event.set()
        self._wake_event.set()

        loop_task, self._loop_task = self._loop_task, None
        if loop_task is not None:
            loop_task.cancel()
            await asyncio.gather(loop_task, return_exceptions=True)

        scheduler, self._scheduler = self._scheduler, None
        if scheduler is not None:
            with suppress(Exception):
                await scheduler.close()

        agent, self._agent = self._agent, None
        if agent is not None:
            try:
                await agent.close(graceful=True, timeout=timeout)
            except Exception as exc:
                logger.warning('关闭 Brain Agent 实例异常：error_type=%s', type(exc).__name__)

        if self._ops_channel is not None:
            with suppress(Exception):
                await self._ops_channel.close()

        if self._owns_middleware_session and self._middleware_session is not None:
            with suppress(Exception):
                await self._middleware_session.close()

        if self._owns_memory_service and self._memory_service is not None:
            with suppress(Exception):
                await self._memory_service.close()

        cleanups = list(self._model_cleanups)
        self._model_cleanups.clear()
        for cleanup in cleanups:
            try:
                res = cleanup()
                if asyncio.iscoroutine(res):
                    await res
            except Exception as exc:
                logger.warning('释放 Brain 模型客户端异常：error_type=%s', type(exc).__name__)


__all__ = ['BrainRuntime']
