"""应用大脑（主 Agent）实例装配与工具名称冲突校验。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
import inspect
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .channel.tools import BrainOpsChannel
    from .group.service import BrainGroupChannelService
    from .memory.tools import BrainMemoryStore

from ..agent import Agent
from ..core.model import CoreSettings
from ..core.prompt import PromptOptions
from ..core.tool import RegisteredTool
from ..providers import Models, RuntimeSettings
from .config import BrainAgentConfig
from .guard import (
    BrainInboxGuard,
    build_brain_finish_task_tool,
    build_read_new_ops_messages_tool,
)
from .prompt import BrainPromptComposer, BrainPromptSpec
from .skills import BrainSkillStore, build_brain_skill_tools

BRAIN_REMINDER_TOOL_NAMES: tuple[str, ...] = (
    'create_reminder',
    'list_reminders',
    'delete_reminder',
)


def validate_unique_tool_names(
    tools: Sequence[RegisteredTool],
    *,
    reserved_names: Sequence[str] = (),
) -> None:
    """校验注入工具名称互不重复且不与保留内置工具名冲突。"""
    reserved = set(reserved_names)
    seen: set[str] = set()
    for tool in tools:
        name = tool.name
        if name in reserved:
            raise ValueError(f'工具名与已启用的内置工具冲突：{name}')
        if name in seen:
            raise ValueError(f'检测到重复的工具名：{name}')
        seen.add(name)


def build_brain_agent(
    models: Models,
    *,
    config: BrainAgentConfig,
    storage: Any = None,
    settings: RuntimeSettings | None = None,
    prompt_spec: BrainPromptSpec | None = None,
    role: str | None = None,
    prompt_options: PromptOptions | None = None,
    tools: Sequence[RegisteredTool] = (),
    tool_factory: Callable[..., Sequence[RegisteredTool]] | None = None,
    inbox_guard: BrainInboxGuard | None = None,
    skill_store: BrainSkillStore | None = None,
    memory_store: BrainMemoryStore | None = None,
    ops_channel: BrainOpsChannel | None = None,
    group_channel: BrainGroupChannelService | None = None,
    finish_task: Any = None,
    guidance_factory: Callable[..., Any] | None = None,
    tool_hooks: Any = None,
    dynamic_context_provider: Callable[[], str | None | Awaitable[str | None]] | None = None,
    has_skills: bool = False,
    has_memory: bool = False,
    has_channel: bool = False,
    has_group_channel: bool = False,
) -> Agent:
    """构建主 Agent（应用大脑）基础运行实例；业务工具、收件箱守卫与扩展能力按需注入。"""
    effective_has_skills = has_skills or skill_store is not None
    effective_has_memory = has_memory or memory_store is not None
    effective_has_channel = has_channel or ops_channel is not None
    effective_has_group = has_group_channel or group_channel is not None
    if role is not None:
        effective_role = role
    elif prompt_spec is not None:
        effective_role = BrainPromptComposer.compose_role_prompt(
            prompt_spec,
            has_skills=effective_has_skills,
            has_memory=effective_has_memory,
            has_channel=effective_has_channel,
            has_group_channel=effective_has_group,
        )
    else:
        raise ValueError('构建 Brain Agent 必须提供 prompt_spec 或显式 role')

    effective_tools = list(tools)
    if skill_store is not None:
        effective_tools.extend(build_brain_skill_tools(skill_store))
    if memory_store is not None:
        from .memory.tools import build_brain_memory_tools

        effective_tools.extend(build_brain_memory_tools(memory_store))
    if ops_channel is not None:
        from .channel.tools import build_brain_ops_channel_tools

        effective_tools.extend(build_brain_ops_channel_tools(ops_channel))
    if group_channel is not None:
        from .group.tools import build_brain_group_channel_tools

        effective_tools.extend(build_brain_group_channel_tools(group_channel, inbox_guard=inbox_guard))
    effective_finish_task = finish_task
    effective_guidance_factory = guidance_factory

    if inbox_guard is not None:
        if inbox_guard.has_ops_inbox and not any(tool.name == inbox_guard.read_tool_name for tool in effective_tools):
            effective_tools.append(build_read_new_ops_messages_tool(inbox_guard))
        if effective_finish_task is None:
            effective_finish_task = build_brain_finish_task_tool(inbox_guard)
        if effective_guidance_factory is None:
            effective_guidance_factory = inbox_guard.make_guidance_factory()
    elif effective_finish_task is None:
        effective_finish_task = build_brain_finish_task_tool(None)

    reserved = [*config.builtin_names, 'finish_task']
    if config.reminder_tools:
        reserved.extend(BRAIN_REMINDER_TOOL_NAMES)
    validate_unique_tool_names(effective_tools, reserved_names=reserved)

    core_options = CoreSettings(
        max_rounds=config.max_rounds,
        max_consecutive_errors=config.max_consecutive_errors,
        progress_reminder_interval_seconds=0,
    )
    return Agent(
        models=models,
        storage=storage,
        role=effective_role,
        settings=settings,
        options=core_options,
        tools=tuple(effective_tools),
        tool_factory=tool_factory,
        builtin_names=config.builtin_names,
        finish_task=effective_finish_task,
        memory_tools=config.memory_tools,
        auto_index_memory=config.auto_index_memory,
        reminder_tools=config.reminder_tools,
        file_note_tools=config.file_note_tools,
        guidance_factory=effective_guidance_factory,
        tool_hooks=tool_hooks,
        prompt_options=prompt_options if prompt_options is not None else BrainPromptComposer.build_prompt_options(),
        dynamic_context_provider=dynamic_context_provider,
        session_capacity=config.session_capacity,
        session_ttl_seconds=config.session_ttl_seconds,
        workspace_retention=config.workspace_retention,
        lease_seconds=config.lease_seconds,
        owner_id=config.owner_id,
    )


async def create_brain_agent(
    models: Models,
    *,
    config: BrainAgentConfig,
    extra_tools_loader: Callable[[], Sequence[RegisteredTool] | Awaitable[Sequence[RegisteredTool]]] | None = None,
    tools: Sequence[RegisteredTool] = (),
    **kwargs: Any,
) -> Agent:
    """异步构建主 Agent：可选通过 `extra_tools_loader` 异步加载外部扩展工具（如 MCP）。"""
    assembled = list(tools)
    if extra_tools_loader is not None:
        loaded = extra_tools_loader()
        if inspect.isawaitable(loaded):
            loaded = await loaded
        assembled.extend(loaded)
    return build_brain_agent(
        models=models,
        config=config,
        tools=tuple(assembled),
        **kwargs,
    )


__all__ = [
    'BRAIN_REMINDER_TOOL_NAMES',
    'build_brain_agent',
    'create_brain_agent',
    'validate_unique_tool_names',
]
