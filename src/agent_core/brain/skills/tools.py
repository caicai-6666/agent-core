"""应用大脑（主 Agent）与授权子 Agent 的 Skill 包工具集（软写+读 / 硬读+受控执行 / 子只读）。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection
import inspect
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictStr

from ...core.tool import RegisteredTool
from ...core.tool.feedback import with_feedback
from ...core.tool.hooks import FeedbackOnlyHook
from ...core.tool.result import ToolExecution, ToolExecutionResult
from .store import BrainSkillStore, SKILL_ENTRY_FILENAME, SkillError


class ListSkillsArguments(BaseModel):
    """列出当前角色有权查看的 Skill 包目录（容忍无参工具常见占位键）。"""

    model_config = ConfigDict(extra='ignore', frozen=True)


class ReadSkillFileArguments(BaseModel):
    """按 Skill 包名与包内相对路径读取文档或配置文件内容。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    skill_name: StrictStr = Field(
        min_length=1,
        max_length=64,
        description='目标 Skill 包目录名（例如 `scope-guide`），须先通过 `list_skills` 确认可见。',
    )
    relative_path: StrictStr = Field(
        default=SKILL_ENTRY_FILENAME,
        min_length=1,
        max_length=255,
        description='包内以正斜杠分隔的纯文本相对路径，默认为入口说明书 `SKILL.md`（禁止 `..` 越界）。',
    )


class WriteSoftSkillFileArguments(BaseModel):
    """创建或更新主 Agent 软进化 Skill 包中的纯文本文件（仅主 Agent 可用）。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    skill_name: StrictStr = Field(
        min_length=1,
        max_length=64,
        description='软进化 Skill 包名（以小写字母或数字开头，仅含小写字母、数字、`-` 与 `_`，不可与只读硬进化 Skill 同名）。',
    )
    relative_path: StrictStr = Field(
        min_length=1,
        max_length=255,
        description='包内相对路径（支持 `.md`、`.txt`、`.json`、`.yaml`、`.yml`）；新建包必须先写入含 `name` 与 `description` Frontmatter 的 `SKILL.md`。',
    )
    content: StrictStr = Field(
        min_length=1,
        description='待写入的完整 UTF-8 文本内容；当 `relative_path` 为 `SKILL.md` 时开头必须带有 YAML Frontmatter。',
    )


class DeleteSoftSkillArguments(BaseModel):
    """删除软进化 Skill 包内的指定文件或下线整个软进化 Skill 包（仅主 Agent 可用）。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    skill_name: StrictStr = Field(
        min_length=1,
        max_length=64,
        description='待删除的软进化 Skill 包名称（禁止删除硬进化只读 Skill）。',
    )
    relative_path: StrictStr | None = Field(
        default=None,
        min_length=1,
        max_length=255,
        description='可选包内相对路径；省略或传 `null` 时下线整个软进化 Skill 包，传入具体路径时仅删除该子文件。',
    )


class GetSkillToolSchemaArguments(BaseModel):
    """查看某个硬进化 Skill 绑定专属工具的参数 JSON Schema（仅主 Agent 可用）。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    skill_name: StrictStr = Field(
        min_length=1,
        max_length=64,
        description='包含可执行工具的硬进化 Skill 包名称，可先通过 `list_skills` 确认其绑定的 `tool_names`。',
    )
    tool_name: StrictStr = Field(
        min_length=1,
        max_length=64,
        description='目标硬进化 Skill 下注册的专属工具名称。',
    )


class InvokeSkillToolArguments(BaseModel):
    """按需受控执行硬进化 Skill 包绑定的专属 Python 工具（仅主 Agent 可用）。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    skill_name: StrictStr = Field(
        min_length=1,
        max_length=64,
        description='目标硬进化 Skill 包名称（软进化纯文本 Skill 不支持工具执行）。',
    )
    tool_name: StrictStr = Field(
        min_length=1,
        max_length=64,
        description='要调用的专属工具名称。',
    )
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description='传递给该专属工具的 JSON 参数对象；若不熟悉具体参数约束，请先调用 `get_skill_tool_schema` 查询。',
        json_schema_extra={
            'additionalProperties': {
                'description': '传递给该硬进化 Skill 工具的单个参数键值；具体字段名、类型与必填要求须与 `get_skill_tool_schema` 返回定义一致。',
            }
        },
    )


def _keep_workspace(_tool_name: str, _raw: str, workspace: object, _arguments: BaseModel):
    return workspace


def _skill_error_execution(
    exc: SkillError,
    *,
    required_action: str,
) -> ToolExecution:
    return ToolExecution(
        result=ToolExecutionResult(
            status='failed',
            failure_mode='correctable',
            tool_result={
                'code': exc.code,
                'reason': exc.message,
                'required_action': required_action,
            },
        )
    )


def _render_failure_feedback(title: str, execution: ToolExecution) -> ToolExecution:
    data = execution.result.tool_result
    reason = data.get('reason', '工具调用未通过校验。') if isinstance(data, dict) else '工具调用未通过校验。'
    action = data.get('required_action', '') if isinstance(data, dict) else ''
    lines = [f'### {title}失败', f'- 原因：{reason}']
    if isinstance(action, str) and action.strip():
        lines.append(f'- 下一步：{action.strip()}')
    return with_feedback(execution, '\n'.join(lines))


def _render_list_skills_feedback(_arguments: BaseModel, execution: ToolExecution, _context: object) -> ToolExecution:
    if execution.result.status != 'succeeded':
        return _render_failure_feedback('查询 Skill 目录', execution)
    payload = execution.result.tool_result or {}
    skills = payload.get('skills', []) if isinstance(payload, dict) else []
    scope = payload.get('scope', 'main') if isinstance(payload, dict) else 'main'
    if not skills:
        empty_msg = (
            '当前没有获准查阅的软进化 Skill。请直接依据已有原则与对话上下文开展引导；'
            if scope == 'subagent'
            else '当前尚未收录任何可用的硬进化或软进化 Skill 包。'
        )
        return with_feedback(execution, empty_msg)

    lines = [f'当前共可查阅 {len(skills)} 个 Skill 包：']
    for idx, item in enumerate(skills, start=1):
        kind_label = '硬进化能力（只读+工具）' if item['kind'] == 'hard' else '软进化经验（纯文本）'
        lines.append('')
        lines.append(f'{idx}. **{item["name"]}**（{kind_label}）')
        lines.append(f'   - 说明：{item["description"]}')
        if item.get('tags'):
            lines.append(f'   - 标签：{", ".join(item["tags"])}')
        lines.append(f'   - 文件：{", ".join(item["files"])}')
        if item.get('tool_names'):
            lines.append(f'   - 可执行工具：{", ".join(item["tool_names"])}（请通过 `get_skill_tool_schema` 与 `invoke_skill_tool` 调用）')
    return with_feedback(execution, '\n'.join(lines))


def _render_read_skill_file_feedback(
    _arguments: BaseModel,
    execution: ToolExecution,
    _context: object,
) -> ToolExecution:
    if execution.result.status != 'succeeded':
        return _render_failure_feedback('读取 Skill 文件', execution)
    data = execution.result.tool_result
    kind_label = '硬进化 Skill' if data['kind'] == 'hard' else '软进化 Skill'
    header = (
        f'已读取 {kind_label} `{data["skill_name"]}/{data["relative_path"]}`'
        f'（{data["size_bytes"]} 字节）：\n\n'
    )
    return with_feedback(execution, header + data['content'])


def _render_write_soft_skill_feedback(
    _arguments: BaseModel,
    execution: ToolExecution,
    _context: object,
) -> ToolExecution:
    if execution.result.status != 'succeeded':
        return _render_failure_feedback('写入软进化 Skill', execution)
    data = execution.result.tool_result
    return with_feedback(
        execution,
        f'已保存软进化 Skill 文件 `{data["skill_name"]}/{data["relative_path"]}`（{data["size_bytes"]} 字节）。',
    )


def _render_delete_soft_skill_feedback(
    _arguments: BaseModel,
    execution: ToolExecution,
    _context: object,
) -> ToolExecution:
    if execution.result.status != 'succeeded':
        return _render_failure_feedback('删除软进化 Skill', execution)
    data = execution.result.tool_result
    if data['deleted_scope'] == 'package':
        msg = f'已下线软进化 Skill 包 `{data["skill_name"]}`（共清理 {data["deleted_files"]} 个文件）。'
    else:
        msg = f'已删除软进化 Skill 文件 `{data["skill_name"]}/{data["relative_path"]}`。'
    return with_feedback(execution, msg)


def _render_get_skill_schema_feedback(
    _arguments: BaseModel,
    execution: ToolExecution,
    _context: object,
) -> ToolExecution:
    if execution.result.status != 'succeeded':
        return _render_failure_feedback('获取 Skill 工具参数定义', execution)
    data = execution.result.tool_result
    schema_json = json.dumps(data['parameters'], ensure_ascii=False, indent=2)
    text = (
        f'硬进化工具 `{data["skill_name"]}.{data["tool_name"]}` 说明：{data["description"]}\n\n'
        f'参数 JSON Schema：\n```json\n{schema_json}\n```'
    )
    return with_feedback(execution, text)


def _render_invoke_skill_tool_feedback(
    _arguments: BaseModel,
    execution: ToolExecution,
    _context: object,
) -> ToolExecution:
    if execution.result.status != 'succeeded':
        return _render_failure_feedback('执行 Skill 工具', execution)
    data = execution.result.tool_result
    rendered = data.get('rendered_text') if isinstance(data, dict) else None
    if isinstance(rendered, str) and rendered.strip():
        return with_feedback(execution, rendered)
    inner_json = json.dumps(data.get('inner_result'), ensure_ascii=False, indent=2)
    return with_feedback(
        execution,
        f'硬进化工具 `{data["skill_name"]}.{data["tool_name"]}` 执行成功：\n```json\n{inner_json}\n```',
    )


AllowedSoftSkillGetter = Callable[[], Collection[str] | Awaitable[Collection[str]]]


async def _resolve_allowed_soft_skills(
    getter: AllowedSoftSkillGetter | None,
) -> frozenset[str] | None:
    if getter is None:
        return None
    raw = getter()
    resolved = await raw if inspect.isawaitable(raw) else raw
    return frozenset(resolved)


def _build_list_skills_tool(
    store: BrainSkillStore,
    *,
    include_hard: bool,
    get_allowed_soft_skills: AllowedSoftSkillGetter | None,
) -> RegisteredTool:
    async def execute(_arguments: ListSkillsArguments) -> ToolExecution:
        allowed = await _resolve_allowed_soft_skills(get_allowed_soft_skills)
        summaries = store.list_skills(include_hard=include_hard, allowed_soft_skills=allowed)
        return ToolExecution(
            result=ToolExecutionResult(
                status='succeeded',
                tool_result={
                    'scope': 'subagent' if not include_hard else 'main',
                    'count': len(summaries),
                    'skills': [item.model_dump(mode='json') for item in summaries],
                },
            )
        )

    description = (
        '列出当前获准使用的软进化 Skill 包目录（含名称、适用说明与包内文件清单）。'
        '仅当主 Agent 明确指派可使用某个软进化 Skill 时查看；阅读具体正文请调用 `read_skill_file`。'
        if not include_hard
        else '列出全部可见的硬进化（含可执行工具名）与软进化 Skill 包目录索引。'
        '了解整体能力目录后，按需调用 `read_skill_file` 阅读对应说明书，或通过 `invoke_skill_tool` 调用硬进化工具。'
    )
    return RegisteredTool(
        name='list_skills',
        description=description,
        arguments_model=ListSkillsArguments,
        handler=_keep_workspace,
        executor=execute,
        return_types=('ordinary',),
        hooks=(FeedbackOnlyHook(_render_list_skills_feedback),),
    )


def _build_read_skill_file_tool(
    store: BrainSkillStore,
    *,
    include_hard: bool,
    get_allowed_soft_skills: AllowedSoftSkillGetter | None,
) -> RegisteredTool:
    async def execute(arguments: ReadSkillFileArguments) -> ToolExecution:
        allowed = await _resolve_allowed_soft_skills(get_allowed_soft_skills)
        try:
            loaded = store.read_skill_file(
                arguments.skill_name,
                arguments.relative_path,
                include_hard=include_hard,
                allowed_soft_skills=allowed,
            )
        except SkillError as exc:
            return _skill_error_execution(
                exc,
                required_action='请先调用 `list_skills` 确认可见的 Skill 名称与准确文件路径后再读取。',
            )
        return ToolExecution(
            result=ToolExecutionResult(
                status='succeeded',
                tool_result=loaded.model_dump(mode='json'),
            )
        )

    description = (
        '只读查看主 Agent 授权给当前会话的软进化 Skill 包内文本文件（默认读取 `SKILL.md`）。'
        if not include_hard
        else '读取硬进化或软进化 Skill 包内的 `SKILL.md` 或子文档/配置文件内容（支持渐进按需阅读，无需一次全读）。'
    )
    return RegisteredTool(
        name='read_skill_file',
        description=description,
        arguments_model=ReadSkillFileArguments,
        handler=_keep_workspace,
        executor=execute,
        return_types=('ordinary',),
        hooks=(FeedbackOnlyHook(_render_read_skill_file_feedback),),
    )


def build_subagent_soft_skill_tools(
    store: BrainSkillStore,
    *,
    get_allowed_soft_skills: AllowedSoftSkillGetter,
) -> tuple[RegisteredTool, ...]:
    """为一线子 Agent 构造严格只读的软进化 Skill 查阅工具（禁止硬 Skill 与任何写入）。"""
    return (
        _build_list_skills_tool(
            store,
            include_hard=False,
            get_allowed_soft_skills=get_allowed_soft_skills,
        ),
        _build_read_skill_file_tool(
            store,
            include_hard=False,
            get_allowed_soft_skills=get_allowed_soft_skills,
        ),
    )


def build_brain_skill_tools(store: BrainSkillStore) -> tuple[RegisteredTool, ...]:
    """为主 Agent 构造完整 Skill 工具集：全量读取 + 软进化写入/删除 + 硬进化 Schema 与受控执行。"""

    async def write_soft_execute(arguments: WriteSoftSkillFileArguments) -> ToolExecution:
        try:
            saved = store.write_soft_skill_file(
                arguments.skill_name,
                arguments.relative_path,
                arguments.content,
            )
        except SkillError as exc:
            return _skill_error_execution(
                exc,
                required_action='请修正包名、相对路径、扩展名或 YAML Frontmatter（`SKILL.md` 必填 `name` 与 `description`）后重试。',
            )
        return ToolExecution(
            result=ToolExecutionResult(
                status='succeeded',
                tool_result=saved.model_dump(mode='json'),
            )
        )

    async def delete_soft_execute(arguments: DeleteSoftSkillArguments) -> ToolExecution:
        try:
            summary = store.delete_soft_skill(arguments.skill_name, arguments.relative_path)
        except SkillError as exc:
            return _skill_error_execution(
                exc,
                required_action='请先调用 `list_skills` 确认目标属于可写的软进化 Skill 且路径准确。',
            )
        return ToolExecution(
            result=ToolExecutionResult(
                status='succeeded',
                tool_result=summary,
            )
        )

    async def get_schema_execute(arguments: GetSkillToolSchemaArguments) -> ToolExecution:
        try:
            skill_name = store.ensure_hard_skill_exists(arguments.skill_name)
            schema_info = store.hard_tool_registry.get_schema(skill_name, arguments.tool_name)
        except SkillError as exc:
            return _skill_error_execution(
                exc,
                required_action='请调用 `list_skills` 或 `read_skill_file` 核对硬进化 Skill 名称与绑定工具名。',
            )
        return ToolExecution(
            result=ToolExecutionResult(
                status='succeeded',
                tool_result=schema_info,
            )
        )

    async def invoke_tool_execute(arguments: InvokeSkillToolArguments) -> ToolExecution:
        try:
            skill_name = store.ensure_hard_skill_exists(arguments.skill_name)
            spec, validated, inner_execution = await store.hard_tool_registry.invoke(
                skill_name,
                arguments.tool_name,
                arguments.arguments,
            )
        except SkillError as exc:
            return _skill_error_execution(
                exc,
                required_action='请先调用 `get_skill_tool_schema` 确认工具参数字段及约束，再修正参数重新调用。',
            )

        inner_result = inner_execution.result
        if inner_result.status != 'succeeded':
            inner_data = inner_result.tool_result if isinstance(inner_result.tool_result, dict) else {}
            reason = (
                inner_data.get('reason')
                or getattr(inner_result.content, 'text', None)
                or '硬进化工具执行失败。'
            )
            action = inner_data.get('required_action') or '请根据工具返回原因调整参数或向开发者核实。'
            return ToolExecution(
                result=ToolExecutionResult(
                    status='failed',
                    failure_mode=inner_result.failure_mode or 'correctable',
                    tool_result={
                        'code': inner_data.get('code', 'skill_tool_failed'),
                        'skill_name': spec.skill_name,
                        'tool_name': spec.tool_name,
                        'reason': reason,
                        'required_action': action,
                    },
                )
            )

        rendered_text: str | None = None
        if spec.feedback_renderer is not None:
            rendered_text = spec.feedback_renderer(validated, inner_execution)
        else:
            raw_text = getattr(inner_result.content, 'text', None)
            if isinstance(raw_text, str) and raw_text.strip():
                rendered_text = raw_text.strip()

        return ToolExecution(
            result=ToolExecutionResult(
                status='succeeded',
                tool_result={
                    'skill_name': spec.skill_name,
                    'tool_name': spec.tool_name,
                    'inner_result': inner_result.tool_result,
                    'rendered_text': rendered_text,
                },
            )
        )

    return (
        _build_list_skills_tool(store, include_hard=True, get_allowed_soft_skills=None),
        _build_read_skill_file_tool(store, include_hard=True, get_allowed_soft_skills=None),
        RegisteredTool(
            name='write_soft_skill_file',
            description=(
                '为主 Agent 沉淀或修订纯文本软进化 Skill 文件（例如跨用户复用的引导策略或方法论）；'
                '新建包必须先写入含 YAML Frontmatter（`name`、`description`）的 `SKILL.md`，禁止写入代码文件或修改硬进化只读 Skill。'
            ),
            arguments_model=WriteSoftSkillFileArguments,
            handler=_keep_workspace,
            executor=write_soft_execute,
            return_types=('ordinary',),
            hooks=(FeedbackOnlyHook(_render_write_soft_skill_feedback),),
        ),
        RegisteredTool(
            name='delete_soft_skill',
            description=(
                '删除主 Agent 软进化 Skill 包内的指定过期文件或下线整个软进化 Skill 包；'
                '硬进化只读 Skill 不可删除。'
            ),
            arguments_model=DeleteSoftSkillArguments,
            handler=_keep_workspace,
            executor=delete_soft_execute,
            return_types=('ordinary',),
            hooks=(FeedbackOnlyHook(_render_delete_soft_skill_feedback),),
        ),
        RegisteredTool(
            name='get_skill_tool_schema',
            description=(
                '查看指定硬进化 Skill 所绑定专属工具的参数 JSON Schema 与字段约束；'
                '在首次调用某硬进化工具前推荐先查明参数结构，再调用 `invoke_skill_tool`。'
            ),
            arguments_model=GetSkillToolSchemaArguments,
            handler=_keep_workspace,
            executor=get_schema_execute,
            return_types=('ordinary',),
            hooks=(FeedbackOnlyHook(_render_get_skill_schema_feedback),),
        ),
        RegisteredTool(
            name='invoke_skill_tool',
            description=(
                '按需调度执行硬进化 Skill 包绑定的专属 Python 工具；'
                '调用前须先通过 `list_skills` / `read_skill_file` 与 `get_skill_tool_schema` 确认工具名及参数格式。'
            ),
            arguments_model=InvokeSkillToolArguments,
            handler=_keep_workspace,
            executor=invoke_tool_execute,
            return_types=('ordinary',),
            hooks=(FeedbackOnlyHook(_render_invoke_skill_tool_feedback),),
        ),
    )


__all__ = [
    'AllowedSoftSkillGetter',
    'DeleteSoftSkillArguments',
    'GetSkillToolSchemaArguments',
    'InvokeSkillToolArguments',
    'ListSkillsArguments',
    'ReadSkillFileArguments',
    'WriteSoftSkillFileArguments',
    'build_brain_skill_tools',
    'build_subagent_soft_skill_tools',
]
