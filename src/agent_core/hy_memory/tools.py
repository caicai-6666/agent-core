"""通用 `hy-memory` 长期认知记忆与工作经验整理工具集（预设裁剪 + 端口契约 + 独立渲染钩子）。"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import re
from typing import Any, Literal, Protocol

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    create_model,
)

from ..core.tool import RegisteredTool
from ..core.tool.feedback import with_feedback
from ..core.tool.hooks import FeedbackOnlyHook
from ..core.tool.progress import ToolProgress
from ..core.tool.result import ToolExecution, ToolExecutionResult

MemorySearchScope = Literal['all', 'cognition', 'experience']
MemoryCategory = Literal['preference', 'fact', 'decision', 'insight', 'other']
MemoryTargetType = Literal['auto', 'cognition', 'working_experience', 'working_fact']
HyMemoryToolPreset = Literal['full', 'cognition', 'readonly']

HY_MEMORY_READONLY_TOOL_NAMES: frozenset[str] = frozenset({
    'read_memory_overview',
    'recall_memory',
    'list_memories',
})
HY_MEMORY_COGNITION_TOOL_NAMES: frozenset[str] = HY_MEMORY_READONLY_TOOL_NAMES | frozenset({
    'save_memory',
    'update_memory',
    'delete_memory',
})
HY_MEMORY_WORKING_TOOL_NAMES: frozenset[str] = frozenset({
    'list_work_history',
    'archive_working_memory',
})
HY_MEMORY_TOOL_NAMES: frozenset[str] = HY_MEMORY_COGNITION_TOOL_NAMES | HY_MEMORY_WORKING_TOOL_NAMES

_ORDERED_TOOL_NAMES: tuple[str, ...] = (
    'read_memory_overview',
    'recall_memory',
    'list_memories',
    'save_memory',
    'update_memory',
    'delete_memory',
    'list_work_history',
    'archive_working_memory',
)

DEFAULT_MEMORY_CATEGORIES: dict[str, str] = {
    'preference': '偏好与习惯',
    'fact': '长期事实与背景',
    'decision': '重要结论与决策',
    'insight': '经验与洞察',
    'other': '其他长期记忆',
}
DEFAULT_MEMORY_CATEGORY = 'insight'

_PRESET_TOOL_SETS: dict[HyMemoryToolPreset, frozenset[str]] = {
    'full': HY_MEMORY_TOOL_NAMES,
    'cognition': HY_MEMORY_COGNITION_TOOL_NAMES,
    'readonly': HY_MEMORY_READONLY_TOOL_NAMES,
}

_BEIJING_TZ = timezone(timedelta(hours=8))
_WHITESPACE_RUN_RE = re.compile(r'\s+')
_BACKTICK_RUN_RE = re.compile(r'`+')

_SCOPE_LABELS: dict[MemorySearchScope, str] = {
    'all': '融合记忆（长期认知 + 工作经验）',
    'cognition': '长期认知与高层规律',
    'experience': '历史工作经验与事实',
}
_CHANNEL_LABELS: dict[str, str] = {
    'schema': '高层归纳规律',
    'normal': '长期认知',
    'proactive': '待关注线索',
    'working_experience': '可复用操作经验',
    'working_fact': '历史工作事实',
    'mixed': '综合召回',
}


def _format_beijing_minute(dt: datetime) -> str:
    return dt.astimezone(_BEIJING_TZ).strftime('%Y-%m-%d %H:%M')


def _wrap_fenced_text_block(text: str) -> str:
    longest = max((len(match.group(0)) for match in _BACKTICK_RUN_RE.finditer(text)), default=0)
    fence = '`' * max(3, longest + 1)
    return f'{fence}text\n{text}\n{fence}'


_DEFAULT_SAVE_CONTENT_DESC = (
    '自包含的长期认知陈述（应写明背景、核心结论与依据，避免依赖“刚才/这次”等模糊指代）。'
)
_DEFAULT_SAVE_CATEGORY_DESC = (
    '记忆分类：`preference`（偏好与习惯）、`fact`（长期事实与背景）、'
    '`decision`（重要结论与决策）、`insight`（经验与洞察，默认）、`other`（其他长期记忆）。'
)
_DEFAULT_TOOL_DESCRIPTIONS: dict[str, str] = {
    'read_memory_overview': (
        '查看长期记忆的全局认知画像与各记忆库规模统计（零模型开销）。'
        '在需要快速了解过往沉淀全貌、查看后台最新归纳总结时优先调用。'
    ),
    'recall_memory': (
        '按自然语言问题从长期记忆中检索相关历史认知、偏好、背景事实及可复用操作经验。'
        '默认 `scope="all"` 同时融合两条沉淀路径的结果；也可按需限定仅查长期认知（`cognition`）或操作经验（`experience`）。'
    ),
    'list_memories': (
        '按更新时间倒序分页盘点已有长期记忆条目，获取每条的 `memory_id`、类别与正文摘要，'
        '用于全面盘点库存、发现重复或准备更新/删除过时记忆。'
    ),
    'save_memory': (
        '主动将值得跨会话长期留存的用户偏好、核心事实、重要决策或总结洞察存入长期记忆，'
        '系统会自动与旧记忆做冲突消解与合并。'
    ),
    'update_memory': (
        '当既有某条长期认知或操作经验因后续实践发现有偏差或被新规则替代时，按 `memory_id` 原地修改其正文内容。'
    ),
    'delete_memory': '按 `memory_id` 主动遗忘并删除错误、重复或已彻底失效的长期记忆或工作经验。',
    'list_work_history': (
        '浏览近期已完成且包含业务工具调用的工作轮次清单（含 `run_id`、时间、任务摘要、调用过的业务工具及是否已归档状态），'
        '便于后续按需挑选一组关联轮次整理沉淀为可复用操作经验。'
    ),
    'archive_working_memory': (
        '根据选定的一组工作轮次句柄 `run_ids`，由系统在后台自动还原这些轮次的完整工具调用与观测轨迹，'
        '提炼为“可复用操作经验”（如何组合工具排查与解决问题的套路），无需手动复述工具 JSON。'
    ),
}


@dataclass(frozen=True)
class MemoryToolProfile:
    """记忆工具文案与分类定制档案，用于在不改动实现逻辑的前提下适配不同业务主体。"""

    categories: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MEMORY_CATEGORIES))
    default_category: str = DEFAULT_MEMORY_CATEGORY
    save_content_description: str = _DEFAULT_SAVE_CONTENT_DESC
    save_category_description: str = _DEFAULT_SAVE_CATEGORY_DESC
    tool_descriptions: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.categories, Mapping) or not self.categories:
            raise ValueError('categories 必须为非空映射')
        normalized_cats: dict[str, str] = {}
        for key, label in self.categories.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError('分类键必须为非空字符串')
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f'分类 `{key}` 的展示名称不能为空')
            normalized_cats[key.strip()] = label.strip()
        if self.default_category not in normalized_cats:
            raise ValueError(f'default_category `{self.default_category}` 必须包含在 categories 中')
        if not self.save_content_description.strip() or not self.save_category_description.strip():
            raise ValueError('save_memory 字段描述不能为空白')
        normalized_descs: dict[str, str] = {}
        for name, desc in self.tool_descriptions.items():
            if name not in HY_MEMORY_TOOL_NAMES:
                raise ValueError(f'tool_descriptions 包含未知记忆工具：{name}')
            if not isinstance(desc, str) or not desc.strip():
                raise ValueError(f'工具 `{name}` 的描述不能为空白')
            normalized_descs[name] = desc.strip()
        object.__setattr__(self, 'categories', normalized_cats)
        object.__setattr__(self, 'tool_descriptions', normalized_descs)


DEFAULT_HY_MEMORY_PROFILE = MemoryToolProfile()


class HyMemoryToolError(Exception):
    """记忆读取、写入、更新或工作轨迹归档异常，转换为模型可纠正或依赖受限反馈。"""

    def __init__(
        self,
        code: str,
        reason: str,
        *,
        required_action: str = '请核对记忆标识或参数后重试。',
        retryable: bool = True,
    ) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.required_action = required_action
        self.retryable = retryable


class MemoryOverviewResult(BaseModel):
    """长期记忆全局认知画像与各通道统计概览。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    profile_text: str = ''
    cognition_count: int = Field(default=0, ge=0)
    working_experience_count: int = Field(default=0, ge=0)
    working_fact_count: int = Field(default=0, ge=0)
    pending_induction_writes: int = Field(default=0, ge=0)
    last_induction_at: AwareDatetime | None = None


class MemoryRecallItem(BaseModel):
    """单条语义召回记忆条目。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    memory_id: StrictStr
    channel: Literal['schema', 'normal', 'proactive', 'working_experience', 'working_fact', 'mixed']
    score: float = Field(default=0.0, ge=0.0)
    content: StrictStr
    category: str = ''
    tags: tuple[StrictStr, ...] = ()
    created_at: AwareDatetime | None = None


class MemoryRecallResult(BaseModel):
    """语义记忆召回结果。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    query: StrictStr
    scope: MemorySearchScope
    items: tuple[MemoryRecallItem, ...] = ()


class MemoryListItem(BaseModel):
    """按时间分页盘点的单条记忆目录条目。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    memory_id: StrictStr
    kind: Literal['cognition', 'working_experience', 'working_fact']
    content: StrictStr
    category: str = ''
    tags: tuple[StrictStr, ...] = ()
    updated_at: AwareDatetime | None = None


class MemoryListResult(BaseModel):
    """分页记忆目录统计与条目。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    scope: MemorySearchScope
    total_matching: int = Field(default=0, ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
    items: tuple[MemoryListItem, ...] = ()


class MemoryWriteResult(BaseModel):
    """主动保存长期认知记忆的结果。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    memory_id: StrictStr = ''
    category: StrictStr
    tags: tuple[StrictStr, ...] = ()
    stored_count: int = Field(default=1, ge=0)


class MemoryMutationResult(BaseModel):
    """修正或删除单条记忆的结果。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    memory_id: StrictStr
    action: Literal['updated', 'deleted']
    affected_count: int = Field(default=1, ge=0)


class WorkHistoryItem(BaseModel):
    """可供挑选归档的单次已完成工作轮次摘要。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    run_id: StrictStr
    completed_at: AwareDatetime | None = None
    trigger_source: StrictStr = ''
    prompt_summary: StrictStr = ''
    tool_names: tuple[StrictStr, ...] = ()
    rounds: int = Field(default=0, ge=0)
    archived: StrictBool = False


class WorkHistoryPage(BaseModel):
    """近期可整理工作轮次目录。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    total_eligible: int = Field(default=0, ge=0)
    only_unarchived: StrictBool = True
    items: tuple[WorkHistoryItem, ...] = ()


class WorkingArchiveResult(BaseModel):
    """将工作轮次轨迹沉淀为可复用操作经验的结果。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    queued_for_turn_end: StrictBool = False
    archived_run_ids: tuple[StrictStr, ...] = ()
    experience_ids: tuple[StrictStr, ...] = ()
    fact_ids: tuple[StrictStr, ...] = ()


class HyMemoryStore(Protocol):
    """通用 `hy-memory` 长期记忆服务端口契约。"""

    async def read_memory_overview(self) -> MemoryOverviewResult: ...

    async def recall_memory(
        self,
        *,
        query: str,
        scope: MemorySearchScope = 'all',
        limit: int = 8,
        since_days: int | None = None,
    ) -> MemoryRecallResult: ...

    async def list_memories(
        self,
        *,
        scope: MemorySearchScope = 'all',
        limit: int = 15,
        offset: int = 0,
    ) -> MemoryListResult: ...

    async def save_memory(
        self,
        *,
        content: str,
        category: str = DEFAULT_MEMORY_CATEGORY,
        tags: list[str] | None = None,
    ) -> MemoryWriteResult: ...

    async def update_memory(
        self,
        *,
        memory_id: str,
        content: str,
        memory_type: MemoryTargetType = 'auto',
    ) -> MemoryMutationResult: ...

    async def delete_memory(
        self,
        *,
        memory_id: str,
        memory_type: MemoryTargetType = 'auto',
    ) -> MemoryMutationResult: ...

    async def list_work_history(
        self,
        *,
        limit: int = 15,
        only_unarchived: bool = True,
    ) -> WorkHistoryPage: ...

    async def archive_working_memory(
        self,
        *,
        run_ids: list[str],
        include_current_turn: bool = False,
        conclusion: str = '',
        tags: list[str] | None = None,
    ) -> WorkingArchiveResult: ...


class ReadMemoryOverviewArguments(BaseModel):
    """读取长期认知总览画像与各记忆通道规模统计（无须传参）。"""

    model_config = ConfigDict(extra='ignore', frozen=True)


class RecallMemoryArguments(BaseModel):
    """按语义检索长期记忆，覆盖高层归纳规律、长期认知及历史操作经验。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    query: StrictStr = Field(
        min_length=1,
        max_length=500,
        description='语义检索自然语言描述或关键词（建议写清楚想回想的问题、现象、规则或操作场景）。',
    )
    scope: MemorySearchScope = Field(
        default='all',
        description='检索范围：`all`（默认，同时召回长期认知与历史工作经验）、`cognition`（仅长期认知与高层规律）、`experience`（仅过往操作经验与工作事实）。',
    )
    limit: StrictInt = Field(
        default=8,
        ge=1,
        le=20,
        description='每个记忆维度最多返回多少条，范围 1~20，默认 8。',
    )
    since_days: StrictInt | None = Field(
        default=None,
        ge=1,
        le=3650,
        description='可选仅检索最近 N 天内沉淀的记忆（例如传 7 表示近 7 天，传 30 表示近 30 天）；不传则不限时间。',
    )


class ListMemoriesArguments(BaseModel):
    """按更新时间倒序浏览长期记忆目录，弥补语义检索遗漏或排查重复/过时条目。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    scope: MemorySearchScope = Field(
        default='all',
        description='目录范围：`all`（全部记忆，默认）、`cognition`（仅长期认知）、`experience`（仅历史工作经验）。',
    )
    limit: StrictInt = Field(
        default=15,
        ge=1,
        le=30,
        description='单页最多返回条数，范围 1~30，默认 15。',
    )
    offset: StrictInt = Field(
        default=0,
        ge=0,
        le=500,
        description='分页起始偏移量，从 0 开始，默认 0。',
    )


class SaveMemoryArguments(BaseModel):
    """主动将值得长期留存的偏好、核心事实、重要决策或经验洞察写入长期记忆。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    content: StrictStr = Field(
        min_length=4,
        max_length=4000,
        description=_DEFAULT_SAVE_CONTENT_DESC,
    )
    category: MemoryCategory = Field(
        default=DEFAULT_MEMORY_CATEGORY,
        description=_DEFAULT_SAVE_CATEGORY_DESC,
    )
    tags: list[StrictStr] = Field(
        default_factory=list,
        max_length=8,
        description='可选关键词标签列表（最多 8 个短标签，用于辅助后续分类检索）。',
    )


class UpdateMemoryArguments(BaseModel):
    """当某条长期认知或操作经验已过时、不准确或被新事实修正时，按 `memory_id` 原地更新正文。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    memory_id: StrictStr = Field(
        min_length=1,
        max_length=128,
        description='目标记忆的唯一标识 `memory_id`（可从 `recall_memory` 或 `list_memories` 返回中获得）。',
    )
    content: StrictStr = Field(
        min_length=4,
        max_length=4000,
        description='修订后的完整、自包含记忆正文。',
    )
    memory_type: MemoryTargetType = Field(
        default='auto',
        description='记忆所属类型：`auto`（默认自动识别）、`cognition`（长期认知）、`working_experience`（工作操作经验）、`working_fact`（工作过程事实）。',
    )


class DeleteMemoryArguments(BaseModel):
    """主动遗忘错误、重复或已彻底失效的记忆条目。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    memory_id: StrictStr = Field(
        min_length=1,
        max_length=128,
        description='要删除的记忆标识 `memory_id`。',
    )
    memory_type: MemoryTargetType = Field(
        default='auto',
        description='可选记忆类型消歧：`auto`（默认自动识别）、`cognition`、`working_experience`、`working_fact`。',
    )


class ListWorkHistoryArguments(BaseModel):
    """列出近期含业务工具调用的已完成工作轮次，供筛选并归档成可复用操作经验。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    limit: StrictInt = Field(
        default=15,
        ge=1,
        le=30,
        description='最多返回多少条近期工作轮次，范围 1~30，默认 15。',
    )
    only_unarchived: StrictBool = Field(
        default=True,
        description='是否仅显示尚未归档为操作经验的轮次，默认 true；设为 false 可同时查看已归档历史。',
    )


class ArchiveWorkingMemoryArguments(BaseModel):
    """按选定工作轮次列表整理沉淀可复用操作经验（支持纳入本轮并在收尾后自动归档）。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    run_ids: list[StrictStr] = Field(
        default_factory=list,
        max_length=10,
        description='要合并整理的历史工作轮次句柄列表 `run_ids`（来自 `list_work_history`，最多 10 个）；若仅整理当前这一轮可留空并设 `include_current_turn=true`。',
    )
    include_current_turn: StrictBool = Field(
        default=False,
        description='是否一并将当前正在执行的本轮工作过程纳入本次整理（设为 true 时会在本轮收尾提交后自动合并归档，无需手填工具 JSON）。',
    )
    conclusion: StrictStr = Field(
        default='',
        max_length=2000,
        description='可选补充一句本组工作轮次的目标与最终结论，帮助更准确地提炼操作经验与生效条件。',
    )
    tags: list[StrictStr] = Field(
        default_factory=list,
        max_length=8,
        description='可选关键词标签列表（最多 8 个短标签，例如 ["排查路径", "操作套路"]）。',
    )


class ArchiveHistoryWorkingMemoryArguments(BaseModel):
    """按选定的历史已完成工作轮次句柄 `run_ids` 整理沉淀可复用操作经验。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    run_ids: list[StrictStr] = Field(
        min_length=1,
        max_length=10,
        description='要合并整理的已完成历史工作轮次句柄列表 `run_ids`（来自 `list_work_history`，至少 1 个、最多 10 个）。',
    )
    conclusion: StrictStr = Field(
        default='',
        max_length=2000,
        description='可选补充一句本组工作轮次的目标与最终结论，帮助更准确地提炼操作经验与生效条件。',
    )
    tags: list[StrictStr] = Field(
        default_factory=list,
        max_length=8,
        description='可选关键词标签列表（最多 8 个短标签，例如 ["排查路径", "操作套路"]）。',
    )


def _build_save_memory_arguments_model(profile: MemoryToolProfile) -> type[BaseModel]:
    if (
        profile.categories == DEFAULT_MEMORY_CATEGORIES
        and profile.default_category == DEFAULT_MEMORY_CATEGORY
        and profile.save_content_description == _DEFAULT_SAVE_CONTENT_DESC
        and profile.save_category_description == _DEFAULT_SAVE_CATEGORY_DESC
    ):
        return SaveMemoryArguments

    category_keys = tuple(profile.categories.keys())
    category_literal = Literal[category_keys]  # type: ignore[valid-type]
    return create_model(
        'CustomSaveMemoryArguments',
        __config__=ConfigDict(extra='forbid', strict=True, frozen=True),
        content=(
            StrictStr,
            Field(min_length=4, max_length=4000, description=profile.save_content_description),
        ),
        category=(
            category_literal,
            Field(default=profile.default_category, description=profile.save_category_description),
        ),
        tags=(
            list[StrictStr],
            Field(
                default_factory=list,
                max_length=8,
                description='可选关键词标签列表（最多 8 个短标签，用于辅助后续分类检索）。',
            ),
        ),
    )


def _keep_workspace(_tool_name: str, _raw: str, workspace: object, _arguments: object) -> object:
    return workspace


def _sanitize_inline(text: str) -> str:
    return _WHITESPACE_RUN_RE.sub(' ', (text or '').strip())


def _error_execution(exc: HyMemoryToolError) -> ToolExecution:
    failure_mode: Literal['dependency', 'correctable', 'failed']
    if exc.code in (
        'MEMORY_DISABLED',
        'MEMORY_EXTRA_NOT_INSTALLED',
        'MEMORY_LLM_NOT_CONFIGURED',
        'MEMORY_EMBEDDING_NOT_CONFIGURED',
        'MEMORY_UNAVAILABLE',
        'STORAGE_UNAVAILABLE',
    ):
        failure_mode = 'dependency'
    elif exc.retryable:
        failure_mode = 'correctable'
    else:
        failure_mode = 'failed'
    return ToolExecution(
        result=ToolExecutionResult(
            status='failed',
            failure_mode=failure_mode,
            tool_result={
                'code': exc.code,
                'reason': exc.reason,
                'required_action': exc.required_action,
            },
        )
    )


def _render_error_feedback(title: str, execution: ToolExecution) -> ToolExecution:
    payload = execution.result.tool_result
    reason = payload.get('reason') if isinstance(payload, dict) else '操作失败'
    action = payload.get('required_action') if isinstance(payload, dict) else '请核对参数后重试。'
    return with_feedback(execution, f'### {title}失败\n- 原因：{reason}\n- 下一步：{action}')


def _format_dt(value: datetime | str | None) -> str:
    if value is None:
        return '未知时间'
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value)
            return _format_beijing_minute(dt)
        except ValueError:
            return value
    return _format_beijing_minute(value)


def _render_overview_feedback(
    _arguments: ReadMemoryOverviewArguments,
    execution: ToolExecution,
    _workspace: object,
) -> ToolExecution:
    if execution.result.status != 'succeeded':
        return _render_error_feedback('读取记忆总览', execution)
    payload = execution.result.tool_result
    if not isinstance(payload, dict):
        return with_feedback(execution, '已读取记忆总览。')

    lines = [
        '### 长期记忆全局概览',
        f"- 长期认知条目：`{payload.get('cognition_count', 0)}` 条",
        f"- 可复用操作经验：`{payload.get('working_experience_count', 0)}` 条"
        f"（关联过程事实：`{payload.get('working_fact_count', 0)}` 条）",
        f"- 待触发全量归纳的新增变更数：`{payload.get('pending_induction_writes', 0)}`",
        f"- 上次后台归纳时间：{_format_dt(payload.get('last_induction_at')) if payload.get('last_induction_at') else '尚未执行'}",
    ]
    profile_text = str(payload.get('profile_text') or '').strip()
    if profile_text:
        lines.extend(['', '#### 全局认知画像与归纳目录', _wrap_fenced_text_block(profile_text)])
    else:
        lines.extend(['', '（当前尚无浓缩后的全局认知画像，随着认知记忆累积将由后台自动归纳生成。）'])
    return with_feedback(execution, '\n'.join(lines))


def _make_render_recall_feedback(category_labels: Mapping[str, str]):
    def _render_recall_feedback(
        _arguments: RecallMemoryArguments,
        execution: ToolExecution,
        _workspace: object,
    ) -> ToolExecution:
        if execution.result.status != 'succeeded':
            return _render_error_feedback('语义召回记忆', execution)
        payload = execution.result.tool_result
        if not isinstance(payload, dict):
            return with_feedback(execution, '已完成记忆检索。')

        items = payload.get('items') or []
        scope = str(payload.get('scope') or 'all')
        scope_label = _SCOPE_LABELS.get(scope, scope)  # type: ignore[arg-type]
        if not items:
            return with_feedback(
                execution,
                f'### 记忆语义召回结果（{scope_label}）\n'
                f"- 检索词：{_sanitize_inline(str(payload.get('query') or ''))}\n"
                '- 结果：未找到高相关长期记忆（可放宽检索范围 `scope="all"`，或调用 `list_memories` 浏览目录）。',
            )

        lines = [
            f'### 记忆语义召回结果（{scope_label}，共命中 {len(items)} 条）',
            f"- 检索词：{_sanitize_inline(str(payload.get('query') or ''))}",
        ]
        grouped: dict[str, list[dict[str, Any]]] = {}
        for item in items:
            if isinstance(item, dict):
                ch = str(item.get('channel') or 'normal')
                grouped.setdefault(ch, []).append(item)

        ordered_channels = ['schema', 'normal', 'proactive', 'working_experience', 'working_fact', 'mixed']
        for ch in ordered_channels:
            group_items = grouped.get(ch) or []
            if not group_items:
                continue
            lines.extend(['', f'#### {_CHANNEL_LABELS.get(ch, ch)}（{len(group_items)} 条）'])
            for idx, it in enumerate(group_items, 1):
                mem_id = str(it.get('memory_id') or '')
                score = float(it.get('score') or 0.0)
                cat = str(it.get('category') or '')
                tags = [str(t) for t in (it.get('tags') or []) if str(t).strip()]
                created_text = _format_dt(it.get('created_at'))
                meta_parts = [f'相关性 {score:.2f}', f'记录于 {created_text}']
                if cat:
                    meta_parts.append(f'分类：{category_labels.get(cat, cat)}')
                if tags:
                    meta_parts.append('标签：' + '、'.join(tags))
                lines.append(f'{idx}. `memory_id={mem_id}`（{"；".join(meta_parts)}）')
                lines.append(_wrap_fenced_text_block(str(it.get('content') or '')))

        return with_feedback(execution, '\n'.join(lines))

    return _render_recall_feedback


def _make_render_list_memories_feedback(category_labels: Mapping[str, str]):
    def _render_list_memories_feedback(
        _arguments: ListMemoriesArguments,
        execution: ToolExecution,
        _workspace: object,
    ) -> ToolExecution:
        if execution.result.status != 'succeeded':
            return _render_error_feedback('盘点记忆目录', execution)
        payload = execution.result.tool_result
        if not isinstance(payload, dict):
            return with_feedback(execution, '已列出记忆目录。')

        items = payload.get('items') or []
        scope = str(payload.get('scope') or 'all')
        total = int(payload.get('total_matching') or 0)
        offset = int(payload.get('offset') or 0)
        if not items:
            return with_feedback(
                execution,
                f'### 长期记忆目录（{_SCOPE_LABELS.get(scope, scope)}）\n- 当前范围暂无记忆条目（total={total}）。',  # type: ignore[arg-type]
            )

        kind_labels = {
            'cognition': '长期认知',
            'working_experience': '可复用经验',
            'working_fact': '工作事实',
        }
        lines = [f'### 长期记忆目录（{_SCOPE_LABELS.get(scope, scope)}，第 {offset + 1}~{offset + len(items)} 条 / 共 {total} 条）']  # type: ignore[arg-type]
        for idx, it in enumerate(items, 1):
            if not isinstance(it, dict):
                continue
            mem_id = str(it.get('memory_id') or '')
            kind = kind_labels.get(str(it.get('kind') or ''), str(it.get('kind') or ''))
            updated = _format_dt(it.get('updated_at'))
            cat = str(it.get('category') or '')
            tags = [str(t) for t in (it.get('tags') or []) if str(t).strip()]
            extra = [kind, f'更新于 {updated}']
            if cat:
                extra.append(category_labels.get(cat, cat))
            if tags:
                extra.append('#' + ' #'.join(tags))
            lines.append(f'{idx}. `memory_id={mem_id}`（{" · ".join(extra)}）')
            lines.append(_wrap_fenced_text_block(str(it.get('content') or '')))
        return with_feedback(execution, '\n'.join(lines))

    return _render_list_memories_feedback


def _make_render_save_memory_feedback(category_labels: Mapping[str, str], default_category: str):
    def _render_save_memory_feedback(
        _arguments: BaseModel,
        execution: ToolExecution,
        _workspace: object,
    ) -> ToolExecution:
        if execution.result.status != 'succeeded':
            return _render_error_feedback('保存长期记忆', execution)
        payload = execution.result.tool_result
        if not isinstance(payload, dict):
            return with_feedback(execution, '已保存长期认知记忆。')
        cat = str(payload.get('category') or default_category)
        tags = [str(t) for t in (payload.get('tags') or []) if str(t).strip()]
        mem_id = str(payload.get('memory_id') or '').strip()
        lines = [
            '### 已沉淀长期认知记忆',
            f'- 分类：{category_labels.get(cat, cat)}',
        ]
        if mem_id:
            lines.append(f'- 记忆标识：`{mem_id}`')
        if tags:
            lines.append('- 标签：' + '、'.join(tags))
        lines.append('- 说明：已与既有认知记忆做去重融合，后续可通过 `recall_memory` 随时召回。')
        return with_feedback(execution, '\n'.join(lines))

    return _render_save_memory_feedback


def _render_mutation_feedback(
    _arguments: BaseModel,
    execution: ToolExecution,
    _workspace: object,
) -> ToolExecution:
    if execution.result.status != 'succeeded':
        return _render_error_feedback('变更长期记忆', execution)
    payload = execution.result.tool_result
    if not isinstance(payload, dict):
        return with_feedback(execution, '已完成记忆变更。')
    action = '更新' if payload.get('action') == 'updated' else '删除'
    return with_feedback(
        execution,
        f"### 已{action}记忆条目\n"
        f"- 记忆标识：`{payload.get('memory_id', '')}`\n"
        f"- 变更条数：`{payload.get('affected_count', 0)}`",
    )


def _render_work_history_feedback(
    _arguments: ListWorkHistoryArguments,
    execution: ToolExecution,
    _workspace: object,
) -> ToolExecution:
    if execution.result.status != 'succeeded':
        return _render_error_feedback('查看可整理工作轮次', execution)
    payload = execution.result.tool_result
    if not isinstance(payload, dict):
        return with_feedback(execution, '已获取近期工作轮次列表。')
    items = payload.get('items') or []
    only_unarchived = bool(payload.get('only_unarchived', True))
    total = int(payload.get('total_eligible') or 0)
    if not items:
        hint = '（可设 `only_unarchived=false` 查看已归档历史）' if only_unarchived else ''
        return with_feedback(execution, f'### 近期可整理工作轮次\n- 当前暂无符合条件的已完成工作轮次{hint}。')

    lines = [
        f'### 近期可整理工作轮次（展示 {len(items)} 条 / 共 {total} 条符合条件）',
        '提示：挑选有关联的工作轮次 `run_id` 传给 `archive_working_memory`，系统会自动还原原始工具调用过程沉淀为操作经验。',
        '',
    ]
    for idx, it in enumerate(items, 1):
        if not isinstance(it, dict):
            continue
        run_id = str(it.get('run_id') or '')
        archived = '[已归档]' if it.get('archived') else '[未归档]'
        tools = ', '.join(str(t) for t in (it.get('tool_names') or []))
        lines.append(
            f"{idx}. {archived} `run_id={run_id}` · 完成于 {_format_dt(it.get('completed_at'))} "
            f"· {it.get('rounds', 0)} 轮"
        )
        lines.append(f'   - 调用业务工具：{tools or "无"}')
        lines.append(f"   - 任务摘要：{_sanitize_inline(str(it.get('prompt_summary') or ''))[:140]}")
    return with_feedback(execution, '\n'.join(lines))


def _render_archive_working_feedback(
    _arguments: BaseModel,
    execution: ToolExecution,
    _workspace: object,
) -> ToolExecution:
    if execution.result.status != 'succeeded':
        return _render_error_feedback('归档操作经验', execution)
    payload = execution.result.tool_result
    if not isinstance(payload, dict):
        return with_feedback(execution, '已提交工作经验归档。')
    if payload.get('queued_for_turn_end'):
        hist_ids = payload.get('archived_run_ids') or []
        return with_feedback(
            execution,
            '### 已登记本轮结束自动合并归档操作经验\n'
            f'- 选定历史轮次数：`{len(hist_ids)}`（将在本轮 `finish_task` 提交固化后立即连同本轮工具轨迹一并抽取出经验与工作事实）',
        )
    run_ids = payload.get('archived_run_ids') or []
    exp_ids = payload.get('experience_ids') or []
    fact_ids = payload.get('fact_ids') or []
    return with_feedback(
        execution,
        '### 已整理并沉淀操作经验\n'
        f'- 覆盖工作轮次：`{len(run_ids)}` 轮（{", ".join(str(r) for r in run_ids)}）\n'
        f'- 抽取可复用经验：`{len(exp_ids)}` 条；过程工作事实：`{len(fact_ids)}` 条',
    )


def _resolve_selected_tool_names(
    *,
    preset: HyMemoryToolPreset,
    include_tools: Collection[str] | None,
    exclude_tools: Collection[str] | None,
) -> tuple[str, ...]:
    if preset not in _PRESET_TOOL_SETS:
        raise ValueError(f'不支持的记忆工具预设：{preset}')
    if include_tools is not None:
        selected = set(include_tools)
        unknown = selected - HY_MEMORY_TOOL_NAMES
        if unknown:
            raise ValueError(f"include_tools 包含未知记忆工具：{', '.join(sorted(unknown))}")
    else:
        selected = set(_PRESET_TOOL_SETS[preset])
    if exclude_tools is not None:
        excluded = set(exclude_tools)
        unknown_ex = excluded - HY_MEMORY_TOOL_NAMES
        if unknown_ex:
            raise ValueError(f"exclude_tools 包含未知记忆工具：{', '.join(sorted(unknown_ex))}")
        selected -= excluded
    if not selected:
        raise ValueError('裁剪后的 hy-memory 工具集合不能为空')
    return tuple(name for name in _ORDERED_TOOL_NAMES if name in selected)


def build_hy_memory_tools(
    memory_store: HyMemoryStore,
    *,
    preset: HyMemoryToolPreset = 'full',
    include_tools: Collection[str] | None = None,
    exclude_tools: Collection[str] | None = None,
    profile: MemoryToolProfile | None = None,
    allow_current_turn_archive: bool = False,
) -> tuple[RegisteredTool, ...]:
    """构建通用长期记忆工具集合；支持预设档位裁剪、自定义分类文案与本轮尾归档开关。"""
    if type(allow_current_turn_archive) is not bool:
        raise ValueError('allow_current_turn_archive 必须为布尔值')
    selected_names = _resolve_selected_tool_names(
        preset=preset,
        include_tools=include_tools,
        exclude_tools=exclude_tools,
    )
    active_profile = profile or DEFAULT_HY_MEMORY_PROFILE
    category_labels = {**DEFAULT_MEMORY_CATEGORIES, **active_profile.categories}
    descriptions = {**_DEFAULT_TOOL_DESCRIPTIONS, **active_profile.tool_descriptions}
    save_args_model = _build_save_memory_arguments_model(active_profile)

    async def exec_read_overview(arguments: ReadMemoryOverviewArguments) -> ToolExecution:
        _ = arguments
        try:
            res = await memory_store.read_memory_overview()
        except HyMemoryToolError as exc:
            return _error_execution(exc)
        return ToolExecution(result=ToolExecutionResult(status='succeeded', tool_result=res.model_dump(mode='json')))

    async def exec_recall(arguments: RecallMemoryArguments) -> ToolExecution:
        try:
            res = await memory_store.recall_memory(
                query=arguments.query,
                scope=arguments.scope,
                limit=arguments.limit,
                since_days=arguments.since_days,
            )
        except HyMemoryToolError as exc:
            return _error_execution(exc)
        return ToolExecution(result=ToolExecutionResult(status='succeeded', tool_result=res.model_dump(mode='json')))

    async def exec_list_memories(arguments: ListMemoriesArguments) -> ToolExecution:
        try:
            res = await memory_store.list_memories(
                scope=arguments.scope,
                limit=arguments.limit,
                offset=arguments.offset,
            )
        except HyMemoryToolError as exc:
            return _error_execution(exc)
        return ToolExecution(result=ToolExecutionResult(status='succeeded', tool_result=res.model_dump(mode='json')))

    async def exec_save_memory(arguments: BaseModel) -> ToolExecution:
        try:
            res = await memory_store.save_memory(
                content=getattr(arguments, 'content'),
                category=getattr(arguments, 'category'),
                tags=list(getattr(arguments, 'tags')),
            )
        except HyMemoryToolError as exc:
            return _error_execution(exc)
        return ToolExecution(result=ToolExecutionResult(status='succeeded', tool_result=res.model_dump(mode='json')))

    async def exec_update_memory(arguments: UpdateMemoryArguments) -> ToolExecution:
        try:
            res = await memory_store.update_memory(
                memory_id=arguments.memory_id,
                content=arguments.content,
                memory_type=arguments.memory_type,
            )
        except HyMemoryToolError as exc:
            return _error_execution(exc)
        return ToolExecution(result=ToolExecutionResult(status='succeeded', tool_result=res.model_dump(mode='json')))

    async def exec_delete_memory(arguments: DeleteMemoryArguments) -> ToolExecution:
        try:
            res = await memory_store.delete_memory(
                memory_id=arguments.memory_id,
                memory_type=arguments.memory_type,
            )
        except HyMemoryToolError as exc:
            return _error_execution(exc)
        return ToolExecution(result=ToolExecutionResult(status='succeeded', tool_result=res.model_dump(mode='json')))

    async def exec_list_work_history(arguments: ListWorkHistoryArguments) -> ToolExecution:
        try:
            res = await memory_store.list_work_history(
                limit=arguments.limit,
                only_unarchived=arguments.only_unarchived,
            )
        except HyMemoryToolError as exc:
            return _error_execution(exc)
        return ToolExecution(result=ToolExecutionResult(status='succeeded', tool_result=res.model_dump(mode='json')))

    async def exec_archive_working(arguments: BaseModel) -> ToolExecution:
        try:
            res = await memory_store.archive_working_memory(
                run_ids=list(getattr(arguments, 'run_ids')),
                include_current_turn=(
                    bool(getattr(arguments, 'include_current_turn', False))
                    if allow_current_turn_archive
                    else False
                ),
                conclusion=getattr(arguments, 'conclusion'),
                tags=list(getattr(arguments, 'tags')),
            )
        except HyMemoryToolError as exc:
            return _error_execution(exc)
        return ToolExecution(result=ToolExecutionResult(status='succeeded', tool_result=res.model_dump(mode='json')))

    archive_desc = descriptions['archive_working_memory']
    if allow_current_turn_archive and 'archive_working_memory' not in active_profile.tool_descriptions:
        archive_desc = (
            '根据选定的一组工作轮次句柄 `run_ids`（可选设 `include_current_turn=true` 纳入本轮自身），'
            '由系统在后台自动还原这些轮次的完整工具调用与观测轨迹并提炼为“可复用操作经验”（如何组合工具排查与解决问题的套路），'
            '无需手动复述工具 JSON。'
        )

    registry: dict[str, RegisteredTool] = {
        'read_memory_overview': RegisteredTool(
            name='read_memory_overview',
            description=descriptions['read_memory_overview'],
            arguments_model=ReadMemoryOverviewArguments,
            handler=_keep_workspace,
            executor=exec_read_overview,
            return_types=('ordinary',),
            progress=ToolProgress(type='recall', message='正在回忆长期记忆'),
            hooks=(FeedbackOnlyHook(_render_overview_feedback),),
        ),
        'recall_memory': RegisteredTool(
            name='recall_memory',
            description=descriptions['recall_memory'],
            arguments_model=RecallMemoryArguments,
            handler=_keep_workspace,
            executor=exec_recall,
            return_types=('ordinary',),
            progress=ToolProgress(type='recall', message='正在回忆相关记忆'),
            hooks=(FeedbackOnlyHook(_make_render_recall_feedback(category_labels)),),
        ),
        'list_memories': RegisteredTool(
            name='list_memories',
            description=descriptions['list_memories'],
            arguments_model=ListMemoriesArguments,
            handler=_keep_workspace,
            executor=exec_list_memories,
            return_types=('ordinary',),
            progress=ToolProgress(type='recall', message='正在回忆历史记忆'),
            hooks=(FeedbackOnlyHook(_make_render_list_memories_feedback(category_labels)),),
        ),
        'save_memory': RegisteredTool(
            name='save_memory',
            description=descriptions['save_memory'],
            arguments_model=save_args_model,
            handler=_keep_workspace,
            executor=exec_save_memory,
            return_types=('ordinary',),
            progress=ToolProgress(type='thinking', message='正在记下长期记忆'),
            hooks=(FeedbackOnlyHook(_make_render_save_memory_feedback(category_labels, active_profile.default_category)),),
        ),
        'update_memory': RegisteredTool(
            name='update_memory',
            description=descriptions['update_memory'],
            arguments_model=UpdateMemoryArguments,
            handler=_keep_workspace,
            executor=exec_update_memory,
            return_types=('ordinary',),
            progress=ToolProgress(type='thinking', message='正在更新长期记忆'),
            hooks=(FeedbackOnlyHook(_render_mutation_feedback),),
        ),
        'delete_memory': RegisteredTool(
            name='delete_memory',
            description=descriptions['delete_memory'],
            arguments_model=DeleteMemoryArguments,
            handler=_keep_workspace,
            executor=exec_delete_memory,
            return_types=('ordinary',),
            progress=ToolProgress(type='thinking', message='正在清理长期记忆'),
            hooks=(FeedbackOnlyHook(_render_mutation_feedback),),
        ),
        'list_work_history': RegisteredTool(
            name='list_work_history',
            description=descriptions['list_work_history'],
            arguments_model=ListWorkHistoryArguments,
            handler=_keep_workspace,
            executor=exec_list_work_history,
            return_types=('ordinary',),
            progress=ToolProgress(type='recall', message='正在回忆过往工作记录'),
            hooks=(FeedbackOnlyHook(_render_work_history_feedback),),
        ),
        'archive_working_memory': RegisteredTool(
            name='archive_working_memory',
            description=archive_desc,
            arguments_model=(
                ArchiveWorkingMemoryArguments
                if allow_current_turn_archive
                else ArchiveHistoryWorkingMemoryArguments
            ),
            handler=_keep_workspace,
            executor=exec_archive_working,
            return_types=('ordinary',),
            progress=ToolProgress(type='thinking', message='正在沉淀工作经验'),
            hooks=(FeedbackOnlyHook(_render_archive_working_feedback),),
        ),
    }
    return tuple(registry[name] for name in selected_names)


__all__ = [
    'ArchiveHistoryWorkingMemoryArguments',
    'ArchiveWorkingMemoryArguments',
    'DEFAULT_HY_MEMORY_PROFILE',
    'DEFAULT_MEMORY_CATEGORIES',
    'DEFAULT_MEMORY_CATEGORY',
    'DeleteMemoryArguments',
    'HY_MEMORY_COGNITION_TOOL_NAMES',
    'HY_MEMORY_READONLY_TOOL_NAMES',
    'HY_MEMORY_TOOL_NAMES',
    'HY_MEMORY_WORKING_TOOL_NAMES',
    'HyMemoryStore',
    'HyMemoryToolError',
    'HyMemoryToolPreset',
    'ListMemoriesArguments',
    'ListWorkHistoryArguments',
    'MemoryCategory',
    'MemoryListItem',
    'MemoryListResult',
    'MemoryMutationResult',
    'MemoryOverviewResult',
    'MemoryRecallItem',
    'MemoryRecallResult',
    'MemorySearchScope',
    'MemoryTargetType',
    'MemoryToolProfile',
    'MemoryWriteResult',
    'ReadMemoryOverviewArguments',
    'RecallMemoryArguments',
    'SaveMemoryArguments',
    'UpdateMemoryArguments',
    'WorkHistoryItem',
    'WorkHistoryPage',
    'WorkingArchiveResult',
    'build_hy_memory_tools',
]
