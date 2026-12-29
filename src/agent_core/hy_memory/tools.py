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
_LAYER_LABELS: dict[str, str] = {
    'l2_fact': '原子事实',
    'l3_summary': '会话摘要',
    'l4_identity': '身份画像',
    'l5_knowledge': '知识结论',
    'l6_schema': '高层规律',
    'l7_intention': '待跟进意图',
}
_OWNER_LABELS: dict[str, str] = {
    'user': '用户',
    'assistant': '助手',
}
_DEGRADED_CHANNEL_LABELS: dict[str, str] = {
    'cognition': '长期认知',
    'experience': '历史工作经验',
}

_MAX_EVOLUTION_HISTORY_DISPLAY = 5
_MAX_CAPSULE_MEMBERS_DISPLAY = 6
_MAX_TIMELINE_ENTRIES_DISPLAY = 8
_MAX_FACT_DETAILS_CHARS = 1200
_MAX_FILES_DISPLAY = 8
_MAX_SOURCE_FACT_IDS_DISPLAY = 6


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
HY_MEMORY_RECALL_RESULT_GUIDE: str = (
    '\n返回结果按记忆类型分组展示：\n'
    '- **高层归纳规律**：跨多次互动总结出的高层次稳定规律或行为模式。\n'
    '- **长期认知**：沉淀的偏好、背景事实、重要结论与身份特征（括号内如「原子事实」「会话摘要」「身份画像」「知识结论」标示其抽象层级）。\n'
    '- **待关注线索**：过往提及、后续仍需留意的意图或跟进事项。\n'
    '- **可复用操作经验**：从过往业务工具执行与排查过程中提炼的操作套路，包含「适用场景」「适用前提」「推荐解法」及可选「有事实背书」「依据事实」「置信度」；复用前务必核对「适用前提」是否与当前环境条件一致。\n'
    '- **历史工作事实**：过往执行工具时观测到的客观事实与精确记录，包含「对象」（区分不同服务/文件）、「当前事实」「演变摘要」（历次变化概括）与「原文细节」（保留精确参数、配置或报错原文）。\n'
    '阅读结果时请遵循以下含义：\n'
    '- **当前有效 / 演变历程（由新至旧）**：该记忆发生过变迁，必须以「当前有效」为最新现状；「演变历程」中的早期记录均已被取代，仅用于理解来龙去脉，切勿当作当前规则或事实。\n'
    '- **同系列时间线 / 会话事件胶囊**：按由新至旧聚合同一主题或同一会话的多条关联进展（成员可能附带「此前版本」或「关联记忆」）。\n'
    '- **归属**：标明记忆所属主体（如用户、助手或特定人物），避免张冠李戴。\n'
    '- **推断备注**：系统结合上下文做的辅助推测而非明确原话，引用时须与明确事实区分。\n'
    '- **时间、相关度与 `memory_id`**：时间均为北京时间（「发生于」指事件原始时间，「记录于」指入库时间）；「相关度」反映与检索词的语义贴合程度；`memory_id` 可直接用于后续更新或删除。若末尾提示某通道暂不可用，表示该通道结果可能缺失，请勿据此断定没有记忆。'
)

_DEFAULT_TOOL_DESCRIPTIONS: dict[str, str] = {
    'read_memory_overview': (
        '查看长期记忆的全局认知画像与各记忆库规模统计（包含长期认知、可复用操作经验与关联过程事实条数，'
        '以及全局认知画像与归纳目录）。在需要快速了解过往沉淀全貌时优先调用。'
    ),
    'recall_memory': (
        '按自然语言问题从长期记忆中检索相关内容。'
        '默认 `scope="all"` 同时融合长期认知与历史工作记忆；'
        '也可限定仅查长期认知（`cognition`）或历史工作记忆（`experience`）。'
        + HY_MEMORY_RECALL_RESULT_GUIDE
    ),
    'list_memories': (
        '按更新时间倒序分页盘点已有记忆条目，返回每条的 `memory_id`、类型（「长期认知」「可复用经验」或「工作事实」）、'
        '更新时间、分类标签与正文，用于全面盘点库存、发现重复或定位待修改/删除的过时条目。'
    ),
    'save_memory': (
        '主动将值得跨会话长期留存的用户偏好、核心事实、重要决策或总结洞察存入「长期认知」记忆。'
        '若与已有记忆存在更新或冲突，系统会自动消解并在保留历史演变链的前提下更新为最新状态，无需手动先删后写。'
    ),
    'update_memory': (
        '当既有某条「长期认知」、「可复用操作经验」或「历史工作事实」因后续实践发现偏差或被新规则替代时，'
        '按 `memory_id` 原地修改其正文内容。'
    ),
    'delete_memory': (
        '按 `memory_id` 主动遗忘并删除错误、重复或已彻底失效的「长期认知」、「可复用操作经验」或「历史工作事实」。'
    ),
    'list_work_history': (
        '浏览近期已完成且包含业务工具调用的工作轮次清单（含 `run_id`、完成时间、任务摘要、调用过的业务工具及是否已归档状态），'
        '便于按需挑选关联轮次整理沉淀为「可复用操作经验」与「历史工作事实」。'
    ),
    'archive_working_memory': (
        '根据选定的一组历史工作轮次句柄 `run_ids`，自动还原这些轮次的完整工具调用与观测轨迹，'
        '提炼沉淀为「可复用操作经验」（含适用场景、适用前提与操作解法）及「历史工作事实」（含对象、客观结论与原文细节），'
        '无需手动复述过程。'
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


class MemoryEvolutionStep(BaseModel):
    """记忆演变链中的单个版本节点（索引 0 为当前有效版本，其余按由新至旧排列）。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    content: StrictStr
    memory_at: AwareDatetime | None = None
    created_at: AwareDatetime | None = None
    speculate: str = ''
    layer: str = ''


class MemoryCapsuleRelatedItem(BaseModel):
    """会话事件胶囊成员附带的关联记忆摘要。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    memory_id: str = ''
    content: StrictStr
    memory_at: AwareDatetime | None = None
    created_at: AwareDatetime | None = None
    evolution_chain: tuple[MemoryEvolutionStep, ...] = ()


class MemoryCapsuleMember(BaseModel):
    """会话事件胶囊中的单条成员记忆。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    memory_id: str = ''
    content: StrictStr
    memory_at: AwareDatetime | None = None
    created_at: AwareDatetime | None = None
    evolution_chain: tuple[MemoryEvolutionStep, ...] = ()
    related_memories: tuple[MemoryCapsuleRelatedItem, ...] = ()


class MemoryTimelineEntry(BaseModel):
    """同系列时间线聚合块中的单条记忆节点（按由新至旧排列）。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    content: StrictStr
    memory_at: AwareDatetime | None = None
    created_at: AwareDatetime | None = None
    evolution_chain: tuple[MemoryEvolutionStep, ...] = ()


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
    memory_at: AwareDatetime | None = None
    layer: str = ''
    owner: str = ''
    speculate: str = ''
    evolution_chain: tuple[MemoryEvolutionStep, ...] = ()
    capsule_memories: tuple[MemoryCapsuleMember, ...] = ()
    timeline_entries: tuple[MemoryTimelineEntry, ...] = ()
    subject: str = ''
    details: str = ''
    fact_chain_summary: str = ''
    task: str = ''
    solution: str = ''
    boundary_envs: str = ''
    via: Literal['', 'fact_link', 'direct'] = ''
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    source_fact_ids: tuple[StrictStr, ...] = ()
    files: tuple[StrictStr, ...] = ()


class MemoryRecallResult(BaseModel):
    """语义记忆召回结果。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    query: StrictStr
    scope: MemorySearchScope
    items: tuple[MemoryRecallItem, ...] = ()
    degraded_channels: tuple[Literal['cognition', 'experience'], ...] = ()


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
        description='检索范围：`all`（默认，同时检索长期认知与历史工作记忆）、`cognition`（仅查高层归纳规律、长期认知与待关注线索）、`experience`（仅查历史工作事实与可复用操作经验）。',
    )
    limit: StrictInt = Field(
        default=8,
        ge=1,
        le=20,
        description='检索结果条数上限（`all` 为融合后总条数上限，`cognition`/`experience` 为单通道上限），范围 1~20，默认 8。',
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
        description='目录范围：`all`（默认，全部记忆）、`cognition`（仅长期认知）、`experience`（仅可复用操作经验）。',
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
        description='记忆所属类型：`auto`（默认自动识别）、`cognition`（长期认知）、`working_experience`（可复用操作经验）、`working_fact`（历史工作事实）。',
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
        description='可选记忆类型消歧：`auto`（默认自动识别）、`cognition`（长期认知）、`working_experience`（可复用操作经验）、`working_fact`（历史工作事实）。',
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
        description='是否一并将当前正在执行的本轮工作过程纳入本次整理（设为 true 时会在本轮收尾提交后自动合并归档，无需手动复述过程）。',
    )
    conclusion: StrictStr = Field(
        default='',
        max_length=2000,
        description='可选补充一句本组工作轮次的目标与最终结论，有助于提炼「适用前提」与「推荐解法」。',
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
        description='可选补充一句本组工作轮次的目标与最终结论，有助于提炼「适用前提」与「推荐解法」。',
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


def _render_indented_fenced_block(text: str, indent: str = '     ') -> list[str]:
    return [f'{indent}{line}' for line in _wrap_fenced_text_block(text).splitlines()]


def _format_time_tag(memory_at: datetime | str | None, created_at: datetime | str | None) -> str:
    if memory_at:
        return f'发生于 {_format_dt(memory_at)}'
    if created_at:
        return f'记录于 {_format_dt(created_at)}'
    return '时间未知'


def _format_step_time(step: Mapping[str, Any]) -> str:
    value = step.get('memory_at') or step.get('created_at')
    if not value:
        return '未知时间'
    return _format_dt(value)


def _truncate_text_with_note(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f'{text[:limit]}\n…（已截断，原文共 {len(text)} 字）'


def _render_inline_or_multiline(prefix: str, text: str, continuation_indent: str) -> list[str]:
    cleaned = (text or '').strip()
    if not cleaned:
        return []
    if '\n' in cleaned or (len(cleaned) > 200 and '\r' in cleaned):
        return [prefix.rstrip(), *_render_indented_fenced_block(cleaned, continuation_indent)]
    return [f'{prefix}{_sanitize_inline(cleaned)}']


def _format_bounded_code_list(values: list[str], *, limit: int, unit: str) -> str:
    shown = [f'`{_sanitize_inline(v)}`' for v in values[:limit] if _sanitize_inline(v)]
    if not shown:
        return ''
    suffix = f'（其余 {len(values) - limit} {unit}已略）' if len(values) > limit else ''
    return '、'.join(shown) + suffix


def _format_degraded_notice(degraded_channels: Any) -> str:
    if not degraded_channels:
        return ''
    labels: list[str] = []
    seen: set[str] = set()
    for ch in degraded_channels:
        label = _DEGRADED_CHANNEL_LABELS.get(str(ch))
        if label and label not in seen:
            seen.add(label)
            labels.append(label)
    if not labels:
        return ''
    return f"> 注：{'、'.join(labels)}通道本次检索暂不可用，以上结果可能不完整。"


def _append_category_and_tags(
    meta_parts: list[str],
    item: Mapping[str, Any],
    category_labels: Mapping[str, str],
) -> None:
    cat = str(item.get('category') or '').strip()
    if cat:
        meta_parts.append(f'分类：{category_labels.get(cat, cat)}')
    tags = [str(t).strip() for t in (item.get('tags') or []) if str(t).strip()]
    if tags:
        meta_parts.append('标签：' + '、'.join(tags))


def _append_owner(meta_parts: list[str], owner_raw: Any) -> None:
    owner = str(owner_raw or '').strip()
    if owner:
        meta_parts.append(f'归属：{_OWNER_LABELS.get(owner.lower(), owner)}')


def _layer_label_for_channel(layer_raw: Any, channel: str) -> str:
    layer = str(layer_raw or '').strip().lower()
    if not layer:
        return ''
    if channel == 'schema' and layer == 'l6_schema':
        return ''
    if channel == 'proactive' and layer == 'l7_intention':
        return ''
    return _LAYER_LABELS.get(layer, '')


def _render_recall_history_suffix(chain: Any) -> str:
    if not isinstance(chain, list) or len(chain) <= 1:
        return ''
    parts: list[str] = []
    history = chain[1:]
    for step in history[:_MAX_EVOLUTION_HISTORY_DISPLAY]:
        if not isinstance(step, Mapping):
            continue
        prev_time = _format_step_time(step)
        prev_text = _sanitize_inline(str(step.get('content') or ''))
        if prev_text:
            parts.append(f'此前版本 `{prev_time}`：{prev_text}')
    if len(history) > _MAX_EVOLUTION_HISTORY_DISPLAY:
        parts.append(f'更早 {len(history) - _MAX_EVOLUTION_HISTORY_DISPLAY} 个历史版本已略')
    return f'（{"；".join(parts)}）' if parts else ''


def _render_recall_item(
    idx: int,
    item: Mapping[str, Any],
    *,
    channel: str,
    category_labels: Mapping[str, str],
) -> list[str]:
    mem_id = str(item.get('memory_id') or '')
    score = float(item.get('score') or 0.0)
    time_tag = _format_time_tag(item.get('memory_at'), item.get('created_at'))
    content = str(item.get('content') or '')
    item_channel = channel if channel in ('working_fact', 'working_experience') else str(item.get('channel') or channel)

    if item_channel == 'working_fact':
        meta_parts: list[str] = []
        subject = _sanitize_inline(str(item.get('subject') or ''))
        if subject:
            meta_parts.append(f'对象：{subject}')
        fact_chain_summary = str(item.get('fact_chain_summary') or '').strip()
        if fact_chain_summary:
            meta_parts.append('有演变')
        meta_parts.extend([f'相关度 {score:.2f}', time_tag])
        _append_category_and_tags(meta_parts, item, category_labels)
        lines = [
            f'{idx}. `memory_id={mem_id}`（{" · ".join(meta_parts)}）',
            '   - **当前事实**：',
            *_render_indented_fenced_block(content, '     '),
        ]
        if fact_chain_summary:
            lines.extend(_render_inline_or_multiline('   - **演变摘要**：', fact_chain_summary, '     '))
        details = str(item.get('details') or '').strip()
        if details:
            lines.append('   - **原文细节**：')
            lines.extend(_render_indented_fenced_block(_truncate_text_with_note(details, _MAX_FACT_DETAILS_CHARS), '     '))
        files = [str(f) for f in (item.get('files') or []) if str(f).strip()]
        if files:
            lines.append(f"   - **涉及文件**：{_format_bounded_code_list(files, limit=_MAX_FILES_DISPLAY, unit='个文件')}")
        return lines

    if item_channel == 'working_experience':
        meta_parts = []
        if str(item.get('via') or '') == 'fact_link':
            meta_parts.append('有事实背书')
        confidence = item.get('confidence')
        if confidence is not None:
            meta_parts.append(f'置信度 {float(confidence):.2f}')
        meta_parts.extend([f'相关度 {score:.2f}', time_tag])
        _append_category_and_tags(meta_parts, item, category_labels)
        lines = [f'{idx}. `memory_id={mem_id}`（{" · ".join(meta_parts)}）']
        task = str(item.get('task') or '').strip()
        solution = str(item.get('solution') or '').strip()
        boundary_envs = str(item.get('boundary_envs') or '').strip()
        if task and solution:
            lines.extend(_render_inline_or_multiline('   - **适用场景**：', task, '     '))
            if boundary_envs:
                lines.extend(_render_inline_or_multiline('   - **适用前提**：', boundary_envs, '     '))
            lines.append('   - **推荐解法**：')
            lines.extend(_render_indented_fenced_block(solution, '     '))
        else:
            if boundary_envs:
                lines.extend(_render_inline_or_multiline('   - **适用前提**：', boundary_envs, '     '))
            lines.append('   - **经验内容**：')
            lines.extend(_render_indented_fenced_block(content, '     '))
        source_fact_ids = [str(fid) for fid in (item.get('source_fact_ids') or []) if str(fid).strip()]
        if source_fact_ids:
            lines.append(
                f"   - **依据事实**：{_format_bounded_code_list(source_fact_ids, limit=_MAX_SOURCE_FACT_IDS_DISPLAY, unit='条事实')}"
            )
        files = [str(f) for f in (item.get('files') or []) if str(f).strip()]
        if files:
            lines.append(f"   - **涉及文件**：{_format_bounded_code_list(files, limit=_MAX_FILES_DISPLAY, unit='个文件')}")
        return lines

    capsule_memories = item.get('capsule_memories') or []
    if isinstance(capsule_memories, list) and capsule_memories:
        meta_parts = ['会话事件胶囊', f'相关度 {score:.2f}', time_tag]
        _append_owner(meta_parts, item.get('owner'))
        _append_category_and_tags(meta_parts, item, category_labels)
        lines = [f'{idx}. `memory_id={mem_id}`（{" · ".join(meta_parts)}）']
        if content.strip():
            lines.append('   - **事件主旨**：')
            lines.extend(_render_indented_fenced_block(content, '     '))
        lines.append(f'   - **关联细节与时间线**（由新至旧，共 {len(capsule_memories)} 条）：')
        for member in capsule_memories[:_MAX_CAPSULE_MEMBERS_DISPLAY]:
            if not isinstance(member, Mapping):
                continue
            member_time = _format_step_time(member)
            member_text = _sanitize_inline(str(member.get('content') or ''))
            history_suffix = _render_recall_history_suffix(member.get('evolution_chain'))
            related_parts: list[str] = []
            for rel in (member.get('related_memories') or []):
                if not isinstance(rel, Mapping):
                    continue
                rel_time = _format_step_time(rel)
                rel_text = _sanitize_inline(str(rel.get('content') or ''))
                if rel_text:
                    related_parts.append(f'关联记忆 `{rel_time}`：{rel_text}')
            related_suffix = f'（{"；".join(related_parts)}）' if related_parts else ''
            lines.append(f'     - `{member_time}`：{member_text}{history_suffix}{related_suffix}')
        if len(capsule_memories) > _MAX_CAPSULE_MEMBERS_DISPLAY:
            lines.append(f'     - （其余 {len(capsule_memories) - _MAX_CAPSULE_MEMBERS_DISPLAY} 条关联记忆已略）')
        return lines

    timeline_entries = item.get('timeline_entries') or []
    if isinstance(timeline_entries, list) and timeline_entries:
        meta_parts = ['同系列时间线', f'共 {len(timeline_entries)} 条', f'相关度 {score:.2f}', time_tag]
        _append_owner(meta_parts, item.get('owner'))
        _append_category_and_tags(meta_parts, item, category_labels)
        lines = [
            f'{idx}. `memory_id={mem_id}`（{" · ".join(meta_parts)}）',
            '   - **同系列时间线**（由新至旧）：',
        ]
        for entry in timeline_entries[:_MAX_TIMELINE_ENTRIES_DISPLAY]:
            if not isinstance(entry, Mapping):
                continue
            entry_time = _format_step_time(entry)
            raw_entry_text = str(entry.get('content') or '')
            history_suffix = _render_recall_history_suffix(entry.get('evolution_chain'))
            if '\n' in raw_entry_text:
                lines.append(f'     - `{entry_time}`：')
                lines.extend(_render_indented_fenced_block(raw_entry_text, '       '))
                if history_suffix:
                    lines.append(f'       {history_suffix}')
            else:
                lines.append(f'     - `{entry_time}`：{_sanitize_inline(raw_entry_text)}{history_suffix}')
        if len(timeline_entries) > _MAX_TIMELINE_ENTRIES_DISPLAY:
            lines.append(f'     - （更早 {len(timeline_entries) - _MAX_TIMELINE_ENTRIES_DISPLAY} 条同系列记录已略）')
        top_speculate = _sanitize_inline(str(item.get('speculate') or ''))
        if top_speculate:
            lines.append(f'   - **推断备注**（系统推测，非明确原话）：{top_speculate}')
        return lines

    evolution_chain = item.get('evolution_chain') or []
    if isinstance(evolution_chain, list) and evolution_chain:
        current_step = evolution_chain[0] if isinstance(evolution_chain[0], Mapping) else {}
        stripped_content = content.lstrip()
        is_unparsed_composite = stripped_content.startswith(
            ('Memory timeline:', 'Related memories:', 'Matched memories:')
        )
        is_timeline_composite = stripped_content.startswith('Memory timeline:')
        current_text = content if is_unparsed_composite else str(current_step.get('content') or content or '')
        meta_parts = []
        if is_unparsed_composite:
            meta_parts.append('同系列时间线' if is_timeline_composite else '关联记忆集合')
        else:
            layer_label = _layer_label_for_channel(item.get('layer') or current_step.get('layer'), item_channel)
            if layer_label:
                meta_parts.append(layer_label)
        if len(evolution_chain) > 1:
            meta_parts.append('有演变')
        meta_parts.extend([f'相关度 {score:.2f}', time_tag])
        _append_owner(meta_parts, item.get('owner'))
        _append_category_and_tags(meta_parts, item, category_labels)
        if is_unparsed_composite:
            heading = (
                '   - **同系列时间线（原始保留）**：'
                if is_timeline_composite
                else '   - **关联记忆集合（原始保留）**：'
            )
        else:
            heading = '   - **当前有效**：'
        lines = [
            f'{idx}. `memory_id={mem_id}`（{" · ".join(meta_parts)}）',
            heading,
            *_render_indented_fenced_block(current_text, '     '),
        ]
        history = evolution_chain[1:]
        if history:
            lines.append('   - **演变历程**（由新至旧，以下早期记录均已被当前版本取代）：')
            for step in history[:_MAX_EVOLUTION_HISTORY_DISPLAY]:
                if not isinstance(step, Mapping):
                    continue
                step_time = _format_step_time(step)
                step_text = _sanitize_inline(str(step.get('content') or ''))
                step_spec = _sanitize_inline(str(step.get('speculate') or ''))
                spec_suffix = f'（推断备注：{step_spec}）' if step_spec else ''
                lines.append(f'     - `{step_time}`：{step_text}{spec_suffix}')
            if len(history) > _MAX_EVOLUTION_HISTORY_DISPLAY:
                lines.append(f'     - （更早 {len(history) - _MAX_EVOLUTION_HISTORY_DISPLAY} 个历史版本已略）')
        top_speculate = _sanitize_inline(str(item.get('speculate') or current_step.get('speculate') or ''))
        if top_speculate:
            lines.append(f'   - **推断备注**（系统推测，非明确原话）：{top_speculate}')
        return lines

    meta_parts = []
    layer_label = _layer_label_for_channel(item.get('layer'), item_channel)
    if layer_label:
        meta_parts.append(layer_label)
    meta_parts.extend([f'相关度 {score:.2f}', time_tag])
    _append_owner(meta_parts, item.get('owner'))
    _append_category_and_tags(meta_parts, item, category_labels)
    lines = [
        f'{idx}. `memory_id={mem_id}`（{" · ".join(meta_parts)}）',
        *_render_indented_fenced_block(content, '   '),
    ]
    speculate = _sanitize_inline(str(item.get('speculate') or ''))
    if speculate:
        lines.append(f'   - **推断备注**（系统推测，非明确原话）：{speculate}')
    return lines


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
        degraded_notice = _format_degraded_notice(payload.get('degraded_channels'))
        if not items:
            empty_lines = [
                f'### 记忆语义召回结果（{scope_label}）',
                f"- 检索词：{_sanitize_inline(str(payload.get('query') or ''))}",
                '- 结果：未找到高相关长期记忆（可放宽检索范围 `scope="all"`，或调用 `list_memories` 浏览目录）。',
            ]
            if degraded_notice:
                empty_lines.extend(['', degraded_notice])
            return with_feedback(execution, '\n'.join(empty_lines))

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
                lines.append('')
                lines.extend(_render_recall_item(idx, it, channel=ch, category_labels=category_labels))

        if degraded_notice:
            lines.extend(['', degraded_notice])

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
            '自动还原这些轮次的完整工具调用与观测轨迹，提炼沉淀为「可复用操作经验」（含适用场景、适用前提与操作解法）'
            '及「历史工作事实」（含对象、客观结论与原文细节），无需手动复述过程。'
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
    'HY_MEMORY_RECALL_RESULT_GUIDE',
    'HY_MEMORY_TOOL_NAMES',
    'HY_MEMORY_WORKING_TOOL_NAMES',
    'HyMemoryStore',
    'HyMemoryToolError',
    'HyMemoryToolPreset',
    'ListMemoriesArguments',
    'ListWorkHistoryArguments',
    'MemoryCapsuleMember',
    'MemoryCapsuleRelatedItem',
    'MemoryCategory',
    'MemoryEvolutionStep',
    'MemoryListItem',
    'MemoryListResult',
    'MemoryMutationResult',
    'MemoryOverviewResult',
    'MemoryRecallItem',
    'MemoryRecallResult',
    'MemorySearchScope',
    'MemoryTargetType',
    'MemoryTimelineEntry',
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
