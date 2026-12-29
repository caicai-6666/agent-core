"""应用大脑（主 Agent）长期认知记忆与经验整理工具集（复用 `agent_core.hy_memory` 通用工具实现）。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr

from ...core.tool import RegisteredTool
from ...hy_memory.tools import (
    HY_MEMORY_RECALL_RESULT_GUIDE,
    HY_MEMORY_TOOL_NAMES,
    ArchiveWorkingMemoryArguments,
    DeleteMemoryArguments,
    HyMemoryStore,
    HyMemoryToolError,
    ListMemoriesArguments,
    ListWorkHistoryArguments,
    MemoryListItem,
    MemoryListResult,
    MemoryMutationResult,
    MemoryOverviewResult,
    MemoryRecallItem,
    MemoryRecallResult,
    MemorySearchScope,
    MemoryTargetType,
    MemoryToolProfile,
    MemoryWriteResult,
    ReadMemoryOverviewArguments,
    RecallMemoryArguments,
    UpdateMemoryArguments,
    WorkHistoryItem,
    WorkHistoryPage,
    WorkingArchiveResult,
    build_hy_memory_tools,
)

MemoryCategory = Literal['insight', 'developer_guidance', 'org_context', 'experiment_tracking', 'other']

BRAIN_MEMORY_TOOL_NAMES: frozenset[str] = HY_MEMORY_TOOL_NAMES
BrainMemoryStore = HyMemoryStore
BrainMemoryToolError = HyMemoryToolError

BRAIN_MEMORY_CATEGORIES: dict[str, str] = {
    'insight': '应用演进洞察',
    'developer_guidance': '开发者指示与偏好',
    'org_context': '企业与协作背景',
    'experiment_tracking': '进化效果追踪',
    'other': '其他长期记忆',
}

_BRAIN_SAVE_CONTENT_DESC = (
    '自包含的中文长期认知陈述（应写明背景、核心结论与依据，避免依赖“刚才/这次”等模糊指代；'
    '注意勿与发给子 Agent 的软 Skill 混淆）。'
)
_BRAIN_SAVE_CATEGORY_DESC = (
    '认知分类：`insight`（应用演进洞察，默认）、`developer_guidance`（开发者指示与偏好）、'
    '`org_context`（企业/部门/组织背景）、`experiment_tracking`（软硬进化后续效果追踪）、`other`（其他长期认知）。'
)


class SaveMemoryArguments(BaseModel):
    """主动将值得跨天/跨周留存的长期认知、开发者指示、组织背景或进化效果观察写入长期大脑记忆。"""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    content: StrictStr = Field(
        min_length=4,
        max_length=4000,
        description=_BRAIN_SAVE_CONTENT_DESC,
    )
    category: MemoryCategory = Field(
        default='insight',
        description=_BRAIN_SAVE_CATEGORY_DESC,
    )
    tags: list[StrictStr] = Field(
        default_factory=list,
        max_length=8,
        description='可选关键词标签列表（最多 8 个短标签，用于辅助后续分类归档，例如 ["排查规则", "引导话术"]）。',
    )


BRAIN_MEMORY_PROFILE = MemoryToolProfile(
    categories=BRAIN_MEMORY_CATEGORIES,
    default_category='insight',
    save_content_description=_BRAIN_SAVE_CONTENT_DESC,
    save_category_description=_BRAIN_SAVE_CATEGORY_DESC,
    tool_descriptions={
        'read_memory_overview': (
            '查看应用大脑的长期认知全局画像与各记忆库规模统计（包含长期认知、可复用操作经验与关联过程事实条数，'
            '以及全局认知画像与归纳目录）。在需要快速了解过往沉淀全貌时优先调用。'
        ),
        'recall_memory': (
            '按自然语言问题从长期大脑记忆中检索相关历史认知、高层规律、开发者偏好及历史工作记忆。'
            '默认 `scope="all"` 同时融合长期认知与历史工作记忆；'
            '也可限定仅查长期认知（`cognition`）或历史工作记忆（`experience`）。'
            + HY_MEMORY_RECALL_RESULT_GUIDE
        ),
        'save_memory': (
            '主动将值得跨周/跨月长期记住的认知结论、开发者指示与偏好、企业组织背景或进化效果观察存入主 Agent 长期大脑记忆。'
            '系统会自动与旧记忆做冲突消解与合并。注意：发给一线子 Agent 参考的话术方法论应写进软 Skill，专项任务指导应写入应用自有的跟进载体，此处仅存主 Agent 自己的长期记忆。'
        ),
        'list_work_history': (
            '浏览主 Agent 近期已完成且包含业务工具调用的工作轮次清单（含 `run_id`、时间、任务摘要、调用过的业务工具及是否已归档状态），'
            '便于后续按需挑选一组关联轮次整理沉淀为可复用操作经验。'
        ),
        'archive_working_memory': (
            '根据你选定的一组工作轮次句柄 `run_ids`（可选设 `include_current_turn=true` 纳入本轮自身），'
            '自动还原这些轮次的完整工具调用与观测轨迹，提炼沉淀为「可复用操作经验」（含适用场景、适用前提与操作解法）'
            '及「历史工作事实」（含对象、客观结论与原文细节）。适合沉淀跨轮完成的复杂排查/治理过程，无需手动复述过程。'
        ),
    },
)


def build_brain_memory_tools(memory_store: BrainMemoryStore) -> tuple[RegisteredTool, ...]:
    """构建挂载到主 Agent 的 8 个长期记忆与工作经验整理工具。"""
    return build_hy_memory_tools(
        memory_store,
        preset='full',
        profile=BRAIN_MEMORY_PROFILE,
        allow_current_turn_archive=True,
    )


__all__ = [
    'ArchiveWorkingMemoryArguments',
    'BRAIN_MEMORY_PROFILE',
    'BRAIN_MEMORY_TOOL_NAMES',
    'BrainMemoryStore',
    'BrainMemoryToolError',
    'DeleteMemoryArguments',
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
    'MemoryWriteResult',
    'ReadMemoryOverviewArguments',
    'RecallMemoryArguments',
    'SaveMemoryArguments',
    'UpdateMemoryArguments',
    'WorkHistoryItem',
    'WorkHistoryPage',
    'WorkingArchiveResult',
    'build_brain_memory_tools',
]
