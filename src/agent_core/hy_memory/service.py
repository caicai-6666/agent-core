"""通用 `hy-memory` 长期认知记忆编排服务：双轨沉淀、多作用域隔离、自动仓库感知与工作史归档。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Collection, Sequence
from contextlib import suppress
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Literal, TypeVar

from ..core.native_messages import messages_from_exchanges
from ..core.tool.runtime_context import current_tool_runtime
from ..tasks import Task, TaskRepository
from .client import HyMemoryEngine, HyMemoryError, HyMemoryNotConfiguredError, HyMemoryUnavailableError
from .tools import (
    DEFAULT_MEMORY_CATEGORY,
    HY_MEMORY_TOOL_NAMES,
    HyMemoryStore,
    HyMemoryToolError,
    MemoryCapsuleMember,
    MemoryCapsuleRelatedItem,
    MemoryEvolutionStep,
    MemoryListItem,
    MemoryListResult,
    MemoryMutationResult,
    MemoryOverviewResult,
    MemoryRecallItem,
    MemoryRecallResult,
    MemorySearchScope,
    MemoryTargetType,
    MemoryTimelineEntry,
    MemoryWriteResult,
    WorkHistoryItem,
    WorkHistoryPage,
    WorkingArchiveResult,
)

logger = logging.getLogger(__name__)

# 这些工具属于记忆管理自身、任务结束或上下文草稿操作，不作为工作经验的业务轨迹。
_BASE_EXCLUDED_WORKING_TOOL_NAMES: frozenset[str] = frozenset({
    *HY_MEMORY_TOOL_NAMES,
    'finish_task',
    'workspace_add',
    'workspace_replace',
    'workspace_delete',
    'compact_context',
})

_TRIGGER_LABELS: dict[str, str] = {
    'user': '用户输入',
    'business': '业务消息',
    'heartbeat': '例行巡检',
    'reminder': '定时提醒',
}

# SDK 内部来源哨兵值不应被回落展示为业务分类名。
_INTERNAL_SOURCE_SENTINELS: frozenset[str] = frozenset({
    'default',
    'episode_capsule',
    'session_episode_rrf',
    'agent_work_archive',
    'brain_work_archive',
    'user_profile',
})
_SDK_WHEN_LINE_RE = re.compile(
    r'^When:\s*(?:\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:\s+UTC|Z|[+-]\d{2}:\d{2})?|Unknown)\s*$'
)
_SDK_WHEN_SUFFIX_RE = re.compile(
    r'\nWhen:\s*(?:\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:\s+UTC|Z|[+-]\d{2}:\d{2})?|Unknown)\s*$'
)
_T = TypeVar('_T')


def _first_present(*values: Any) -> Any:
    for val in values:
        if val is not None and val != '':
            return val
    return None


def _parse_timestamp(value: Any) -> datetime | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)) and value > 0:
        ts = float(value) / 1000.0 if float(value) > 1e11 else float(value)
        return datetime.fromtimestamp(ts, tz=timezone.utc)
    if isinstance(value, str) and value.strip():
        raw = value.strip()
        try:
            dt = datetime.fromisoformat(raw.replace('Z', '+00:00'))
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def _parse_sdk_when_text(value: str) -> datetime | None:
    raw = (value or '').strip()
    if not raw or raw.casefold() == 'unknown':
        return None
    normalized = re.sub(r'\s+UTC$', '+00:00', raw)
    return _parse_timestamp(normalized)


def _sort_desc_by_time(items: Sequence[_T], time_getter: Callable[[_T], datetime | None]) -> tuple[_T, ...]:
    indexed = list(enumerate(items))

    def _sort_key(pair: tuple[int, _T]) -> tuple[int, float, int]:
        idx, item = pair
        dt = time_getter(item)
        if dt is None:
            return (1, 0.0, idx)
        return (0, -dt.timestamp(), idx)

    indexed.sort(key=_sort_key)
    return tuple(item for _, item in indexed)


def _extract_recall_score(entry: dict[str, Any]) -> float:
    # `scene="all"` 下 SDK 会把 score 覆写为 RRF 排名分（≈0.016），必须优先取原始语义分 lane_score。
    for key in ('lane_score', 'score', 'rrf_score'):
        raw = entry.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(val):
            return max(0.0, val)
    return 0.0


def _extract_string_tuple(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        text = str(item).strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return tuple(out)


def _extract_confidence(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if math.isfinite(val) and 0.0 <= val <= 1.0:
        return val
    return None


def _extract_via(raw: Any) -> Literal['', 'fact_link', 'direct']:
    text = str(raw or '').strip()
    if text == 'fact_link':
        return 'fact_link'
    if text == 'direct':
        return 'direct'
    return ''


def _strip_sdk_plain_wrapper(text: str) -> str:
    raw = (text or '').strip()
    if not raw.startswith('Memory:'):
        return raw
    match = _SDK_WHEN_SUFFIX_RE.search(raw)
    if match is None:
        return raw
    inner = raw[len('Memory:'):match.start()].strip()
    return inner if inner else raw


def _extract_episode_header_content(text: str) -> str:
    raw = (text or '').strip()
    if raw.startswith('Episode:'):
        head = raw.split('\nMatched memories:', 1)[0]
        match = _SDK_WHEN_SUFFIX_RE.search(head)
        if match is not None:
            head = head[:match.start()]
        return head[len('Episode:'):].strip()
    if raw.startswith('Episode context:'):
        head = raw.split('\nTimeline:', 1)[0].split('\nMemories:', 1)[0]
        return head[len('Episode context:'):].strip()
    return _strip_sdk_plain_wrapper(raw)


def _parse_sdk_timeline_content(text: str) -> tuple[MemoryTimelineEntry, ...]:
    """解析 `hy-memory` `same_series_timeline` 生成的 `Memory timeline:` 文本块并按由新至旧排序。

    兼容 `hy-memory` 原样拼接的未缩进多行/空行正文以及带 2/4 空格缩进的历史续行格式。
    """
    raw = (text or '').strip()
    if not raw.startswith('Memory timeline:'):
        return ()
    lines = raw.splitlines()
    if len(lines) < 2 or lines[0] != 'Memory timeline:':
        return ()

    entries: list[MemoryTimelineEntry] = []
    idx = 1
    total = len(lines)
    while idx < total:
        line = lines[idx]
        if not line.strip():
            idx += 1
            continue
        if line.startswith('- Memory:'):
            body_lines = [line[len('- Memory:'):].lstrip()]
            idx += 1
            when_dt: datetime | None = None
            found_when = False
            while idx < total:
                cur = lines[idx]
                if cur.startswith('  ') and _SDK_WHEN_LINE_RE.match(cur[2:]):
                    when_dt = _parse_sdk_when_text(cur[2:].split(':', 1)[1])
                    found_when = True
                    idx += 1
                    break
                if cur.startswith('- Memory:') or cur.startswith('- Current:'):
                    break
                body_lines.append(cur[2:] if cur.startswith('  ') else cur)
                idx += 1
            content = '\n'.join(body_lines).strip()
            if not found_when or not content:
                return ()
            entries.append(MemoryTimelineEntry(content=content, memory_at=when_dt))
            continue

        if line.startswith('- Current:'):
            cur_lines = [line[len('- Current:'):].lstrip()]
            idx += 1
            cur_when: datetime | None = None
            found_when = False
            while idx < total:
                cur = lines[idx]
                if cur.startswith('  ') and _SDK_WHEN_LINE_RE.match(cur[2:]):
                    cur_when = _parse_sdk_when_text(cur[2:].split(':', 1)[1])
                    found_when = True
                    idx += 1
                    break
                if (
                    cur.startswith('- Memory:')
                    or cur.startswith('- Current:')
                    or (cur.startswith('  ') and cur.strip() == 'History:')
                ):
                    break
                cur_lines.append(cur[2:] if cur.startswith('  ') else cur)
                idx += 1
            cur_content = '\n'.join(cur_lines).strip()
            if not found_when or not cur_content:
                return ()
            while idx < total and not lines[idx].strip():
                idx += 1
            history_steps: list[MemoryEvolutionStep] = []
            if idx < total and lines[idx].startswith('  ') and lines[idx].strip() == 'History:':
                idx += 1
                while idx < total:
                    h_line = lines[idx]
                    if not h_line.strip():
                        idx += 1
                        continue
                    if h_line.startswith('  - '):
                        h_body = [h_line[4:]]
                        idx += 1
                        h_when: datetime | None = None
                        h_found_when = False
                        while idx < total:
                            sub = lines[idx]
                            if sub.startswith('    ') and _SDK_WHEN_LINE_RE.match(sub[4:]):
                                h_when = _parse_sdk_when_text(sub[4:].split(':', 1)[1])
                                h_found_when = True
                                idx += 1
                                break
                            if (
                                sub.startswith('  - ')
                                or sub.startswith('- Memory:')
                                or sub.startswith('- Current:')
                            ):
                                break
                            h_body.append(sub[4:] if sub.startswith('    ') else sub)
                            idx += 1
                        h_text = '\n'.join(h_body).strip()
                        if not h_found_when or not h_text:
                            return ()
                        history_steps.append(MemoryEvolutionStep(content=h_text, memory_at=h_when))
                        continue
                    if h_line.startswith('- Memory:') or h_line.startswith('- Current:'):
                        break
                    return ()
                if not history_steps:
                    return ()
            sorted_history = _sort_desc_by_time(history_steps, lambda s: s.memory_at or s.created_at)
            chain = (
                MemoryEvolutionStep(content=cur_content, memory_at=cur_when),
                *sorted_history,
            )
            entries.append(MemoryTimelineEntry(content=cur_content, memory_at=cur_when, evolution_chain=chain))
            continue

        return ()

    if not entries:
        return ()
    return _sort_desc_by_time(entries, lambda e: e.memory_at or e.created_at)


def _parse_evolution_chain(raw_chain: Any) -> tuple[MemoryEvolutionStep, ...]:
    if not isinstance(raw_chain, list):
        return ()
    steps: list[MemoryEvolutionStep] = []
    for raw_step in raw_chain:
        if not isinstance(raw_step, dict):
            continue
        content = str(raw_step.get('content') or '').strip()
        if not content:
            continue
        steps.append(
            MemoryEvolutionStep(
                content=content,
                memory_at=_parse_timestamp(raw_step.get('memory_at')),
                created_at=_parse_timestamp(_first_present(raw_step.get('gmt_created'), raw_step.get('created_at'))),
                speculate=str(raw_step.get('speculate') or '').strip(),
                layer=str(raw_step.get('layer') or '').strip(),
            )
        )
    if len(steps) <= 1:
        return tuple(steps)
    # 索引 0 固定为当前有效版本，历史版本按发生时间（缺失回落入库时间）由新至旧排列。
    head = steps[0]
    sorted_history = _sort_desc_by_time(steps[1:], lambda s: s.memory_at or s.created_at)
    return (head, *sorted_history)


def _parse_capsule_memories(raw_members: Any) -> tuple[MemoryCapsuleMember, ...]:
    if not isinstance(raw_members, list):
        return ()
    members: list[MemoryCapsuleMember] = []
    for raw in raw_members:
        if not isinstance(raw, dict):
            continue
        chain = _parse_evolution_chain(raw.get('evolution_chain'))
        raw_content = _strip_sdk_plain_wrapper(str(raw.get('content') or ''))
        content = chain[0].content if chain else raw_content
        if not content:
            continue
        related_items: list[MemoryCapsuleRelatedItem] = []
        for rel in raw.get('related_memories') or []:
            if not isinstance(rel, dict):
                continue
            rel_chain = _parse_evolution_chain(rel.get('evolution_chain'))
            rel_raw_content = _strip_sdk_plain_wrapper(str(rel.get('content') or ''))
            rel_content = rel_chain[0].content if rel_chain else rel_raw_content
            if not rel_content:
                continue
            rel_memory_at = _parse_timestamp(rel.get('memory_at')) or (rel_chain[0].memory_at if rel_chain else None)
            related_items.append(
                MemoryCapsuleRelatedItem(
                    memory_id=_extract_memory_id(rel),
                    content=rel_content,
                    memory_at=rel_memory_at,
                    created_at=_parse_timestamp(_first_present(rel.get('gmt_created'), rel.get('created_at'))),
                    evolution_chain=rel_chain,
                )
            )
        member_memory_at = _parse_timestamp(raw.get('memory_at')) or (chain[0].memory_at if chain else None)
        members.append(
            MemoryCapsuleMember(
                memory_id=_extract_memory_id(raw),
                content=content,
                memory_at=member_memory_at,
                created_at=_parse_timestamp(_first_present(raw.get('gmt_created'), raw.get('created_at'))),
                evolution_chain=chain,
                related_memories=_sort_desc_by_time(related_items, lambda r: r.memory_at or r.created_at),
            )
        )
    return _sort_desc_by_time(members, lambda m: m.memory_at or m.created_at)


def _extract_item_content(
    entry: dict[str, Any],
    *,
    is_working_experience: bool,
    is_working_fact: bool,
) -> str:
    if is_working_experience:
        existing = str(entry.get('content') or '').strip()
        if existing:
            return existing
        task = str(entry.get('task') or '').strip()
        solution = str(entry.get('solution') or '').strip()
        return '\n'.join(part for part in (task, solution) if part)
    if is_working_fact:
        statement = str(entry.get('statement') or '').strip()
        return statement if statement else str(entry.get('content') or '').strip()
    return str(entry.get('content') or '')


def _extract_meta_category_and_tags(
    raw_meta: Any,
    fallback_source: Any = None,
    raw_tags: Any = None,
    *,
    allow_source_fallback: bool = True,
    extra_ignored_sources: Collection[str] = (),
) -> tuple[str, tuple[str, ...]]:
    entries: list[dict[str, Any]] = []
    if isinstance(raw_meta, dict):
        entries = [raw_meta]
    elif isinstance(raw_meta, list):
        entries = [item for item in raw_meta if isinstance(item, dict)]

    category = ''
    tags: list[str] = []
    seen_tags: set[str] = set()
    for entry in entries:
        cat = entry.get('category')
        if isinstance(cat, str) and cat.strip():
            category = cat.strip()
        raw_meta_tags = entry.get('tags')
        if isinstance(raw_meta_tags, (list, tuple)):
            for tag in raw_meta_tags:
                text = str(tag).strip()
                if text and text not in seen_tags:
                    seen_tags.add(text)
                    tags.append(text)
    if isinstance(raw_tags, (list, tuple)):
        for tag in raw_tags:
            text = str(tag).strip()
            if text and text not in seen_tags:
                seen_tags.add(text)
                tags.append(text)
    if allow_source_fallback and not category and isinstance(fallback_source, str) and fallback_source.strip():
        src = fallback_source.strip()
        if src not in _INTERNAL_SOURCE_SENTINELS and src not in extra_ignored_sources:
            category = src
    return category, tuple(tags)


def _extract_memory_id(item: dict[str, Any]) -> str:
    for key in ('memory_id', 'id', 'experience_id', 'fact_id', 'node_id'):
        val = item.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ''


def _map_sdk_error(exc: HyMemoryError) -> HyMemoryToolError:
    if isinstance(exc, HyMemoryNotConfiguredError):
        return HyMemoryToolError(
            exc.code,
            exc.detail,
            required_action='请检查长期记忆功能开关、可选依赖安装与模型连接配置。',
            retryable=False,
        )
    if isinstance(exc, HyMemoryUnavailableError):
        return HyMemoryToolError(
            'MEMORY_UNAVAILABLE',
            exc.detail,
            required_action='记忆引擎暂时不可用，请稍后重试；切勿编造记忆内容。',
            retryable=True,
        )
    return HyMemoryToolError(
        exc.code,
        exc.detail,
        required_action='请核对输入内容或记忆标识后重试。',
        retryable=True,
    )


def _normalize_tags(tags: Sequence[str] | None) -> tuple[str, ...]:
    if not tags:
        return ()
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in tags:
        text = str(item).strip()
        if text and text not in seen:
            seen.add(text)
            cleaned.append(text[:40])
            if len(cleaned) >= 8:
                break
    return tuple(cleaned)


def _extract_tool_names_from_task(task: Task, excluded_tools: Collection[str]) -> tuple[str, ...]:
    try:
        messages = messages_from_exchanges(task.exchanges)
    except Exception:
        messages = list(task.exchanges)
    names: list[str] = []
    seen: set[str] = set()
    for msg in messages:
        if not isinstance(msg, dict) or msg.get('role') != 'assistant':
            continue
        for tc in msg.get('tool_calls') or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get('function') if isinstance(tc.get('function'), dict) else {}
            name = str(fn.get('name') or tc.get('name') or '').strip()
            if name and name not in excluded_tools and name not in seen:
                seen.add(name)
                names.append(name)
    return tuple(names)


def _extract_task_answer(task: Task) -> str:
    if isinstance(task.result, dict):
        ans = task.result.get('answer')
        if isinstance(ans, str) and ans.strip():
            return ans.strip()
    for kind, text in reversed(task.outputs):
        if kind == 'final' and isinstance(text, str) and text.strip():
            return text.strip()
    return ''


def _normalize_tool_call(tc: dict[str, Any], excluded_tools: Collection[str]) -> tuple[str, dict[str, Any]] | None:
    fn = tc.get('function') if isinstance(tc.get('function'), dict) else {}
    name = str(fn.get('name') or tc.get('name') or '').strip()
    if not name or name in excluded_tools:
        return None
    call_id = str(tc.get('id') or '').strip()
    raw_args = fn.get('arguments') if 'arguments' in fn else tc.get('arguments', '{}')
    args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
    normalized = {
        'id': call_id or f'call_{name}',
        'type': 'function',
        'function': {
            'name': name,
            'arguments': args_str,
        },
    }
    return call_id, normalized


def _build_working_messages(
    tasks: Sequence[Task],
    *,
    conclusion: str,
    max_tool_output_chars: int,
    excluded_tools: Collection[str],
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    has_business_tool = False

    for task in tasks:
        question = (task.question or '').strip()
        if question:
            messages.append({'role': 'user', 'content': question})

        try:
            native_msgs = messages_from_exchanges(task.exchanges)
        except Exception:
            native_msgs = list(task.exchanges)

        dropped_call_ids: set[str] = set()
        for msg in native_msgs:
            if not isinstance(msg, dict):
                continue
            role = msg.get('role')
            if role == 'assistant':
                raw_calls = msg.get('tool_calls') or []
                kept_calls: list[dict[str, Any]] = []
                for tc in raw_calls:
                    if not isinstance(tc, dict):
                        continue
                    call_id = str(tc.get('id') or '').strip()
                    norm = _normalize_tool_call(tc, excluded_tools)
                    if norm is None:
                        if call_id:
                            dropped_call_ids.add(call_id)
                    else:
                        kept_calls.append(norm[1])
                        has_business_tool = True

                content = str(msg.get('content') or '').strip()
                if kept_calls:
                    messages.append({'role': 'assistant', 'content': content, 'tool_calls': kept_calls})
                elif content:
                    messages.append({'role': 'assistant', 'content': content})
            elif role == 'tool':
                call_id = str(msg.get('tool_call_id') or '').strip()
                tool_name = str(msg.get('name') or '').strip()
                if call_id and call_id in dropped_call_ids:
                    continue
                if tool_name in excluded_tools:
                    continue
                content = str(msg.get('content') or '')
                if len(content) > max_tool_output_chars:
                    content = content[:max_tool_output_chars] + '\n...[输出已截断]'
                messages.append({
                    'role': 'tool',
                    'tool_call_id': call_id,
                    'name': tool_name,
                    'content': content,
                })
                has_business_tool = True
            elif role == 'user':
                content = str(msg.get('content') or '').strip()
                if content:
                    messages.append({'role': 'user', 'content': content})

        answer = _extract_task_answer(task)
        if answer:
            messages.append({'role': 'assistant', 'content': answer})

    if conclusion.strip():
        messages.append({
            'role': 'assistant',
            'content': f'本次整理归纳的结论与适用条件：{conclusion.strip()}',
        })

    if not has_business_tool:
        raise HyMemoryToolError(
            'MISSING_BUSINESS_TOOL_TRACE',
            '所选工作轮次清洗后未包含有效业务工具调用轨迹，无法归档为操作经验。',
            required_action='请通过 `list_work_history` 挑选实际调用过业务工具的轮次后再试。',
            retryable=True,
        )
    return messages


def _map_memory_target(
    memory_type: MemoryTargetType,
) -> tuple[Literal['chat', 'experience', 'fact'] | None, Literal['working', 'coding'] | None]:
    if memory_type == 'cognition':
        return 'chat', None
    if memory_type == 'working_experience':
        return 'experience', 'working'
    if memory_type == 'working_fact':
        return 'fact', 'working'
    return None, None


class _PendingTurnArchive:
    __slots__ = ('run_ids', 'expected_active_id', 'conclusion', 'tags', 'repo')

    def __init__(
        self,
        *,
        run_ids: list[str],
        expected_active_id: str | None,
        conclusion: str,
        tags: tuple[str, ...],
        repo: TaskRepository,
    ) -> None:
        self.run_ids = run_ids
        self.expected_active_id = expected_active_id
        self.conclusion = conclusion
        self.tags = tags
        self.repo = repo


class HyMemoryService(HyMemoryStore):
    """通用长期认知记忆与工作经验归档服务（支持多作用域隔离、共享 Engine 与自动仓库感知）。"""

    def __init__(
        self,
        *,
        engine: HyMemoryEngine,
        user_id: str,
        workspace_id: str,
        agent_id: str = 'default_agent',
        tree_id: str | None = None,
        repository_provider: Callable[[], TaskRepository] | None = None,
        work_archive_source: str = 'agent_work_archive',
        session_prefix: str = 'agent',
        state_path: Path | None = None,
        extra_excluded_working_tools: Collection[str] = (),
        owns_engine: bool = False,
    ) -> None:
        if not user_id.strip():
            raise ValueError('user_id 不能为空白')
        if not workspace_id.strip():
            raise ValueError('workspace_id 不能为空白')
        if not agent_id.strip():
            raise ValueError('agent_id 不能为空白')
        if not work_archive_source.strip():
            raise ValueError('work_archive_source 不能为空白')
        if not session_prefix.strip():
            raise ValueError('session_prefix 不能为空白')
        self._engine = engine
        self._user_id = user_id.strip()
        self._workspace_id = workspace_id.strip()
        self._agent_id = agent_id.strip()
        self._tree_id = tree_id.strip() if isinstance(tree_id, str) and tree_id.strip() else None
        self._repository_provider = repository_provider
        self._work_archive_source = work_archive_source.strip()
        self._session_prefix = session_prefix.strip()
        self._excluded_working_tools: frozenset[str] = frozenset({
            *_BASE_EXCLUDED_WORKING_TOOL_NAMES,
            *(str(name).strip() for name in extra_excluded_working_tools if str(name).strip()),
        })
        self._owns_engine = owns_engine

        if state_path is not None:
            self._state_path = Path(state_path)
        else:
            scope_key = f'{self._user_id}\0{self._workspace_id}\0{self._agent_id}'
            scope_digest = hashlib.sha256(scope_key.encode('utf-8')).hexdigest()[:24]
            self._state_path = engine.data_dir / 'service_states' / f'{scope_digest}.json'

        self._state_lock = asyncio.Lock()
        self._evolve_lock = asyncio.Lock()
        self._state_loaded = False
        self._archived_run_ids: list[str] = []
        self._archived_run_id_set: set[str] = set()
        self._pending_evolve_writes = 0
        self._last_evolve_at: float | None = None
        self._pending_turn_archives: list[_PendingTurnArchive] = []

    @property
    def engine(self) -> HyMemoryEngine:
        return self._engine

    @property
    def user_id(self) -> str:
        return self._user_id

    @property
    def workspace_id(self) -> str:
        return self._workspace_id

    @property
    def agent_id(self) -> str:
        return self._agent_id

    @property
    def tree_id(self) -> str | None:
        return self._tree_id

    def bind_repository_provider(self, provider: Callable[[], TaskRepository]) -> None:
        """绑定由调用方管理的任务仓库工厂（优先于执行期 `current_tool_runtime()` 自动回退）。"""
        self._repository_provider = provider

    def _task_repo(self) -> TaskRepository:
        if self._repository_provider is not None:
            try:
                return self._repository_provider()
            except Exception as exc:
                logger.warning('获取任务仓库失败: type=%s', type(exc).__name__)
                raise HyMemoryToolError(
                    'STORAGE_UNAVAILABLE',
                    '暂时无法读取工作历史记录。',
                    required_action='请稍后重试。',
                    retryable=True,
                ) from None

        try:
            runtime_ctx = current_tool_runtime()
            journal = runtime_ctx.journal
            repo = getattr(journal, 'repository', None)
        except Exception:
            repo = None
        if isinstance(repo, TaskRepository):
            return repo
        raise HyMemoryToolError(
            'STORAGE_UNAVAILABLE',
            '工作历史存储尚未就绪，暂时无法读取历史工作轮次。',
            required_action='请稍后重试，或优先使用 `save_memory` 沉淀文字结论。',
            retryable=True,
        )

    def _load_state_unlocked(self) -> None:
        if self._state_loaded:
            return
        self._state_loaded = True
        if not self._state_path.exists():
            return
        try:
            raw = json.loads(self._state_path.read_text(encoding='utf-8'))
            if not isinstance(raw, dict):
                return
            run_ids = [str(x).strip() for x in (raw.get('archived_run_ids') or []) if str(x).strip()]
            seen: set[str] = set()
            deduped: list[str] = []
            for rid in run_ids:
                if rid not in seen:
                    seen.add(rid)
                    deduped.append(rid)
            self._archived_run_ids = deduped
            self._archived_run_id_set = seen
            self._pending_evolve_writes = max(0, int(raw.get('pending_evolve_writes') or 0))
            last_ts = raw.get('last_evolve_at')
            self._last_evolve_at = float(last_ts) if isinstance(last_ts, (int, float)) else None
        except Exception as exc:
            logger.warning('读取记忆服务状态文件失败，已按空状态初始化: type=%s', type(exc).__name__)
            self._archived_run_ids = []
            self._archived_run_id_set = set()
            self._pending_evolve_writes = 0
            self._last_evolve_at = None

    def _save_state_unlocked(self) -> None:
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._state_path.with_suffix('.json.tmp')
        payload = {
            'scope': {
                'user_id': self._user_id,
                'workspace_id': self._workspace_id,
                'agent_id': self._agent_id,
            },
            'archived_run_ids': self._archived_run_ids,
            'pending_evolve_writes': self._pending_evolve_writes,
            'last_evolve_at': self._last_evolve_at,
        }
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(tmp_path, self._state_path)

    async def _ensure_state_loaded(self) -> None:
        async with self._state_lock:
            self._load_state_unlocked()

    async def _increment_pending_evolve(self) -> None:
        async with self._state_lock:
            self._load_state_unlocked()
            self._pending_evolve_writes += 1
            self._save_state_unlocked()

    async def _mark_runs_archived(self, run_ids: Sequence[str]) -> None:
        async with self._state_lock:
            self._load_state_unlocked()
            changed = False
            for rid in run_ids:
                if rid and rid not in self._archived_run_id_set:
                    self._archived_run_id_set.add(rid)
                    self._archived_run_ids.append(rid)
                    changed = True
            if changed:
                self._save_state_unlocked()

    async def read_memory_overview(self) -> MemoryOverviewResult:
        await self._ensure_state_loaded()
        try:
            profile_res = await self._engine.get_user_profile(user_id=self._user_id)
            stats_res = await self._engine.memory_stats(user_id=self._user_id)
        except HyMemoryError as exc:
            raise _map_sdk_error(exc) from None

        profile_obj = profile_res.get('profile')
        profile_text = str(profile_obj.get('content') or '').strip() if isinstance(profile_obj, dict) else ''
        scenes = stats_res.get('scenes') if isinstance(stats_res.get('scenes'), dict) else {}
        chat_stats = scenes.get('chat') if isinstance(scenes.get('chat'), dict) else {}
        working_stats = scenes.get('working') if isinstance(scenes.get('working'), dict) else {}

        return MemoryOverviewResult(
            profile_text=profile_text,
            cognition_count=max(0, int(chat_stats.get('count') or 0)),
            working_experience_count=max(0, int(working_stats.get('count') or 0)),
            working_fact_count=max(0, int(working_stats.get('facts') or 0)),
            pending_induction_writes=self._pending_evolve_writes,
            last_induction_at=_parse_timestamp(self._last_evolve_at),
        )

    async def recall_memory(
        self,
        *,
        query: str,
        scope: MemorySearchScope = 'all',
        limit: int = 8,
        since_days: int | None = None,
    ) -> MemoryRecallResult:
        cleaned_query = query.strip()
        if not cleaned_query:
            raise HyMemoryToolError('EMPTY_QUERY', '检索词不能为空。', retryable=True)

        scene_map: dict[MemorySearchScope, Literal['all', 'chat', 'working']] = {
            'all': 'all',
            'cognition': 'chat',
            'experience': 'working',
        }
        scene = scene_map[scope]
        created_after = (time.time() - since_days * 86400.0) if since_days is not None else None
        try:
            raw = await self._engine.search(
                cleaned_query,
                scene=scene,
                user_ids=[self._user_id],
                workspace_id=self._workspace_id if scene != 'chat' else None,
                limit=limit,
                min_score=0.25,
                working_fact_min_score=0.25,
                working_experience_min_score=0.30,
                schema_min_score=0.25,
                schema_limit=limit,
                created_after=created_after,
            )
        except HyMemoryError as exc:
            raise _map_sdk_error(exc) from None

        items: list[MemoryRecallItem] = []
        if scene == 'chat':
            memories = raw.get('memories') or {}
            if isinstance(memories, dict):
                for ch_name in ('schema', 'normal', 'proactive'):
                    for entry in memories.get(ch_name) or []:
                        if isinstance(entry, dict):
                            items.append(self._to_recall_item(entry, channel=ch_name))  # type: ignore[arg-type]
        elif scene == 'working':
            for entry in raw.get('experiences') or []:
                if isinstance(entry, dict):
                    items.append(self._to_recall_item(entry, channel='working_experience'))
            for entry in raw.get('facts') or []:
                if isinstance(entry, dict):
                    items.append(self._to_recall_item(entry, channel='working_fact'))
        else:
            for entry in raw.get('memories') or []:
                if not isinstance(entry, dict):
                    continue
                if str(entry.get('scene') or '') == 'coding':
                    continue
                ch = self._infer_all_recall_channel(entry)
                items.append(self._to_recall_item(entry, channel=ch))

        degraded_channels: list[Literal['cognition', 'experience']] = []
        if scene == 'all':
            errors = raw.get('errors') if isinstance(raw.get('errors'), dict) else {}
            chat_err = errors.get('chat')
            if isinstance(chat_err, str) and chat_err.strip() and not chat_err.strip().startswith('disabled:'):
                degraded_channels.append('cognition')
            working_err = errors.get('working')
            if isinstance(working_err, str) and working_err.strip() and not working_err.strip().startswith('disabled:'):
                degraded_channels.append('experience')

        return MemoryRecallResult(
            query=cleaned_query,
            scope=scope,
            items=tuple(items),
            degraded_channels=tuple(degraded_channels),
        )

    def _infer_all_recall_channel(
        self, entry: dict[str, Any]
    ) -> Literal['schema', 'normal', 'proactive', 'working_experience', 'working_fact', 'mixed']:
        scene = str(entry.get('scene') or '')
        kind = str(entry.get('kind') or '')
        layer = str(entry.get('layer') or '').lower()
        if scene == 'working' or kind in ('experience', 'fact'):
            return 'working_fact' if kind == 'fact' else 'working_experience'
        if 'schema' in layer or 'l6' in layer:
            return 'schema'
        if 'intention' in layer or 'l7' in layer:
            return 'proactive'
        if scene == 'chat' or kind == 'chat':
            return 'normal'
        return 'mixed'

    def _to_recall_item(
        self,
        entry: dict[str, Any],
        *,
        channel: Literal['schema', 'normal', 'proactive', 'working_experience', 'working_fact', 'mixed'],
    ) -> MemoryRecallItem:
        is_working_experience = channel == 'working_experience'
        is_working_fact = channel == 'working_fact'
        is_working = is_working_experience or is_working_fact
        # 工作记忆的 source 仅表示归档写入来源，不得回落展示为业务分类。
        category, tags = _extract_meta_category_and_tags(
            entry.get('meta'),
            entry.get('source'),
            raw_tags=entry.get('tags'),
            allow_source_fallback=not is_working,
            extra_ignored_sources=(self._work_archive_source,),
        )
        score = _extract_recall_score(entry)
        created_at = _parse_timestamp(
            _first_present(entry.get('created_at'), entry.get('gmt_created'), entry.get('updated_at'))
        )
        memory_at = _parse_timestamp(entry.get('memory_at'))
        raw_content = str(entry.get('content') or '')

        evolution_chain: tuple[MemoryEvolutionStep, ...] = ()
        capsule_memories: tuple[MemoryCapsuleMember, ...] = ()
        timeline_entries: tuple[MemoryTimelineEntry, ...] = ()
        subject = ''
        details = ''
        fact_chain_summary = ''
        task = ''
        solution = ''
        boundary_envs = ''
        via: Literal['', 'fact_link', 'direct'] = ''
        confidence: float | None = None
        source_fact_ids: tuple[str, ...] = ()
        files: tuple[str, ...] = ()

        if is_working:
            content = _extract_item_content(
                entry,
                is_working_experience=is_working_experience,
                is_working_fact=is_working_fact,
            )
            files = _extract_string_tuple(entry.get('files'))
            if is_working_fact:
                subject = str(entry.get('subject') or '').strip()
                details = str(entry.get('details') or '').strip()
                fact_chain_summary = str(entry.get('fact_chain_summary') or '').strip()
            else:
                task = str(entry.get('task') or '').strip()
                solution = str(entry.get('solution') or '').strip()
                boundary_envs = str(entry.get('boundary_envs') or '').strip()
                via = _extract_via(entry.get('via'))
                confidence = _extract_confidence(entry.get('confidence'))
                source_fact_ids = _extract_string_tuple(entry.get('source_fact_ids'))
        else:
            evolution_chain = _parse_evolution_chain(entry.get('evolution_chain'))
            capsule_memories = _parse_capsule_memories(entry.get('capsule_memories'))
            is_composite_raw = raw_content.lstrip().startswith(
                ('Memory timeline:', 'Related memories:', 'Matched memories:')
            )
            if not capsule_memories and raw_content.lstrip().startswith('Memory timeline:'):
                timeline_entries = _parse_sdk_timeline_content(raw_content)

            if capsule_memories:
                content = _extract_episode_header_content(raw_content)
            elif timeline_entries:
                content = timeline_entries[0].content
            elif is_composite_raw:
                # 无法结构化解析的复合块即便并存顶层演变链，也必须无损保留原始正文。
                content = raw_content.strip()
            elif evolution_chain:
                content = evolution_chain[0].content
            else:
                content = _strip_sdk_plain_wrapper(raw_content)

            if memory_at is None:
                if timeline_entries and timeline_entries[0].memory_at is not None:
                    memory_at = timeline_entries[0].memory_at
                elif evolution_chain and evolution_chain[0].memory_at is not None:
                    memory_at = evolution_chain[0].memory_at

        return MemoryRecallItem(
            memory_id=_extract_memory_id(entry),
            channel=channel,
            score=score,
            content=content,
            category=category,
            tags=tags,
            created_at=created_at,
            memory_at=memory_at,
            layer=str(entry.get('layer') or '').strip(),
            owner=str(entry.get('owner') or '').strip(),
            speculate=str(entry.get('speculate') or '').strip(),
            evolution_chain=evolution_chain,
            capsule_memories=capsule_memories,
            timeline_entries=timeline_entries,
            subject=subject,
            details=details,
            fact_chain_summary=fact_chain_summary,
            task=task,
            solution=solution,
            boundary_envs=boundary_envs,
            via=via,
            confidence=confidence,
            source_fact_ids=source_fact_ids,
            files=files,
        )

    async def list_memories(
        self,
        *,
        scope: MemorySearchScope = 'all',
        limit: int = 15,
        offset: int = 0,
    ) -> MemoryListResult:
        scene_map: dict[MemorySearchScope, Literal['all', 'chat', 'working']] = {
            'all': 'all',
            'cognition': 'chat',
            'experience': 'working',
        }
        scene = scene_map[scope]
        try:
            raw = await self._engine.list_memories(
                user_id=self._user_id,
                scene=scene,
                workspace_id=self._workspace_id if scene == 'working' else None,
                limit=limit,
                offset=offset,
                order='desc',
            )
        except HyMemoryError as exc:
            raise _map_sdk_error(exc) from None

        entries: list[dict[str, Any]] = []
        total = 0
        if scene == 'chat':
            vdb = raw.get('vdb') if isinstance(raw.get('vdb'), dict) else {}
            entries = [e for e in (vdb.get('memories') or []) if isinstance(e, dict)]
            total = int(vdb.get('total') or len(entries))
        elif scene == 'working':
            entries = [e for e in (raw.get('experiences') or []) if isinstance(e, dict)]
            total = int(raw.get('total') or len(entries))
        else:
            entries = [
                e for e in (raw.get('memories') or [])
                if isinstance(e, dict) and str(e.get('scene') or '') != 'coding'
            ]
            totals = raw.get('totals') if isinstance(raw.get('totals'), dict) else {}
            if totals:
                total = int(totals.get('chat') or 0) + int(totals.get('working') or 0)
            else:
                total = int(raw.get('total') or len(entries))

        items: list[MemoryListItem] = []
        for entry in entries:
            kind_raw = str(entry.get('kind') or entry.get('scene') or '')
            if kind_raw == 'fact':
                kind: Literal['cognition', 'working_experience', 'working_fact'] = 'working_fact'
            elif scene == 'working' or kind_raw in ('experience', 'working'):
                kind = 'working_experience'
            else:
                kind = 'cognition'
            is_working = kind in ('working_experience', 'working_fact')
            cat, tags = _extract_meta_category_and_tags(
                entry.get('meta'),
                entry.get('source'),
                raw_tags=entry.get('tags'),
                allow_source_fallback=not is_working,
                extra_ignored_sources=(self._work_archive_source,),
            )
            updated = _parse_timestamp(
                _first_present(
                    entry.get('updated_at'),
                    entry.get('gmt_modified'),
                    entry.get('created_at'),
                    entry.get('gmt_created'),
                )
            )
            content = _extract_item_content(
                entry,
                is_working_experience=(kind == 'working_experience'),
                is_working_fact=(kind == 'working_fact'),
            )
            items.append(
                MemoryListItem(
                    memory_id=_extract_memory_id(entry),
                    kind=kind,
                    content=content,
                    category=cat,
                    tags=tags,
                    updated_at=updated,
                )
            )

        return MemoryListResult(
            scope=scope,
            total_matching=max(0, total),
            limit=limit,
            offset=offset,
            items=tuple(items),
        )

    async def save_memory(
        self,
        *,
        content: str,
        category: str = DEFAULT_MEMORY_CATEGORY,
        tags: list[str] | None = None,
    ) -> MemoryWriteResult:
        cleaned = content.strip()
        if len(cleaned) < 4:
            raise HyMemoryToolError('CONTENT_TOO_SHORT', '记忆正文过短，请补充完整自包含的陈述。', retryable=True)
        norm_tags = _normalize_tags(tags)
        day_key = datetime.now(timezone.utc).strftime('%Y-%m-%d')
        try:
            res = await self._engine.add_chat(
                cleaned,
                user_id=self._user_id,
                agent_id=self._agent_id,
                session_id=f'{self._session_prefix}-cognition-{day_key}',
                source=category,
                meta={'category': category, 'tags': list(norm_tags)},
            )
        except HyMemoryError as exc:
            raise _map_sdk_error(exc) from None

        await self._increment_pending_evolve()
        memory_ids = res.get('memory_ids') if isinstance(res.get('memory_ids'), list) else []
        primary_id = str(res.get('memory_id') or (memory_ids[0] if memory_ids else '') or '').strip()
        return MemoryWriteResult(
            memory_id=primary_id,
            category=category,
            tags=norm_tags,
            stored_count=max(len(memory_ids), 1 if primary_id else 0),
        )

    async def update_memory(
        self,
        *,
        memory_id: str,
        content: str,
        memory_type: MemoryTargetType = 'auto',
    ) -> MemoryMutationResult:
        kind, variant = _map_memory_target(memory_type)
        try:
            await self._engine.update(memory_id.strip(), content.strip(), kind=kind, variant=variant)
        except HyMemoryError as exc:
            raise _map_sdk_error(exc) from None
        if memory_type in ('auto', 'cognition'):
            await self._increment_pending_evolve()
        return MemoryMutationResult(memory_id=memory_id.strip(), action='updated', affected_count=1)

    async def delete_memory(
        self,
        *,
        memory_id: str,
        memory_type: MemoryTargetType = 'auto',
    ) -> MemoryMutationResult:
        kind, variant = _map_memory_target(memory_type)
        try:
            res = await self._engine.delete(memory_id.strip(), kind=kind, variant=variant)
        except HyMemoryError as exc:
            raise _map_sdk_error(exc) from None
        affected = int(res.get('deleted_count') or 1)
        if memory_type in ('auto', 'cognition'):
            await self._increment_pending_evolve()
        return MemoryMutationResult(memory_id=memory_id.strip(), action='deleted', affected_count=max(0, affected))

    async def list_work_history(
        self,
        *,
        limit: int = 15,
        only_unarchived: bool = True,
    ) -> WorkHistoryPage:
        await self._ensure_state_loaded()
        repo = self._task_repo()
        try:
            tree = await repo.tree(include_display=False)
        except Exception as exc:
            logger.warning('读取任务工作树目录失败: type=%s', type(exc).__name__)
            raise HyMemoryToolError(
                'STORAGE_UNAVAILABLE',
                '暂时无法读取工作历史记录。',
                required_action='请稍后重试。',
                retryable=True,
            ) from None

        eligible: list[WorkHistoryItem] = []
        for node in reversed(tree.nodes):
            if node.status != 'complete':
                continue
            is_archived = node.id in self._archived_run_id_set
            if only_unarchived and is_archived:
                continue
            try:
                task, _ = await repo.load(node.id, include_workspace=False)
            except Exception:
                continue
            tool_names = _extract_tool_names_from_task(task, self._excluded_working_tools)
            if not tool_names:
                continue
            eligible.append(
                WorkHistoryItem(
                    run_id=node.id,
                    completed_at=node.finished_at or node.created_at,
                    trigger_source=_TRIGGER_LABELS.get(node.source, node.source),
                    prompt_summary=(node.question or '').strip()[:200],
                    tool_names=tool_names,
                    rounds=node.rounds,
                    archived=is_archived,
                )
            )

        return WorkHistoryPage(
            total_eligible=len(eligible),
            only_unarchived=only_unarchived,
            items=tuple(eligible[:limit]),
        )

    async def archive_working_memory(
        self,
        *,
        run_ids: list[str],
        include_current_turn: bool = False,
        conclusion: str = '',
        tags: list[str] | None = None,
    ) -> WorkingArchiveResult:
        cleaned_ids: list[str] = []
        seen: set[str] = set()
        for rid in run_ids:
            text = str(rid).strip()
            if text and text not in seen:
                seen.add(text)
                cleaned_ids.append(text)

        if not cleaned_ids and not include_current_turn:
            raise HyMemoryToolError(
                'EMPTY_ARCHIVE_TARGET',
                '必须至少指定一个历史工作轮次 `run_id`，或将 `include_current_turn` 设为 true。',
                required_action='请先调用 `list_work_history` 选取轮次，或设置 `include_current_turn=true`。',
                retryable=True,
            )

        repo = self._task_repo()
        try:
            tree = await repo.tree(include_display=False)
        except Exception as exc:
            logger.warning('归档工作经验读取工作树失败: type=%s', type(exc).__name__)
            raise HyMemoryToolError(
                'STORAGE_UNAVAILABLE',
                '暂时无法读取工作历史记录。',
                required_action='请稍后重试。',
                retryable=True,
            ) from None
        node_order = {node.id: (idx, node) for idx, node in enumerate(tree.nodes)}

        for rid in cleaned_ids:
            entry = node_order.get(rid)
            if entry is None:
                raise HyMemoryToolError(
                    'WORK_RUN_NOT_FOUND',
                    f'未找到工作轮次 `{rid}`。',
                    required_action='请通过 `list_work_history` 重新获取有效 `run_id`。',
                    retryable=True,
                )
            if entry[1].status != 'complete':
                raise HyMemoryToolError(
                    'WORK_RUN_NOT_COMPLETE',
                    f'工作轮次 `{rid}` 尚未完成（当前状态为 {entry[1].status}），请勿将其作为历史轮次传入；若想包含当前轮次请传 `include_current_turn=true`。',
                    retryable=True,
                )

        ordered_ids = sorted(cleaned_ids, key=lambda r: node_order[r][0])
        norm_tags = _normalize_tags(tags)

        if include_current_turn:
            self._pending_turn_archives.append(
                _PendingTurnArchive(
                    run_ids=ordered_ids,
                    expected_active_id=tree.active,
                    conclusion=conclusion.strip(),
                    tags=norm_tags,
                    repo=repo,
                )
            )
            return WorkingArchiveResult(
                queued_for_turn_end=True,
                archived_run_ids=tuple(ordered_ids),
            )

        return await self._execute_working_archive(
            repo=repo,
            ordered_run_ids=ordered_ids,
            conclusion=conclusion.strip(),
            tags=norm_tags,
        )

    async def _execute_working_archive(
        self,
        *,
        repo: TaskRepository,
        ordered_run_ids: list[str],
        conclusion: str,
        tags: tuple[str, ...],
    ) -> WorkingArchiveResult:
        tasks: list[Task] = []
        try:
            for rid in ordered_run_ids:
                task, _ = await repo.load(rid, include_workspace=False)
                tasks.append(task)
        except Exception as exc:
            logger.warning('加载待归档工作轮次失败: type=%s', type(exc).__name__)
            raise HyMemoryToolError(
                'STORAGE_UNAVAILABLE',
                '读取目标工作轮次详情失败，请稍后重试。',
                required_action='请稍后重试或重新调用 `list_work_history` 检查可用轮次。',
                retryable=True,
            ) from None
        tasks.sort(key=lambda t: t.created_at)

        messages = _build_working_messages(
            tasks,
            conclusion=conclusion,
            max_tool_output_chars=self._engine.config.working_tool_output_max_chars,
            excluded_tools=self._excluded_working_tools,
        )
        try:
            res = await self._engine.add_working(
                messages,
                user_id=self._user_id,
                agent_id=self._agent_id,
                session_id=f'{self._session_prefix}-work-{ordered_run_ids[-1]}',
                workspace_id=self._workspace_id,
                source=self._work_archive_source,
                meta={'run_ids': ordered_run_ids, 'tags': list(tags)},
            )
        except HyMemoryError as exc:
            raise _map_sdk_error(exc) from None

        await self._mark_runs_archived(ordered_run_ids)
        exp_ids = tuple(str(x) for x in (res.get('experience_ids') or []) if str(x).strip())
        fact_ids = tuple(str(x) for x in (res.get('fact_ids') or []) if str(x).strip())
        return WorkingArchiveResult(
            queued_for_turn_end=False,
            archived_run_ids=tuple(ordered_run_ids),
            experience_ids=exp_ids,
            fact_ids=fact_ids,
        )

    async def flush_pending_working_archives(self) -> int:
        """在单轮提交完成后立即处理登记了 `include_current_turn=True` 的归档计划。"""
        if not self._pending_turn_archives:
            return 0
        pending = list(self._pending_turn_archives)
        self._pending_turn_archives.clear()

        flushed = 0
        for item in pending:
            try:
                repo = self._task_repo() if self._repository_provider is not None else item.repo
                tree = await repo.tree(include_display=False)
            except HyMemoryToolError as exc:
                logger.warning('冲刷工作经验前获取任务仓库失败: code=%s', exc.code)
                continue
            except Exception as exc:
                logger.warning('冲刷工作经验前读取任务树失败: type=%s', type(exc).__name__)
                continue

            node_index = {node.id: (idx, node) for idx, node in enumerate(tree.nodes)}
            candidate_current = item.expected_active_id or tree.head
            combined = list(item.run_ids)
            if candidate_current and candidate_current not in combined:
                node_pair = node_index.get(candidate_current)
                if node_pair is not None and node_pair[1].status == 'complete':
                    combined.append(candidate_current)
            ordered = sorted(
                (rid for rid in combined if rid in node_index and node_index[rid][1].status == 'complete'),
                key=lambda r: node_index[r][0],
            )
            if not ordered:
                continue
            try:
                await self._execute_working_archive(
                    repo=repo,
                    ordered_run_ids=ordered,
                    conclusion=item.conclusion,
                    tags=item.tags,
                )
                flushed += 1
            except HyMemoryToolError as exc:
                logger.warning('本轮结束归档工作经验未成功: code=%s', exc.code)
            except Exception as exc:
                logger.warning('本轮结束归档工作经验异常: type=%s', type(exc).__name__)
        return flushed

    async def maybe_run_background_evolve(self) -> bool:
        """在空闲期按累计写入阈值与冷却时间触发一次后台 `ultra evolve()`；失败仅记录告警。"""
        config = self._engine.config
        if not config.enabled or config.mode != 'ultra':
            return False
        threshold = config.auto_evolve_every_n_writes
        if threshold <= 0 or not self._engine.can_initialize():
            return False

        async with self._evolve_lock:
            async with self._state_lock:
                self._load_state_unlocked()
                if self._pending_evolve_writes < threshold:
                    return False
                now = time.time()
                if (
                    self._last_evolve_at is not None
                    and config.auto_evolve_cooldown_seconds > 0
                    and (now - self._last_evolve_at) < config.auto_evolve_cooldown_seconds
                ):
                    return False
                writes_snapshot = self._pending_evolve_writes

            try:
                await self._engine.evolve(user_id=self._user_id, agent_id=self._agent_id)
            except HyMemoryError as exc:
                logger.warning('后台记忆归纳失败（保留待归纳计数供下次重试）: code=%s', exc.code)
                return False
            except Exception as exc:
                logger.warning('后台记忆归纳异常（保留待归纳计数供下次重试）: type=%s', type(exc).__name__)
                return False

            async with self._state_lock:
                self._load_state_unlocked()
                self._pending_evolve_writes = max(0, self._pending_evolve_writes - writes_snapshot)
                self._last_evolve_at = time.time()
                self._save_state_unlocked()
            logger.info('已完成后台全量认知归纳（消费变更数=%d）', writes_snapshot)
            return True

    async def on_turn_complete(self, *, run_evolve: bool = True) -> dict[str, int | bool]:
        """在轮次结束后统一冲刷待归档经验并按需触发后台认知归纳。"""
        flushed = await self.flush_pending_working_archives()
        evolved = await self.maybe_run_background_evolve() if run_evolve else False
        return {'flushed_archives': flushed, 'evolved': evolved}

    async def close(self) -> None:
        self._pending_turn_archives.clear()
        if self._owns_engine:
            with suppress(Exception):
                await self._engine.close()


__all__ = ['HyMemoryService']
