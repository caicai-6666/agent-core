"""持久信箱式排队与回答前检查：复用 runtime_queue，通过回答前预览让模型自主消费或跳过。"""
from collections.abc import Awaitable, Callable, Sequence
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from inspect import isawaitable
from textwrap import dedent
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .core.context_rendering.attachment import render_attachments
from .core.context_rendering.block import text_block
from .core.guidance import INBOX_PRE_REPLY_INTERRUPT_CODE
from .core.model import AgentDependencyError, CoreSettings
from .core.prompt.guidance import build_system_guidence_message
from .core.tool.feedback import with_feedback
from .core.tool.hooks import FeedbackOnlyHook
from .core.tool.registry import RegisteredTool
from .core.tool.result import ToolExecution, ToolExecutionResult, ToolGuidance
from .storage import StorageConflict, Write

READ_INBOX_MESSAGES_TOOL_NAME = 'read_inbox_messages'
_BEIJING_TZ = timezone(timedelta(hours=8))


class InboxPolicy(BaseModel):
    """会话级持久信箱与回答前检查策略；不可变且支持按值比较。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    enabled: bool = Field(default=True, strict=True)
    max_interrupts: int = Field(default=2, strict=True, ge=0)
    mid_turn_notice: bool = Field(default=False, strict=True)
    max_batch_messages: int | None = Field(default=None, strict=True, ge=1)
    preview_max_chars: int = Field(default=80, strict=True, ge=1)

    @property
    def is_active(self) -> bool:
        """enabled=False 或 max_interrupts=0 时统一退回旧无检查隔离排队。"""
        return self.enabled and self.max_interrupts > 0


def default_inbox_policy(mode: str) -> InboxPolicy:
    """queue 模式默认启用回答前信箱检查，interruptible 模式默认关闭。"""
    if mode == 'queue':
        return InboxPolicy()
    return InboxPolicy(enabled=False)


class InboxPreviewItem(BaseModel):
    """单条待读信箱消息的模型可见精简预览（不含内部标识）。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    arrived_at: str
    summary: str
    attachment_count: int
    truncated: bool


class InboxPreview(BaseModel):
    """回答前检查生成的精简信箱预览快照。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    unread_count: int
    new_count: int
    items: tuple[InboxPreviewItem, ...]


def _format_arrived_at(raw: str | None) -> str:
    if not isinstance(raw, str) or not raw.strip():
        return '未知'
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return '未知'
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return parsed.isoformat(timespec='seconds')
    return parsed.astimezone(_BEIJING_TZ).isoformat(timespec='seconds') + '（北京时间）'


def _build_preview_summary(question: str, max_chars: int) -> tuple[str, bool]:
    # 移除不可见控制字符并折叠空白，确保精简预览单行可读且不突破长度上限。
    sanitized = ''.join(
        ' ' if ch.isspace() else ch
        for ch in question
        if ch.isspace() or (ord(ch) >= 32 and not (0x7F <= ord(ch) <= 0x9F))
    )
    compact = ' '.join(sanitized.split())
    if len(compact) <= max_chars:
        return compact, False
    if max_chars == 1:
        return '…', True
    return compact[: max_chars - 1] + '…', True


def _build_preview_items(items: Sequence[dict[str, Any]], max_chars: int) -> tuple[InboxPreviewItem, ...]:
    preview_items: list[InboxPreviewItem] = []
    for item in items:
        summary, truncated = _build_preview_summary(str(item.get('question', '')), max_chars)
        attachments = item.get('attachments')
        attachment_count = len(attachments) if isinstance(attachments, list) else 0
        preview_items.append(
            InboxPreviewItem(
                arrived_at=_format_arrived_at(item.get('created_at')),
                summary=summary,
                attachment_count=attachment_count,
                truncated=truncated,
            )
        )
    return tuple(preview_items)


def _render_preview_lines(items: Sequence[dict[str, Any] | InboxPreviewItem]) -> str:
    lines: list[str] = []
    for index, item in enumerate(items, start=1):
        if isinstance(item, InboxPreviewItem):
            arrived_at = item.arrived_at
            attachment_count = item.attachment_count
            summary = item.summary
        else:
            arrived_at = str(item.get('arrived_at', '未知'))
            attachment_count = int(item.get('attachment_count', 0))
            summary = str(item.get('summary', ''))
        summary_text = summary if summary else '（无正文摘要）'
        lines.append(f'{index}. 到达时间：{arrived_at}｜附件数：{attachment_count} 个｜摘要：{summary_text}')
    return '\n'.join(lines)


def _preview_count_line(unread_count: int, new_count: int) -> str:
    if new_count < unread_count:
        return f'当前共有 {unread_count} 条待读新消息（其中新增 {new_count} 条）：'
    return f'当前共有 {unread_count} 条待读新消息：'


def render_inbox_interrupt_receipt(tool_result: dict[str, Any]) -> str:
    """将回答前信箱检查结果渲染为面向模型的精简预览回执。"""
    unread_count = int(tool_result.get('unread_count', 0))
    new_count = int(tool_result.get('new_count', unread_count))
    items = tool_result.get('items') or []
    header_line = _preview_count_line(unread_count, new_count)
    preview_lines = _render_preview_lines(items)
    return dedent(f"""
        ### 回答前新消息提醒

        状态：本轮回答尚未提交，请先确认是否需要合并新消息。
        {header_line}
        {preview_lines}

        你可以自行选择下一步：
        1. 调用 `{READ_INBOX_MESSAGES_TOOL_NAME}` 读取完整消息内容与附件信息，调整答复后再调用 `finish_task`；
        2. 若新消息无需并入当前回答，可直接再次调用 `finish_task` 先完成本次答复，未读消息将保留并由下一轮独立处理。
    """).strip()


def _format_attachments_for_message(attachments: Any) -> str:
    if not isinstance(attachments, list) or not attachments:
        return ''
    try:
        return render_attachments(attachments)
    except Exception:
        return f'附件数：{len(attachments)} 个'


class SessionInboxGuard:
    """单轮任务专属的持久信箱守卫；直接读取并原子消费 runtime_queue。"""

    def __init__(
        self,
        *,
        repository,
        active_task_id: str,
        active_source: str,
        active_advance_head: bool,
        policy: InboxPolicy,
        active_owner_id: str | None = None,
        on_absorbed: Callable[[list[dict[str, Any]]], None | Awaitable[None]] | None = None,
    ) -> None:
        if not isinstance(policy, InboxPolicy):
            raise TypeError('policy 必须为 InboxPolicy 实例')
        if type(active_advance_head) is not bool:
            raise ValueError('active_advance_head 必须为布尔值')
        if active_owner_id is not None and (not isinstance(active_owner_id, str) or not active_owner_id.strip()):
            raise ValueError('active_owner_id 必须为非空字符串或 None')
        if on_absorbed is not None and not callable(on_absorbed):
            raise TypeError('on_absorbed 必须可调用或为 None')
        self.repository = repository
        self.active_task_id = active_task_id
        self.active_source = active_source
        self.active_advance_head = active_advance_head
        self.active_owner_id = active_owner_id
        self.policy = policy
        self._on_absorbed = on_absorbed
        self.seen_notice_ids: set[str] = set()
        self.interrupt_count: int = 0
        self._last_remaining_count: int = 0

    def _is_eligible(self, item: Any) -> bool:
        if self.active_source not in ('user', 'business'):
            return False
        if not isinstance(item, dict):
            return False
        if item.get('id') == self.active_task_id:
            return False
        if bool(item.get('deferred', False)):
            return False
        if item.get('replace') is not None:
            return False
        if item.get('source') != self.active_source:
            return False
        if item.get('parent_id', 'latest') != 'latest':
            return False
        item_advance_head = True if item.get('advance_head') is None else item.get('advance_head')
        return item_advance_head == self.active_advance_head

    @staticmethod
    def _sort_eligible(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Python list.sort 为稳定排序：按 priority 降序，同优先级保持原入队到达顺序。
        return sorted(items, key=lambda entry: entry.get('priority', 0), reverse=True)

    async def peek_eligible(self) -> list[dict[str, Any]]:
        """只读查询当前持久队列中全部与本轮兼容的待读条目。"""
        if not self.policy.is_active or self.active_source not in ('user', 'business'):
            return []
        record = await self.repository.storage.read(self.repository.scope, 'runtime_queue')
        raw_items = record.value.get('items', []) if record and isinstance(record.value, dict) else []
        eligible = [deepcopy(item) for item in raw_items if self._is_eligible(item)]
        return self._sort_eligible(eligible)

    async def peek_unseen(self) -> list[dict[str, Any]]:
        """返回本轮尚未提示过模型的兼容新消息。"""
        eligible = await self.peek_eligible()
        return [item for item in eligible if item.get('id') not in self.seen_notice_ids]

    def can_interrupt(self) -> bool:
        """判断是否仍允许因新消息暂缓回答前收口。"""
        return (
            self.policy.is_active
            and self.active_source in ('user', 'business')
            and self.interrupt_count < self.policy.max_interrupts
        )

    async def should_suppress_preview(self) -> bool:
        """开步前已存在可触发拦截的未提示新消息时，抑制本轮流式预览以避免闪烁撤回。"""
        if not self.can_interrupt():
            return False
        return bool(await self.peek_unseen())

    async def check_before_finish(self, *, preview_streamed: bool) -> InboxPreview | None:
        """回答提交前检查未提示新消息；已流式吐出最终正文或达上限时直接放行。"""
        if not self.can_interrupt() or preview_streamed:
            return None
        eligible = await self.peek_eligible()
        unseen = [item for item in eligible if item.get('id') not in self.seen_notice_ids]
        if not unseen:
            return None
        self.interrupt_count += 1
        for item in eligible:
            item_id = item.get('id')
            if isinstance(item_id, str):
                self.seen_notice_ids.add(item_id)
        return InboxPreview(
            unread_count=len(eligible),
            new_count=len(unseen),
            items=_build_preview_items(eligible, self.policy.preview_max_chars),
        )

    async def check_before_send(self) -> InboxPreview | None:
        """供宿主自定义外发工具按需复用的发前信箱检查入口。"""
        return await self.check_before_finish(preview_streamed=False)

    async def _verify_ownership(self):
        """核实当前任务仍持有树活动权与有效租约，并返回用于同事务 CAS 守卫的 tree 记录。"""
        tree_rec = await self.repository.storage.read(self.repository.scope, 'tree')
        if (
            tree_rec is None
            or not isinstance(tree_rec.value, dict)
            or tree_rec.value.get('active') != self.active_task_id
        ):
            raise AgentDependencyError('当前任务已失去执行所有权，已终止本次信箱消费')
        if self.active_owner_id is not None:
            lease_rec = await self.repository.storage.read(self.repository.scope, 'active_lease')
            if lease_rec is None or not isinstance(lease_rec.value, dict):
                raise AgentDependencyError('当前任务租约已失效，已终止本次信箱消费')
            lease_val = lease_rec.value
            if lease_val.get('task_id') != self.active_task_id or lease_val.get('owner_id') != self.active_owner_id:
                raise AgentDependencyError('当前任务租约已转移，已终止本次信箱消费')
            expires_raw = lease_val.get('expires_at')
            if not isinstance(expires_raw, str) or not expires_raw.strip():
                raise AgentDependencyError('当前任务租约已过期，已终止本次信箱消费')
            try:
                expires_at = datetime.fromisoformat(expires_raw)
            except ValueError as error:
                raise AgentDependencyError('当前任务租约已过期，已终止本次信箱消费') from error
            if expires_at.tzinfo is None or expires_at.utcoffset() is None or expires_at <= datetime.now(timezone.utc):
                raise AgentDependencyError('当前任务租约已过期，已终止本次信箱消费')
        return tree_rec

    async def consume_eligible(self) -> list[dict[str, Any]]:
        """绑定宿主 tree 版本 CAS 原子移除兼容条目并写入吸收映射；失权时立即终止。"""
        if not self.policy.is_active or self.active_source not in ('user', 'business'):
            self._last_remaining_count = 0
            return []
        while True:
            tree_rec = await self._verify_ownership()
            record = await self.repository.storage.read(self.repository.scope, 'runtime_queue')
            raw_items = list(record.value.get('items', [])) if record and isinstance(record.value, dict) else []
            eligible = self._sort_eligible([item for item in raw_items if self._is_eligible(item)])
            if not eligible:
                self._last_remaining_count = 0
                return []
            if self.policy.max_batch_messages is not None:
                selected = eligible[: self.policy.max_batch_messages]
            else:
                selected = eligible
            selected_ids = {item['id'] for item in selected}
            remaining_items = [item for item in raw_items if item.get('id') not in selected_ids]
            remaining_eligible_count = len(eligible) - len(selected)
            absorbed_at = datetime.now(timezone.utc).isoformat()
            # 绑定 tree 版本而不写 active_lease：既防止已恢复/失权宿主消费队列，也不干扰并发 renew_lease()。
            writes = [
                Write('tree', tree_rec.version, tree_rec.value),
                Write('runtime_queue', record.version, {'items': remaining_items}),
                *[
                    Write(
                        'runtime_absorbed:' + item['id'],
                        None,
                        {'absorbed_by': self.active_task_id, 'absorbed_at': absorbed_at},
                    )
                    for item in selected
                ],
            ]
            try:
                await self.repository.storage.atomic(self.repository.scope, writes)
            except StorageConflict:
                continue
            self._last_remaining_count = remaining_eligible_count
            for item in selected:
                item_id = item.get('id')
                if isinstance(item_id, str):
                    self.seen_notice_ids.add(item_id)
            consumed = [deepcopy(item) for item in selected]
            if self._on_absorbed is not None:
                callback_result = self._on_absorbed(consumed)
                if isawaitable(callback_result):
                    await callback_result
            return consumed


class ReadInboxMessagesArguments(BaseModel):
    """无必填参数：兼容模型偶尔附带的占位字段，实际消费本轮兼容的待读新消息。"""

    model_config = ConfigDict(extra='ignore', frozen=True)


def _render_read_inbox_messages_feedback(
    _arguments: ReadInboxMessagesArguments,
    execution: ToolExecution,
    _context: object,
) -> ToolExecution:
    """独立渲染 `read_inbox_messages` 的模型可读正文，与结构化返回值严格分离。"""
    if execution.result.status != 'succeeded':
        data = execution.result.tool_result
        if isinstance(data, dict) and isinstance(data.get('reason'), str) and data['reason'].strip():
            return with_feedback(
                execution,
                dedent(f"""
                    ### 读取待读新消息

                    状态：读取失败
                    原因：{data['reason']}
                """).strip(),
            )
        return execution
    data = execution.result.tool_result
    count = int(data.get('count', 0)) if isinstance(data, dict) else 0
    if count <= 0:
        return with_feedback(
            execution,
            dedent("""
                ### 读取待读新消息

                状态：查询已完成，当前没有待读取的新消息。
                下一步：请继续完成当前任务，或直接调用 `finish_task` 提交最终答复。
            """).strip(),
        )
    remaining_count = int(data.get('remaining_count', 0))
    messages = data.get('messages') or []
    sections: list[str] = [
        '### 读取待读新消息',
        '',
        f'状态：已成功读取 {count} 条新消息，请结合以下内容调整当前回复。',
    ]
    if remaining_count > 0:
        sections.append(f'剩余待读：尚有 {remaining_count} 条兼容新消息未读取，可再次调用 `{READ_INBOX_MESSAGES_TOOL_NAME}` 继续查看。')
    for index, msg in enumerate(messages, start=1):
        arrived_at = str(msg.get('arrived_at', '未知'))
        attachments = msg.get('attachments') or []
        attachment_count = len(attachments) if isinstance(attachments, list) else 0
        question = str(msg.get('question', ''))
        supplemental = str(msg.get('supplemental', '') or '')
        sections.extend([
            '',
            f'#### 新消息 {index}',
            f'到达时间：{arrived_at}',
            f'附件数：{attachment_count} 个',
            '',
            text_block(question),
        ])
        attachment_section = _format_attachments_for_message(attachments)
        if attachment_section:
            sections.extend(['', attachment_section])
        if supplemental:
            sections.extend(['', '补充上下文：', text_block(supplemental)])
    return with_feedback(execution, '\n'.join(sections))


def build_read_inbox_messages_tool(guard: SessionInboxGuard) -> RegisteredTool:
    """构建消费持久信箱待读消息的内置工具。"""

    def prepare(_tool_name: str, _raw: str, workspace: object, _arguments: ReadInboxMessagesArguments):
        return workspace

    async def execute(_arguments: ReadInboxMessagesArguments) -> ToolExecution:
        try:
            consumed = await guard.consume_eligible()
        except AgentDependencyError:
            return ToolExecution(
                result=ToolExecutionResult(
                    status='failed',
                    failure_mode='dependency',
                    tool_result={
                        'code': 'inbox_ownership_lost',
                        'reason': '当前任务已失去执行所有权，未消费待读新消息。',
                    },
                )
            )
        messages = [
            {
                'arrived_at': _format_arrived_at(item.get('created_at')),
                'question': str(item.get('question', '')),
                'attachments': deepcopy(item.get('attachments') or []),
                'supplemental': str(item.get('supplemental', '') or ''),
            }
            for item in consumed
        ]
        return ToolExecution(
            result=ToolExecutionResult(
                status='succeeded',
                tool_result={
                    'count': len(messages),
                    'remaining_count': guard._last_remaining_count,
                    'messages': messages,
                },
            )
        )

    return RegisteredTool(
        name=READ_INBOX_MESSAGES_TOOL_NAME,
        description=(
            '读取当前任务执行期间新到达的待读消息。无需参数，调用后会返回本批新消息的完整正文、'
            '到达时间、附件清单与补充上下文，并将其并入本轮处理；阅读后请结合新信息调整回复，'
            '完成后再调用 `finish_task` 提交。'
        ),
        arguments_model=ReadInboxMessagesArguments,
        handler=prepare,
        executor=execute,
        return_types=('ordinary',),
        hooks=(FeedbackOnlyHook(_render_read_inbox_messages_feedback),),
    )


def _render_inbox_interrupt_feedback(
    _arguments: BaseModel,
    execution: ToolExecution,
    _context: object,
) -> ToolExecution:
    """仅在命中回答前信箱拦截时替换回执正文；其余情况原样透传。"""
    if (
        execution.result.status == 'failed'
        and execution.result.tool_result.get('code') == INBOX_PRE_REPLY_INTERRUPT_CODE
    ):
        return with_feedback(execution, render_inbox_interrupt_receipt(execution.result.tool_result))
    return execution


def wrap_inbox_finish_guard(
    entry: RegisteredTool,
    guard: SessionInboxGuard,
    *,
    has_streamed_final: Callable[[], bool],
) -> RegisteredTool:
    """为 finish_task 包装回答前信箱检查，命中时跳过原业务与展示钩子并输出精简预览。"""
    if entry.name != 'finish_task' or entry.output_kind != 'final':
        raise ValueError('回答前信箱检查只能包装 finish_task 工具')
    if not callable(has_streamed_final):
        raise TypeError('has_streamed_final 必须可调用')

    original_executor = entry.executor
    guard_rejected = False

    def is_intercepted(execution: ToolExecution) -> bool:
        return (
            guard_rejected
            or (
                execution.result.status == 'failed'
                and execution.result.tool_result.get('code') == INBOX_PRE_REPLY_INTERRUPT_CODE
            )
        )

    async def guarded_executor(args):
        nonlocal guard_rejected
        guard_rejected = False
        preview = await guard.check_before_finish(preview_streamed=bool(has_streamed_final()))
        if preview is not None:
            guard_rejected = True
            items_payload = [item.model_dump(mode='json') for item in preview.items]
            reason = (
                _preview_count_line(preview.unread_count, preview.new_count)
                + '\n'
                + _render_preview_lines(preview.items)
            )
            required_action = (
                f'请自行选择：调用 `{READ_INBOX_MESSAGES_TOOL_NAME}` 读取完整消息并结合调整答复后'
                '再调用 `finish_task`；或若新消息无需并入当前回答，直接再次调用 `finish_task` '
                '结束当前答复（未读消息将保留并由下一轮独立处理）。'
            )
            return ToolExecutionResult(
                status='failed',
                failure_mode='correctable',
                tool_result={
                    'code': INBOX_PRE_REPLY_INTERRUPT_CODE,
                    'unread_count': preview.unread_count,
                    'new_count': preview.new_count,
                    'items': items_payload,
                },
                system_guidence=[
                    ToolGuidance(
                        source='tool',
                        message=build_system_guidence_message(
                            kind='action_guidance',
                            reason=reason,
                            required_action=required_action,
                        ),
                    )
                ],
            )
        if original_executor is None:
            return ToolExecutionResult(status='succeeded', tool_result={'status': 'accepted'})
        raw = original_executor(args)
        if isawaitable(raw):
            raw = await raw
        return replace(raw) if isinstance(raw, ToolExecution) else ToolExecution(ToolExecutionResult.model_validate(raw))

    def wrap_hook(hook):
        if isinstance(hook, FeedbackOnlyHook):
            original_render = hook.render

            def guarded_render(arguments, execution, context):
                if is_intercepted(execution):
                    return execution
                return original_render(arguments, execution, context)

            return FeedbackOnlyHook(guarded_render)

        def guarded_hook(arguments, execution, context):
            if is_intercepted(execution):
                return execution
            return hook(arguments, execution, context)

        return guarded_hook

    wrapped_hooks = (*tuple(wrap_hook(hook) for hook in entry.hooks), FeedbackOnlyHook(_render_inbox_interrupt_feedback))
    return replace(entry, executor=guarded_executor, hooks=wrapped_hooks)


class InboxRequestGuidance:
    """可选的步前温和新消息提醒；独立追踪已提醒集合，不消耗回答前打断次数。"""

    def __init__(self, guard: SessionInboxGuard) -> None:
        self._guard = guard
        self._reminded_ids: set[str] = set()

    async def before_request(self, round_number: int) -> dict[str, str] | None:
        _ = round_number
        if not self._guard.policy.is_active or not self._guard.policy.mid_turn_notice:
            return None
        eligible = await self._guard.peek_eligible()
        fresh = [
            item
            for item in eligible
            if item.get('id') not in self._reminded_ids and item.get('id') not in self._guard.seen_notice_ids
        ]
        if not fresh:
            return None
        for item in eligible:
            item_id = item.get('id')
            if isinstance(item_id, str):
                self._reminded_ids.add(item_id)
        preview_items = _build_preview_items(eligible, self._guard.policy.preview_max_chars)
        reason = _preview_count_line(len(eligible), len(fresh)) + '\n' + _render_preview_lines(preview_items)
        return build_system_guidence_message(
            kind='action_guidance',
            reason=reason,
            required_action=(
                f'如新消息与当前处理相关，可先调用 `{READ_INBOX_MESSAGES_TOOL_NAME}` 读取完整内容；'
                '也可以继续当前步骤，未读消息不会丢失。'
            ),
        )

    def after_output(self, kind: str) -> None:
        _ = kind


class _CompositeRequestGuidance:
    """将既有请求提示策略与可选信箱步前提醒按顺序组合。"""

    def __init__(self, base_guidance, inbox_guidance: InboxRequestGuidance) -> None:
        self._base = base_guidance
        self._inbox = inbox_guidance

    async def before_request(self, round_number: int) -> dict[str, str] | list[dict[str, str]] | None:
        collected: list[dict[str, str]] = []
        if self._base is not None:
            base_value = self._base.before_request(round_number)
            if isawaitable(base_value):
                base_value = await base_value
            if isinstance(base_value, (list, tuple)):
                collected.extend(base_value)
            elif base_value is not None:
                collected.append(base_value)
        inbox_value = await self._inbox.before_request(round_number)
        if inbox_value is not None:
            collected.append(inbox_value)
        if not collected:
            return None
        if len(collected) == 1:
            return collected[0]
        return collected

    def after_output(self, kind: str) -> None:
        if self._base is not None:
            self._base.after_output(kind)
        self._inbox.after_output(kind)


def compose_inbox_guidance_factory(
    base_factory: Callable[[CoreSettings], Any] | None,
    guard: SessionInboxGuard,
) -> Callable[[CoreSettings], _CompositeRequestGuidance]:
    """构造同时执行既有策略与步前信箱提醒的 RequestGuidance 工厂。"""

    def _factory(options: CoreSettings) -> _CompositeRequestGuidance:
        base_guidance = base_factory(options) if base_factory is not None else None
        return _CompositeRequestGuidance(base_guidance, InboxRequestGuidance(guard))

    return _factory


__all__ = [
    'INBOX_PRE_REPLY_INTERRUPT_CODE',
    'InboxPolicy',
    'InboxPreview',
    'InboxPreviewItem',
    'InboxRequestGuidance',
    'READ_INBOX_MESSAGES_TOOL_NAME',
    'ReadInboxMessagesArguments',
    'SessionInboxGuard',
    'build_read_inbox_messages_tool',
    'compose_inbox_guidance_factory',
    'default_inbox_policy',
    'render_inbox_interrupt_receipt',
    'wrap_inbox_finish_guard',
]
