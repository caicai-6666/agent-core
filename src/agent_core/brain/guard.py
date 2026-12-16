"""应用大脑（主 Agent）收件箱软感知打断引导、读取工具与 `finish_task` 未读门禁。"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
import threading
from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel, ConfigDict, Field

from ..core.json_codec import ModelActionRejected
from ..core.model import CoreSettings
from ..core.prompt.guidance import build_system_guidence_message
from ..core.tool import FinishTaskTool, OutputArguments, RegisteredTool
from ..core.tool.feedback import with_feedback
from ..core.tool.hooks import FeedbackOnlyHook
from ..core.tool.result import ToolExecution, ToolExecutionResult
from .context import InboxIncomingMessage, render_mid_turn_unread_notice, render_ops_messages_batch
from .group.context import (
    READ_NEW_GROUP_MESSAGES_TOOL_NAME,
    render_group_passive_heartbeat_notice,
    render_group_wakeup_notice,
)

if TYPE_CHECKING:
    from .group.models import GroupIncomingMessage
    from .group.service import GroupInboxSource

READ_NEW_OPS_MESSAGES_TOOL_NAME = 'read_new_ops_messages'


class InboxSource(Protocol):
    """主 Agent 收件箱抽象数据源（隔离具体内存/数据库实现）。"""

    def peek_unread(self) -> tuple[InboxIncomingMessage, ...]:
        """只读快照当前待读取的未读开发者消息。"""
        ...

    async def consume_unread(self) -> tuple[InboxIncomingMessage, ...]:
        """原子提取并将当前未读消息标记为已被当前轮次读入轨迹。"""
        ...


class InMemoryInbox:
    """进程内线程安全收件箱缓冲（按 `message_id` 幂等去重，支持 `requeue` 回退，便于联调与单测）。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._pending: deque[InboxIncomingMessage] = deque()
        self._seen_ids: set[str] = set()
        self._consumed_by_id: dict[str, InboxIncomingMessage] = {}

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def enqueue(self, *messages: InboxIncomingMessage) -> int:
        """写入一条或多条下行消息；重复 `message_id` 自动跳过。"""
        added = 0
        with self._lock:
            for msg in messages:
                if msg.message_id in self._seen_ids:
                    continue
                self._seen_ids.add(msg.message_id)
                self._pending.append(msg)
                added += 1
        return added

    def peek_unread(self) -> tuple[InboxIncomingMessage, ...]:
        with self._lock:
            return tuple(self._pending)

    async def consume_unread(self) -> tuple[InboxIncomingMessage, ...]:
        with self._lock:
            if not self._pending:
                return ()
            batch = tuple(self._pending)
            self._pending.clear()
            for msg in batch:
                self._consumed_by_id[msg.message_id] = msg
            return batch

    async def requeue(self, message_ids: Sequence[str]) -> int:
        """任务取消或零副作用失败时将本批消息按原序放回队首重新排队。"""
        with self._lock:
            pending_ids = {msg.message_id for msg in self._pending}
            restored: list[InboxIncomingMessage] = []
            for message_id in message_ids:
                if message_id in pending_ids:
                    continue
                msg = self._consumed_by_id.pop(message_id, None)
                if msg is not None:
                    restored.append(msg)
                    pending_ids.add(message_id)
            for msg in reversed(restored):
                self._pending.appendleft(msg)
            return len(restored)


class BrainInboxGuidance:
    """符合 `agent-core` `RequestGuidance` 契约的步前未读消息红点提醒器。"""

    def __init__(self, guard: 'BrainInboxGuard') -> None:
        self._guard = guard

    def before_request(self, round_number: int) -> dict[str, str] | None:
        return self._guard.build_before_request_guidance(round_number=round_number)

    def after_output(self, kind: str) -> None:
        _ = kind


class BrainInboxGuard:
    """管理单轮执行中的双邮箱软感知打断、心跳首轮旁听提示、提前收口拦截与同群发前门禁。"""

    def __init__(
        self,
        inbox: InboxSource | None = None,
        *,
        group_inbox: GroupInboxSource | None = None,
        max_mid_turn_absorbs: int = 3,
        max_pre_send_deferrals_per_room: int = 2,
        read_tool_name: str = READ_NEW_OPS_MESSAGES_TOOL_NAME,
        group_read_tool_name: str = READ_NEW_GROUP_MESSAGES_TOOL_NAME,
    ) -> None:
        if inbox is None and group_inbox is None:
            raise ValueError('inbox 与 group_inbox 不能同时为空')
        if max_mid_turn_absorbs < 1:
            raise ValueError('max_mid_turn_absorbs 必须大于等于 1')
        if max_pre_send_deferrals_per_room < 0:
            raise ValueError('max_pre_send_deferrals_per_room 不能为负数')
        if not read_tool_name.strip():
            raise ValueError('read_tool_name 不能为空白')
        if not group_read_tool_name.strip():
            raise ValueError('group_read_tool_name 不能为空白')
        self._inbox = inbox
        self._group_inbox = group_inbox
        self._max_mid_turn_absorbs = max_mid_turn_absorbs
        self._max_pre_send_deferrals_per_room = max_pre_send_deferrals_per_room
        self.read_tool_name = read_tool_name
        self.group_read_tool_name = group_read_tool_name
        self._lock = threading.RLock()
        self._absorbed_batches = 0
        self._pre_send_deferrals: dict[str, int] = {}
        self._round1_passive_noticed = False

    @property
    def has_ops_inbox(self) -> bool:
        return self._inbox is not None

    @property
    def has_group_inbox(self) -> bool:
        return self._group_inbox is not None

    @property
    def max_mid_turn_absorbs(self) -> int:
        return self._max_mid_turn_absorbs

    @property
    def max_pre_send_deferrals_per_room(self) -> int:
        return self._max_pre_send_deferrals_per_room

    @property
    def absorbed_batches(self) -> int:
        with self._lock:
            return self._absorbed_batches

    def pre_send_deferrals_used(self, room_id: str) -> int:
        with self._lock:
            return self._pre_send_deferrals.get(room_id, 0)

    def begin_turn(self) -> None:
        """每轮任务启动时重置执行中吸收次数、同群发前退让计数与首轮旁听提醒标记。"""
        with self._lock:
            self._absorbed_batches = 0
            self._pre_send_deferrals.clear()
            self._round1_passive_noticed = False

    def can_absorb_more(self) -> bool:
        """判断是否仍允许在当前轮次继续顺延吸收高优新消息。"""
        with self._lock:
            return self._absorbed_batches < self._max_mid_turn_absorbs

    def peek_unread(self) -> tuple[InboxIncomingMessage, ...]:
        if self._inbox is None:
            return ()
        return self._inbox.peek_unread()

    def peek_group_wakeup_unread(self) -> tuple[GroupIncomingMessage, ...]:
        if self._group_inbox is None:
            return ()
        return self._group_inbox.peek_wakeup_unread()

    def peek_group_all_unread(self, *, room_id: str | None = None) -> tuple[GroupIncomingMessage, ...]:
        if self._group_inbox is None:
            return ()
        return self._group_inbox.peek_all_unread(room_id=room_id)

    async def consume_unread(self) -> tuple[InboxIncomingMessage, ...]:
        """拉取未读私聊消息并记入本轮已吸收批次数（空批次不消耗预算）。"""
        if self._inbox is None:
            return ()
        batch = await self._inbox.consume_unread()
        if batch:
            with self._lock:
                self._absorbed_batches += 1
        return batch

    async def consume_group_unread(self, *, room_id: str | None = None) -> tuple[GroupIncomingMessage, ...]:
        """拉取未读群消息；仅当包含 `should_wake=True` 消息时计入强打断顺延预算。"""
        if self._group_inbox is None:
            return ()
        batch = await self._group_inbox.consume_unread(room_id=room_id)
        if batch and any(msg.should_wake for msg in batch):
            with self._lock:
                self._absorbed_batches += 1
        return batch

    def try_defer_group_send(self, room_id: str) -> tuple[GroupIncomingMessage, ...] | None:
        """同群发前门禁：发现群内尚有未读发言且未达退让上限时暂缓本次发送。"""
        if self._group_inbox is None or self._max_pre_send_deferrals_per_room <= 0:
            return None
        pending = self._group_inbox.peek_all_unread(room_id=room_id)
        if not pending:
            return None
        with self._lock:
            used = self._pre_send_deferrals.get(room_id, 0)
            if used >= self._max_pre_send_deferrals_per_room:
                return None
            self._pre_send_deferrals[room_id] = used + 1
            return pending

    def build_before_request_guidance(self, *, round_number: int = 1) -> dict[str, str] | None:
        """区分高优强打断（全轮次）与心跳/定时唤醒首轮旁听提示（仅 round 1）。"""
        if self.can_absorb_more():
            ops_unread = self.peek_unread()
            group_wakeup = self.peek_group_wakeup_unread()
            if ops_unread and group_wakeup:
                reason = (
                    render_mid_turn_unread_notice(ops_unread, read_tool_name=self.read_tool_name)
                    + '\n'
                    + render_group_wakeup_notice(group_wakeup, read_tool_name=self.group_read_tool_name)
                )
                return build_system_guidence_message(
                    kind='action_guidance',
                    reason=reason,
                    required_action=(
                        f'请先分别调用 `{self.read_tool_name}` 与 `{self.group_read_tool_name}` 查看新消息后再决定回复策略。'
                    ),
                )
            if ops_unread:
                notice = render_mid_turn_unread_notice(ops_unread, read_tool_name=self.read_tool_name)
                return build_system_guidence_message(
                    kind='action_guidance',
                    reason=notice,
                    required_action=(
                        f'请先调用 `{self.read_tool_name}` 读取执行期间新到的消息内容，'
                        '再决定将其合并入当前回复还是单独另行回复。'
                    ),
                )
            if group_wakeup:
                notice = render_group_wakeup_notice(group_wakeup, read_tool_name=self.group_read_tool_name)
                return build_system_guidence_message(
                    kind='action_guidance',
                    reason=notice,
                    required_action=(
                        f'请先调用 `{self.group_read_tool_name}` 阅览协作群新动态后再决定是否回应。'
                    ),
                )

        # 情况 B：仅在 round_number == 1 且无高优未读时，温和提示休眠期间积累的旁听群动态。
        if round_number == 1 and self._group_inbox is not None:
            with self._lock:
                if self._round1_passive_noticed:
                    return None
                passive_all = self.peek_group_all_unread()
                if not passive_all:
                    return None
                self._round1_passive_noticed = True
            return build_system_guidence_message(
                kind='action_guidance',
                reason=render_group_passive_heartbeat_notice(
                    passive_all,
                    read_tool_name=self.group_read_tool_name,
                ),
                required_action=(
                    f'请先调用 `{self.group_read_tool_name}` 阅览旁听群动态后再判断是否需要回应或静默消化。'
                ),
            )
        return None

    def assert_can_finish(self) -> None:
        """在 `finish_task` 前仅兜底检查高优未读（私聊 + `should_wake=True` 群消息），绝不因普通旁听拦截。"""
        if not self.can_absorb_more():
            return
        ops_unread = self.peek_unread()
        group_wakeup = self.peek_group_wakeup_unread()
        if not ops_unread and not group_wakeup:
            return
        reasons: list[str] = []
        actions: list[str] = []
        if ops_unread:
            ids = '、'.join(f'`{item.message_id}`' for item in ops_unread[:3])
            if len(ops_unread) > 3:
                ids += f' 等 {len(ops_unread)} 条'
            reasons.append(f'收件箱新增了 {len(ops_unread)} 条尚未读取的开发者消息（{ids}）')
            actions.append(f'调用 `{self.read_tool_name}`')
        if group_wakeup:
            ids = '、'.join(f'`{item.message_id}`' for item in group_wakeup[:3])
            if len(group_wakeup) > 3:
                ids += f' 等 {len(group_wakeup)} 条'
            reasons.append(f'协作群新增了 {len(group_wakeup)} 条需关注的新消息（{ids}）')
            actions.append(f'调用 `{self.group_read_tool_name}`')
        raise ModelActionRejected(
            '当前不能结束本轮任务：在你执行期间' + '，且'.join(reasons) + '。',
            '请先' + '并'.join(actions) + '查看内容，判断是否需要补充或回应后再调用 `finish_task`。',
        )

    def make_guidance_factory(self) -> Callable[[CoreSettings], BrainInboxGuidance]:
        """生成绑定当前守卫的 `RequestGuidance` 工厂。"""

        def _factory(options: CoreSettings) -> BrainInboxGuidance:
            _ = options
            self.begin_turn()
            return BrainInboxGuidance(self)

        return _factory


class ReadNewOpsMessagesArguments(BaseModel):
    """无参数工具：容忍模型偶尔附带的占位键，实际读取全部待处理开发者新消息。"""

    model_config = ConfigDict(extra='ignore', frozen=True)


def _render_read_new_ops_messages_feedback(
    _arguments: ReadNewOpsMessagesArguments,
    execution: ToolExecution,
    _context: object,
) -> ToolExecution:
    """独立渲染 `read_new_ops_messages` 的模型可读正文，与结构化返回值分离。"""
    payload = execution.result.tool_result
    if isinstance(payload, dict) and payload.get('count', 0) > 0:
        rendered = payload.get('rendered_markdown')
        if isinstance(rendered, str) and rendered.strip():
            return with_feedback(execution, rendered)
    return with_feedback(
        execution,
        '当前没有尚未读取的新开发者消息，可继续推进当前任务或调用 finish_task 收口。',
    )


def build_read_new_ops_messages_tool(guard: BrainInboxGuard) -> RegisteredTool:
    """构建执行期软打断读取工具：将新到达的开发者消息正式拉入当前轮次轨迹。"""

    def prepare(_tool_name: str, _raw: str, workspace: object, _arguments: ReadNewOpsMessagesArguments):
        return workspace

    async def execute(_arguments: ReadNewOpsMessagesArguments) -> ToolExecution:
        batch = await guard.consume_unread()
        if not batch:
            return ToolExecution(
                result=ToolExecutionResult(
                    status='succeeded',
                    tool_result={'count': 0, 'message_ids': []},
                )
            )
        rendered_markdown = render_ops_messages_batch(batch, mode='mid_turn')
        return ToolExecution(
            result=ToolExecutionResult(
                status='succeeded',
                tool_result={
                    'count': len(batch),
                    'message_ids': [msg.message_id for msg in batch],
                    'rendered_markdown': rendered_markdown,
                },
            )
        )

    return RegisteredTool(
        name=guard.read_tool_name,
        description=(
            '在收到执行期新消息提醒或准备结束本轮前，调用本工具拉取开发者在执行期间新发送的未读消息。'
            '工具无需必填参数，会返回本批新消息的完整业务内容、引用摘录及 PDF 附件索引并标记为已读入本轮上下文；'
            '阅读后请自主判断是合并到当前回复中，还是分条另行回复。'
        ),
        arguments_model=ReadNewOpsMessagesArguments,
        handler=prepare,
        executor=execute,
        return_types=('ordinary',),
        hooks=(FeedbackOnlyHook(_render_read_new_ops_messages_feedback),),
    )


class BrainFinishTaskArguments(OutputArguments):
    """主 Agent 收口参数：兼容未读消息门禁与 agent-core 心跳同事务静默裁剪契约。"""

    # agent_core.heartbeat.supports_heartbeat_pruning 要求两个字段的注解严格为原生 bool。
    send_to_user: bool = Field(
        default=False,
        strict=True,
        description='是否向当前轮次调用方交付结果；后台主 Agent 对外部开发者发消息均须通过跨平台发送工具，常规后台收口与心跳静默结束一律显式填 false。',
    )
    prune_current_task: bool = Field(
        default=False,
        strict=True,
        description='仅在例行心跳轮次未调用其他工具、未修改工作区、无新结论且同时显式传入 send_to_user=false 时填 true，以同事务静默裁剪本次空转心跳记录；其他场景一律填 false。',
    )


class BrainFinishTaskTool(FinishTaskTool):
    """绑定收件箱未读检查与心跳裁剪契约的主 Agent `finish_task` 工具（达顺延上限后自动放行防死循环）。"""

    arguments_model = BrainFinishTaskArguments
    description = (
        '提交本轮内部总结并结束当前执行轮次（仅作后台收口，不会自动向普通用户广播）。'
        '在例行心跳轮次中若未调用其他工具、未修改工作区且确认无事可做，可同时显式传入 `send_to_user=false, prune_current_task=true` 静默裁剪本次空转记录。'
    )

    def __init__(self, guard: BrainInboxGuard | None = None) -> None:
        self._guard = guard
        if guard is not None:
            tools_hint: list[str] = []
            if guard.has_ops_inbox:
                tools_hint.append(f'`{guard.read_tool_name}`')
            if guard.has_group_inbox:
                tools_hint.append(f'`{guard.group_read_tool_name}`')
            joined = ' 或 '.join(tools_hint)
            self.description = (
                '提交本轮内部总结并结束当前执行轮次（仅作后台收口，不会自动向普通用户广播）。'
                '若执行期间收到了尚未读取的新消息提醒且未达本轮顺延上限，'
                f'须先调用 {joined} 拉取并处理新消息后再调用本工具结束本轮；'
                '在例行心跳轮次中若未调用其他工具、未修改工作区且确认无事可做，可同时显式传入 `send_to_user=false, prune_current_task=true` 静默裁剪本次空转记录。'
            )
        super().__init__()

    def build_registration(self) -> RegisteredTool:
        base = super().build_registration()

        def guarded_handler(name, raw, workspace, arguments):
            _ = (name, raw, arguments)
            if self._guard is not None:
                self._guard.assert_can_finish()
            return workspace

        return RegisteredTool(
            name=base.name,
            description=base.description,
            arguments_model=base.arguments_model,
            handler=guarded_handler,
            output_kind=base.output_kind,
            deliver_output=lambda args: bool(args.send_to_user),
            hooks=base.hooks,
        )


def build_brain_finish_task_tool(guard: BrainInboxGuard | None = None) -> BrainFinishTaskTool:
    """创建绑定未读消息门禁与心跳裁剪契约的主 Agent 收口工具。"""
    return BrainFinishTaskTool(guard)


# 兼容历史命名
OpsInboxSource = InboxSource
InMemoryOpsInbox = InMemoryInbox

__all__ = [
    'BrainFinishTaskArguments',
    'BrainFinishTaskTool',
    'BrainInboxGuidance',
    'BrainInboxGuard',
    'InMemoryInbox',
    'InMemoryOpsInbox',
    'InboxSource',
    'OpsInboxSource',
    'READ_NEW_OPS_MESSAGES_TOOL_NAME',
    'ReadNewOpsMessagesArguments',
    'build_brain_finish_task_tool',
    'build_read_new_ops_messages_tool',
]
