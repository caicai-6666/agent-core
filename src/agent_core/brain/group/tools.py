"""主 Agent 跨平台多群协作内置工具集（4 个工具，严禁与 1:1 私聊通道共用工具名）。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr

from ...core.tool import RegisteredTool
from ...core.tool.feedback import with_feedback
from ...core.tool.hooks import FeedbackOnlyHook
from ...core.tool.result import ToolExecution, ToolExecutionResult
from ..context import format_beijing_time, wrap_fenced_text_block
from .context import (
    READ_NEW_GROUP_MESSAGES_TOOL_NAME,
    render_group_messages_batch,
    render_pre_send_deferral_feedback,
)
from .models import GroupChannelError, GroupTransportError
from .service import BrainGroupChannelService

if TYPE_CHECKING:
    from ..guard import BrainInboxGuard

BRAIN_GROUP_TOOL_NAMES: frozenset[str] = frozenset({
    'list_my_groups',
    READ_NEW_GROUP_MESSAGES_TOOL_NAME,
    'send_group_message',
    'list_group_history',
})

_ROLE_LABELS: dict[str, str] = {
    'developer': '开发者',
    'agent': '应用大脑',
    'system': '群系统',
}


class ListMyGroupsArguments(BaseModel):
    """查询当前应用所加入全部跨平台协作群的参数模型。"""

    model_config = ConfigDict(extra='ignore', frozen=True)

    include_dissolved: bool = Field(
        default=False,
        strict=True,
        description='是否一并列出已解散的只读历史群；默认 false 仅显示当前活跃成员群。',
    )


class ReadNewGroupMessagesArguments(BaseModel):
    """消费并阅览各群或指定群未读新消息的参数模型。"""

    model_config = ConfigDict(extra='ignore', frozen=True)

    room_id: StrictStr | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description='可选的目标群 ID；传入则只消费并展示该群的未读消息，省略或填 null 时一次性消费全部协作群当前未读。',
    )


class SendGroupMessageArguments(BaseModel):
    """向指定协作群发送纯 Markdown 消息的参数模型（严禁暴露 mention_all 与 sender）。"""

    model_config = ConfigDict(extra='forbid', frozen=True)

    room_id: StrictStr = Field(
        min_length=1,
        max_length=64,
        description='目标协作群唯一标识（如 `lobby` 或 `grp_*`）；可通过 `list_my_groups` 查看。',
    )
    content: StrictStr = Field(
        min_length=1,
        description='发送至协作群的纯 Markdown 消息正文（全群成员可见，请保持客观简洁）。',
    )
    mentions: list[
        Annotated[
            StrictStr,
            Field(
                min_length=1,
                max_length=64,
                description='需要显式点名并唤醒的群成员 `platform_code`，不得填入当前应用自身或非群成员。',
            ),
        ]
    ] = Field(
        default_factory=list,
        description='可选的精确 `@` 对象列表（填写群成员的 `platform_code`）；普通协同回复无需强点名时留空列表。',
    )
    reply_to_message_id: StrictStr | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description='可选的被引用同群历史消息 `message_id`；仅用于明确指向某条发言消除歧义时填写，省略则直接发言。',
    )


class ListGroupHistoryArguments(BaseModel):
    """按页回查指定协作群本地归档历史记录的参数模型。"""

    model_config = ConfigDict(extra='ignore', frozen=True)

    room_id: StrictStr = Field(
        min_length=1,
        max_length=64,
        description='目标协作群唯一标识（包括仍需回查归档的已解散群）。',
    )
    limit: int = Field(
        default=20,
        ge=1,
        le=50,
        strict=True,
        description='单次最多返回的历史消息条数（1 至 50，默认 20）。',
    )
    before_seq: int | None = Field(
        default=None,
        ge=1,
        strict=True,
        description='可选的向前翻页游标：仅返回群序号 `seq` 严格小于该值的更早消息，省略则从最新消息向前取一页。',
    )
    keyword: StrictStr | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        description='可选的正文关键字过滤条件（不区分大小写子串匹配）；省略则不过滤。',
    )


def _keep_workspace(_name: str, _raw: str, workspace: object, _arguments: BaseModel) -> object:
    return workspace


def _failure_mode_for_error(exc: GroupChannelError) -> Literal['correctable', 'dependency', 'failed']:
    if isinstance(exc, GroupTransportError) or exc.status_code in (401, 429, 500, 502, 503, 504):
        return 'dependency'
    if exc.status_code in (403, 404, 409, 413, 422):
        return 'correctable'
    return 'failed'


def _error_execution(exc: GroupChannelError) -> ToolExecution:
    return ToolExecution(
        result=ToolExecutionResult(
            status='failed',
            failure_mode=_failure_mode_for_error(exc),
            tool_result={
                'status': 'error',
                'code': exc.code,
                'reason': exc.reason,
                'required_action': exc.required_action,
            },
        )
    )


def _render_group_error_feedback(title: str, execution: ToolExecution) -> ToolExecution:
    payload = execution.result.tool_result if isinstance(execution.result.tool_result, dict) else {}
    reason = str(payload.get('reason') or '操作未完成。')
    action = str(payload.get('required_action') or '请核对参数后重试。')
    body = '\n'.join([
        f'### {title}',
        '',
        '状态：未完成',
        f'原因：{reason}',
        f'下一步：{action}',
    ])
    return with_feedback(execution, body)


def _truncate_member_description(raw: object, *, max_chars: int = 160) -> str:
    """将成员长篇职责说明压成单行摘要并截断至约 160 字，避免膨胀群列表上下文。"""
    if not isinstance(raw, str):
        return ''
    compact = ' '.join(raw.split())
    if not compact:
        return ''
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 1].rstrip() + '…'


def _render_list_groups_feedback(
    _arguments: ListMyGroupsArguments,
    execution: ToolExecution,
    _context: object,
) -> ToolExecution:
    if execution.result.status == 'failed':
        return _render_group_error_feedback('协作群清单查询', execution)
    payload = execution.result.tool_result if isinstance(execution.result.tool_result, dict) else {}
    rooms = payload.get('rooms') or []
    if not rooms:
        return with_feedback(execution, '当前未加入任何跨平台协作群。')

    lines = [f'### 我加入的跨平台协作群（共 {len(rooms)} 个）']
    for item in rooms:
        room_type_label = '默认全员大厅' if item.get('room_type') == 'default_all' else '自定义专题群'
        status_label = '已解散' if item.get('status') == 'dissolved' else '活跃'
        muted_tag = ' · ⚠️ 本平台在本群已被禁言' if item.get('self_muted') else ''
        lines.extend([
            '',
            f'#### 《{item.get("name")}》（`room_id`: `{item.get("room_id")}` · {room_type_label} · {status_label}{muted_tag}）',
            f'- **群定位**：{item.get("description") or "（无说明）"}',
            f'- **当前未读数**：{item.get("unread_count", 0)} 条 · 最新群序号 `seq={item.get("latest_seq", 0)}`',
        ])
        members = item.get('members') or []
        if members:
            member_parts: list[str] = []
            for m in members:
                role_label = _ROLE_LABELS.get(m.get('role', ''), str(m.get('role', '')))
                short_desc = _truncate_member_description(m.get('description'))
                desc = f' — {short_desc}' if short_desc else ''
                m_muted = '[禁言]' if m.get('muted') else ''
                member_parts.append(f'`{m.get("platform_code")}`({m.get("name")} · {role_label}{m_muted}{desc})')
            lines.append('- **成员**：' + '；'.join(member_parts))
    return with_feedback(execution, '\n'.join(lines))


def _render_read_group_feedback(
    _arguments: ReadNewGroupMessagesArguments,
    execution: ToolExecution,
    _context: object,
) -> ToolExecution:
    if execution.result.status == 'failed':
        return _render_group_error_feedback('读取协作群未读消息', execution)
    payload = execution.result.tool_result if isinstance(execution.result.tool_result, dict) else {}
    if payload.get('count', 0) > 0:
        rendered = payload.get('rendered_markdown')
        if isinstance(rendered, str) and rendered.strip():
            return with_feedback(execution, rendered)
    return with_feedback(execution, '当前目标范围没有尚未读取的新群聊消息，可继续推进当前任务。')


def _render_send_group_feedback(
    _arguments: SendGroupMessageArguments,
    execution: ToolExecution,
    _context: object,
) -> ToolExecution:
    if execution.result.status == 'failed':
        return _render_group_error_feedback('发送协作群消息', execution)
    payload = execution.result.tool_result if isinstance(execution.result.tool_result, dict) else {}
    if payload.get('deferred'):
        rendered = payload.get('rendered_feedback')
        if isinstance(rendered, str) and rendered.strip():
            return with_feedback(execution, rendered)

    room_name = payload.get('room_name') or payload.get('room_id')
    mentions = payload.get('mentions') or []
    mentions_line = f'- **点名唤醒**：{", ".join(f"`@{m}`" for m in mentions)}' if mentions else '- **点名唤醒**：无'
    lines = [
        '### 协作群消息已发出',
        '',
        f'- **目标群**：《{room_name}》（`{payload.get("room_id")}`）',
        f'- **消息 ID**：`{payload.get("message_id")}` · 群序号 `seq={payload.get("seq")}`',
        mentions_line,
    ]
    if payload.get('wakeup_suppressed'):
        lines.append(
            '- **⚠️ 熔断提示**：消息已发送，但本群触发了纯 Agent 连续互 `@` 熔断，'
            '对方不会被自动唤醒，如需继续推进请等待开发者介入。'
        )
    return with_feedback(execution, '\n'.join(lines))


def _render_list_history_feedback(
    _arguments: ListGroupHistoryArguments,
    execution: ToolExecution,
    _context: object,
) -> ToolExecution:
    if execution.result.status == 'failed':
        return _render_group_error_feedback('查询协作群历史消息', execution)
    payload = execution.result.tool_result if isinstance(execution.result.tool_result, dict) else {}
    items = payload.get('messages') or []
    room_name = payload.get('room_name') or payload.get('room_id')
    room_id = payload.get('room_id')
    if not items:
        return with_feedback(execution, f'协作群《{room_name}》（`{room_id}`）当前条件下没有匹配的历史消息。')

    lines = [
        f'### 协作群历史归档：《{room_name}》（`{room_id}` · 共返回 {len(items)} 条）',
    ]
    for item in items:
        role_label = _ROLE_LABELS.get(item.get('sender_type', ''), str(item.get('sender_type', '')))
        sender_name = item.get('sender_username') or item.get('sender_platform_name') or item.get('sender_platform_code')
        lines.extend([
            '',
            f'#### `seq={item.get("seq")}` · {item.get("sent_at_bj")} · {sender_name}({item.get("sender_platform_code")}) · {role_label}',
            f'- **消息 ID**：`{item.get("message_id")}`',
            wrap_fenced_text_block(str(item.get('content') or '')),
        ])
    return with_feedback(execution, '\n'.join(lines))


def build_brain_group_channel_tools(
    group_channel: BrainGroupChannelService,
    *,
    inbox_guard: BrainInboxGuard | None = None,
) -> tuple[RegisteredTool, ...]:
    """构建主 Agent 跨平台多群协作 4 个工具（含同群发前门禁与独立 `FeedbackOnlyHook`）。"""

    async def exec_list_groups(arguments: ListMyGroupsArguments) -> ToolExecution:
        try:
            views = await group_channel.list_my_groups(include_dissolved=arguments.include_dissolved)
        except GroupChannelError as exc:
            return _error_execution(exc)
        serialized = [
            {
                'room_id': view.room.room_id,
                'room_type': view.room.room_type,
                'name': view.room.name,
                'description': view.room.description,
                'status': view.room.status,
                'self_muted': view.room.self_muted,
                'latest_seq': view.room.latest_seq,
                'unread_count': view.unread_count,
                'members': [m.model_dump(mode='json') for m in view.room.members],
            }
            for view in views
        ]
        return ToolExecution(result=ToolExecutionResult(status='succeeded', tool_result={'rooms': serialized}))

    async def exec_read_new_group_messages(arguments: ReadNewGroupMessagesArguments) -> ToolExecution:
        clean_room = arguments.room_id.strip() if arguments.room_id else None
        if inbox_guard is not None and inbox_guard.has_group_inbox:
            batch = await inbox_guard.consume_group_unread(room_id=clean_room)
        else:
            batch = await group_channel.inbox.consume_unread(room_id=clean_room)
        if not batch:
            return ToolExecution(
                result=ToolExecutionResult(status='succeeded', tool_result={'count': 0, 'message_ids': []})
            )
        rendered = render_group_messages_batch(
            batch,
            mode='mid_turn',
            max_inline_messages_per_room=group_channel.config.max_inline_messages_per_room,
        )
        return ToolExecution(
            result=ToolExecutionResult(
                status='succeeded',
                tool_result={
                    'count': len(batch),
                    'message_ids': [msg.message_id for msg in batch],
                    'rendered_markdown': rendered,
                },
            )
        )

    async def exec_send_group_message(arguments: SendGroupMessageArguments) -> ToolExecution:
        defer_fn = inbox_guard.try_defer_group_send if inbox_guard is not None and inbox_guard.has_group_inbox else None
        try:
            result = await group_channel.send_message(
                room_id=arguments.room_id,
                content=arguments.content,
                mentions=arguments.mentions,
                reply_to_message_id=arguments.reply_to_message_id,
                check_pre_send=defer_fn,
            )
        except GroupChannelError as exc:
            return _error_execution(exc)

        if result.deferred:
            deferrals_used = (
                inbox_guard.pre_send_deferrals_used(result.room_id)
                if inbox_guard is not None
                else 1
            )
            max_deferrals = (
                inbox_guard.max_pre_send_deferrals_per_room
                if inbox_guard is not None
                else group_channel.config.max_pre_send_deferrals_per_room
            )
            read_tool = (
                inbox_guard.group_read_tool_name
                if inbox_guard is not None
                else READ_NEW_GROUP_MESSAGES_TOOL_NAME
            )
            rendered_defer = render_pre_send_deferral_feedback(
                room_id=result.room_id,
                room_name=result.room_name,
                pending_messages=result.pending_messages,
                deferrals_used=deferrals_used,
                max_deferrals=max_deferrals,
                read_tool_name=read_tool,
            )
            senders = list(
                dict.fromkeys(
                    (msg.sender.username if msg.sender else msg.sender_platform_name).strip()
                    or msg.sender_platform_code
                    for msg in result.pending_messages
                )
            )
            return ToolExecution(
                result=ToolExecutionResult(
                    status='succeeded',
                    tool_result={
                        'sent': False,
                        'deferred': True,
                        'room_id': result.room_id,
                        'room_name': result.room_name,
                        'unread_count': len(result.pending_messages),
                        'senders': senders,
                        'rendered_feedback': rendered_defer,
                    },
                )
            )

        return ToolExecution(
            result=ToolExecutionResult(
                status='succeeded',
                tool_result={
                    'sent': True,
                    'deferred': False,
                    'room_id': result.room_id,
                    'room_name': result.room_name,
                    'message_id': result.message_id,
                    'seq': result.seq,
                    'mentions': list(result.mentions),
                    'wakeup_suppressed': result.wakeup_suppressed,
                    'duplicate': result.duplicate,
                    'created_at': result.created_at.isoformat() if result.created_at else None,
                },
            )
        )

    async def exec_list_group_history(arguments: ListGroupHistoryArguments) -> ToolExecution:
        try:
            view = await group_channel.list_group_history(
                arguments.room_id,
                limit=arguments.limit,
                before_seq=arguments.before_seq,
                keyword=arguments.keyword,
            )
        except GroupChannelError as exc:
            return _error_execution(exc)

        serialized = [
            {
                'message_id': msg.message_id,
                'seq': msg.seq,
                'sender_platform_code': msg.sender_platform_code,
                'sender_platform_name': msg.sender_platform_name,
                'sender_type': msg.sender_type,
                'sender_username': msg.sender_username,
                'content': msg.content,
                'mentions': list(msg.mentions),
                'reply_to_message_id': msg.reply_to_message_id,
                'sent_at_bj': format_beijing_time(msg.sent_at),
            }
            for msg in view.messages
        ]
        return ToolExecution(
            result=ToolExecutionResult(
                status='succeeded',
                tool_result={
                    'room_id': view.room_id,
                    'room_name': view.room_name,
                    'room_status': view.room_status,
                    'messages': serialized,
                },
            )
        )

    read_tool_name = inbox_guard.group_read_tool_name if inbox_guard is not None else READ_NEW_GROUP_MESSAGES_TOOL_NAME
    return (
        RegisteredTool(
            name='list_my_groups',
            description=(
                '列出当前应用加入的全部跨平台协作群（全员大厅置顶），返回每个群的 `room_id`、名称、用途说明、'
                '状态、成员列表（含 `platform_code` 与角色职责）、本平台是否被禁言及当前未读条数。'
            ),
            arguments_model=ListMyGroupsArguments,
            handler=_keep_workspace,
            executor=exec_list_groups,
            return_types=('ordinary',),
            hooks=(FeedbackOnlyHook(_render_list_groups_feedback),),
        ),
        RegisteredTool(
            name=read_tool_name,
            description=(
                '消费并阅览当前未读的跨平台协作群消息与群系统变动；可传入 `room_id` 只读指定群，'
                '或省略以一次性读取全部协作群未读动态（单群超出上限会自动折叠早期旁听并给出回查指引）。'
            ),
            arguments_model=ReadNewGroupMessagesArguments,
            handler=_keep_workspace,
            executor=exec_read_new_group_messages,
            return_types=('ordinary',),
            hooks=(FeedbackOnlyHook(_render_read_group_feedback),),
        ),
        RegisteredTool(
            name='send_group_message',
            description=(
                '向指定跨平台协作群发送全群可见的纯 Markdown 消息；支持通过 `mentions` 精确 `@` 同群成员的 `platform_code` '
                '或按 `reply_to_message_id` 引用同群消息。发送前会自动核对同群是否已有他人抢先发言，若有将暂缓并提示先读后决定。'
            ),
            arguments_model=SendGroupMessageArguments,
            handler=_keep_workspace,
            executor=exec_send_group_message,
            return_types=('ordinary',),
            hooks=(FeedbackOnlyHook(_render_send_group_feedback),),
        ),
        RegisteredTool(
            name='list_group_history',
            description=(
                '按本地持久化归档翻阅指定协作群（包括已解散群）的历史消息记录，支持按 `before_seq` 向前翻页及关键字过滤。'
            ),
            arguments_model=ListGroupHistoryArguments,
            handler=_keep_workspace,
            executor=exec_list_group_history,
            return_types=('ordinary',),
            hooks=(FeedbackOnlyHook(_render_list_history_feedback),),
        ),
    )


__all__ = [
    'BRAIN_GROUP_TOOL_NAMES',
    'ListGroupHistoryArguments',
    'ListMyGroupsArguments',
    'ReadNewGroupMessagesArguments',
    'SendGroupMessageArguments',
    'build_brain_group_channel_tools',
]
