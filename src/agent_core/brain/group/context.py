"""主 Agent 跨平台多群协作上下文工程：分群渲染、超出折叠、发前暂缓与心跳旁听提示。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Literal

from ..context import (
    DEFAULT_QUOTE_EXCERPT_MAX_CHARS,
    format_beijing_minute,
    format_beijing_time,
    render_quoted_excerpt,
    wrap_fenced_text_block,
)
from .models import GroupIncomingMessage

READ_NEW_GROUP_MESSAGES_TOOL_NAME = 'read_new_group_messages'

_SENDER_ROLE_LABELS: dict[str, str] = {
    'developer': '开发者',
    'agent': '应用大脑',
    'system': '群系统',
}


def _format_group_sender(message: GroupIncomingMessage) -> str:
    """生成群消息发送人标识：`发送方中文名(platform_code) · 角色`。"""
    role_label = _SENDER_ROLE_LABELS.get(message.sender_type, message.sender_type)
    display_name = message.sender_platform_name.strip() or message.sender_platform_code
    if message.sender is not None and message.sender.username.strip():
        display_name = message.sender.username.strip()
    return f'{display_name}({message.sender_platform_code}) · {role_label}'


def _format_group_badges(message: GroupIncomingMessage) -> str:
    """返回符合规范的群消息醒目状态标签列表。"""
    badges: list[str] = []
    if message.message_type == 'system_event':
        badges.append('⚙️ 群系统事件')
    if message.is_mentioned:
        badges.append('🔔 显式 @你')
    if message.mention_all:
        badges.append('📢 开发者全体通知')
    if message.message_type != 'system_event' and not message.is_mentioned and not message.mention_all:
        badges.append('👀 旁听动态')
    if message.wakeup_suppressed:
        badges.append('⏸️ 熔断静默')
    return ' | '.join(badges)


def render_group_message_block(
    message: GroupIncomingMessage,
    *,
    quote_max_chars: int = DEFAULT_QUOTE_EXCERPT_MAX_CHARS,
) -> str:
    """渲染单条群聊消息（使用动态反引号围栏包裹正文，防止内嵌标题或代码块越界）。"""
    sent_ts = format_beijing_time(message.sent_at)
    sender_text = _format_group_sender(message)
    badges = _format_group_badges(message)

    lines = [
        f'#### [{sent_ts}] {sender_text} · [{badges}]',
        f'- **消息 ID**：`{message.message_id}` · 群序号 `seq={message.seq}`',
    ]
    if message.mentions:
        mentions_text = '、'.join(f'`@{code}`' for code in message.mentions)
        lines.append(f'- **提及对象**：{mentions_text}')
    if message.reply_to is not None:
        quoted = message.reply_to
        q_time = format_beijing_minute(quoted.sent_at)
        q_name = (quoted.sender_username or quoted.sender_platform_name).strip() or quoted.sender_platform_code
        lines.append(
            f'- **引用同群历史消息**：`{quoted.message_id}`（{q_name}({quoted.sender_platform_code}) 于 {q_time} · seq={quoted.seq}）'
        )
        excerpt, truncated = render_quoted_excerpt(quoted.content, max_chars=quote_max_chars)
        if excerpt:
            suffix = '……（原文较长，如需查看全文可调用 `list_group_history` 查阅）' if truncated else ''
            lines.append(f'  > 摘录：{excerpt}{suffix}')

    lines.append(wrap_fenced_text_block(message.content))
    return '\n'.join(lines)


def _select_inline_messages(
    room_messages: Sequence[GroupIncomingMessage],
    *,
    max_inline: int,
) -> tuple[tuple[GroupIncomingMessage, ...], tuple[GroupIncomingMessage, ...]]:
    """当单群未读超过上限时优先保留 `should_wake=True` 与最新消息，折叠较早旁听消息。"""
    ordered = sorted(room_messages, key=lambda item: (item.seq, item.sent_at, item.message_id))
    if len(ordered) <= max_inline:
        return (), tuple(ordered)

    keep_indices: set[int] = set()
    wake_indices = [idx for idx, msg in enumerate(ordered) if msg.should_wake]
    for idx in wake_indices[-max_inline:]:
        keep_indices.add(idx)

    for idx in range(len(ordered) - 1, -1, -1):
        if len(keep_indices) >= max_inline:
            break
        keep_indices.add(idx)

    shown = tuple(msg for idx, msg in enumerate(ordered) if idx in keep_indices)
    folded = tuple(msg for idx, msg in enumerate(ordered) if idx not in keep_indices)
    return folded, shown


def render_group_messages_batch(
    messages: Sequence[GroupIncomingMessage],
    *,
    mode: Literal['initial', 'mid_turn'] = 'initial',
    max_inline_messages_per_room: int = 15,
    quote_max_chars: int = DEFAULT_QUOTE_EXCERPT_MAX_CHARS,
) -> str:
    """将多群未读消息按群分组并按唤醒权重排列渲染（超出上限自动折叠早期旁听消息）。"""
    if not messages:
        raise ValueError('待渲染的群聊消息列表不能为空')

    grouped: dict[str, list[GroupIncomingMessage]] = defaultdict(list)
    for msg in messages:
        grouped[msg.room_id].append(msg)

    # 包含强唤醒消息的群排在最前，其次默认全员大厅 `default_all`。
    sorted_rooms = sorted(
        grouped.items(),
        key=lambda kv: (
            0 if any(m.should_wake for m in kv[1]) else 1,
            0 if kv[1][0].room_type == 'default_all' else 1,
            kv[1][0].room_name,
            kv[0],
        ),
    )

    total = len(messages)
    sections: list[str] = []
    if mode == 'initial':
        sections.extend([
            f'共涉及 {len(sorted_rooms)} 个协作群、{total} 条未读动态：',
            '> 说明：群内回复默认仅填所需字段，按需在 `mentions` 填入精准 `platform_code`；无需礼貌性“收到/好的”。',
        ])
    else:
        sections.append(f'已拉取并标为已读的 {total} 条协作群消息（涉及 {len(sorted_rooms)} 个群）：')

    for room_id, room_msgs in sorted_rooms:
        sample = room_msgs[0]
        folded, shown = _select_inline_messages(room_msgs, max_inline=max_inline_messages_per_room)
        dissolved_tag = '（已解散只读归档）' if sample.room_status == 'dissolved' else ''
        sections.extend([
            '',
            f'### 群聊《{sample.room_name}》（`room_id`: `{room_id}` · 本批 {len(room_msgs)} 条）{dissolved_tag}',
        ])
        if folded:
            first_shown_seq = shown[0].seq
            sections.append(
                f'> （已折叠较早的 {len(folded)} 条旁听消息，`seq <= {folded[-1].seq}`；'
                f'如需回顾完整上下文，请调用 `list_group_history(room_id="{room_id}", before_seq={first_shown_seq})`）'
            )
        for msg in shown:
            sections.extend(['', render_group_message_block(msg, quote_max_chars=quote_max_chars)])

    return '\n'.join(sections)


def render_group_wakeup_notice(
    unread_messages: Sequence[GroupIncomingMessage],
    *,
    read_tool_name: str = READ_NEW_GROUP_MESSAGES_TOOL_NAME,
) -> str:
    """生成执行期收到高优群消息（`should_wake=True`）的步前红点提示。"""
    if not unread_messages:
        raise ValueError('unread_messages 不能为空')

    count = len(unread_messages)
    room_names = list(dict.fromkeys(f'《{item.room_name}》' for item in unread_messages))
    rooms_text = '、'.join(room_names[:3])
    if len(room_names) > 3:
        rooms_text += f' 等 {len(room_names)} 个群'
    latest_time = format_beijing_time(max(item.sent_at for item in unread_messages))
    return (
        f'在你处理本轮任务期间，协作群 {rooms_text} 于 {latest_time}（北京时间）又发来了 {count} 条需要关注的新消息。'
        f'请先调用 `{read_tool_name}` 查看详情后再决定是否回应。'
    )


def render_group_passive_heartbeat_notice(
    unread_messages: Sequence[GroupIncomingMessage],
    *,
    read_tool_name: str = READ_NEW_GROUP_MESSAGES_TOOL_NAME,
) -> str:
    """生成后台心跳/定时唤醒首轮的群聊旁听汇总提醒（不主动打断后续推理）。"""
    if not unread_messages:
        raise ValueError('unread_messages 不能为空')

    count = len(unread_messages)
    room_names = list(dict.fromkeys(f'《{item.room_name}》' for item in unread_messages))
    rooms_text = '、'.join(room_names[:3])
    if len(room_names) > 3:
        rooms_text += ' 等'
    return (
        f'在你休眠期间，跨平台协作群有 {count} 条尚未阅读的旁听消息或群变动（涉及群{rooms_text}）。'
        f'请先调用 `{read_tool_name}` 阅览；阅览后若无需发言，可直接 `finish_task(send_to_user=false, prune_current_task=false)` '
        '静默消化（注意不要裁剪本轮记录）。'
    )


def render_pre_send_deferral_feedback(
    *,
    room_id: str,
    room_name: str,
    pending_messages: Sequence[GroupIncomingMessage],
    deferrals_used: int,
    max_deferrals: int,
    read_tool_name: str = READ_NEW_GROUP_MESSAGES_TOOL_NAME,
) -> str:
    """生成同群发前门禁暂缓发送的面向模型中文引导。"""
    senders = list(
        dict.fromkeys(
            (msg.sender.username if msg.sender else msg.sender_platform_name).strip() or msg.sender_platform_code
            for msg in pending_messages
        )
    )
    senders_text = '、'.join(senders[:4]) + (' 等' if len(senders) > 4 else '')
    return '\n'.join([
        '### 群聊消息暂缓发送（同群有未读新发言）',
        '',
        f'- **目标群**：《{room_name}》（`{room_id}`）',
        f'- **发送状态**：本次未发出（`sent=false`），已触发发前同群未读门禁（第 {deferrals_used}/{max_deferrals} 次退让）。',
        f'- **新增未读**：{len(pending_messages)} 条（来自：{senders_text}）。',
        f'- **下一步**：请先调用 `{read_tool_name}(room_id="{room_id}")` 阅览对方最新发言，再自主决定重新组织内容发送，或若对方已答完直接放弃发言。',
    ])


__all__ = [
    'READ_NEW_GROUP_MESSAGES_TOOL_NAME',
    'render_group_message_block',
    'render_group_messages_batch',
    'render_group_passive_heartbeat_notice',
    'render_group_wakeup_notice',
    'render_pre_send_deferral_feedback',
]
