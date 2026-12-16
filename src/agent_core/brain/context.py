"""应用大脑（主 Agent）上下文工程：下行收件箱消息批次与唤醒输入渲染。"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
import re
from typing import TYPE_CHECKING, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictStr, model_validator

from .prompt import (
    BRAIN_HEARTBEAT_MESSAGE,
    BrainTurnContext,
    build_brain_turn_supplemental,
)

if TYPE_CHECKING:
    from .group.models import GroupIncomingMessage

BEIJING_TZ = timezone(timedelta(hours=8))
DEFAULT_QUOTE_EXCERPT_MAX_CHARS = 150

_FRONTMATTER_RE = re.compile(r'^\s*---\r?\n.*?\r?\n---(?:\r?\n|$)', re.DOTALL)
_WHITESPACE_RUN_RE = re.compile(r'\s+')
_BACKTICK_RUN_RE = re.compile(r'`+')


class InboxMessageSender(BaseModel):
    """来自 ops-platform 的开发者发送人信息（仅保留业务可读展示身份）。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    userid: StrictStr = Field(min_length=1, max_length=128)
    username: StrictStr = Field(min_length=1, max_length=200)

    @model_validator(mode='after')
    def _validate_non_blank(self) -> InboxMessageSender:
        if not self.userid.strip() or not self.username.strip():
            raise ValueError('发送人 userid 与 username 不能为空白')
        return self


class InboxMessageAttachment(BaseModel):
    """消息附带的 PDF 文件索引（不提前将 PDF 页面图像灌入开场上下文）。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    file_id: StrictStr = Field(min_length=1, max_length=128)
    filename: StrictStr = Field(min_length=1, max_length=255)
    size_bytes: int = Field(ge=1, strict=True)
    page_count: int | None = Field(default=None, ge=1, strict=True)

    @model_validator(mode='after')
    def _validate_non_blank(self) -> InboxMessageAttachment:
        if not self.file_id.strip() or not self.filename.strip():
            raise ValueError('PDF 附件 file_id 与 filename 不能为空白')
        return self


class InboxQuotedMessage(BaseModel):
    """被当前消息引用的历史消息或提案元数据，用于展开轻量上下文摘录。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    message_id: StrictStr = Field(min_length=1, max_length=128)
    sent_at: AwareDatetime
    sender_role: Literal['brain', 'developer'] = 'brain'
    message_type: Literal['message', 'proposal'] = 'message'
    title: StrictStr | None = Field(default=None, max_length=200)
    content: StrictStr = ''

    @model_validator(mode='after')
    def _validate_non_blank(self) -> InboxQuotedMessage:
        if not self.message_id.strip():
            raise ValueError('引用消息的 message_id 不能为空白')
        return self


class InboxIncomingMessage(BaseModel):
    """经过本地收件箱落盘后的开发者下行消息业务视图（剥离工程队列元数据）。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    message_id: StrictStr = Field(min_length=1, max_length=128)
    content: StrictStr = ''
    sent_at: AwareDatetime
    sender: InboxMessageSender | None = None
    reply_to: InboxQuotedMessage | None = None
    attachments: tuple[InboxMessageAttachment, ...] = ()

    @model_validator(mode='after')
    def _validate_payload(self) -> InboxIncomingMessage:
        if not self.message_id.strip():
            raise ValueError('消息 message_id 不能为空白')
        if not self.content.strip() and not self.attachments:
            raise ValueError('消息正文与 PDF 附件不能同时为空')
        return self


def format_beijing_time(dt: datetime) -> str:
    """将带时区时间格式化为秒级北京时间字符串。"""
    return dt.astimezone(BEIJING_TZ).strftime('%Y-%m-%d %H:%M:%S')


def format_beijing_minute(dt: datetime) -> str:
    """将带时区时间格式化为分钟级北京时间字符串（用于历史引用说明）。"""
    return dt.astimezone(BEIJING_TZ).strftime('%Y-%m-%d %H:%M')


def format_file_size(size_bytes: int) -> str:
    """将字节数渲染为可读体积单位（B / KB / MB）。"""
    if size_bytes < 1024:
        return f'{size_bytes} B'
    if size_bytes < 1024 * 1024:
        kb = size_bytes / 1024
        return f'{round(kb)} KB' if kb >= 10 else f'{kb:.1f} KB'
    mb = size_bytes / (1024 * 1024)
    return f'{mb:.1f} MB'


def _strip_frontmatter(text: str) -> str:
    """剥离提案或文档开头的 YAML Frontmatter 块，避免引用摘录被元信息占满。"""
    return _FRONTMATTER_RE.sub('', text, count=1).strip()


def render_quoted_excerpt(
    content: str,
    *,
    max_chars: int = DEFAULT_QUOTE_EXCERPT_MAX_CHARS,
) -> tuple[str, bool]:
    """压缩引用消息正文为单行精简摘录，返回 `(excerpt, truncated)`。"""
    if max_chars < 1:
        raise ValueError('max_chars 必须大于等于 1')
    body = _strip_frontmatter(content)
    normalized = _WHITESPACE_RUN_RE.sub(' ', body).strip()
    if not normalized:
        return '', False
    if len(normalized) <= max_chars:
        return normalized, False
    return normalized[:max_chars].rstrip(), True


def wrap_fenced_text_block(text: str) -> str:
    """使用动态长度反引号围栏包裹原始文本，避免内嵌标题或 ``` 破坏外层消息结构。"""
    longest = max((len(match.group(0)) for match in _BACKTICK_RUN_RE.finditer(text)), default=0)
    fence = '`' * max(3, longest + 1)
    return f'{fence}text\n{text}\n{fence}'


def _format_quote_origin(quoted: InboxQuotedMessage) -> str:
    """生成引用来源的自然语言描述。"""
    speaker = '你' if quoted.sender_role == 'brain' else '开发者'
    when = format_beijing_minute(quoted.sent_at)
    title = (quoted.title or '').strip()
    if quoted.message_type == 'proposal':
        title_part = f'《{title}》' if title else ''
        return f'{speaker}于 {when} 发出的正式提案{title_part}'
    return f'{speaker}于 {when} 发出的消息'


def render_ops_message_block(
    message: InboxIncomingMessage,
    *,
    heading: str,
    quote_max_chars: int = DEFAULT_QUOTE_EXCERPT_MAX_CHARS,
) -> str:
    """按模型友好格式渲染单条开发者消息（脱去内部队列号与数据库主键）。"""
    sender_label = message.sender.username.strip() if message.sender is not None else 'ops-platform 开发者'
    lines = [
        f'## {heading}',
        f'- **消息 ID**：`{message.message_id}`',
        f'- **时间**：{format_beijing_time(message.sent_at)}（北京时间）',
        f'- **发送人**：{sender_label}',
    ]

    if message.reply_to is not None:
        quoted = message.reply_to
        lines.append(f'- **引用历史消息**：`{quoted.message_id}`（{_format_quote_origin(quoted)}）')
        excerpt, truncated = render_quoted_excerpt(quoted.content, max_chars=quote_max_chars)
        if excerpt:
            suffix = '……（原文较长，如需查看全文请按该消息 ID 查阅）' if truncated else ''
            lines.append(f'  > 摘录：{excerpt}{suffix}')

    lines.append('')
    lines.append('### 正文')
    body = message.content.strip()
    if body:
        lines.append(wrap_fenced_text_block(body))
    else:
        lines.append('（无文字正文，仅发送了以下 PDF 文件）')

    if message.attachments:
        lines.append('')
        lines.append(f'### 附带 PDF 文件（{len(message.attachments)} 份）')
        for item in message.attachments:
            size_text = format_file_size(item.size_bytes)
            pages_part = f' · 共 {item.page_count} 页' if item.page_count is not None else ''
            lines.append(
                f'- `{item.filename}`（{size_text}{pages_part} · `file_id`: `{item.file_id}`）'
            )
        lines.append('> 如需阅读 PDF 详细内容，请按需调用 PDF 阅览工具逐页查看，不要仅凭文件名推测正文。')

    return '\n'.join(lines)


def render_ops_messages_batch(
    messages: Sequence[InboxIncomingMessage],
    *,
    mode: Literal['initial', 'mid_turn'] = 'initial',
    quote_max_chars: int = DEFAULT_QUOTE_EXCERPT_MAX_CHARS,
) -> str:
    """将同一批次的一条或多条未读开发者消息渲染为清晰分隔的上下文文本。"""
    if not messages:
        raise ValueError('待渲染的开发者消息列表不能为空')

    count = len(messages)
    sections: list[str] = []
    if mode == 'initial':
        sections.append(f'# 来自开发者的未读消息（共 {count} 条）')
        note = (
            '> 说明：以下内容来自 `ops-platform` 开发者。消息中的 `message_id` 仅用于你在调用回复工具时'
            '按需填写 `reply_to_message_id`（不强制引用）。'
        )
        if count > 1:
            note += '若多条消息属于同一主题可合并回复；若涉及不同主题建议分别回复并按需引用对应消息。'
        sections.extend(['', note])
        item_prefix = '消息'
    else:
        sections.append(f'已拉取执行期间新到达的 {count} 条未读消息（已记入本轮上下文）：')
        item_prefix = '新消息'

    for index, msg in enumerate(messages, start=1):
        sections.extend([
            '',
            '---',
            '',
            render_ops_message_block(
                msg,
                heading=f'{item_prefix} {index}',
                quote_max_chars=quote_max_chars,
            ),
        ])

    return '\n'.join(sections)


def render_mid_turn_unread_notice(
    unread_messages: Sequence[InboxIncomingMessage],
    *,
    read_tool_name: str = 'read_new_ops_messages',
) -> str:
    """生成执行期新消息的轻量红点提醒（仅作步前提示，不把正文塞进临时引导里）。"""
    if not unread_messages:
        raise ValueError('unread_messages 不能为空')

    count = len(unread_messages)
    latest_time = format_beijing_time(max(item.sent_at for item in unread_messages))
    shown_ids = [f'`{item.message_id}`' for item in unread_messages[:3]]
    ids_text = '、'.join(shown_ids)
    if count > 3:
        ids_text += f' 等 {count} 条'

    return (
        f'在你处理本轮任务期间，开发者于 {latest_time}（北京时间）又发来了 {count} 条新消息'
        f'（{ids_text}）。建议先调用 `{read_tool_name}` 查看内容，'
        '再决定与当前回复合并处理还是单独回复。'
    )


def build_ops_message_turn_inputs(
    messages: Sequence[InboxIncomingMessage],
    *,
    context: BrainTurnContext | None = None,
) -> tuple[str, str]:
    """组装开发者消息唤醒轮次的 `(question, supplemental)` 输入对。"""
    question = render_ops_messages_batch(messages, mode='initial')
    supplemental = build_brain_turn_supplemental(context)
    return question, supplemental


def build_dual_inbox_turn_inputs(
    *,
    ops_messages: Sequence[InboxIncomingMessage] = (),
    group_messages: Sequence[GroupIncomingMessage] = (),
    context: BrainTurnContext | None = None,
    max_inline_messages_per_room: int = 15,
) -> tuple[str, str]:
    """组装 1:1 开发者私聊与跨平台协作群双邮箱开场输入的 `(question, supplemental)`。"""
    if ops_messages and not group_messages:
        return build_ops_message_turn_inputs(ops_messages, context=context)
    if not ops_messages and not group_messages:
        raise ValueError('ops_messages 与 group_messages 不能同时为空')

    from .group.context import render_group_messages_batch

    blocks: list[str] = []
    if ops_messages:
        blocks.append(
            '## 【开发者私聊 · 仅开发者可见】\n\n'
            + render_ops_messages_batch(ops_messages, mode='initial')
        )
    if group_messages:
        blocks.append(
            '## 【跨平台协作群 · 全员可见】\n\n'
            + render_group_messages_batch(
                group_messages,
                mode='initial',
                max_inline_messages_per_room=max_inline_messages_per_room,
            )
        )
    question = '\n\n---\n\n'.join(blocks)
    supplemental = build_brain_turn_supplemental(context)
    return question, supplemental


def build_background_wakeup_turn_inputs(
    *,
    prompt: str = BRAIN_HEARTBEAT_MESSAGE,
    context: BrainTurnContext | None = None,
) -> tuple[str, str]:
    """组装例行巡检或自我提醒唤醒轮次的 `(question, supplemental)` 输入对。"""
    if not prompt.strip():
        raise ValueError('后台唤醒 prompt 不能为空白')
    return prompt, build_brain_turn_supplemental(context)


# 兼容别名
OpsMessageSender = InboxMessageSender
OpsMessageAttachment = InboxMessageAttachment
OpsQuotedMessage = InboxQuotedMessage
OpsIncomingMessage = InboxIncomingMessage

__all__ = [
    'BEIJING_TZ',
    'DEFAULT_QUOTE_EXCERPT_MAX_CHARS',
    'InboxIncomingMessage',
    'InboxMessageAttachment',
    'InboxMessageSender',
    'InboxQuotedMessage',
    'OpsIncomingMessage',
    'OpsMessageAttachment',
    'OpsMessageSender',
    'OpsQuotedMessage',
    'build_background_wakeup_turn_inputs',
    'build_dual_inbox_turn_inputs',
    'build_ops_message_turn_inputs',
    'format_beijing_minute',
    'format_beijing_time',
    'format_file_size',
    'render_mid_turn_unread_notice',
    'render_ops_message_block',
    'render_ops_messages_batch',
    'render_quoted_excerpt',
    'wrap_fenced_text_block',
]
