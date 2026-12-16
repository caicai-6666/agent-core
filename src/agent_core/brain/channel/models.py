"""主 Agent 跨平台消息总线持久化实体与状态定义。"""

from __future__ import annotations

from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictStr, model_validator

BrainChannelDirection = Literal['inbound', 'outbound']
BrainChannelMessageType = Literal['message', 'proposal']
BrainChannelInboxStatus = Literal['unread', 'consumed', 'sent']


class BrainChannelAttachmentSnapshot(BaseModel):
    """随通道消息记录持久化的纯 PDF 附件摘要（供消息查询与上下文渲染复用）。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    file_id: StrictStr = Field(min_length=1, max_length=128)
    filename: StrictStr = Field(min_length=1, max_length=255)
    size_bytes: int = Field(ge=1, strict=True)
    sha256: StrictStr = Field(pattern=r'^[0-9a-fA-F]{64}$')
    page_count: int | None = Field(default=None, ge=1, strict=True)

    @model_validator(mode='after')
    def _validate_non_blank(self) -> BrainChannelAttachmentSnapshot:
        if not self.file_id.strip() or not self.filename.strip():
            raise ValueError('附件 file_id 与 filename 不能为空白')
        return self


class BrainChannelAttachmentRecord(BaseModel):
    """本地持久化的 `brain_channel_attachments` 实体记录。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    file_id: StrictStr = Field(min_length=1, max_length=128)
    direction: BrainChannelDirection
    message_id: StrictStr | None = Field(default=None, min_length=1, max_length=128)
    original_filename: StrictStr = Field(min_length=1, max_length=255)
    rel_path: StrictStr = Field(min_length=1, max_length=512)
    mime_type: Literal['application/pdf'] = 'application/pdf'
    size_bytes: int = Field(ge=1, strict=True)
    sha256: StrictStr = Field(pattern=r'^[0-9a-f]{64}$')
    page_count: int | None = Field(default=None, ge=1, strict=True)
    created_at: AwareDatetime


class BrainChannelMessageRecord(BaseModel):
    """本地持久化的 `brain_channel_messages` 实体记录。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    message_id: StrictStr = Field(min_length=8, max_length=128)
    direction: BrainChannelDirection
    message_type: BrainChannelMessageType
    seq: int | None = Field(default=None, ge=1, strict=True)
    title: StrictStr | None = Field(default=None, max_length=200)
    content: StrictStr = ''
    reply_to_message_id: StrictStr | None = Field(default=None, min_length=8, max_length=128)
    sender_userid: StrictStr | None = Field(default=None, min_length=1, max_length=128)
    sender_username: StrictStr | None = Field(default=None, min_length=1, max_length=200)
    attachments: tuple[BrainChannelAttachmentSnapshot, ...] = ()
    inbox_status: BrainChannelInboxStatus
    sent_at: AwareDatetime
    created_at: AwareDatetime
    consumed_at: AwareDatetime | None = None

    @model_validator(mode='after')
    def _validate_state(self) -> BrainChannelMessageRecord:
        if not self.message_id.strip():
            raise ValueError('message_id 不能为空白')
        if not self.content.strip() and not self.attachments:
            raise ValueError('消息正文与附件不能同时为空')
        if self.direction == 'outbound' and self.inbox_status != 'sent':
            raise ValueError('上行发出消息状态必须为 sent')
        if self.direction == 'inbound' and self.inbox_status == 'sent':
            raise ValueError('下行接收消息状态不能为 sent')
        return self


__all__ = [
    'BrainChannelAttachmentRecord',
    'BrainChannelAttachmentSnapshot',
    'BrainChannelDirection',
    'BrainChannelInboxStatus',
    'BrainChannelMessageRecord',
    'BrainChannelMessageType',
]
