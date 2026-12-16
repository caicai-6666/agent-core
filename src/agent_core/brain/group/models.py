"""主 Agent 跨平台多群协作通道领域模型、收件箱视图与领域异常定义。"""

from __future__ import annotations

from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictStr, model_validator

AgentGroupMemberRole = Literal['developer', 'agent']
AgentGroupRoomType = Literal['default_all', 'custom']
AgentGroupRoomStatus = Literal['active', 'dissolved']
BrainGroupDirection = Literal['inbound', 'outbound']
AgentGroupMessageType = Literal['message', 'system_event']
AgentGroupEventType = Literal['room_created', 'room_updated', 'member_added', 'member_removed', 'room_dissolved']
AgentGroupSenderType = Literal['developer', 'agent', 'system']
BrainGroupInboxStatus = Literal['unread', 'consumed', 'sent']


class AgentGroupMemberSnapshot(BaseModel):
    """群成员实时快照（不含密钥或内部追踪字段）。"""

    model_config = ConfigDict(frozen=True, extra='ignore')

    platform_code: StrictStr = Field(min_length=1, max_length=64)
    name: StrictStr = Field(min_length=1, max_length=128)
    description: StrictStr = Field(default='', max_length=512)
    role: AgentGroupMemberRole
    muted: bool = False


class AgentGroupSender(BaseModel):
    """人类开发者群消息携带的可选发送人信息。"""

    model_config = ConfigDict(frozen=True, extra='ignore')

    userid: StrictStr = Field(min_length=1, max_length=128)
    username: StrictStr = Field(min_length=1, max_length=200)

    @model_validator(mode='after')
    def _validate_non_blank(self) -> AgentGroupSender:
        if not self.userid.strip() or not self.username.strip():
            raise ValueError('发送人 userid 与 username 不能为空白')
        return self


class BrainGroupRoomRecord(BaseModel):
    """本地持久化的多群元数据与成员快照记录（对应 `brain_group_rooms`）。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    room_id: StrictStr = Field(min_length=1, max_length=64)
    room_type: AgentGroupRoomType
    name: StrictStr = Field(min_length=1, max_length=128)
    description: StrictStr = Field(default='', max_length=512)
    status: AgentGroupRoomStatus = 'active'
    members: tuple[AgentGroupMemberSnapshot, ...] = ()
    latest_seq: int = Field(default=0, ge=0, strict=True)
    cursor_seq: int = Field(default=0, ge=0, strict=True)
    self_muted: bool = False
    consecutive_agent_mentions: int = Field(default=0, ge=0, strict=True)
    is_member: bool = True
    created_at: AwareDatetime
    updated_at: AwareDatetime
    dissolved_at: AwareDatetime | None = None
    synced_at: AwareDatetime


class BrainGroupMessageRecord(BaseModel):
    """本地持久化的群聊收发消息与系统事件记录（对应 `brain_group_messages`）。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    message_id: StrictStr = Field(min_length=1, max_length=128)
    room_id: StrictStr = Field(min_length=1, max_length=64)
    seq: int = Field(ge=0, strict=True)
    direction: BrainGroupDirection
    message_type: AgentGroupMessageType = 'message'
    event_type: AgentGroupEventType | None = None
    sender_platform_code: StrictStr = Field(min_length=1, max_length=64)
    sender_platform_name: StrictStr = Field(min_length=1, max_length=128)
    sender_type: AgentGroupSenderType
    sender_userid: StrictStr | None = Field(default=None, max_length=128)
    sender_username: StrictStr | None = Field(default=None, max_length=200)
    content: StrictStr = Field(min_length=1)
    mentions: tuple[StrictStr, ...] = ()
    mention_all: bool = False
    reply_to_message_id: StrictStr | None = Field(default=None, max_length=128)
    wakeup_suppressed: bool = False
    is_mentioned: bool = False
    should_wake: bool = False
    inbox_status: BrainGroupInboxStatus = 'unread'
    sent_at: AwareDatetime
    created_at: AwareDatetime
    consumed_at: AwareDatetime | None = None


class GroupQuotedMessage(BaseModel):
    """同群引用消息的精简只读摘录视图。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    message_id: StrictStr = Field(min_length=1, max_length=128)
    seq: int = Field(ge=0, strict=True)
    sender_platform_code: StrictStr = Field(min_length=1, max_length=64)
    sender_platform_name: StrictStr = Field(min_length=1, max_length=128)
    sender_type: AgentGroupSenderType
    sender_username: StrictStr | None = Field(default=None, max_length=200)
    sent_at: AwareDatetime
    content: StrictStr = ''


class GroupIncomingMessage(BaseModel):
    """经过本地群收件箱落盘后的模型可读消息视图（用于渲染上下文、分级唤醒与发前门禁）。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    message_id: StrictStr = Field(min_length=1, max_length=128)
    room_id: StrictStr = Field(min_length=1, max_length=64)
    room_name: StrictStr = Field(min_length=1, max_length=128)
    room_type: AgentGroupRoomType = 'custom'
    room_status: AgentGroupRoomStatus = 'active'
    seq: int = Field(ge=0, strict=True)
    message_type: AgentGroupMessageType = 'message'
    event_type: AgentGroupEventType | None = None
    sender_platform_code: StrictStr = Field(min_length=1, max_length=64)
    sender_platform_name: StrictStr = Field(min_length=1, max_length=128)
    sender_type: AgentGroupSenderType
    sender: AgentGroupSender | None = None
    content: StrictStr
    mentions: tuple[StrictStr, ...] = ()
    mention_all: bool = False
    reply_to: GroupQuotedMessage | None = None
    wakeup_suppressed: bool = False
    is_mentioned: bool = False
    should_wake: bool = False
    sent_at: AwareDatetime


class BrainGroupStorageUnavailableError(RuntimeError):
    """多群协作本地持久化仓储不可用或操作失败。"""


class GroupChannelError(RuntimeError):
    """多群协作通道领域异常基类；携带机器错误码与面向模型的纠正动作。"""

    def __init__(
        self,
        code: str,
        reason: str,
        required_action: str = '',
        *,
        status_code: int | None = None,
    ) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.required_action = required_action
        self.status_code = status_code


class GroupAuthError(GroupChannelError):
    """平台会话访问令牌缺失或失效。"""

    def __init__(
        self,
        reason: str = '当前平台会话凭证不可用，中间件拒绝了群通道请求。',
        required_action: str = '请等待后台自动重新登录后重试。',
    ) -> None:
        super().__init__('auth_unavailable', reason, required_action, status_code=401)


class GroupMutedError(GroupChannelError):
    """本平台在目标群已被禁言。"""

    def __init__(
        self,
        reason: str = '当前应用在该协作群已被管理员禁言，无法向该群发言。',
        required_action: str = '请尊重群禁言规则停止向该群发送消息；必要时改为在 1:1 开发者私聊中汇报。',
    ) -> None:
        super().__init__('muted', reason, required_action, status_code=403)


class GroupMembershipForbiddenError(GroupChannelError):
    """本平台已非目标群成员或无权访问该群。"""

    def __init__(
        self,
        reason: str = '当前应用不是该协作群成员或无权操作该群。',
        required_action: str = '请调用 `list_my_groups` 核对当前有效成员群列表后再操作。',
    ) -> None:
        super().__init__('membership_forbidden', reason, required_action, status_code=403)


class GroupRoomNotFoundError(GroupChannelError):
    """目标群不存在。"""

    def __init__(
        self,
        reason: str = '目标协作群不存在。',
        required_action: str = '请调用 `list_my_groups` 确认正确的 `room_id`。',
    ) -> None:
        super().__init__('room_not_found', reason, required_action, status_code=404)


class GroupRoomDissolvedError(GroupChannelError):
    """目标群已解散，仅允许查阅历史归档。"""

    def __init__(
        self,
        reason: str = '该协作群已解散，禁止继续向该群发送新消息。',
        required_action: str = '请停止向该群发言；如需回顾既往讨论可调用 `list_group_history`。',
    ) -> None:
        super().__init__('room_dissolved', reason, required_action, status_code=409)


class GroupPayloadConflictError(GroupChannelError):
    """同 message_id 提交了不同载荷。"""

    def __init__(
        self,
        reason: str = '相同消息标识提交了不同的群消息内容，被中间件拒绝。',
        required_action: str = '请勿复用冲突的消息标识，重新发起发送即可。',
    ) -> None:
        super().__init__('payload_conflict', reason, required_action, status_code=409)


class GroupPayloadTooLargeError(GroupChannelError):
    """群消息正文超出中间件字节上限。"""

    def __init__(
        self,
        reason: str = '群消息正文长度超出平台字节上限，未发出。',
        required_action: str = '请精简正文长度后重试。',
    ) -> None:
        super().__init__('payload_too_large', reason, required_action, status_code=413)


class GroupInvalidArgumentError(GroupChannelError):
    """群消息参数未通过业务或服务端校验（如 @ 了非群成员或自己）。"""

    def __init__(
        self,
        reason: str,
        required_action: str = '请调用 `list_my_groups` 核对群成员列表与参数后重试。',
        *,
        status_code: int | None = 422,
    ) -> None:
        super().__init__('invalid_arguments', reason, required_action, status_code=status_code)


class GroupRateLimitedError(GroupChannelError):
    """请求触发中间件限流（429）。"""

    def __init__(
        self,
        retry_after_seconds: float | None = None,
        *,
        reason: str | None = None,
    ) -> None:
        self.retry_after_seconds = retry_after_seconds
        wait_hint = (
            f'请在约 {int(retry_after_seconds) if retry_after_seconds >= 1 else retry_after_seconds:.1f} 秒后再试。'
            if retry_after_seconds is not None and retry_after_seconds > 0
            else '请稍后再试，避免高频连续调用。'
        )
        super().__init__(
            'rate_limited',
            reason or f'群聊接口请求过于频繁，已被限流。{wait_hint}',
            wait_hint,
            status_code=429,
        )


class GroupTransportError(GroupChannelError):
    """中间件群通道网络超时或服务暂时不可达。"""

    def __init__(
        self,
        reason: str = '跨平台群聊中间件暂时不可用或网络超时。',
        required_action: str = '请稍后重试，或诚实说明群消息发送暂未成功。',
        *,
        status_code: int | None = 503,
    ) -> None:
        super().__init__('transport_error', reason, required_action, status_code=status_code)


__all__ = [
    'AgentGroupEventType',
    'AgentGroupMemberRole',
    'AgentGroupMemberSnapshot',
    'AgentGroupMessageType',
    'AgentGroupRoomStatus',
    'AgentGroupRoomType',
    'AgentGroupSender',
    'AgentGroupSenderType',
    'BrainGroupDirection',
    'BrainGroupInboxStatus',
    'BrainGroupMessageRecord',
    'BrainGroupRoomRecord',
    'BrainGroupStorageUnavailableError',
    'GroupAuthError',
    'GroupChannelError',
    'GroupIncomingMessage',
    'GroupInvalidArgumentError',
    'GroupMembershipForbiddenError',
    'GroupMutedError',
    'GroupPayloadConflictError',
    'GroupPayloadTooLargeError',
    'GroupQuotedMessage',
    'GroupRateLimitedError',
    'GroupRoomDissolvedError',
    'GroupRoomNotFoundError',
    'GroupTransportError',
]
