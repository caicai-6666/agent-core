"""middleware-service `agent-group` 多群协作 HTTP 客户端与协议模型。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
from typing import Literal

import httpx
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, SecretStr, StrictStr, field_validator, model_validator

from .models import (
    AgentGroupEventType,
    AgentGroupMemberSnapshot,
    AgentGroupMessageType,
    AgentGroupRoomStatus,
    AgentGroupRoomType,
    AgentGroupSender,
    AgentGroupSenderType,
    GroupAuthError,
    GroupChannelError,
    GroupInvalidArgumentError,
    GroupMembershipForbiddenError,
    GroupMutedError,
    GroupPayloadConflictError,
    GroupPayloadTooLargeError,
    GroupRateLimitedError,
    GroupRoomDissolvedError,
    GroupRoomNotFoundError,
    GroupTransportError,
)

logger = logging.getLogger(__name__)

AGENT_GROUP_MAX_CONTENT_BYTES = 65536


class AgentGroupRoomSnapshot(BaseModel):
    """中间件返回的协作群详情快照。"""

    model_config = ConfigDict(frozen=True, extra='ignore')

    room_id: StrictStr = Field(min_length=1, max_length=64)
    room_type: AgentGroupRoomType
    name: StrictStr = Field(min_length=1, max_length=128)
    description: StrictStr = Field(default='', max_length=512)
    status: AgentGroupRoomStatus
    members: list[AgentGroupMemberSnapshot] = Field(default_factory=list)
    latest_seq: int = Field(default=0, ge=0, strict=True)
    cursor_seq: int | None = Field(default=None, ge=0, strict=True)
    unread_count: int = Field(default=0, ge=0, strict=True)
    self_muted: bool = False
    consecutive_agent_mentions: int = Field(default=0, ge=0, strict=True)
    created_at: AwareDatetime
    updated_at: AwareDatetime
    dissolved_at: AwareDatetime | None = None


AgentGroupRoomSummary = AgentGroupRoomSnapshot


class AgentGroupListRoomsResponse(BaseModel):
    """`GET /middleware-service/api/agent-group/rooms` 响应体。"""

    model_config = ConfigDict(frozen=True, extra='ignore')

    platform_code: StrictStr = Field(min_length=1, max_length=64)
    rooms: list[AgentGroupRoomSnapshot] = Field(default_factory=list)


class AgentGroupPublishRequest(BaseModel):
    """`POST /middleware-service/api/agent-group/messages/publish` 请求体（业务侧固定 mention_all=False, sender=None）。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    room_id: StrictStr = Field(min_length=1, max_length=64)
    message_id: StrictStr = Field(min_length=1, max_length=128)
    content: StrictStr = Field(min_length=1)
    mentions: list[StrictStr] = Field(default_factory=list)
    mention_all: Literal[False] = False
    reply_to_message_id: StrictStr | None = Field(default=None, max_length=128)
    sent_at: AwareDatetime
    sender: None = None

    @field_validator('sent_at', mode='before')
    @classmethod
    def _reject_numeric_timestamp(cls, value: object) -> object:
        if isinstance(value, (int, float, bool)):
            raise ValueError('sent_at 必须为带时区的 ISO-8601 时间字符串或 AwareDatetime')
        return value

    @field_validator('room_id', 'message_id', 'content')
    @classmethod
    def _validate_required_non_blank(cls, value: str, info) -> str:
        if not value.strip():
            raise ValueError(f'{info.field_name} 不能为空白')
        return value

    @field_validator('mentions')
    @classmethod
    def _normalize_mentions(cls, items: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in items:
            token = item.strip()
            if not token or token in seen:
                continue
            seen.add(token)
            cleaned.append(token)
        return cleaned


class AgentGroupPublishResponse(BaseModel):
    """`POST /middleware-service/api/agent-group/messages/publish` 响应体。"""

    model_config = ConfigDict(frozen=True, extra='ignore')

    room_id: StrictStr = Field(min_length=1, max_length=64)
    message_id: StrictStr = Field(min_length=1, max_length=128)
    seq: int = Field(ge=1, strict=True)
    sender_platform_code: StrictStr = Field(min_length=1, max_length=64)
    sender_platform_name: StrictStr = Field(default='', max_length=128)
    mentions: list[StrictStr] = Field(default_factory=list)
    mention_all: bool = False
    wakeup_suppressed: bool = False
    duplicate: bool = False
    created_at: AwareDatetime


class AgentGroupDeliveredMessage(BaseModel):
    """`agent-group/messages/pull` 单条投递消息（已逐字段对齐 middleware-service）。"""

    model_config = ConfigDict(frozen=True, extra='ignore')

    room_id: StrictStr = Field(min_length=1, max_length=64)
    room_name: StrictStr = Field(min_length=1, max_length=128)
    room_type: AgentGroupRoomType
    room_status: AgentGroupRoomStatus
    seq: int = Field(ge=0, strict=True)
    message_id: StrictStr = Field(min_length=1, max_length=128)
    message_type: AgentGroupMessageType
    event_type: AgentGroupEventType | None = None
    sender_platform_code: StrictStr = Field(min_length=1, max_length=64)
    sender_platform_name: StrictStr = Field(min_length=1, max_length=128)
    sender_type: AgentGroupSenderType
    sender: AgentGroupSender | None = None
    content: StrictStr
    mentions: list[StrictStr] = Field(default_factory=list)
    mention_all: bool = False
    reply_to_message_id: StrictStr | None = Field(default=None, max_length=128)
    wakeup_suppressed: bool = False
    is_mentioned: bool = False
    should_wake: bool = False
    sent_at: AwareDatetime
    created_at: AwareDatetime


class AgentGroupTrimmedNotice(BaseModel):
    """服务端流保留窗口裁剪通知。"""

    model_config = ConfigDict(frozen=True, extra='ignore')

    room_id: StrictStr = Field(min_length=1, max_length=64)
    previous_cursor_seq: int = Field(ge=0, strict=True)
    first_available_seq: int = Field(ge=0, strict=True)
    skipped_count: int = Field(ge=0, strict=True)


class AgentGroupPullResponse(BaseModel):
    """`POST /middleware-service/api/agent-group/messages/pull` 响应体。"""

    model_config = ConfigDict(frozen=True, extra='ignore')

    messages: list[AgentGroupDeliveredMessage] = Field(default_factory=list)
    ack_cursors: dict[StrictStr, int] = Field(default_factory=dict)
    has_more: bool = False
    trimmed_rooms: list[AgentGroupTrimmedNotice] = Field(default_factory=list)


class AgentGroupAckResult(BaseModel):
    """单个群游标确认结果（严格对齐 middleware-service RoomCursorAdvanceResult）。"""

    model_config = ConfigDict(frozen=True, extra='ignore')

    room_id: StrictStr = Field(min_length=1, max_length=64)
    previous_cursor_seq: int = Field(ge=0, strict=True)
    current_cursor_seq: int = Field(ge=0, strict=True)
    advanced: bool = False


class AgentGroupAckResponse(BaseModel):
    """`POST /middleware-service/api/agent-group/messages/ack` 响应体。"""

    model_config = ConfigDict(frozen=True, extra='ignore')

    results: list[AgentGroupAckResult] = Field(default_factory=list)


def _extract_error_detail(response: httpx.Response) -> tuple[str, str]:
    """安全提取中间件 HTTP 错误中的短错误码与可读描述（不记录敏感正文）。"""
    err_code = ''
    detail = ''
    try:
        payload = response.json()
    except Exception:
        return '', ''
    if isinstance(payload, dict):
        raw_detail = payload.get('detail')
        if isinstance(raw_detail, dict):
            err_code = str(raw_detail.get('code') or raw_detail.get('error_code') or '').strip()
            detail = str(raw_detail.get('message') or raw_detail.get('detail') or '').strip()
        elif isinstance(raw_detail, str):
            detail = raw_detail.strip()
        if not err_code:
            err_code = str(payload.get('code') or payload.get('error_code') or '').strip()
        if not detail:
            detail = str(payload.get('message') or '').strip()
    return err_code, detail


def _parse_retry_after(raw: str | None) -> float | None:
    if not raw or not raw.strip():
        return None
    try:
        val = float(raw.strip())
    except ValueError:
        return None
    return val if val >= 0 else None


def map_group_http_error(response: httpx.Response) -> GroupChannelError:
    """将中间件 HTTP 状态码映射为结构化群聊领域异常，不泄露 token 或未授权细节。"""
    status = response.status_code
    err_code, detail = _extract_error_detail(response)
    lowered = f'{err_code} {detail}'.lower()

    if status == 401:
        return GroupAuthError()
    if status == 403:
        if 'mute' in lowered or '禁言' in detail:
            return GroupMutedError(reason=detail or '当前应用在该协作群已被管理员禁言，无法发送消息。')
        return GroupMembershipForbiddenError(reason=detail or '当前应用不是该协作群成员或无权操作该群。')
    if status == 404:
        return GroupRoomNotFoundError(reason=detail or '目标协作群不存在。')
    if status == 409:
        if 'dissolv' in lowered or '解散' in detail:
            return GroupRoomDissolvedError(reason=detail or '该协作群已解散，禁止继续向该群发送新消息。')
        return GroupPayloadConflictError(reason=detail or '相同消息标识提交了不同的群消息内容，被中间件拒绝。')
    if status == 413:
        return GroupPayloadTooLargeError(reason=detail or '群消息正文长度超出平台字节上限，未发出。')
    if status == 422:
        return GroupInvalidArgumentError(
            reason=detail or '群聊参数校验未通过（例如 @ 了非群成员或当前应用自身）。',
            required_action='请核对 `room_id`、`mentions` 及正文内容后重试。',
            status_code=422,
        )
    if status == 429:
        retry_after = _parse_retry_after(response.headers.get('Retry-After'))
        return GroupRateLimitedError(retry_after_seconds=retry_after)
    return GroupTransportError(
        reason=f'跨平台群聊中间件返回服务异常（HTTP {status}）。',
        status_code=status,
    )


class AgentGroupMiddlewareClient:
    """`middleware-service` `/agent-group/*` 异步 HTTP 客户端；严禁在日志中记录 token 或正文。"""

    def __init__(self, base_url: str, *, timeout_seconds: float = 40.0, transport=None) -> None:
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip('/') + '/',
            timeout=timeout_seconds,
            limits=httpx.Limits(keepalive_expiry=3.0),
            follow_redirects=False,
            trust_env=False,
            transport=transport,
        )

    async def close(self) -> None:
        await self._http.aclose()

    async def _request(
        self,
        method: str,
        path: str,
        *,
        token: SecretStr,
        retry_on_stale_connection: bool = False,
        **kwargs,
    ) -> httpx.Response:
        # 对幂等读/游标同步接口，遇到对端提前关闭空闲 Keep-Alive 连接导致的 ReadError/RemoteProtocolError 时自动重试 1 次。
        max_attempts = 2 if retry_on_stale_connection else 1
        response: httpx.Response | None = None
        for attempt in range(max_attempts):
            try:
                response = await self._http.request(
                    method,
                    path,
                    headers={'Authorization': f'Bearer {token.get_secret_value()}'},
                    **kwargs,
                )
                break
            except (httpx.ReadError, httpx.RemoteProtocolError) as exc:
                if attempt + 1 < max_attempts:
                    continue
                logger.warning('群通道 HTTP 传输异常：method=%s path=%s error_type=%s', method, path, type(exc).__name__)
                raise GroupTransportError('群聊中间件网络请求失败。') from exc
            except httpx.TimeoutException as exc:
                logger.warning('群通道 HTTP 请求超时：method=%s path=%s', method, path)
                raise GroupTransportError('群聊中间件请求超时。') from exc
            except httpx.HTTPError as exc:
                logger.warning('群通道 HTTP 传输异常：method=%s path=%s error_type=%s', method, path, type(exc).__name__)
                raise GroupTransportError('群聊中间件网络请求失败。') from exc

        assert response is not None
        if response.status_code >= 400:
            raise map_group_http_error(response)
        return response

    async def list_rooms(
        self,
        *,
        token: SecretStr,
        include_dissolved: bool = False,
    ) -> AgentGroupListRoomsResponse:
        """查询当前应用所在全部跨平台协作群清单及成员快照。"""
        response = await self._request(
            'GET',
            'middleware-service/api/agent-group/rooms',
            token=token,
            retry_on_stale_connection=True,
            params={'include_dissolved': 'true' if include_dissolved else 'false'},
        )
        if response.status_code != 200:
            raise GroupTransportError(f'群清单接口返回意外状态码：{response.status_code}', status_code=response.status_code)
        return AgentGroupListRoomsResponse.model_validate(response.json())

    async def publish_message(
        self,
        *,
        token: SecretStr,
        payload: AgentGroupPublishRequest,
    ) -> AgentGroupPublishResponse:
        """向指定跨平台协作群发布纯 Markdown 消息。"""
        response = await self._request(
            'POST',
            'middleware-service/api/agent-group/messages/publish',
            token=token,
            json=payload.model_dump(mode='json'),
        )
        if response.status_code not in (200, 201):
            raise GroupTransportError(f'群消息发布接口返回意外状态码：{response.status_code}', status_code=response.status_code)
        result = AgentGroupPublishResponse.model_validate(response.json())
        if result.message_id != payload.message_id or result.room_id != payload.room_id:
            raise GroupTransportError('中间件返回的群消息回执与请求 room_id/message_id 不一致')
        return result

    async def pull_messages(
        self,
        *,
        token: SecretStr,
        limit: int = 20,
        room_ids: Sequence[str] | None = None,
    ) -> AgentGroupPullResponse | None:
        """增量拉取未确认群消息（`204` 返回 `None`；传 `room_ids` 时仅拉取指定群）。"""
        body: dict[str, object] = {'limit': int(limit)}
        if room_ids is not None:
            body['room_ids'] = [rid for rid in room_ids if rid]
        response = await self._request(
            'POST',
            'middleware-service/api/agent-group/messages/pull',
            token=token,
            retry_on_stale_connection=True,
            json=body,
        )
        if response.status_code == 204:
            return None
        if response.status_code != 200:
            raise GroupTransportError(f'群消息拉取接口返回意外状态码：{response.status_code}', status_code=response.status_code)
        return AgentGroupPullResponse.model_validate(response.json())

    async def ack_messages(
        self,
        *,
        token: SecretStr,
        cursors: Mapping[str, int],
    ) -> AgentGroupAckResponse:
        """按 `{room_id: cursor_seq}` 推进中间件服务端消费游标。"""
        response = await self._request(
            'POST',
            'middleware-service/api/agent-group/messages/ack',
            token=token,
            retry_on_stale_connection=True,
            json={'cursors': {str(k): int(v) for k, v in cursors.items()}},
        )
        if response.status_code != 200:
            raise GroupTransportError(f'群消息确认接口返回意外状态码：{response.status_code}', status_code=response.status_code)
        return AgentGroupAckResponse.model_validate(response.json())


__all__ = [
    'AGENT_GROUP_MAX_CONTENT_BYTES',
    'AgentGroupAckResponse',
    'AgentGroupAckResult',
    'AgentGroupDeliveredMessage',
    'AgentGroupListRoomsResponse',
    'AgentGroupMiddlewareClient',
    'AgentGroupPublishRequest',
    'AgentGroupPublishResponse',
    'AgentGroupPullResponse',
    'AgentGroupRoomSnapshot',
    'AgentGroupRoomSummary',
    'AgentGroupTrimmedNotice',
    'map_group_http_error',
]
