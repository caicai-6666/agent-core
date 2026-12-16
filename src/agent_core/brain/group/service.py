"""主 Agent 跨平台多群协作通道服务、双优先级持久化收件箱与极速单群同步。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
import inspect
import logging
import threading
import time
from typing import Any, Protocol
from uuid import uuid4

from ..channel.middleware import MiddlewareTokenProvider
from ..config import BrainGroupChannelConfig, MiddlewareClientConfig
from .middleware import (
    AGENT_GROUP_MAX_CONTENT_BYTES,
    AgentGroupMiddlewareClient,
    AgentGroupPublishRequest,
    AgentGroupRoomSnapshot,
)
from .models import (
    AgentGroupMemberSnapshot,
    BrainGroupMessageRecord,
    BrainGroupRoomRecord,
    GroupAuthError,
    GroupChannelError,
    GroupIncomingMessage,
    GroupInvalidArgumentError,
    GroupMembershipForbiddenError,
    GroupMutedError,
    GroupPayloadTooLargeError,
    GroupQuotedMessage,
    GroupRoomDissolvedError,
    GroupRoomNotFoundError,
    AgentGroupSender,
)
from .repository import BrainGroupChannelRepository

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class GroupInboxSource(Protocol):
    """主 Agent 群聊收件箱抽象协议（区分高优唤醒未读与全量未读）。"""

    def peek_wakeup_unread(self) -> tuple[GroupIncomingMessage, ...]: ...

    def peek_all_unread(self, *, room_id: str | None = None) -> tuple[GroupIncomingMessage, ...]: ...

    async def consume_unread(self, *, room_id: str | None = None) -> tuple[GroupIncomingMessage, ...]: ...

    async def requeue(self, message_ids: Sequence[str]) -> int: ...


class InMemoryGroupInbox:
    """进程内线程安全群聊收件箱（便于单测、独立守卫验证及非数据库环境联调）。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._pending: list[GroupIncomingMessage] = []
        self._seen_ids: set[str] = set()
        self._consumed_by_id: dict[str, GroupIncomingMessage] = {}

    def enqueue(self, *messages: GroupIncomingMessage) -> int:
        added = 0
        with self._lock:
            for msg in messages:
                if msg.message_id in self._seen_ids:
                    continue
                self._seen_ids.add(msg.message_id)
                self._pending.append(msg)
                added += 1
            if added:
                self._pending.sort(key=lambda item: (item.sent_at, item.seq, item.message_id))
        return added

    def peek_wakeup_unread(self) -> tuple[GroupIncomingMessage, ...]:
        with self._lock:
            return tuple(msg for msg in self._pending if msg.should_wake)

    def peek_all_unread(self, *, room_id: str | None = None) -> tuple[GroupIncomingMessage, ...]:
        with self._lock:
            if room_id is None:
                return tuple(self._pending)
            return tuple(msg for msg in self._pending if msg.room_id == room_id)

    async def consume_unread(self, *, room_id: str | None = None) -> tuple[GroupIncomingMessage, ...]:
        with self._lock:
            if not self._pending:
                return ()
            if room_id is None:
                batch = tuple(self._pending)
                self._pending.clear()
            else:
                batch = tuple(msg for msg in self._pending if msg.room_id == room_id)
                self._pending = [msg for msg in self._pending if msg.room_id != room_id]
            for msg in batch:
                self._consumed_by_id[msg.message_id] = msg
            return batch

    async def requeue(self, message_ids: Sequence[str]) -> int:
        if not message_ids:
            return 0
        with self._lock:
            pending_ids = {msg.message_id for msg in self._pending}
            restored = 0
            for message_id in message_ids:
                if message_id in pending_ids:
                    continue
                msg = self._consumed_by_id.pop(message_id, None)
                if msg is not None:
                    self._pending.append(msg)
                    pending_ids.add(message_id)
                    restored += 1
            if restored:
                self._pending.sort(key=lambda item: (item.sent_at, item.seq, item.message_id))
            return restored


def _to_quoted_view(rec: BrainGroupMessageRecord) -> GroupQuotedMessage:
    return GroupQuotedMessage(
        message_id=rec.message_id,
        seq=rec.seq,
        sender_platform_code=rec.sender_platform_code,
        sender_platform_name=rec.sender_platform_name,
        sender_type=rec.sender_type,
        sender_username=rec.sender_username,
        sent_at=rec.sent_at,
        content=rec.content,
    )


async def _enrich_group_messages(
    repo: BrainGroupChannelRepository,
    records: Sequence[BrainGroupMessageRecord],
    *,
    rooms_cache: dict[str, BrainGroupRoomRecord] | None = None,
) -> tuple[GroupIncomingMessage, ...]:
    if not records:
        return ()

    room_map = dict(rooms_cache or {})
    missing_room_ids = {rec.room_id for rec in records if rec.room_id not in room_map}
    if missing_room_ids:
        all_rooms = await repo.list_rooms(include_dissolved=True, include_non_member=True)
        for room in all_rooms:
            room_map[room.room_id] = room

    quote_ids = [rec.reply_to_message_id for rec in records if rec.reply_to_message_id]
    quote_map = await repo.get_messages_by_ids(quote_ids) if quote_ids else {}

    enriched: list[GroupIncomingMessage] = []
    for rec in records:
        room = room_map.get(rec.room_id)
        sender = (
            AgentGroupSender(userid=rec.sender_userid, username=rec.sender_username)
            if rec.sender_userid and rec.sender_username
            else None
        )
        quoted = quote_map.get(rec.reply_to_message_id) if rec.reply_to_message_id else None
        # 同群引用防越权：仅展开同属于 `rec.room_id` 的历史消息摘要。
        reply_to = _to_quoted_view(quoted) if quoted is not None and quoted.room_id == rec.room_id else None
        enriched.append(
            GroupIncomingMessage(
                message_id=rec.message_id,
                room_id=rec.room_id,
                room_name=room.name if room is not None else rec.room_id,
                room_type=room.room_type if room is not None else ('default_all' if rec.room_id == 'lobby' else 'custom'),
                room_status=room.status if room is not None else 'active',
                seq=rec.seq,
                message_type=rec.message_type,
                event_type=rec.event_type,
                sender_platform_code=rec.sender_platform_code,
                sender_platform_name=rec.sender_platform_name,
                sender_type=rec.sender_type,
                sender=sender,
                content=rec.content,
                mentions=rec.mentions,
                mention_all=rec.mention_all,
                reply_to=reply_to,
                wakeup_suppressed=rec.wakeup_suppressed,
                is_mentioned=rec.is_mentioned,
                should_wake=rec.should_wake,
                sent_at=rec.sent_at,
            )
        )
    return tuple(enriched)


class PersistentGroupInbox:
    """衔接数据库 `brain_group_messages` 持久化未读状态与内存实时队列快照。"""

    def __init__(self, repository: BrainGroupChannelRepository) -> None:
        self._repo = repository
        self._lock = threading.RLock()
        self._pending: list[GroupIncomingMessage] = []
        self._pending_by_id: dict[str, GroupIncomingMessage] = {}
        self._consumed_by_id: dict[str, GroupIncomingMessage] = {}

    def peek_wakeup_unread(self) -> tuple[GroupIncomingMessage, ...]:
        with self._lock:
            return tuple(msg for msg in self._pending if msg.should_wake)

    def peek_all_unread(self, *, room_id: str | None = None) -> tuple[GroupIncomingMessage, ...]:
        with self._lock:
            if room_id is None:
                return tuple(self._pending)
            return tuple(msg for msg in self._pending if msg.room_id == room_id)

    def append_loaded(self, messages: Sequence[GroupIncomingMessage]) -> int:
        added = 0
        with self._lock:
            for msg in messages:
                if msg.message_id in self._pending_by_id or msg.message_id in self._consumed_by_id:
                    continue
                self._pending_by_id[msg.message_id] = msg
                self._pending.append(msg)
                added += 1
            if added:
                self._pending.sort(key=lambda item: (item.sent_at, item.seq, item.message_id))
        return added

    async def sync_from_repository(self) -> tuple[int, int]:
        """从仓储加载全部 `unread` 群消息并刷新内存视图，返回 `(wakeup_count, total_count)`。"""
        records = await self._repo.list_unread_inbound(limit=1000)
        enriched = await _enrich_group_messages(self._repo, records)
        with self._lock:
            self._pending = list(enriched)
            self._pending.sort(key=lambda item: (item.sent_at, item.seq, item.message_id))
            self._pending_by_id = {msg.message_id: msg for msg in self._pending}
            for mid in self._pending_by_id:
                self._consumed_by_id.pop(mid, None)
            wakeup = sum(1 for msg in self._pending if msg.should_wake)
            return wakeup, len(self._pending)

    async def consume_unread(self, *, room_id: str | None = None) -> tuple[GroupIncomingMessage, ...]:
        consumed_records = await self._repo.consume_unread_inbound(room_id=room_id, limit=200)
        if not consumed_records:
            # 清理内存里可能残留但库内已被外部消费的条目。
            if room_id is None:
                with self._lock:
                    self._pending.clear()
                    self._pending_by_id.clear()
            else:
                with self._lock:
                    self._pending = [msg for msg in self._pending if msg.room_id != room_id]
                    self._pending_by_id = {msg.message_id: msg for msg in self._pending}
            return ()

        enriched_fresh = await _enrich_group_messages(self._repo, consumed_records)
        with self._lock:
            result: list[GroupIncomingMessage] = []
            consumed_ids: set[str] = set()
            for item in enriched_fresh:
                existing = self._pending_by_id.pop(item.message_id, None)
                chosen = existing if existing is not None else item
                self._consumed_by_id[chosen.message_id] = chosen
                result.append(chosen)
                consumed_ids.add(chosen.message_id)
            self._pending = [msg for msg in self._pending if msg.message_id not in consumed_ids]
            result.sort(key=lambda item: (item.sent_at, item.seq, item.message_id))
            return tuple(result)

    async def requeue(self, message_ids: Sequence[str]) -> int:
        ids = [mid for mid in message_ids if mid]
        if not ids:
            return 0
        count = await self._repo.requeue_inbound_messages(ids)
        with self._lock:
            restored = 0
            for mid in ids:
                if mid in self._pending_by_id:
                    continue
                msg = self._consumed_by_id.pop(mid, None)
                if msg is not None:
                    self._pending_by_id[mid] = msg
                    self._pending.append(msg)
                    restored += 1
            if restored:
                self._pending.sort(key=lambda item: (item.sent_at, item.seq, item.message_id))
        return count


@dataclass(frozen=True, slots=True)
class BrainGroupSyncSummary:
    """单次群消息聚合拉取摘要。"""

    pulled: int = 0
    saved: int = 0
    wakeup_saved: int = 0
    trimmed_count: int = 0


@dataclass(frozen=True, slots=True)
class GroupRoomView:
    """面向 `list_my_groups` 工具的群详情与当前未读计数视图。"""

    room: BrainGroupRoomRecord
    unread_count: int


@dataclass(frozen=True, slots=True)
class GroupHistoryView:
    """面向 `list_group_history` 工具的本地归档分页视图。"""

    room_id: str
    room_name: str
    room_status: str
    messages: tuple[BrainGroupMessageRecord, ...]


@dataclass(frozen=True, slots=True)
class GroupSendResult:
    """面向 `send_group_message` 工具的结构化发送/暂缓回执。"""

    sent: bool
    deferred: bool
    room_id: str
    room_name: str
    message_id: str | None = None
    seq: int | None = None
    mentions: tuple[str, ...] = ()
    wakeup_suppressed: bool = False
    duplicate: bool = False
    created_at: datetime | None = None
    pending_messages: tuple[GroupIncomingMessage, ...] = ()


def _snapshot_to_room_record(snap: AgentGroupRoomSnapshot, *, synced_at: datetime) -> BrainGroupRoomRecord:
    return BrainGroupRoomRecord(
        room_id=snap.room_id,
        room_type=snap.room_type,
        name=snap.name,
        description=snap.description,
        status=snap.status,
        members=tuple(
            AgentGroupMemberSnapshot(
                platform_code=m.platform_code,
                name=m.name,
                description=m.description,
                role=m.role,
                muted=m.muted,
            )
            for m in snap.members
        ),
        latest_seq=snap.latest_seq,
        cursor_seq=snap.cursor_seq or 0,
        self_muted=snap.self_muted,
        consecutive_agent_mentions=snap.consecutive_agent_mentions,
        is_member=True,
        created_at=snap.created_at,
        updated_at=snap.updated_at,
        dissolved_at=snap.dissolved_at,
        synced_at=synced_at,
    )


class BrainGroupChannelService:
    """应用大脑多群协作总控服务：后台聚合拉取、群清单同步、发前单群同步与受控发言。"""

    def __init__(
        self,
        *,
        repository: BrainGroupChannelRepository,
        session: MiddlewareTokenProvider,
        middleware_config: MiddlewareClientConfig,
        group_config: BrainGroupChannelConfig,
        client: AgentGroupMiddlewareClient | None = None,
        on_wakeup_inbound: Callable[[], Any] | None = None,
    ) -> None:
        self._repo = repository
        self._session = session
        self._middleware_config = middleware_config
        self._group_config = group_config
        self._owns_client = client is None
        if client is not None:
            self._client: AgentGroupMiddlewareClient | None = client
        elif middleware_config.base_url is not None:
            self._client = AgentGroupMiddlewareClient(
                str(middleware_config.base_url),
                timeout_seconds=middleware_config.request_timeout_seconds,
            )
        else:
            self._client = None
        self._on_wakeup_inbound = on_wakeup_inbound
        self._inbox = PersistentGroupInbox(repository)

        self._outbound_sent_count = 0
        self._sync_once_lock = asyncio.Lock()
        self._room_locks: dict[str, asyncio.Lock] = {}
        self._poll_task: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def inbox(self) -> PersistentGroupInbox:
        return self._inbox

    @property
    def outbound_sent_count(self) -> int:
        return self._outbound_sent_count

    @property
    def platform_code(self) -> str:
        return self._middleware_config.platform_code

    @property
    def config(self) -> BrainGroupChannelConfig:
        return self._group_config

    def _get_room_lock(self, room_id: str) -> asyncio.Lock:
        lock = self._room_locks.get(room_id)
        if lock is None:
            lock = asyncio.Lock()
            self._room_locks[room_id] = lock
        return lock

    def _ensure_client(self) -> AgentGroupMiddlewareClient:
        if self._client is None:
            raise GroupChannelError(
                'channel_not_configured',
                '当前未配置跨平台群聊中间件客户端。',
                required_action='请检查 MiddlewareClientConfig.base_url 与密钥配置。',
            )
        return self._client

    def _require_token(self):
        token = self._session.get_access_token()
        if token is None or not token.get_secret_value().strip():
            raise GroupAuthError()
        return token

    async def _notify_wakeup_if_needed(self) -> None:
        if self._on_wakeup_inbound is None:
            return
        try:
            res = self._on_wakeup_inbound()
            if inspect.isawaitable(res):
                await res
        except Exception as exc:
            logger.warning('触发群聊强唤醒回调异常：error_type=%s', type(exc).__name__)

    async def sync_rooms(self, *, include_dissolved: bool = True) -> tuple[BrainGroupRoomRecord, ...]:
        """从中间件拉取并刷新全量群清单与成员快照，自动将退出群标为 `is_member=False`。"""
        client = self._ensure_client()
        token = self._require_token()
        try:
            async with asyncio.timeout(self._middleware_config.request_timeout_seconds):
                resp = await client.list_rooms(token=token, include_dissolved=include_dissolved)
        except GroupAuthError:
            self._session.invalidate_access_token(token)
            raise

        now = _utc_now()
        records = tuple(_snapshot_to_room_record(item, synced_at=now) for item in resp.rooms)
        await self._repo.upsert_rooms(records, mark_missing_non_member=True)
        return records

    async def _persist_and_ack_pull(
        self,
        resp: Any,
    ) -> tuple[int, int, int]:
        """保存拉取到的群消息并确认游标；返回 `(pulled, saved, wakeup_saved)`。"""
        for notice in resp.trimmed_rooms:
            logger.warning(
                '群聊流保留窗口发生裁剪：room_id=%s prev=%s first=%s skipped=%s',
                notice.room_id,
                notice.previous_cursor_seq,
                notice.first_available_seq,
                notice.skipped_count,
            )

        if not resp.messages:
            if resp.ack_cursors:
                token = self._require_token()
                client = self._ensure_client()
                try:
                    async with asyncio.timeout(self._middleware_config.request_timeout_seconds):
                        await client.ack_messages(token=token, cursors=resp.ack_cursors)
                except GroupAuthError:
                    self._session.invalidate_access_token(token)
                    raise
            return 0, 0, 0

        existing_rooms = {
            room.room_id: room
            for room in await self._repo.list_rooms(include_dissolved=True, include_non_member=True)
        }
        need_room_refresh = False
        to_insert: list[BrainGroupMessageRecord] = []
        for msg in resp.messages:
            if msg.message_type == 'system_event' or msg.room_id not in existing_rooms:
                need_room_refresh = True
            to_insert.append(
                BrainGroupMessageRecord(
                    message_id=msg.message_id,
                    room_id=msg.room_id,
                    seq=msg.seq,
                    direction='inbound',
                    message_type=msg.message_type,
                    event_type=msg.event_type,
                    sender_platform_code=msg.sender_platform_code,
                    sender_platform_name=msg.sender_platform_name,
                    sender_type=msg.sender_type,
                    sender_userid=msg.sender.userid if msg.sender is not None else None,
                    sender_username=msg.sender.username if msg.sender is not None else None,
                    content=msg.content,
                    mentions=tuple(msg.mentions),
                    mention_all=msg.mention_all,
                    reply_to_message_id=msg.reply_to_message_id,
                    wakeup_suppressed=msg.wakeup_suppressed,
                    is_mentioned=msg.is_mentioned,
                    should_wake=msg.should_wake,
                    inbox_status='unread',
                    sent_at=msg.sent_at,
                    created_at=msg.created_at,
                )
            )

        inserted = await self._repo.save_inbound_batch(to_insert)

        # 本地事务成功后再推进服务端 ack 游标，保证崩溃后可无丢重新拉取。
        if resp.ack_cursors:
            token = self._require_token()
            client = self._ensure_client()
            try:
                async with asyncio.timeout(self._middleware_config.request_timeout_seconds):
                    await client.ack_messages(token=token, cursors=resp.ack_cursors)
            except GroupAuthError:
                self._session.invalidate_access_token(token)
                raise

        if need_room_refresh:
            with suppress(Exception):
                await self.sync_rooms(include_dissolved=True)

        enriched = await _enrich_group_messages(self._repo, inserted)
        self._inbox.append_loaded(enriched)
        wakeup_saved = sum(1 for item in enriched if item.should_wake)
        return len(resp.messages), len(inserted), wakeup_saved

    async def sync_once(self, *, max_pages: int = 10) -> BrainGroupSyncSummary:
        """聚合拉取全群增量消息；仅在存在 `should_wake=True` 新入库消息时主动唤醒主 Agent。"""
        async with self._sync_once_lock:
            client = self._ensure_client()
            pulled_total = 0
            saved_total = 0
            wakeup_total = 0
            trimmed_total = 0

            for _ in range(max(1, max_pages)):
                token = self._require_token()
                try:
                    async with asyncio.timeout(self._middleware_config.request_timeout_seconds):
                        resp = await client.pull_messages(token=token, limit=self._group_config.max_batch)
                except GroupAuthError:
                    self._session.invalidate_access_token(token)
                    raise
                if resp is None:
                    break

                trimmed_total += len(resp.trimmed_rooms)
                pulled, saved, wakeup_saved = await self._persist_and_ack_pull(resp)
                pulled_total += pulled
                saved_total += saved
                wakeup_total += wakeup_saved
                if not resp.has_more:
                    break

            if wakeup_total > 0:
                await self._notify_wakeup_if_needed()

            return BrainGroupSyncSummary(
                pulled=pulled_total,
                saved=saved_total,
                wakeup_saved=wakeup_total,
                trimmed_count=trimmed_total,
            )

    async def sync_room_once(self, room_id: str) -> int:
        """极速定向拉取单个群最新消息（供发前门禁使用）；中间件抖动时降级返回 0。"""
        clean_id = room_id.strip()
        if not clean_id:
            return 0
        lock = self._get_room_lock(clean_id)
        async with lock:
            client = self._ensure_client()
            saved_total = 0
            try:
                for _ in range(5):
                    token = self._require_token()
                    async with asyncio.timeout(self._middleware_config.request_timeout_seconds):
                        resp = await client.pull_messages(
                            token=token,
                            limit=self._group_config.max_batch,
                            room_ids=[clean_id],
                        )
                    if resp is None:
                        break
                    _, saved, _ = await self._persist_and_ack_pull(resp)
                    saved_total += saved
                    if not resp.has_more:
                        break
            except GroupAuthError:
                token = self._session.get_access_token()
                if token is not None:
                    self._session.invalidate_access_token(token)
                logger.warning('发前单群同步会话凭证失效，降级检查本地未读：room_id=%s', clean_id)
                return saved_total
            except (GroupChannelError, TimeoutError, Exception) as exc:
                logger.warning(
                    '发前单群同步降级（改用本地未读）：room_id=%s error_type=%s',
                    clean_id,
                    type(exc).__name__,
                )
                return saved_total
            return saved_total

    async def list_my_groups(self, *, include_dissolved: bool = False) -> tuple[GroupRoomView, ...]:
        """返回本地群列表及各群当前未读计数；冷库无数据时尽力向中间件补拉一次。"""
        rooms = await self._repo.list_rooms(include_dissolved=include_dissolved)
        if not rooms and self._session.get_access_token() is not None and self._client is not None:
            with suppress(Exception):
                await self.sync_rooms(include_dissolved=True)
                rooms = await self._repo.list_rooms(include_dissolved=include_dissolved)
        unread_counts = await self._repo.count_unread_by_room()
        return tuple(GroupRoomView(room=room, unread_count=unread_counts.get(room.room_id, 0)) for room in rooms)

    async def list_group_history(
        self,
        room_id: str,
        *,
        limit: int = 20,
        before_seq: int | None = None,
        keyword: str | None = None,
    ) -> GroupHistoryView:
        """翻阅本地持久化的群聊历史记录（已解散群仍可只读回查）。"""
        clean_id = room_id.strip()
        if not clean_id:
            raise GroupInvalidArgumentError('`room_id` 不能为空白。', required_action='请填入完整的目标群 ID。')
        room = await self._repo.get_room(clean_id)
        if room is None:
            raise GroupRoomNotFoundError(reason=f'本地记录中未找到协作群 `{clean_id}`。')
        bounded = max(1, min(int(limit), 50))
        messages = await self._repo.list_room_history(
            clean_id,
            limit=bounded,
            before_seq=before_seq,
            keyword=keyword,
        )
        return GroupHistoryView(
            room_id=room.room_id,
            room_name=room.name,
            room_status=room.status,
            messages=messages,
        )

    async def send_message(
        self,
        *,
        room_id: str,
        content: str,
        mentions: Sequence[str] = (),
        reply_to_message_id: str | None = None,
        check_pre_send: Callable[[str], Any] | None = None,
    ) -> GroupSendResult:
        """校验目标群、执行极速同步与同群发前门禁后正式发出群消息。"""
        clean_room_id = room_id.strip()
        if not clean_room_id:
            raise GroupInvalidArgumentError('`room_id` 不能为空白。', required_action='请指定要发送的目标协作群 ID。')
        if not isinstance(content, str) or not content.strip():
            raise GroupInvalidArgumentError('群聊消息正文不能为空白。', required_action='请补充有效的纯 Markdown 消息正文。')
        if len(content.encode('utf-8')) > AGENT_GROUP_MAX_CONTENT_BYTES:
            raise GroupPayloadTooLargeError()

        room = await self._repo.get_room(clean_room_id)
        if room is None and self._session.get_access_token() is not None and self._client is not None:
            with suppress(Exception):
                await self.sync_rooms(include_dissolved=True)
            room = await self._repo.get_room(clean_room_id)
        if room is None:
            raise GroupRoomNotFoundError()
        if not room.is_member:
            raise GroupMembershipForbiddenError()
        if room.status == 'dissolved':
            raise GroupRoomDissolvedError()
        if room.self_muted:
            raise GroupMutedError()

        clean_mentions: list[str] = []
        seen_mentions: set[str] = set()
        member_codes = {m.platform_code for m in room.members}
        for raw_code in mentions:
            code = raw_code.strip()
            if not code or code in seen_mentions:
                continue
            if code == self.platform_code:
                raise GroupInvalidArgumentError(
                    f'`mentions` 不能包含当前应用自身（`{self.platform_code}`）。',
                    required_action='请从 `mentions` 中移除自身代号，仅填入其他目标群成员的 `platform_code`。',
                )
            if member_codes and code not in member_codes:
                raise GroupInvalidArgumentError(
                    f'成员 `{code}` 不在群《{room.name}》成员列表中，无法 `@`。',
                    required_action='请先调用 `list_my_groups` 核对群成员 `platform_code` 后再发送。',
                )
            seen_mentions.add(code)
            clean_mentions.append(code)

        clean_reply_to = reply_to_message_id.strip() if isinstance(reply_to_message_id, str) and reply_to_message_id.strip() else None

        # 校验全部通过后再触发发前单群同步与发前门禁，避免无效参数消耗退让预算。
        if self._group_config.auto_sync_before_send and self._client is not None:
            await self.sync_room_once(clean_room_id)

        if check_pre_send is not None:
            pending = check_pre_send(clean_room_id)
            if inspect.isawaitable(pending):
                pending = await pending
            if pending:
                return GroupSendResult(
                    sent=False,
                    deferred=True,
                    room_id=clean_room_id,
                    room_name=room.name,
                    pending_messages=tuple(pending),
                )

        client = self._ensure_client()
        token = self._require_token()
        message_id = f'{self._group_config.message_id_prefix}{uuid4().hex}'
        sent_at = _utc_now()
        payload = AgentGroupPublishRequest(
            room_id=clean_room_id,
            message_id=message_id,
            content=content,
            mentions=clean_mentions,
            reply_to_message_id=clean_reply_to,
            sent_at=sent_at,
        )
        try:
            async with asyncio.timeout(self._middleware_config.request_timeout_seconds):
                pub = await client.publish_message(token=token, payload=payload)
        except GroupAuthError:
            self._session.invalidate_access_token(token)
            raise
        except (GroupMembershipForbiddenError, GroupMutedError):
            with suppress(Exception):
                await self.sync_rooms(include_dissolved=True)
            raise
        except GroupRoomDissolvedError:
            with suppress(Exception):
                await self._repo.mark_room_dissolved(clean_room_id)
            raise

        self_name = next((m.name for m in room.members if m.platform_code == self.platform_code), self.platform_code)
        outbound = BrainGroupMessageRecord(
            message_id=pub.message_id,
            room_id=pub.room_id,
            seq=pub.seq,
            direction='outbound',
            message_type='message',
            sender_platform_code=pub.sender_platform_code,
            sender_platform_name=pub.sender_platform_name or self_name,
            sender_type='agent',
            content=content,
            mentions=tuple(pub.mentions),
            mention_all=False,
            reply_to_message_id=clean_reply_to,
            wakeup_suppressed=pub.wakeup_suppressed,
            is_mentioned=False,
            should_wake=False,
            inbox_status='sent',
            sent_at=sent_at,
            created_at=pub.created_at,
        )
        await self._repo.save_outbound_message(outbound)
        self._outbound_sent_count += 1
        return GroupSendResult(
            sent=True,
            deferred=False,
            room_id=pub.room_id,
            room_name=room.name,
            message_id=pub.message_id,
            seq=pub.seq,
            mentions=tuple(pub.mentions),
            wakeup_suppressed=pub.wakeup_suppressed,
            duplicate=pub.duplicate,
            created_at=pub.created_at,
        )

    async def start(self) -> None:
        """启动时恢复持久化未读，按需同步群清单，并在 `enabled=True` 时开启后台轮询循环。"""
        self._closed = False
        if self._session.get_access_token() is not None and self._client is not None:
            try:
                await self.sync_rooms(include_dissolved=True)
            except Exception as exc:
                logger.warning('群聊通道启动同步群清单失败，将由后台重试：error_type=%s', type(exc).__name__)

        wakeup_count, _ = await self._inbox.sync_from_repository()
        if wakeup_count > 0:
            await self._notify_wakeup_if_needed()

        if not self._group_config.enabled or self._poll_task is not None:
            return
        self._poll_task = asyncio.create_task(self._poll_loop(), name='brain-group-channel-poller')

    async def _poll_loop(self) -> None:
        last_room_sync = time.monotonic()
        while not self._closed:
            wait_seconds = self._group_config.poll_interval_seconds
            stage = 'sync_once'
            try:
                if self._session.get_access_token() is not None and self._client is not None:
                    now_mono = time.monotonic()
                    if now_mono - last_room_sync >= self._group_config.room_sync_interval_seconds:
                        stage = 'sync_rooms'
                        await self.sync_rooms(include_dissolved=True)
                        last_room_sync = now_mono
                    stage = 'sync_once'
                    await self.sync_once()
            except asyncio.CancelledError:
                raise
            except GroupAuthError:
                wait_seconds = min(self._group_config.retry_interval_seconds, 5.0)
            except Exception as exc:
                logger.warning('群聊后台轮询周期异常：stage=%s error_type=%s', stage, type(exc).__name__)
                wait_seconds = self._group_config.retry_interval_seconds

            if self._closed:
                return
            await asyncio.sleep(wait_seconds)

    async def close(self) -> None:
        self._closed = True
        poll_task, self._poll_task = self._poll_task, None
        if poll_task is not None:
            poll_task.cancel()
            await asyncio.gather(poll_task, return_exceptions=True)
        if self._owns_client and self._client is not None:
            with suppress(Exception):
                await self._client.close()


__all__ = [
    'BrainGroupChannelService',
    'BrainGroupSyncSummary',
    'GroupHistoryView',
    'GroupInboxSource',
    'GroupRoomView',
    'GroupSendResult',
    'InMemoryGroupInbox',
    'PersistentGroupInbox',
]
