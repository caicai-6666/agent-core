"""主 Agent 跨平台多群协作本地持久化仓储（MySQL / SQLite / 内存三实现）。"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
import sqlite3
from typing import Any, Protocol

from ...adapters.sqlite import SQLiteStorage
from .models import (
    AgentGroupMemberSnapshot,
    BrainGroupMessageRecord,
    BrainGroupRoomRecord,
    BrainGroupStorageUnavailableError,
)
from .schema import brain_group_schema_sql

logger = logging.getLogger(__name__)

_ROOM_COLUMNS = (
    'room_id, room_type, name, description, status, members_json, latest_seq, cursor_seq, '
    'self_muted, consecutive_agent_mentions, is_member, created_at, updated_at, dissolved_at, synced_at'
)

_GROUP_MESSAGE_COLUMNS = (
    'message_id, room_id, seq, direction, message_type, event_type, '
    'sender_platform_code, sender_platform_name, sender_type, sender_userid, sender_username, '
    'content, mentions_json, mention_all, reply_to_message_id, '
    'wakeup_suppressed, is_mentioned, should_wake, inbox_status, sent_at, created_at, consumed_at'
)


class BrainGroupChannelRepository(Protocol):
    """主 Agent 多群元数据与群消息持久化读写契约。"""

    async def upsert_rooms(
        self,
        rooms: Sequence[BrainGroupRoomRecord],
        *,
        mark_missing_non_member: bool = False,
    ) -> None: ...

    async def get_room(self, room_id: str) -> BrainGroupRoomRecord | None: ...

    async def list_rooms(
        self,
        *,
        include_dissolved: bool = False,
        include_non_member: bool = False,
    ) -> tuple[BrainGroupRoomRecord, ...]: ...

    async def mark_room_dissolved(
        self,
        room_id: str,
        *,
        dissolved_at: datetime | None = None,
    ) -> None: ...

    async def save_inbound_batch(
        self,
        messages: Sequence[BrainGroupMessageRecord],
    ) -> tuple[BrainGroupMessageRecord, ...]: ...

    async def save_outbound_message(self, message: BrainGroupMessageRecord) -> None: ...

    async def list_unread_inbound(
        self,
        *,
        room_id: str | None = None,
        only_wakeup: bool = False,
        limit: int = 200,
    ) -> tuple[BrainGroupMessageRecord, ...]: ...

    async def consume_unread_inbound(
        self,
        *,
        room_id: str | None = None,
        limit: int = 200,
    ) -> tuple[BrainGroupMessageRecord, ...]: ...

    async def requeue_inbound_messages(self, message_ids: Sequence[str]) -> int: ...

    async def count_unread_by_room(self) -> dict[str, int]: ...

    async def get_message(self, message_id: str) -> BrainGroupMessageRecord | None: ...

    async def get_messages_by_ids(
        self,
        message_ids: Sequence[str],
    ) -> dict[str, BrainGroupMessageRecord]: ...

    async def list_room_history(
        self,
        room_id: str,
        *,
        limit: int = 20,
        before_seq: int | None = None,
        keyword: str | None = None,
    ) -> tuple[BrainGroupMessageRecord, ...]: ...


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _to_utc_naive(value: datetime) -> datetime:
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def _to_utc_iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _parse_datetime_value(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    raise ValueError(f'无法解析时间字段：{type(value).__name__}')


def _encode_members(items: Sequence[AgentGroupMemberSnapshot]) -> str:
    return json.dumps([item.model_dump(mode='json') for item in items], ensure_ascii=False)


def _decode_members(raw: Any) -> tuple[AgentGroupMemberSnapshot, ...]:
    data = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(data, list):
        return ()
    return tuple(AgentGroupMemberSnapshot.model_validate(item) for item in data)


def _encode_mentions(items: Sequence[str]) -> str:
    return json.dumps(list(items), ensure_ascii=False)


def _decode_mentions(raw: Any) -> tuple[str, ...]:
    data = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(data, list):
        return ()
    return tuple(str(item) for item in data)


def _room_sort_key(room: BrainGroupRoomRecord) -> tuple[int, int, str, str]:
    """默认大群 `default_all`（如 `lobby`）置顶，活跃群优先于已解散群。"""
    return (
        0 if room.room_type == 'default_all' else 1,
        0 if room.status == 'active' else 1,
        room.name,
        room.room_id,
    )


def _row_to_room(row: dict[str, Any]) -> BrainGroupRoomRecord:
    return BrainGroupRoomRecord(
        room_id=row['room_id'],
        room_type=row['room_type'],
        name=row['name'],
        description=row['description'],
        status=row['status'],
        members=_decode_members(row['members_json']),
        latest_seq=int(row['latest_seq']),
        cursor_seq=int(row['cursor_seq']),
        self_muted=bool(row['self_muted']),
        consecutive_agent_mentions=int(row['consecutive_agent_mentions']),
        is_member=bool(row['is_member']),
        created_at=_parse_datetime_value(row['created_at']),
        updated_at=_parse_datetime_value(row['updated_at']),
        dissolved_at=_parse_datetime_value(row['dissolved_at']) if row.get('dissolved_at') is not None else None,
        synced_at=_parse_datetime_value(row['synced_at']),
    )


def _row_to_message(row: dict[str, Any]) -> BrainGroupMessageRecord:
    return BrainGroupMessageRecord(
        message_id=row['message_id'],
        room_id=row['room_id'],
        seq=int(row['seq']),
        direction=row['direction'],
        message_type=row['message_type'],
        event_type=row.get('event_type'),
        sender_platform_code=row['sender_platform_code'],
        sender_platform_name=row['sender_platform_name'],
        sender_type=row['sender_type'],
        sender_userid=row.get('sender_userid'),
        sender_username=row.get('sender_username'),
        content=row['content'],
        mentions=_decode_mentions(row['mentions_json']),
        mention_all=bool(row['mention_all']),
        reply_to_message_id=row.get('reply_to_message_id'),
        wakeup_suppressed=bool(row['wakeup_suppressed']),
        is_mentioned=bool(row['is_mentioned']),
        should_wake=bool(row['should_wake']),
        inbox_status=row['inbox_status'],
        sent_at=_parse_datetime_value(row['sent_at']),
        created_at=_parse_datetime_value(row['created_at']),
        consumed_at=_parse_datetime_value(row['consumed_at']) if row.get('consumed_at') is not None else None,
    )


class InMemoryBrainGroupRepository:
    """线程/协程安全的内存多群通道仓储，便于单测与无库本地验证。"""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._rooms: dict[str, BrainGroupRoomRecord] = {}
        self._messages: dict[str, BrainGroupMessageRecord] = {}
        self._room_seq_index: dict[tuple[str, int], str] = {}

    async def upsert_rooms(
        self,
        rooms: Sequence[BrainGroupRoomRecord],
        *,
        mark_missing_non_member: bool = False,
    ) -> None:
        async with self._lock:
            seen_ids: set[str] = set()
            for room in rooms:
                seen_ids.add(room.room_id)
                existing = self._rooms.get(room.room_id)
                merged_latest = max(existing.latest_seq, room.latest_seq) if existing is not None else room.latest_seq
                merged_cursor = max(existing.cursor_seq, room.cursor_seq) if existing is not None else room.cursor_seq
                self._rooms[room.room_id] = room.model_copy(
                    update={'latest_seq': merged_latest, 'cursor_seq': merged_cursor}
                )
            if mark_missing_non_member:
                now = _utc_now()
                for rid, rec in list(self._rooms.items()):
                    if rid not in seen_ids and rec.status == 'active' and rec.is_member:
                        self._rooms[rid] = rec.model_copy(update={'is_member': False, 'synced_at': now})

    async def get_room(self, room_id: str) -> BrainGroupRoomRecord | None:
        async with self._lock:
            return self._rooms.get(room_id)

    async def list_rooms(
        self,
        *,
        include_dissolved: bool = False,
        include_non_member: bool = False,
    ) -> tuple[BrainGroupRoomRecord, ...]:
        async with self._lock:
            items = [
                rec
                for rec in self._rooms.values()
                if (include_dissolved or rec.status == 'active') and (include_non_member or rec.is_member)
            ]
            items.sort(key=_room_sort_key)
            return tuple(items)

    async def mark_room_dissolved(
        self,
        room_id: str,
        *,
        dissolved_at: datetime | None = None,
    ) -> None:
        ts = dissolved_at or _utc_now()
        async with self._lock:
            rec = self._rooms.get(room_id)
            if rec is None:
                return
            self._rooms[room_id] = rec.model_copy(
                update={'status': 'dissolved', 'dissolved_at': rec.dissolved_at or ts, 'synced_at': ts}
            )

    async def save_inbound_batch(
        self,
        messages: Sequence[BrainGroupMessageRecord],
    ) -> tuple[BrainGroupMessageRecord, ...]:
        inserted: list[BrainGroupMessageRecord] = []
        async with self._lock:
            for msg in messages:
                if msg.direction != 'inbound':
                    raise ValueError('save_inbound_batch 仅接受 inbound 消息')
                if msg.message_id in self._messages or (msg.room_id, msg.seq) in self._room_seq_index:
                    continue
                self._messages[msg.message_id] = msg
                self._room_seq_index[(msg.room_id, msg.seq)] = msg.message_id
                inserted.append(msg)
                room = self._rooms.get(msg.room_id)
                if room is not None and msg.seq > room.latest_seq:
                    self._rooms[msg.room_id] = room.model_copy(update={'latest_seq': msg.seq})
        return tuple(inserted)

    async def save_outbound_message(self, message: BrainGroupMessageRecord) -> None:
        if message.direction != 'outbound':
            raise ValueError('save_outbound_message 仅接受 outbound 消息')
        async with self._lock:
            if message.message_id in self._messages or (message.room_id, message.seq) in self._room_seq_index:
                return
            self._messages[message.message_id] = message
            self._room_seq_index[(message.room_id, message.seq)] = message.message_id
            room = self._rooms.get(message.room_id)
            if room is not None and message.seq > room.latest_seq:
                self._rooms[message.room_id] = room.model_copy(update={'latest_seq': message.seq})

    async def list_unread_inbound(
        self,
        *,
        room_id: str | None = None,
        only_wakeup: bool = False,
        limit: int = 200,
    ) -> tuple[BrainGroupMessageRecord, ...]:
        bounded = max(1, min(int(limit), 1000))
        async with self._lock:
            items = [
                rec
                for rec in self._messages.values()
                if rec.direction == 'inbound'
                and rec.inbox_status == 'unread'
                and (room_id is None or rec.room_id == room_id)
                and (not only_wakeup or rec.should_wake)
            ]
            items.sort(key=lambda item: (item.created_at, item.seq, item.message_id))
            return tuple(items[:bounded])

    async def consume_unread_inbound(
        self,
        *,
        room_id: str | None = None,
        limit: int = 200,
    ) -> tuple[BrainGroupMessageRecord, ...]:
        bounded = max(1, min(int(limit), 1000))
        now = _utc_now()
        async with self._lock:
            unread = [
                rec
                for rec in self._messages.values()
                if rec.direction == 'inbound'
                and rec.inbox_status == 'unread'
                and (room_id is None or rec.room_id == room_id)
            ]
            unread.sort(key=lambda item: (item.created_at, item.seq, item.message_id))
            batch = unread[:bounded]
            consumed: list[BrainGroupMessageRecord] = []
            for rec in batch:
                updated = rec.model_copy(update={'inbox_status': 'consumed', 'consumed_at': now})
                self._messages[rec.message_id] = updated
                consumed.append(updated)
            return tuple(consumed)

    async def requeue_inbound_messages(self, message_ids: Sequence[str]) -> int:
        if not message_ids:
            return 0
        count = 0
        async with self._lock:
            for mid in message_ids:
                rec = self._messages.get(mid)
                if rec is not None and rec.direction == 'inbound' and rec.inbox_status == 'consumed':
                    self._messages[mid] = rec.model_copy(update={'inbox_status': 'unread', 'consumed_at': None})
                    count += 1
        return count

    async def count_unread_by_room(self) -> dict[str, int]:
        async with self._lock:
            counts: dict[str, int] = {}
            for rec in self._messages.values():
                if rec.direction == 'inbound' and rec.inbox_status == 'unread':
                    counts[rec.room_id] = counts.get(rec.room_id, 0) + 1
            return counts

    async def get_message(self, message_id: str) -> BrainGroupMessageRecord | None:
        async with self._lock:
            return self._messages.get(message_id)

    async def get_messages_by_ids(
        self,
        message_ids: Sequence[str],
    ) -> dict[str, BrainGroupMessageRecord]:
        if not message_ids:
            return {}
        async with self._lock:
            return {
                mid: self._messages[mid]
                for mid in message_ids
                if mid in self._messages
            }

    async def list_room_history(
        self,
        room_id: str,
        *,
        limit: int = 20,
        before_seq: int | None = None,
        keyword: str | None = None,
    ) -> tuple[BrainGroupMessageRecord, ...]:
        bounded = max(1, min(int(limit), 50))
        kw = keyword.strip().lower() if keyword else ''
        async with self._lock:
            matched = [
                rec
                for rec in self._messages.values()
                if rec.room_id == room_id
                and (before_seq is None or rec.seq < before_seq)
                and (not kw or kw in rec.content.lower())
            ]
            # 先取最近的 N 条，再按群内 seq 升序呈现，符合自然阅读顺序。
            matched.sort(key=lambda item: (item.seq, item.created_at), reverse=True)
            selected = matched[:bounded]
            selected.sort(key=lambda item: (item.seq, item.created_at))
            return tuple(selected)


class SQLiteBrainGroupRepository:
    """基于 SQLite 的主 Agent 多群元数据与群消息持久化仓储。"""

    def __init__(self, path_or_storage: str | Path | SQLiteStorage) -> None:
        if isinstance(path_or_storage, SQLiteStorage):
            self._storage: SQLiteStorage | None = path_or_storage
            self._db = path_or_storage._db
            self._lock = path_or_storage._lock
        else:
            self._storage = SQLiteStorage(path_or_storage)
            self._db = self._storage._db
            self._lock = self._storage._lock
        self._table_ready = False

    async def close(self) -> None:
        return None

    async def ensure_table(self) -> None:
        if self._table_ready:
            return
        try:
            async with self._lock:
                for stmt in brain_group_schema_sql('sqlite'):
                    self._db.execute(stmt)
                self._db.commit()
            self._table_ready = True
        except Exception as exc:
            logger.warning('初始化 SQLite 群聊通道持久化表失败：error_type=%s', type(exc).__name__)
            raise BrainGroupStorageUnavailableError('主 Agent 群聊通道表不可用') from exc

    @asynccontextmanager
    async def _transaction(self):
        await self.ensure_table()
        async with self._lock:
            self._db.execute('BEGIN IMMEDIATE')
            try:
                yield
                self._db.execute('COMMIT')
            except BaseException:
                self._db.execute('ROLLBACK')
                raise

    @staticmethod
    def _rows_to_dicts(cursor: sqlite3.Cursor) -> list[dict[str, Any]]:
        cols = [col[0] for col in (cursor.description or ())]
        return [dict(zip(cols, row, strict=True)) for row in cursor.fetchall()]

    async def upsert_rooms(
        self,
        rooms: Sequence[BrainGroupRoomRecord],
        *,
        mark_missing_non_member: bool = False,
    ) -> None:
        try:
            async with self._transaction():
                seen_ids: list[str] = []
                for room in rooms:
                    seen_ids.append(room.room_id)
                    self._db.execute(
                        f"""
                        INSERT INTO brain_group_rooms ({_ROOM_COLUMNS})
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(room_id) DO UPDATE SET
                            room_type = excluded.room_type,
                            name = excluded.name,
                            description = excluded.description,
                            status = excluded.status,
                            members_json = excluded.members_json,
                            latest_seq = MAX(brain_group_rooms.latest_seq, excluded.latest_seq),
                            cursor_seq = MAX(brain_group_rooms.cursor_seq, excluded.cursor_seq),
                            self_muted = excluded.self_muted,
                            consecutive_agent_mentions = excluded.consecutive_agent_mentions,
                            is_member = excluded.is_member,
                            updated_at = excluded.updated_at,
                            dissolved_at = COALESCE(brain_group_rooms.dissolved_at, excluded.dissolved_at),
                            synced_at = excluded.synced_at
                        """,
                        (
                            room.room_id,
                            room.room_type,
                            room.name,
                            room.description,
                            room.status,
                            _encode_members(room.members),
                            int(room.latest_seq),
                            int(room.cursor_seq),
                            1 if room.self_muted else 0,
                            int(room.consecutive_agent_mentions),
                            1 if room.is_member else 0,
                            _to_utc_iso(room.created_at),
                            _to_utc_iso(room.updated_at),
                            _to_utc_iso(room.dissolved_at) if room.dissolved_at is not None else None,
                            _to_utc_iso(room.synced_at),
                        ),
                    )
                if mark_missing_non_member:
                    now_iso = _to_utc_iso(_utc_now())
                    if seen_ids:
                        placeholders = ', '.join(['?'] * len(seen_ids))
                        self._db.execute(
                            f"""
                            UPDATE brain_group_rooms
                            SET is_member = 0, synced_at = ?
                            WHERE status = 'active' AND is_member = 1 AND room_id NOT IN ({placeholders})
                            """,
                            (now_iso, *seen_ids),
                        )
                    else:
                        self._db.execute(
                            """
                            UPDATE brain_group_rooms
                            SET is_member = 0, synced_at = ?
                            WHERE status = 'active' AND is_member = 1
                            """,
                            (now_iso,),
                        )
        except BrainGroupStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('写入群聊元数据失败：error_type=%s', type(exc).__name__)
            raise BrainGroupStorageUnavailableError('写入群聊元数据失败') from exc

    async def get_room(self, room_id: str) -> BrainGroupRoomRecord | None:
        try:
            await self.ensure_table()
            async with self._lock:
                cur = self._db.execute(f'SELECT {_ROOM_COLUMNS} FROM brain_group_rooms WHERE room_id = ?', (room_id,))
                rows = self._rows_to_dicts(cur)
            return _row_to_room(rows[0]) if rows else None
        except Exception as exc:
            logger.warning('查询群聊详情失败：room_id=%s error_type=%s', room_id, type(exc).__name__)
            raise BrainGroupStorageUnavailableError('查询群聊详情失败') from exc

    async def list_rooms(
        self,
        *,
        include_dissolved: bool = False,
        include_non_member: bool = False,
    ) -> tuple[BrainGroupRoomRecord, ...]:
        conditions: list[str] = []
        if not include_dissolved:
            conditions.append("status = 'active'")
        if not include_non_member:
            conditions.append('is_member = 1')
        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ''
        try:
            await self.ensure_table()
            async with self._lock:
                cur = self._db.execute(f'SELECT {_ROOM_COLUMNS} FROM brain_group_rooms {where_clause}')
                rows = self._rows_to_dicts(cur)
            items = [_row_to_room(row) for row in rows]
            items.sort(key=_room_sort_key)
            return tuple(items)
        except Exception as exc:
            logger.warning('查询群聊清单失败：error_type=%s', type(exc).__name__)
            raise BrainGroupStorageUnavailableError('查询群聊清单失败') from exc

    async def mark_room_dissolved(
        self,
        room_id: str,
        *,
        dissolved_at: datetime | None = None,
    ) -> None:
        ts_iso = _to_utc_iso(dissolved_at or _utc_now())
        try:
            async with self._transaction():
                self._db.execute(
                    """
                    UPDATE brain_group_rooms
                    SET status = 'dissolved',
                        dissolved_at = COALESCE(dissolved_at, ?),
                        synced_at = ?
                    WHERE room_id = ?
                    """,
                    (ts_iso, ts_iso, room_id),
                )
        except BrainGroupStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('标记群聊解散失败：room_id=%s error_type=%s', room_id, type(exc).__name__)
            raise BrainGroupStorageUnavailableError('更新群聊状态失败') from exc

    def _insert_message(self, msg: BrainGroupMessageRecord) -> bool:
        cur = self._db.execute(
            f"""
            INSERT OR IGNORE INTO brain_group_messages ({_GROUP_MESSAGE_COLUMNS})
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                msg.message_id,
                msg.room_id,
                int(msg.seq),
                msg.direction,
                msg.message_type,
                msg.event_type,
                msg.sender_platform_code,
                msg.sender_platform_name,
                msg.sender_type,
                msg.sender_userid,
                msg.sender_username,
                msg.content,
                _encode_mentions(msg.mentions),
                1 if msg.mention_all else 0,
                msg.reply_to_message_id,
                1 if msg.wakeup_suppressed else 0,
                1 if msg.is_mentioned else 0,
                1 if msg.should_wake else 0,
                msg.inbox_status,
                _to_utc_iso(msg.sent_at),
                _to_utc_iso(msg.created_at),
                _to_utc_iso(msg.consumed_at) if msg.consumed_at is not None else None,
            ),
        )
        return cur.rowcount == 1

    async def save_inbound_batch(
        self,
        messages: Sequence[BrainGroupMessageRecord],
    ) -> tuple[BrainGroupMessageRecord, ...]:
        if not messages:
            return ()
        for msg in messages:
            if msg.direction != 'inbound':
                raise ValueError('save_inbound_batch 仅接受 inbound 消息')
        inserted: list[BrainGroupMessageRecord] = []
        max_seq_by_room: dict[str, int] = {}
        try:
            async with self._transaction():
                for msg in messages:
                    if self._insert_message(msg):
                        inserted.append(msg)
                    prev = max_seq_by_room.get(msg.room_id, 0)
                    if msg.seq > prev:
                        max_seq_by_room[msg.room_id] = msg.seq
                for rid, seq_val in max_seq_by_room.items():
                    self._db.execute(
                        'UPDATE brain_group_rooms SET latest_seq = MAX(latest_seq, ?) WHERE room_id = ?',
                        (int(seq_val), rid),
                    )
            return tuple(inserted)
        except BrainGroupStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('批量写入下行群消息失败：error_type=%s', type(exc).__name__)
            raise BrainGroupStorageUnavailableError('写入群聊收件箱失败') from exc

    async def save_outbound_message(self, message: BrainGroupMessageRecord) -> None:
        if message.direction != 'outbound':
            raise ValueError('save_outbound_message 仅接受 outbound 消息')
        try:
            async with self._transaction():
                self._insert_message(message)
                self._db.execute(
                    'UPDATE brain_group_rooms SET latest_seq = MAX(latest_seq, ?) WHERE room_id = ?',
                    (int(message.seq), message.room_id),
                )
        except BrainGroupStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('写入上行群消息失败：message_id=%s error_type=%s', message.message_id, type(exc).__name__)
            raise BrainGroupStorageUnavailableError('写入群聊发件箱失败') from exc

    async def list_unread_inbound(
        self,
        *,
        room_id: str | None = None,
        only_wakeup: bool = False,
        limit: int = 200,
    ) -> tuple[BrainGroupMessageRecord, ...]:
        bounded = max(1, min(int(limit), 1000))
        conditions = ["direction = 'inbound'", "inbox_status = 'unread'"]
        params: list[Any] = []
        if room_id is not None:
            conditions.append('room_id = ?')
            params.append(room_id)
        if only_wakeup:
            conditions.append('should_wake = 1')
        params.append(bounded)
        try:
            await self.ensure_table()
            async with self._lock:
                cur = self._db.execute(
                    f"""
                    SELECT {_GROUP_MESSAGE_COLUMNS}
                    FROM brain_group_messages
                    WHERE {' AND '.join(conditions)}
                    ORDER BY created_at ASC, seq ASC, message_id ASC
                    LIMIT ?
                    """,
                    tuple(params),
                )
                rows = self._rows_to_dicts(cur)
            return tuple(_row_to_message(row) for row in rows)
        except Exception as exc:
            logger.warning('查询群聊未读消息失败：error_type=%s', type(exc).__name__)
            raise BrainGroupStorageUnavailableError('查询群聊收件箱失败') from exc

    async def consume_unread_inbound(
        self,
        *,
        room_id: str | None = None,
        limit: int = 200,
    ) -> tuple[BrainGroupMessageRecord, ...]:
        bounded = max(1, min(int(limit), 1000))
        now = _utc_now()
        now_iso = _to_utc_iso(now)
        conditions = ["direction = 'inbound'", "inbox_status = 'unread'"]
        select_params: list[Any] = []
        if room_id is not None:
            conditions.append('room_id = ?')
            select_params.append(room_id)
        select_params.append(bounded)
        try:
            async with self._transaction():
                cur = self._db.execute(
                    f"""
                    SELECT {_GROUP_MESSAGE_COLUMNS}
                    FROM brain_group_messages
                    WHERE {' AND '.join(conditions)}
                    ORDER BY created_at ASC, seq ASC, message_id ASC
                    LIMIT ?
                    """,
                    tuple(select_params),
                )
                rows = self._rows_to_dicts(cur)
                if not rows:
                    return ()
                ids = [row['message_id'] for row in rows]
                placeholders = ', '.join(['?'] * len(ids))
                self._db.execute(
                    f"""
                    UPDATE brain_group_messages
                    SET inbox_status = 'consumed', consumed_at = ?
                    WHERE message_id IN ({placeholders}) AND inbox_status = 'unread'
                    """,
                    (now_iso, *ids),
                )
            return tuple(_row_to_message(row).model_copy(update={'inbox_status': 'consumed', 'consumed_at': now}) for row in rows)
        except BrainGroupStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('原子消费群聊未读消息失败：error_type=%s', type(exc).__name__)
            raise BrainGroupStorageUnavailableError('消费群聊未读消息失败') from exc

    async def requeue_inbound_messages(self, message_ids: Sequence[str]) -> int:
        ids = [mid for mid in message_ids if mid]
        if not ids:
            return 0
        placeholders = ', '.join(['?'] * len(ids))
        try:
            async with self._transaction():
                cur = self._db.execute(
                    f"""
                    UPDATE brain_group_messages
                    SET inbox_status = 'unread', consumed_at = NULL
                    WHERE direction = 'inbound' AND inbox_status = 'consumed' AND message_id IN ({placeholders})
                    """,
                    tuple(ids),
                )
                return int(cur.rowcount or 0)
        except BrainGroupStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('回退群聊消息为 unread 失败：error_type=%s', type(exc).__name__)
            raise BrainGroupStorageUnavailableError('回退群聊消息失败') from exc

    async def count_unread_by_room(self) -> dict[str, int]:
        try:
            await self.ensure_table()
            async with self._lock:
                cur = self._db.execute(
                    """
                    SELECT room_id, COUNT(*) AS cnt
                    FROM brain_group_messages
                    WHERE direction = 'inbound' AND inbox_status = 'unread'
                    GROUP BY room_id
                    """
                )
                rows = self._rows_to_dicts(cur)
            return {row['room_id']: int(row['cnt']) for row in rows}
        except Exception as exc:
            logger.warning('统计各群未读数失败：error_type=%s', type(exc).__name__)
            raise BrainGroupStorageUnavailableError('统计各群未读数失败') from exc

    async def get_message(self, message_id: str) -> BrainGroupMessageRecord | None:
        try:
            await self.ensure_table()
            async with self._lock:
                cur = self._db.execute(
                    f'SELECT {_GROUP_MESSAGE_COLUMNS} FROM brain_group_messages WHERE message_id = ?',
                    (message_id,),
                )
                rows = self._rows_to_dicts(cur)
            return _row_to_message(rows[0]) if rows else None
        except Exception as exc:
            logger.warning('查询群消息详情失败：message_id=%s error_type=%s', message_id, type(exc).__name__)
            raise BrainGroupStorageUnavailableError('查询群消息详情失败') from exc

    async def get_messages_by_ids(
        self,
        message_ids: Sequence[str],
    ) -> dict[str, BrainGroupMessageRecord]:
        ids = list({mid for mid in message_ids if mid})
        if not ids:
            return {}
        placeholders = ', '.join(['?'] * len(ids))
        try:
            await self.ensure_table()
            async with self._lock:
                cur = self._db.execute(
                    f'SELECT {_GROUP_MESSAGE_COLUMNS} FROM brain_group_messages WHERE message_id IN ({placeholders})',
                    tuple(ids),
                )
                rows = self._rows_to_dicts(cur)
            records = [_row_to_message(row) for row in rows]
            return {rec.message_id: rec for rec in records}
        except Exception as exc:
            logger.warning('批量查询引用群消息失败：error_type=%s', type(exc).__name__)
            raise BrainGroupStorageUnavailableError('批量查询引用群消息失败') from exc

    async def list_room_history(
        self,
        room_id: str,
        *,
        limit: int = 20,
        before_seq: int | None = None,
        keyword: str | None = None,
    ) -> tuple[BrainGroupMessageRecord, ...]:
        bounded = max(1, min(int(limit), 50))
        conditions = ['room_id = ?']
        params: list[Any] = [room_id]
        if before_seq is not None:
            conditions.append('seq < ?')
            params.append(int(before_seq))
        kw = keyword.strip() if keyword else ''
        if kw:
            conditions.append("LOWER(content) LIKE '%' || LOWER(?) || '%'")
            params.append(kw)
        params.append(bounded)
        try:
            await self.ensure_table()
            async with self._lock:
                cur = self._db.execute(
                    f"""
                    SELECT {_GROUP_MESSAGE_COLUMNS}
                    FROM brain_group_messages
                    WHERE {' AND '.join(conditions)}
                    ORDER BY seq DESC, created_at DESC
                    LIMIT ?
                    """,
                    tuple(params),
                )
                rows = self._rows_to_dicts(cur)
            items = [_row_to_message(row) for row in rows]
            items.sort(key=lambda item: (item.seq, item.created_at))
            return tuple(items)
        except Exception as exc:
            logger.warning('查询群历史消息失败：room_id=%s error_type=%s', room_id, type(exc).__name__)
            raise BrainGroupStorageUnavailableError('查询群历史消息失败') from exc


class MySQLBrainGroupRepository:
    """基于 MySQL 8+ 的主 Agent 多群元数据与群消息仓储（可复用 `MySQLStorage.pool` 或子类重写 `_transaction()`）。"""

    def __init__(self, pool_or_storage: Any = None) -> None:
        self._pool = pool_or_storage.pool if hasattr(pool_or_storage, 'pool') else pool_or_storage
        self._table_ready = False

    @asynccontextmanager
    async def _transaction(self):
        if self._pool is None:
            raise BrainGroupStorageUnavailableError('未提供 MySQL 连接池，无法执行群聊仓储事务。')
        try:
            from asyncmy.cursors import DictCursor  # type: ignore[import-not-found]
        except ModuleNotFoundError:
            raise BrainGroupStorageUnavailableError(
                '未安装可选依赖 asyncmy，请先安装 agent-core[mysql] 后重试。'
            ) from None

        async with self._pool.acquire() as conn:
            await conn.begin()
            try:
                async with conn.cursor(DictCursor) as cur:
                    yield cur
                await conn.commit()
            except BaseException:
                await conn.rollback()
                raise

    async def ensure_table(self) -> None:
        if self._table_ready:
            return
        try:
            async with self._transaction() as cursor:
                for stmt in brain_group_schema_sql('mysql'):
                    await cursor.execute(stmt)
            self._table_ready = True
        except BrainGroupStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('初始化 MySQL 群聊持久化表失败：error_type=%s', type(exc).__name__)
            raise BrainGroupStorageUnavailableError('主 Agent 群聊通道表不可用') from exc

    async def upsert_rooms(
        self,
        rooms: Sequence[BrainGroupRoomRecord],
        *,
        mark_missing_non_member: bool = False,
    ) -> None:
        await self.ensure_table()
        try:
            async with self._transaction() as cursor:
                seen_ids: list[str] = []
                for room in rooms:
                    seen_ids.append(room.room_id)
                    await cursor.execute(
                        f"""
                        INSERT INTO brain_group_rooms ({_ROOM_COLUMNS})
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) AS new_row
                        ON DUPLICATE KEY UPDATE
                            room_type = new_row.room_type,
                            name = new_row.name,
                            description = new_row.description,
                            status = new_row.status,
                            members_json = new_row.members_json,
                            latest_seq = GREATEST(brain_group_rooms.latest_seq, new_row.latest_seq),
                            cursor_seq = GREATEST(brain_group_rooms.cursor_seq, new_row.cursor_seq),
                            self_muted = new_row.self_muted,
                            consecutive_agent_mentions = new_row.consecutive_agent_mentions,
                            is_member = new_row.is_member,
                            updated_at = new_row.updated_at,
                            dissolved_at = COALESCE(brain_group_rooms.dissolved_at, new_row.dissolved_at),
                            synced_at = new_row.synced_at
                        """,
                        (
                            room.room_id,
                            room.room_type,
                            room.name,
                            room.description,
                            room.status,
                            _encode_members(room.members),
                            int(room.latest_seq),
                            int(room.cursor_seq),
                            1 if room.self_muted else 0,
                            int(room.consecutive_agent_mentions),
                            1 if room.is_member else 0,
                            _to_utc_naive(room.created_at),
                            _to_utc_naive(room.updated_at),
                            _to_utc_naive(room.dissolved_at) if room.dissolved_at is not None else None,
                            _to_utc_naive(room.synced_at),
                        ),
                    )
                if mark_missing_non_member:
                    now_naive = _to_utc_naive(_utc_now())
                    if seen_ids:
                        placeholders = ', '.join(['%s'] * len(seen_ids))
                        await cursor.execute(
                            f"""
                            UPDATE brain_group_rooms
                            SET is_member = 0, synced_at = %s
                            WHERE status = 'active' AND is_member = 1 AND room_id NOT IN ({placeholders})
                            """,
                            (now_naive, *seen_ids),
                        )
                    else:
                        await cursor.execute(
                            """
                            UPDATE brain_group_rooms
                            SET is_member = 0, synced_at = %s
                            WHERE status = 'active' AND is_member = 1
                            """,
                            (now_naive,),
                        )
        except BrainGroupStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('MySQL 写入群聊元数据失败：error_type=%s', type(exc).__name__)
            raise BrainGroupStorageUnavailableError('写入群聊元数据失败') from exc

    async def get_room(self, room_id: str) -> BrainGroupRoomRecord | None:
        await self.ensure_table()
        try:
            async with self._transaction() as cursor:
                await cursor.execute(
                    f'SELECT {_ROOM_COLUMNS} FROM brain_group_rooms WHERE room_id = %s',
                    (room_id,),
                )
                row = await cursor.fetchone()
            return _row_to_room(row) if row is not None else None
        except BrainGroupStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('MySQL 查询群聊详情失败：room_id=%s error_type=%s', room_id, type(exc).__name__)
            raise BrainGroupStorageUnavailableError('查询群聊详情失败') from exc

    async def list_rooms(
        self,
        *,
        include_dissolved: bool = False,
        include_non_member: bool = False,
    ) -> tuple[BrainGroupRoomRecord, ...]:
        await self.ensure_table()
        conditions: list[str] = []
        if not include_dissolved:
            conditions.append("status = 'active'")
        if not include_non_member:
            conditions.append('is_member = 1')
        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ''
        try:
            async with self._transaction() as cursor:
                await cursor.execute(f'SELECT {_ROOM_COLUMNS} FROM brain_group_rooms {where_clause}')
                rows = await cursor.fetchall()
            items = [_row_to_room(row) for row in rows]
            items.sort(key=_room_sort_key)
            return tuple(items)
        except BrainGroupStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('MySQL 查询群聊清单失败：error_type=%s', type(exc).__name__)
            raise BrainGroupStorageUnavailableError('查询群聊清单失败') from exc

    async def mark_room_dissolved(
        self,
        room_id: str,
        *,
        dissolved_at: datetime | None = None,
    ) -> None:
        await self.ensure_table()
        ts_naive = _to_utc_naive(dissolved_at or _utc_now())
        try:
            async with self._transaction() as cursor:
                await cursor.execute(
                    """
                    UPDATE brain_group_rooms
                    SET status = 'dissolved',
                        dissolved_at = COALESCE(dissolved_at, %s),
                        synced_at = %s
                    WHERE room_id = %s
                    """,
                    (ts_naive, ts_naive, room_id),
                )
        except BrainGroupStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('MySQL 标记群聊解散失败：room_id=%s error_type=%s', room_id, type(exc).__name__)
            raise BrainGroupStorageUnavailableError('更新群聊状态失败') from exc

    async def _insert_message(self, cursor: Any, msg: BrainGroupMessageRecord) -> bool:
        await cursor.execute(
            f"""
            INSERT IGNORE INTO brain_group_messages ({_GROUP_MESSAGE_COLUMNS})
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                msg.message_id,
                msg.room_id,
                int(msg.seq),
                msg.direction,
                msg.message_type,
                msg.event_type,
                msg.sender_platform_code,
                msg.sender_platform_name,
                msg.sender_type,
                msg.sender_userid,
                msg.sender_username,
                msg.content,
                _encode_mentions(msg.mentions),
                1 if msg.mention_all else 0,
                msg.reply_to_message_id,
                1 if msg.wakeup_suppressed else 0,
                1 if msg.is_mentioned else 0,
                1 if msg.should_wake else 0,
                msg.inbox_status,
                _to_utc_naive(msg.sent_at),
                _to_utc_naive(msg.created_at),
                _to_utc_naive(msg.consumed_at) if msg.consumed_at is not None else None,
            ),
        )
        return cursor.rowcount == 1

    async def save_inbound_batch(
        self,
        messages: Sequence[BrainGroupMessageRecord],
    ) -> tuple[BrainGroupMessageRecord, ...]:
        if not messages:
            return ()
        for msg in messages:
            if msg.direction != 'inbound':
                raise ValueError('save_inbound_batch 仅接受 inbound 消息')
        await self.ensure_table()
        inserted: list[BrainGroupMessageRecord] = []
        max_seq_by_room: dict[str, int] = {}
        try:
            async with self._transaction() as cursor:
                for msg in messages:
                    if await self._insert_message(cursor, msg):
                        inserted.append(msg)
                    prev = max_seq_by_room.get(msg.room_id, 0)
                    if msg.seq > prev:
                        max_seq_by_room[msg.room_id] = msg.seq
                for rid, seq_val in max_seq_by_room.items():
                    await cursor.execute(
                        'UPDATE brain_group_rooms SET latest_seq = GREATEST(latest_seq, %s) WHERE room_id = %s',
                        (int(seq_val), rid),
                    )
            return tuple(inserted)
        except BrainGroupStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('MySQL 批量写入下行群消息失败：error_type=%s', type(exc).__name__)
            raise BrainGroupStorageUnavailableError('写入群聊收件箱失败') from exc

    async def save_outbound_message(self, message: BrainGroupMessageRecord) -> None:
        if message.direction != 'outbound':
            raise ValueError('save_outbound_message 仅接受 outbound 消息')
        await self.ensure_table()
        try:
            async with self._transaction() as cursor:
                await self._insert_message(cursor, message)
                await cursor.execute(
                    'UPDATE brain_group_rooms SET latest_seq = GREATEST(latest_seq, %s) WHERE room_id = %s',
                    (int(message.seq), message.room_id),
                )
        except BrainGroupStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('MySQL 写入上行群消息失败：message_id=%s error_type=%s', message.message_id, type(exc).__name__)
            raise BrainGroupStorageUnavailableError('写入群聊发件箱失败') from exc

    async def list_unread_inbound(
        self,
        *,
        room_id: str | None = None,
        only_wakeup: bool = False,
        limit: int = 200,
    ) -> tuple[BrainGroupMessageRecord, ...]:
        await self.ensure_table()
        bounded = max(1, min(int(limit), 1000))
        conditions = ["direction = 'inbound'", "inbox_status = 'unread'"]
        params: list[Any] = []
        if room_id is not None:
            conditions.append('room_id = %s')
            params.append(room_id)
        if only_wakeup:
            conditions.append('should_wake = 1')
        params.append(bounded)
        try:
            async with self._transaction() as cursor:
                await cursor.execute(
                    f"""
                    SELECT {_GROUP_MESSAGE_COLUMNS}
                    FROM brain_group_messages
                    WHERE {' AND '.join(conditions)}
                    ORDER BY created_at ASC, seq ASC, message_id ASC
                    LIMIT %s
                    """,
                    tuple(params),
                )
                rows = await cursor.fetchall()
            return tuple(_row_to_message(row) for row in rows)
        except BrainGroupStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('MySQL 查询群聊未读消息失败：error_type=%s', type(exc).__name__)
            raise BrainGroupStorageUnavailableError('查询群聊收件箱失败') from exc

    async def consume_unread_inbound(
        self,
        *,
        room_id: str | None = None,
        limit: int = 200,
    ) -> tuple[BrainGroupMessageRecord, ...]:
        await self.ensure_table()
        bounded = max(1, min(int(limit), 1000))
        now = _utc_now()
        now_naive = _to_utc_naive(now)
        conditions = ["direction = 'inbound'", "inbox_status = 'unread'"]
        select_params: list[Any] = []
        if room_id is not None:
            conditions.append('room_id = %s')
            select_params.append(room_id)
        select_params.append(bounded)
        try:
            async with self._transaction() as cursor:
                await cursor.execute(
                    f"""
                    SELECT {_GROUP_MESSAGE_COLUMNS}
                    FROM brain_group_messages
                    WHERE {' AND '.join(conditions)}
                    ORDER BY created_at ASC, seq ASC, message_id ASC
                    LIMIT %s
                    FOR UPDATE
                    """,
                    tuple(select_params),
                )
                rows = await cursor.fetchall()
                if not rows:
                    return ()
                ids = [row['message_id'] for row in rows]
                placeholders = ', '.join(['%s'] * len(ids))
                await cursor.execute(
                    f"""
                    UPDATE brain_group_messages
                    SET inbox_status = 'consumed', consumed_at = %s
                    WHERE message_id IN ({placeholders}) AND inbox_status = 'unread'
                    """,
                    (now_naive, *ids),
                )
            return tuple(_row_to_message(row).model_copy(update={'inbox_status': 'consumed', 'consumed_at': now}) for row in rows)
        except BrainGroupStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('MySQL 原子消费群聊未读消息失败：error_type=%s', type(exc).__name__)
            raise BrainGroupStorageUnavailableError('消费群聊未读消息失败') from exc

    async def requeue_inbound_messages(self, message_ids: Sequence[str]) -> int:
        ids = [mid for mid in message_ids if mid]
        if not ids:
            return 0
        await self.ensure_table()
        placeholders = ', '.join(['%s'] * len(ids))
        try:
            async with self._transaction() as cursor:
                await cursor.execute(
                    f"""
                    UPDATE brain_group_messages
                    SET inbox_status = 'unread', consumed_at = NULL
                    WHERE direction = 'inbound' AND inbox_status = 'consumed' AND message_id IN ({placeholders})
                    """,
                    tuple(ids),
                )
                return int(cursor.rowcount or 0)
        except BrainGroupStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('MySQL 回退群聊消息为 unread 失败：error_type=%s', type(exc).__name__)
            raise BrainGroupStorageUnavailableError('回退群聊消息失败') from exc

    async def count_unread_by_room(self) -> dict[str, int]:
        await self.ensure_table()
        try:
            async with self._transaction() as cursor:
                await cursor.execute(
                    """
                    SELECT room_id, COUNT(*) AS cnt
                    FROM brain_group_messages
                    WHERE direction = 'inbound' AND inbox_status = 'unread'
                    GROUP BY room_id
                    """
                )
                rows = await cursor.fetchall()
            return {row['room_id']: int(row['cnt']) for row in rows}
        except BrainGroupStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('MySQL 统计各群未读数失败：error_type=%s', type(exc).__name__)
            raise BrainGroupStorageUnavailableError('统计各群未读数失败') from exc

    async def get_message(self, message_id: str) -> BrainGroupMessageRecord | None:
        await self.ensure_table()
        try:
            async with self._transaction() as cursor:
                await cursor.execute(
                    f'SELECT {_GROUP_MESSAGE_COLUMNS} FROM brain_group_messages WHERE message_id = %s',
                    (message_id,),
                )
                row = await cursor.fetchone()
            return _row_to_message(row) if row is not None else None
        except BrainGroupStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('MySQL 查询群消息详情失败：message_id=%s error_type=%s', message_id, type(exc).__name__)
            raise BrainGroupStorageUnavailableError('查询群消息详情失败') from exc

    async def get_messages_by_ids(
        self,
        message_ids: Sequence[str],
    ) -> dict[str, BrainGroupMessageRecord]:
        ids = list({mid for mid in message_ids if mid})
        if not ids:
            return {}
        await self.ensure_table()
        placeholders = ', '.join(['%s'] * len(ids))
        try:
            async with self._transaction() as cursor:
                await cursor.execute(
                    f'SELECT {_GROUP_MESSAGE_COLUMNS} FROM brain_group_messages WHERE message_id IN ({placeholders})',
                    tuple(ids),
                )
                rows = await cursor.fetchall()
            records = [_row_to_message(row) for row in rows]
            return {rec.message_id: rec for rec in records}
        except BrainGroupStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('MySQL 批量查询引用群消息失败：error_type=%s', type(exc).__name__)
            raise BrainGroupStorageUnavailableError('批量查询引用群消息失败') from exc

    async def list_room_history(
        self,
        room_id: str,
        *,
        limit: int = 20,
        before_seq: int | None = None,
        keyword: str | None = None,
    ) -> tuple[BrainGroupMessageRecord, ...]:
        await self.ensure_table()
        bounded = max(1, min(int(limit), 50))
        conditions = ['room_id = %s']
        params: list[Any] = [room_id]
        if before_seq is not None:
            conditions.append('seq < %s')
            params.append(int(before_seq))
        kw = keyword.strip() if keyword else ''
        if kw:
            conditions.append('content LIKE %s')
            params.append(f'%{kw}%')
        params.append(bounded)
        try:
            async with self._transaction() as cursor:
                await cursor.execute(
                    f"""
                    SELECT {_GROUP_MESSAGE_COLUMNS}
                    FROM brain_group_messages
                    WHERE {' AND '.join(conditions)}
                    ORDER BY seq DESC, created_at DESC
                    LIMIT %s
                    """,
                    tuple(params),
                )
                rows = await cursor.fetchall()
            items = [_row_to_message(row) for row in rows]
            items.sort(key=lambda item: (item.seq, item.created_at))
            return tuple(items)
        except BrainGroupStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('MySQL 查询群历史消息失败：room_id=%s error_type=%s', room_id, type(exc).__name__)
            raise BrainGroupStorageUnavailableError('查询群历史消息失败') from exc


__all__ = [
    'BrainGroupChannelRepository',
    'InMemoryBrainGroupRepository',
    'MySQLBrainGroupRepository',
    'SQLiteBrainGroupRepository',
]
