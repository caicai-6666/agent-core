"""主 Agent 跨平台双向消息收发件箱持久化仓储（MySQL / SQLite / 内存三实现）。"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sqlite3
import threading
from typing import Any, Protocol

from ...adapters.sqlite import SQLiteStorage
from .models import (
    BrainChannelAttachmentRecord,
    BrainChannelAttachmentSnapshot,
    BrainChannelDirection,
    BrainChannelMessageRecord,
    BrainChannelMessageType,
)
from .schema import brain_schema_sql

logger = logging.getLogger(__name__)

_MESSAGE_COLUMNS = (
    'message_id, direction, message_type, seq, title, content, reply_to_message_id, '
    'sender_userid, sender_username, attachments_json, inbox_status, sent_at, created_at, consumed_at'
)

_ATTACHMENT_COLUMNS = (
    'file_id, direction, message_id, original_filename, rel_path, mime_type, '
    'size_bytes, sha256, page_count, created_at'
)


class BrainChannelStorageUnavailableError(RuntimeError):
    """主 Agent 消息总线持久化存储不可用或操作失败。"""


class BrainChannelRepository(Protocol):
    """主 Agent 跨平台消息与 PDF 附件持久化读写契约。"""

    async def save_inbound_message(
        self,
        message: BrainChannelMessageRecord,
        attachments: Sequence[BrainChannelAttachmentRecord] = (),
    ) -> bool: ...

    async def save_outbound_message(
        self,
        message: BrainChannelMessageRecord,
        attachments: Sequence[BrainChannelAttachmentRecord] = (),
    ) -> None: ...

    async def list_unread_inbound(self, *, limit: int = 200) -> tuple[BrainChannelMessageRecord, ...]: ...

    async def consume_unread_inbound(self, *, limit: int = 50) -> tuple[BrainChannelMessageRecord, ...]: ...

    async def requeue_inbound_messages(self, message_ids: Sequence[str]) -> int: ...

    async def get_message(self, message_id: str) -> BrainChannelMessageRecord | None: ...

    async def list_recent_messages(
        self,
        *,
        limit: int = 20,
        direction: BrainChannelDirection | None = None,
        message_type: BrainChannelMessageType | None = None,
    ) -> tuple[BrainChannelMessageRecord, ...]: ...

    async def get_attachment(self, file_id: str) -> BrainChannelAttachmentRecord | None: ...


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


def _encode_attachments(items: Sequence[BrainChannelAttachmentSnapshot]) -> str:
    return json.dumps(
        [item.model_dump(mode='json') for item in items],
        ensure_ascii=False,
        allow_nan=False,
        separators=(',', ':'),
    )


def _decode_attachments(raw: Any) -> tuple[BrainChannelAttachmentSnapshot, ...]:
    if raw is None or raw == '':
        return ()
    parsed = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else raw
    if not isinstance(parsed, list):
        raise ValueError('attachments_json 字段格式不合法')
    return tuple(BrainChannelAttachmentSnapshot.model_validate(item) for item in parsed)


def _row_to_message(row: dict[str, Any]) -> BrainChannelMessageRecord:
    consumed_at = row.get('consumed_at')
    return BrainChannelMessageRecord(
        message_id=row['message_id'],
        direction=row['direction'],
        message_type=row['message_type'],
        seq=int(row['seq']) if row.get('seq') is not None else None,
        title=row.get('title'),
        content=str(row.get('content') or ''),
        reply_to_message_id=row.get('reply_to_message_id'),
        sender_userid=row.get('sender_userid'),
        sender_username=row.get('sender_username'),
        attachments=_decode_attachments(row.get('attachments_json')),
        inbox_status=row['inbox_status'],
        sent_at=_parse_datetime_value(row['sent_at']),
        created_at=_parse_datetime_value(row['created_at']),
        consumed_at=_parse_datetime_value(consumed_at) if consumed_at is not None else None,
    )


def _row_to_attachment(row: dict[str, Any]) -> BrainChannelAttachmentRecord:
    return BrainChannelAttachmentRecord(
        file_id=row['file_id'],
        direction=row['direction'],
        message_id=row.get('message_id'),
        original_filename=row['original_filename'],
        rel_path=row['rel_path'],
        mime_type=row['mime_type'],
        size_bytes=int(row['size_bytes']),
        sha256=row['sha256'],
        page_count=int(row['page_count']) if row.get('page_count') is not None else None,
        created_at=_parse_datetime_value(row['created_at']),
    )


class InMemoryBrainChannelRepository:
    """线程安全内存消息总线仓储（严格对齐持久化语义，供单测与离线联调使用）。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._messages: dict[str, BrainChannelMessageRecord] = {}
        self._attachments: dict[str, BrainChannelAttachmentRecord] = {}

    async def save_inbound_message(
        self,
        message: BrainChannelMessageRecord,
        attachments: Sequence[BrainChannelAttachmentRecord] = (),
    ) -> bool:
        if message.direction != 'inbound':
            raise ValueError('save_inbound_message 仅接受 inbound 消息')
        with self._lock:
            if message.message_id in self._messages:
                return False
            self._messages[message.message_id] = message
            for att in attachments:
                if att.file_id not in self._attachments:
                    self._attachments[att.file_id] = att
            return True

    async def save_outbound_message(
        self,
        message: BrainChannelMessageRecord,
        attachments: Sequence[BrainChannelAttachmentRecord] = (),
    ) -> None:
        if message.direction != 'outbound':
            raise ValueError('save_outbound_message 仅接受 outbound 消息')
        with self._lock:
            self._messages.setdefault(message.message_id, message)
            for att in attachments:
                self._attachments.setdefault(att.file_id, att)

    async def list_unread_inbound(self, *, limit: int = 200) -> tuple[BrainChannelMessageRecord, ...]:
        bounded = max(1, min(int(limit), 1000))
        with self._lock:
            items = [
                msg
                for msg in self._messages.values()
                if msg.direction == 'inbound' and msg.inbox_status == 'unread'
            ]
            items.sort(key=lambda m: (m.seq or 0, m.created_at, m.message_id))
            return tuple(items[:bounded])

    async def consume_unread_inbound(self, *, limit: int = 50) -> tuple[BrainChannelMessageRecord, ...]:
        bounded = max(1, min(int(limit), 200))
        now = _utc_now()
        with self._lock:
            unread = [
                msg
                for msg in self._messages.values()
                if msg.direction == 'inbound' and msg.inbox_status == 'unread'
            ]
            unread.sort(key=lambda m: (m.seq or 0, m.created_at, m.message_id))
            selected = unread[:bounded]
            consumed: list[BrainChannelMessageRecord] = []
            for item in selected:
                updated = item.model_copy(update={'inbox_status': 'consumed', 'consumed_at': now})
                self._messages[item.message_id] = updated
                consumed.append(updated)
            return tuple(consumed)

    async def requeue_inbound_messages(self, message_ids: Sequence[str]) -> int:
        if not message_ids:
            return 0
        target_ids = set(message_ids)
        updated_count = 0
        with self._lock:
            for msg_id in target_ids:
                existing = self._messages.get(msg_id)
                if existing is not None and existing.direction == 'inbound' and existing.inbox_status == 'consumed':
                    self._messages[msg_id] = existing.model_copy(
                        update={'inbox_status': 'unread', 'consumed_at': None}
                    )
                    updated_count += 1
        return updated_count

    async def get_message(self, message_id: str) -> BrainChannelMessageRecord | None:
        with self._lock:
            return self._messages.get(message_id)

    async def list_recent_messages(
        self,
        *,
        limit: int = 20,
        direction: BrainChannelDirection | None = None,
        message_type: BrainChannelMessageType | None = None,
    ) -> tuple[BrainChannelMessageRecord, ...]:
        bounded = max(1, min(int(limit), 200))
        with self._lock:
            items = list(self._messages.values())
            if direction is not None:
                items = [m for m in items if m.direction == direction]
            if message_type is not None:
                items = [m for m in items if m.message_type == message_type]
            items.sort(key=lambda m: (m.sent_at, m.created_at, m.message_id), reverse=True)
            return tuple(items[:bounded])

    async def get_attachment(self, file_id: str) -> BrainChannelAttachmentRecord | None:
        with self._lock:
            return self._attachments.get(file_id)


class SQLiteBrainChannelRepository:
    """基于 SQLite 的主 Agent 跨平台消息收发件箱与附件仓储（可复用 `SQLiteStorage` 或独立文件）。"""

    def __init__(self, source: SQLiteStorage | str | Path) -> None:
        if isinstance(source, SQLiteStorage):
            self._db = source._db
            self._lock = source._lock
            self._owns_db = False
        else:
            conn = sqlite3.connect(str(source), check_same_thread=False, isolation_level=None)
            conn.execute('PRAGMA busy_timeout=5000')
            conn.execute('PRAGMA journal_mode=WAL')
            conn.execute('PRAGMA foreign_keys=ON')
            self._db = conn
            self._lock = asyncio.Lock()
            self._owns_db = True
        self._table_ready = False

    async def ensure_table(self) -> None:
        """幂等创建 `brain_channel_messages` 与 `brain_channel_attachments` 表及索引。"""
        if self._table_ready:
            return
        try:
            async with self._lock:
                if self._table_ready:
                    return
                self._db.execute('PRAGMA foreign_keys=ON')
                self._db.execute('BEGIN IMMEDIATE')
                try:
                    for stmt in brain_schema_sql('sqlite'):
                        self._db.execute(stmt)
                    self._db.execute('COMMIT')
                except BaseException:
                    self._db.execute('ROLLBACK')
                    raise
                self._table_ready = True
        except Exception as exc:
            logger.warning('初始化 SQLite 主 Agent 通道持久化表失败：error_type=%s', type(exc).__name__)
            raise BrainChannelStorageUnavailableError('主 Agent 消息通道持久化表不可用') from exc

    async def close(self) -> None:
        if self._owns_db:
            self._db.close()

    def _insert_message_and_attachments(
        self,
        message: BrainChannelMessageRecord,
        attachments: Sequence[BrainChannelAttachmentRecord],
    ) -> bool:
        cur = self._db.execute(
            f"""
            INSERT OR IGNORE INTO brain_channel_messages ({_MESSAGE_COLUMNS})
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                message.message_id,
                message.direction,
                message.message_type,
                message.seq,
                message.title,
                message.content,
                message.reply_to_message_id,
                message.sender_userid,
                message.sender_username,
                _encode_attachments(message.attachments),
                message.inbox_status,
                _to_utc_iso(message.sent_at),
                _to_utc_iso(message.created_at),
                _to_utc_iso(message.consumed_at) if message.consumed_at is not None else None,
            ),
        )
        inserted = cur.rowcount == 1
        for att in attachments:
            self._db.execute(
                f"""
                INSERT OR IGNORE INTO brain_channel_attachments ({_ATTACHMENT_COLUMNS})
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    att.file_id,
                    att.direction,
                    att.message_id,
                    att.original_filename,
                    att.rel_path,
                    att.mime_type,
                    att.size_bytes,
                    att.sha256,
                    att.page_count,
                    _to_utc_iso(att.created_at),
                ),
            )
        return inserted

    @asynccontextmanager
    async def _transaction(self):
        await self.ensure_table()
        async with self._lock:
            self._db.execute('PRAGMA foreign_keys=ON')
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

    async def save_inbound_message(
        self,
        message: BrainChannelMessageRecord,
        attachments: Sequence[BrainChannelAttachmentRecord] = (),
    ) -> bool:
        if message.direction != 'inbound':
            raise ValueError('save_inbound_message 仅接受 inbound 消息')
        try:
            async with self._transaction():
                return self._insert_message_and_attachments(message, attachments)
        except Exception as exc:
            logger.warning('写入下行消息失败：message_id=%s error_type=%s', message.message_id, type(exc).__name__)
            raise BrainChannelStorageUnavailableError('写入主 Agent 收件箱失败') from exc

    async def save_outbound_message(
        self,
        message: BrainChannelMessageRecord,
        attachments: Sequence[BrainChannelAttachmentRecord] = (),
    ) -> None:
        if message.direction != 'outbound':
            raise ValueError('save_outbound_message 仅接受 outbound 消息')
        try:
            async with self._transaction():
                self._insert_message_and_attachments(message, attachments)
        except Exception as exc:
            logger.warning('写入上行消息失败：message_id=%s error_type=%s', message.message_id, type(exc).__name__)
            raise BrainChannelStorageUnavailableError('写入主 Agent 发件箱失败') from exc

    async def list_unread_inbound(self, *, limit: int = 200) -> tuple[BrainChannelMessageRecord, ...]:
        bounded = max(1, min(int(limit), 1000))
        try:
            await self.ensure_table()
            async with self._lock:
                cur = self._db.execute(
                    f"""
                    SELECT {_MESSAGE_COLUMNS}
                    FROM brain_channel_messages
                    WHERE direction = 'inbound' AND inbox_status = 'unread'
                    ORDER BY COALESCE(seq, 0) ASC, created_at ASC, message_id ASC
                    LIMIT ?
                    """,
                    (bounded,),
                )
                rows = self._rows_to_dicts(cur)
            return tuple(_row_to_message(row) for row in rows)
        except Exception as exc:
            logger.warning('查询未读下行消息失败：error_type=%s', type(exc).__name__)
            raise BrainChannelStorageUnavailableError('查询主 Agent 收件箱失败') from exc

    async def consume_unread_inbound(self, *, limit: int = 50) -> tuple[BrainChannelMessageRecord, ...]:
        bounded = max(1, min(int(limit), 200))
        now = _utc_now()
        now_iso = _to_utc_iso(now)
        try:
            async with self._transaction():
                cur = self._db.execute(
                    f"""
                    SELECT {_MESSAGE_COLUMNS}
                    FROM brain_channel_messages
                    WHERE direction = 'inbound' AND inbox_status = 'unread'
                    ORDER BY COALESCE(seq, 0) ASC, created_at ASC, message_id ASC
                    LIMIT ?
                    """,
                    (bounded,),
                )
                rows = self._rows_to_dicts(cur)
                if not rows:
                    return ()
                ids = [row['message_id'] for row in rows]
                placeholders = ', '.join(['?'] * len(ids))
                self._db.execute(
                    f"""
                    UPDATE brain_channel_messages
                    SET inbox_status = 'consumed', consumed_at = ?
                    WHERE message_id IN ({placeholders}) AND inbox_status = 'unread'
                    """,
                    (now_iso, *ids),
                )
            return tuple(
                _row_to_message(row).model_copy(update={'inbox_status': 'consumed', 'consumed_at': now})
                for row in rows
            )
        except Exception as exc:
            logger.warning('原子消费未读下行消息失败：error_type=%s', type(exc).__name__)
            raise BrainChannelStorageUnavailableError('消费主 Agent 收件箱失败') from exc

    async def requeue_inbound_messages(self, message_ids: Sequence[str]) -> int:
        if not message_ids:
            return 0
        clean_ids = list(dict.fromkeys(item for item in message_ids if item))
        if not clean_ids:
            return 0
        placeholders = ', '.join(['?'] * len(clean_ids))
        try:
            async with self._transaction():
                cur = self._db.execute(
                    f"""
                    UPDATE brain_channel_messages
                    SET inbox_status = 'unread', consumed_at = NULL
                    WHERE direction = 'inbound'
                      AND inbox_status = 'consumed'
                      AND message_id IN ({placeholders})
                    """,
                    tuple(clean_ids),
                )
                return int(cur.rowcount)
        except Exception as exc:
            logger.warning('退回未读下行消息失败：error_type=%s', type(exc).__name__)
            raise BrainChannelStorageUnavailableError('退回主 Agent 收件箱消息失败') from exc

    async def get_message(self, message_id: str) -> BrainChannelMessageRecord | None:
        try:
            await self.ensure_table()
            async with self._lock:
                cur = self._db.execute(
                    f'SELECT {_MESSAGE_COLUMNS} FROM brain_channel_messages WHERE message_id = ?',
                    (message_id,),
                )
                rows = self._rows_to_dicts(cur)
            return _row_to_message(rows[0]) if rows else None
        except Exception as exc:
            logger.warning('读取通道消息详情失败：message_id=%s error_type=%s', message_id, type(exc).__name__)
            raise BrainChannelStorageUnavailableError('读取主 Agent 消息详情失败') from exc

    async def list_recent_messages(
        self,
        *,
        limit: int = 20,
        direction: BrainChannelDirection | None = None,
        message_type: BrainChannelMessageType | None = None,
    ) -> tuple[BrainChannelMessageRecord, ...]:
        bounded = max(1, min(int(limit), 200))
        conditions: list[str] = []
        params: list[Any] = []
        if direction is not None:
            conditions.append('direction = ?')
            params.append(direction)
        if message_type is not None:
            conditions.append('message_type = ?')
            params.append(message_type)
        where_sql = ('WHERE ' + ' AND '.join(conditions)) if conditions else ''
        params.append(bounded)
        try:
            await self.ensure_table()
            async with self._lock:
                cur = self._db.execute(
                    f"""
                    SELECT {_MESSAGE_COLUMNS}
                    FROM brain_channel_messages
                    {where_sql}
                    ORDER BY sent_at DESC, created_at DESC, message_id DESC
                    LIMIT ?
                    """,
                    tuple(params),
                )
                rows = self._rows_to_dicts(cur)
            return tuple(_row_to_message(row) for row in rows)
        except Exception as exc:
            logger.warning('列出近期通道消息失败：error_type=%s', type(exc).__name__)
            raise BrainChannelStorageUnavailableError('查询主 Agent 历史消息失败') from exc

    async def get_attachment(self, file_id: str) -> BrainChannelAttachmentRecord | None:
        try:
            await self.ensure_table()
            async with self._lock:
                cur = self._db.execute(
                    f'SELECT {_ATTACHMENT_COLUMNS} FROM brain_channel_attachments WHERE file_id = ?',
                    (file_id,),
                )
                rows = self._rows_to_dicts(cur)
            return _row_to_attachment(rows[0]) if rows else None
        except Exception as exc:
            logger.warning('读取通道附件元数据失败：file_id=%s error_type=%s', file_id, type(exc).__name__)
            raise BrainChannelStorageUnavailableError('读取主 Agent 通道附件失败') from exc


class MySQLBrainChannelRepository:
    """基于 MySQL 8+ 的主 Agent 跨平台消息收发件箱与附件仓储（可复用 `MySQLStorage.pool` 或连接池）。"""

    def __init__(self, pool_or_storage: Any) -> None:
        self._pool = pool_or_storage.pool if hasattr(pool_or_storage, 'pool') else pool_or_storage
        self._table_ready = False

    @asynccontextmanager
    async def _transaction(self):
        try:
            from asyncmy.cursors import DictCursor  # type: ignore[import-not-found]
        except ModuleNotFoundError:
            raise BrainChannelStorageUnavailableError(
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
        """幂等创建 `brain_channel_messages` 与 `brain_channel_attachments` 表。"""
        if self._table_ready:
            return
        try:
            async with self._transaction() as cursor:
                for stmt in brain_schema_sql('mysql'):
                    await cursor.execute(stmt)
            self._table_ready = True
        except BrainChannelStorageUnavailableError:
            raise
        except Exception as exc:
            logger.warning('初始化主 Agent 通道持久化表失败：error_type=%s', type(exc).__name__)
            raise BrainChannelStorageUnavailableError('主 Agent 消息通道持久化表不可用') from exc

    async def _insert_message_and_attachments(
        self,
        cursor: Any,
        message: BrainChannelMessageRecord,
        attachments: Sequence[BrainChannelAttachmentRecord],
    ) -> bool:
        await cursor.execute(
            f"""
            INSERT IGNORE INTO brain_channel_messages ({_MESSAGE_COLUMNS})
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                message.message_id,
                message.direction,
                message.message_type,
                message.seq,
                message.title,
                message.content,
                message.reply_to_message_id,
                message.sender_userid,
                message.sender_username,
                _encode_attachments(message.attachments),
                message.inbox_status,
                _to_utc_naive(message.sent_at),
                _to_utc_naive(message.created_at),
                _to_utc_naive(message.consumed_at) if message.consumed_at is not None else None,
            ),
        )
        inserted = cursor.rowcount == 1
        for att in attachments:
            await cursor.execute(
                f"""
                INSERT IGNORE INTO brain_channel_attachments ({_ATTACHMENT_COLUMNS})
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    att.file_id,
                    att.direction,
                    att.message_id,
                    att.original_filename,
                    att.rel_path,
                    att.mime_type,
                    att.size_bytes,
                    att.sha256,
                    att.page_count,
                    _to_utc_naive(att.created_at),
                ),
            )
        return inserted

    async def save_inbound_message(
        self,
        message: BrainChannelMessageRecord,
        attachments: Sequence[BrainChannelAttachmentRecord] = (),
    ) -> bool:
        if message.direction != 'inbound':
            raise ValueError('save_inbound_message 仅接受 inbound 消息')
        await self.ensure_table()
        try:
            async with self._transaction() as cursor:
                return await self._insert_message_and_attachments(cursor, message, attachments)
        except Exception as exc:
            logger.warning(
                '写入下行消息失败：message_id=%s error_type=%s',
                message.message_id,
                type(exc).__name__,
            )
            raise BrainChannelStorageUnavailableError('写入主 Agent 收件箱失败') from exc

    async def save_outbound_message(
        self,
        message: BrainChannelMessageRecord,
        attachments: Sequence[BrainChannelAttachmentRecord] = (),
    ) -> None:
        if message.direction != 'outbound':
            raise ValueError('save_outbound_message 仅接受 outbound 消息')
        await self.ensure_table()
        try:
            async with self._transaction() as cursor:
                await self._insert_message_and_attachments(cursor, message, attachments)
        except Exception as exc:
            logger.warning(
                '写入上行消息失败：message_id=%s error_type=%s',
                message.message_id,
                type(exc).__name__,
            )
            raise BrainChannelStorageUnavailableError('写入主 Agent 发件箱失败') from exc

    async def list_unread_inbound(self, *, limit: int = 200) -> tuple[BrainChannelMessageRecord, ...]:
        await self.ensure_table()
        bounded = max(1, min(int(limit), 1000))
        try:
            async with self._transaction() as cursor:
                await cursor.execute(
                    f"""
                    SELECT {_MESSAGE_COLUMNS}
                    FROM brain_channel_messages
                    WHERE direction = 'inbound' AND inbox_status = 'unread'
                    ORDER BY COALESCE(seq, 0) ASC, created_at ASC, message_id ASC
                    LIMIT %s
                    """,
                    (bounded,),
                )
                rows = await cursor.fetchall()
            return tuple(_row_to_message(row) for row in rows)
        except Exception as exc:
            logger.warning('查询未读下行消息失败：error_type=%s', type(exc).__name__)
            raise BrainChannelStorageUnavailableError('查询主 Agent 收件箱失败') from exc

    async def consume_unread_inbound(self, *, limit: int = 50) -> tuple[BrainChannelMessageRecord, ...]:
        await self.ensure_table()
        bounded = max(1, min(int(limit), 200))
        now = _utc_now()
        now_naive = _to_utc_naive(now)
        try:
            async with self._transaction() as cursor:
                await cursor.execute(
                    f"""
                    SELECT {_MESSAGE_COLUMNS}
                    FROM brain_channel_messages
                    WHERE direction = 'inbound' AND inbox_status = 'unread'
                    ORDER BY COALESCE(seq, 0) ASC, created_at ASC, message_id ASC
                    LIMIT %s
                    FOR UPDATE
                    """,
                    (bounded,),
                )
                rows = await cursor.fetchall()
                if not rows:
                    return ()
                ids = [row['message_id'] for row in rows]
                placeholders = ', '.join(['%s'] * len(ids))
                await cursor.execute(
                    f"""
                    UPDATE brain_channel_messages
                    SET inbox_status = 'consumed', consumed_at = %s
                    WHERE message_id IN ({placeholders}) AND inbox_status = 'unread'
                    """,
                    (now_naive, *ids),
                )
            return tuple(
                _row_to_message(row).model_copy(update={'inbox_status': 'consumed', 'consumed_at': now})
                for row in rows
            )
        except Exception as exc:
            logger.warning('原子消费未读下行消息失败：error_type=%s', type(exc).__name__)
            raise BrainChannelStorageUnavailableError('消费主 Agent 收件箱失败') from exc

    async def requeue_inbound_messages(self, message_ids: Sequence[str]) -> int:
        if not message_ids:
            return 0
        await self.ensure_table()
        clean_ids = list(dict.fromkeys(item for item in message_ids if item))
        if not clean_ids:
            return 0
        placeholders = ', '.join(['%s'] * len(clean_ids))
        try:
            async with self._transaction() as cursor:
                await cursor.execute(
                    f"""
                    UPDATE brain_channel_messages
                    SET inbox_status = 'unread', consumed_at = NULL
                    WHERE direction = 'inbound'
                      AND inbox_status = 'consumed'
                      AND message_id IN ({placeholders})
                    """,
                    tuple(clean_ids),
                )
                return int(cursor.rowcount)
        except Exception as exc:
            logger.warning('退回未读下行消息失败：error_type=%s', type(exc).__name__)
            raise BrainChannelStorageUnavailableError('退回主 Agent 收件箱消息失败') from exc

    async def get_message(self, message_id: str) -> BrainChannelMessageRecord | None:
        await self.ensure_table()
        try:
            async with self._transaction() as cursor:
                await cursor.execute(
                    f'SELECT {_MESSAGE_COLUMNS} FROM brain_channel_messages WHERE message_id = %s',
                    (message_id,),
                )
                row = await cursor.fetchone()
            return _row_to_message(row) if row is not None else None
        except Exception as exc:
            logger.warning('读取通道消息详情失败：message_id=%s error_type=%s', message_id, type(exc).__name__)
            raise BrainChannelStorageUnavailableError('读取主 Agent 消息详情失败') from exc

    async def list_recent_messages(
        self,
        *,
        limit: int = 20,
        direction: BrainChannelDirection | None = None,
        message_type: BrainChannelMessageType | None = None,
    ) -> tuple[BrainChannelMessageRecord, ...]:
        await self.ensure_table()
        bounded = max(1, min(int(limit), 200))
        conditions: list[str] = []
        params: list[Any] = []
        if direction is not None:
            conditions.append('direction = %s')
            params.append(direction)
        if message_type is not None:
            conditions.append('message_type = %s')
            params.append(message_type)
        where_sql = ('WHERE ' + ' AND '.join(conditions)) if conditions else ''
        params.append(bounded)
        try:
            async with self._transaction() as cursor:
                await cursor.execute(
                    f"""
                    SELECT {_MESSAGE_COLUMNS}
                    FROM brain_channel_messages
                    {where_sql}
                    ORDER BY sent_at DESC, created_at DESC, message_id DESC
                    LIMIT %s
                    """,
                    tuple(params),
                )
                rows = await cursor.fetchall()
            return tuple(_row_to_message(row) for row in rows)
        except Exception as exc:
            logger.warning('列出近期通道消息失败：error_type=%s', type(exc).__name__)
            raise BrainChannelStorageUnavailableError('查询主 Agent 历史消息失败') from exc

    async def get_attachment(self, file_id: str) -> BrainChannelAttachmentRecord | None:
        await self.ensure_table()
        try:
            async with self._transaction() as cursor:
                await cursor.execute(
                    f'SELECT {_ATTACHMENT_COLUMNS} FROM brain_channel_attachments WHERE file_id = %s',
                    (file_id,),
                )
                row = await cursor.fetchone()
            return _row_to_attachment(row) if row is not None else None
        except Exception as exc:
            logger.warning('读取通道附件元数据失败：file_id=%s error_type=%s', file_id, type(exc).__name__)
            raise BrainChannelStorageUnavailableError('读取主 Agent 通道附件失败') from exc


__all__ = [
    'BrainChannelRepository',
    'BrainChannelStorageUnavailableError',
    'InMemoryBrainChannelRepository',
    'MySQLBrainChannelRepository',
    'SQLiteBrainChannelRepository',
]
