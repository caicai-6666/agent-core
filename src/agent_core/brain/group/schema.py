"""主 Agent 跨平台多群协作独立表结构契约，与 `agent_core.schema_sql()` 及 `brain_channel_*` 完全隔离。"""

from __future__ import annotations

from typing import Literal

MYSQL_BRAIN_GROUP_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS brain_group_rooms (
        room_id VARCHAR(64) COLLATE utf8mb4_bin NOT NULL,
        room_type VARCHAR(32) NOT NULL,
        name VARCHAR(128) NOT NULL,
        description VARCHAR(512) NOT NULL,
        status VARCHAR(32) NOT NULL,
        members_json LONGTEXT NOT NULL,
        latest_seq BIGINT NOT NULL DEFAULT 0,
        cursor_seq BIGINT NOT NULL DEFAULT 0,
        self_muted TINYINT(1) NOT NULL DEFAULT 0,
        consecutive_agent_mentions INT NOT NULL DEFAULT 0,
        is_member TINYINT(1) NOT NULL DEFAULT 1,
        created_at DATETIME(6) NOT NULL,
        updated_at DATETIME(6) NOT NULL,
        dissolved_at DATETIME(6) NULL,
        synced_at DATETIME(6) NOT NULL,
        PRIMARY KEY (room_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """.strip(),
    """
    CREATE TABLE IF NOT EXISTS brain_group_messages (
        message_id VARCHAR(128) COLLATE utf8mb4_bin NOT NULL,
        room_id VARCHAR(64) COLLATE utf8mb4_bin NOT NULL,
        seq BIGINT NOT NULL,
        direction VARCHAR(16) NOT NULL,
        message_type VARCHAR(32) NOT NULL,
        event_type VARCHAR(32) NULL,
        sender_platform_code VARCHAR(64) COLLATE utf8mb4_bin NOT NULL,
        sender_platform_name VARCHAR(128) NOT NULL,
        sender_type VARCHAR(16) NOT NULL,
        sender_userid VARCHAR(128) COLLATE utf8mb4_bin NULL,
        sender_username VARCHAR(200) NULL,
        content LONGTEXT NOT NULL,
        mentions_json TEXT NOT NULL,
        mention_all TINYINT(1) NOT NULL DEFAULT 0,
        reply_to_message_id VARCHAR(128) COLLATE utf8mb4_bin NULL,
        wakeup_suppressed TINYINT(1) NOT NULL DEFAULT 0,
        is_mentioned TINYINT(1) NOT NULL DEFAULT 0,
        should_wake TINYINT(1) NOT NULL DEFAULT 0,
        inbox_status VARCHAR(16) NOT NULL,
        sent_at DATETIME(6) NOT NULL,
        created_at DATETIME(6) NOT NULL,
        consumed_at DATETIME(6) NULL,
        PRIMARY KEY (message_id),
        UNIQUE KEY uq_brain_group_msg_room_seq (room_id, seq),
        INDEX idx_brain_group_msg_unread (inbox_status, should_wake, created_at, seq),
        INDEX idx_brain_group_msg_room_unread (room_id, inbox_status, seq)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """.strip(),
)

SQLITE_BRAIN_GROUP_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS brain_group_rooms (
        room_id TEXT PRIMARY KEY,
        room_type TEXT NOT NULL CHECK (room_type IN ('default_all', 'custom')),
        name TEXT NOT NULL,
        description TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('active', 'dissolved')),
        members_json TEXT NOT NULL,
        latest_seq INTEGER NOT NULL DEFAULT 0,
        cursor_seq INTEGER NOT NULL DEFAULT 0,
        self_muted INTEGER NOT NULL DEFAULT 0,
        consecutive_agent_mentions INTEGER NOT NULL DEFAULT 0,
        is_member INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        dissolved_at TEXT NULL,
        synced_at TEXT NOT NULL
    )
    """.strip(),
    """
    CREATE TABLE IF NOT EXISTS brain_group_messages (
        message_id TEXT PRIMARY KEY,
        room_id TEXT NOT NULL,
        seq INTEGER NOT NULL,
        direction TEXT NOT NULL CHECK (direction IN ('inbound', 'outbound')),
        message_type TEXT NOT NULL CHECK (message_type IN ('message', 'system_event')),
        event_type TEXT NULL,
        sender_platform_code TEXT NOT NULL,
        sender_platform_name TEXT NOT NULL,
        sender_type TEXT NOT NULL CHECK (sender_type IN ('developer', 'agent', 'system')),
        sender_userid TEXT NULL,
        sender_username TEXT NULL,
        content TEXT NOT NULL,
        mentions_json TEXT NOT NULL,
        mention_all INTEGER NOT NULL DEFAULT 0,
        reply_to_message_id TEXT NULL,
        wakeup_suppressed INTEGER NOT NULL DEFAULT 0,
        is_mentioned INTEGER NOT NULL DEFAULT 0,
        should_wake INTEGER NOT NULL DEFAULT 0,
        inbox_status TEXT NOT NULL CHECK (inbox_status IN ('unread', 'consumed', 'sent')),
        sent_at TEXT NOT NULL,
        created_at TEXT NOT NULL,
        consumed_at TEXT NULL
    )
    """.strip(),
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_brain_group_msg_room_seq
    ON brain_group_messages (room_id, seq)
    """.strip(),
    """
    CREATE INDEX IF NOT EXISTS idx_brain_group_msg_unread
    ON brain_group_messages (inbox_status, should_wake, created_at, seq)
    """.strip(),
    """
    CREATE INDEX IF NOT EXISTS idx_brain_group_msg_room_unread
    ON brain_group_messages (room_id, inbox_status, seq)
    """.strip(),
)


def brain_group_schema_sql(dialect: Literal['mysql', 'sqlite']) -> tuple[str, ...]:
    """返回独立的 `brain_group_*` DDL 语句列表，不混入 `agent_core.schema_sql()` 或 `brain_schema_sql()`。"""
    if dialect == 'mysql':
        return MYSQL_BRAIN_GROUP_SCHEMA_STATEMENTS
    if dialect == 'sqlite':
        return SQLITE_BRAIN_GROUP_SCHEMA_STATEMENTS
    raise ValueError(f'不支持的数据库方言：{dialect}')


__all__ = [
    'MYSQL_BRAIN_GROUP_SCHEMA_STATEMENTS',
    'SQLITE_BRAIN_GROUP_SCHEMA_STATEMENTS',
    'brain_group_schema_sql',
]
