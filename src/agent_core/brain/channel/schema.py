"""主 Agent 跨平台消息通道独立表结构契约，与 `agent_core.schema_sql()` 隔离按需部署。"""

from __future__ import annotations

from typing import Literal

MYSQL_BRAIN_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS brain_channel_messages (
        message_id VARCHAR(128) COLLATE utf8mb4_bin NOT NULL,
        direction ENUM('inbound', 'outbound') NOT NULL,
        message_type ENUM('message', 'proposal') NOT NULL,
        seq BIGINT UNSIGNED NULL,
        title VARCHAR(200) NULL,
        content LONGTEXT NOT NULL,
        reply_to_message_id VARCHAR(128) COLLATE utf8mb4_bin NULL,
        sender_userid VARCHAR(128) COLLATE utf8mb4_bin NULL,
        sender_username VARCHAR(200) NULL,
        attachments_json JSON NOT NULL,
        inbox_status ENUM('unread', 'consumed', 'sent') NOT NULL,
        sent_at DATETIME(6) NOT NULL,
        created_at DATETIME(6) NOT NULL,
        consumed_at DATETIME(6) NULL,
        PRIMARY KEY (message_id),
        INDEX idx_brain_channel_inbox (direction, inbox_status, seq, created_at, message_id),
        INDEX idx_brain_channel_recent (sent_at DESC, created_at DESC, message_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """.strip(),
    """
    CREATE TABLE IF NOT EXISTS brain_channel_attachments (
        file_id VARCHAR(128) COLLATE utf8mb4_bin NOT NULL,
        direction ENUM('inbound', 'outbound') NOT NULL,
        message_id VARCHAR(128) COLLATE utf8mb4_bin NULL,
        original_filename VARCHAR(255) NOT NULL,
        rel_path VARCHAR(512) NOT NULL,
        mime_type VARCHAR(64) NOT NULL,
        size_bytes BIGINT UNSIGNED NOT NULL,
        sha256 CHAR(64) NOT NULL,
        page_count INT UNSIGNED NULL,
        created_at DATETIME(6) NOT NULL,
        PRIMARY KEY (file_id),
        INDEX idx_brain_channel_att_message (message_id),
        CONSTRAINT fk_brain_channel_att_message
            FOREIGN KEY (message_id) REFERENCES brain_channel_messages (message_id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """.strip(),
)

SQLITE_BRAIN_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS brain_channel_messages (
        message_id TEXT PRIMARY KEY,
        direction TEXT NOT NULL CHECK (direction IN ('inbound', 'outbound')),
        message_type TEXT NOT NULL CHECK (message_type IN ('message', 'proposal')),
        seq INTEGER NULL,
        title TEXT NULL,
        content TEXT NOT NULL,
        reply_to_message_id TEXT NULL,
        sender_userid TEXT NULL,
        sender_username TEXT NULL,
        attachments_json TEXT NOT NULL,
        inbox_status TEXT NOT NULL CHECK (inbox_status IN ('unread', 'consumed', 'sent')),
        sent_at TEXT NOT NULL,
        created_at TEXT NOT NULL,
        consumed_at TEXT NULL
    )
    """.strip(),
    """
    CREATE INDEX IF NOT EXISTS idx_brain_channel_inbox
    ON brain_channel_messages (direction, inbox_status, COALESCE(seq, 0), created_at, message_id)
    """.strip(),
    """
    CREATE INDEX IF NOT EXISTS idx_brain_channel_recent
    ON brain_channel_messages (sent_at DESC, created_at DESC, message_id DESC)
    """.strip(),
    """
    CREATE TABLE IF NOT EXISTS brain_channel_attachments (
        file_id TEXT PRIMARY KEY,
        direction TEXT NOT NULL CHECK (direction IN ('inbound', 'outbound')),
        message_id TEXT NULL REFERENCES brain_channel_messages(message_id) ON DELETE CASCADE,
        original_filename TEXT NOT NULL,
        rel_path TEXT NOT NULL,
        mime_type TEXT NOT NULL,
        size_bytes INTEGER NOT NULL,
        sha256 TEXT NOT NULL,
        page_count INTEGER NULL,
        created_at TEXT NOT NULL
    )
    """.strip(),
    """
    CREATE INDEX IF NOT EXISTS idx_brain_channel_att_message
    ON brain_channel_attachments (message_id)
    """.strip(),
)


def brain_schema_sql(dialect: Literal['mysql', 'sqlite']) -> tuple[str, ...]:
    """返回独立的 `brain_channel_*` DDL 语句列表，不混入 `agent_core.schema_sql()`。"""
    if dialect == 'mysql':
        return MYSQL_BRAIN_SCHEMA_STATEMENTS
    if dialect == 'sqlite':
        return SQLITE_BRAIN_SCHEMA_STATEMENTS
    raise ValueError(f'不支持的数据库方言：{dialect}')


__all__ = [
    'MYSQL_BRAIN_SCHEMA_STATEMENTS',
    'SQLITE_BRAIN_SCHEMA_STATEMENTS',
    'brain_schema_sql',
]
