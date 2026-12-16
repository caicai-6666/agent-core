"""主 Agent 跨平台消息总线服务、持久化收件箱与后台下行拉取器。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import inspect
import logging
import math
from pathlib import PurePath
import re
import threading
import time
from typing import Any
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field

from ..config import BrainChannelConfig, MiddlewareClientConfig
from ..context import (
    InboxIncomingMessage,
    InboxMessageAttachment,
    InboxMessageSender,
    InboxQuotedMessage,
    render_quoted_excerpt,
)
from .file_store import (
    PROPOSAL_DRAFT_ID_PATTERN,
    BrainChannelFileStore,
    StoredProposalDraft,
    _dump_frontmatter_yaml,
    _load_frontmatter_yaml,
    render_markdown_to_pdf_bytes,
)
from .middleware import (
    AGENT_CHANNEL_MAX_ATTACHMENTS,
    AGENT_CHANNEL_MAX_CONTENT_BYTES,
    AGENT_CHANNEL_MESSAGE_ID_PATTERN,
    AgentChannelToOpsPublishRequest,
    MiddlewareClient,
    MiddlewareTokenProvider,
)
from .models import (
    BrainChannelAttachmentRecord,
    BrainChannelAttachmentSnapshot,
    BrainChannelMessageRecord,
)
from .repository import (
    BrainChannelRepository,
    BrainChannelStorageUnavailableError,
)
from .tools import (
    MarkdownPdfAttachmentInput,
    OpsAttachmentSummary,
    OpsChannelError,
    OpsMessageDetail,
    OpsMessageDirectionFilter,
    OpsMessageSummary,
    OpsMessageTypeFilter,
    OpsProposalCategory,
    OpsProposalPriority,
    OpsSendMessageResult,
    ProposalDraftDetail,
    ProposalDraftEditMode,
    ProposalDraftSummary,
)

logger = logging.getLogger(__name__)

_MESSAGE_ID_RE = re.compile(AGENT_CHANNEL_MESSAGE_ID_PATTERN)
_FRONTMATTER_BLOCK_RE = re.compile(r'^\s*---\r?\n(.*?)\r?\n---(?:\r?\n|$)', re.DOTALL)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_pdf_filename(filename: str) -> str:
    base = PurePath((filename or '').replace('\\', '/')).name.strip()
    if not base or base in ('.', '..'):
        base = 'attachment.pdf'
    if not base.lower().endswith('.pdf'):
        base = f'{base}.pdf'
    return base[:255]


def extract_proposal_title(content: str) -> str | None:
    """从提案正文开头的 YAML Frontmatter 提取简明标题；缺失或解析失败返回 None。"""
    match = _FRONTMATTER_BLOCK_RE.match(content or '')
    if not match:
        return None
    parsed = _load_frontmatter_yaml(match.group(1))
    if not parsed:
        return None
    raw_title = parsed.get('title')
    if isinstance(raw_title, str) and raw_title.strip():
        return raw_title.strip()[:200]
    return None


def build_proposal_markdown(
    *,
    title: str,
    category: OpsProposalCategory,
    priority: OpsProposalPriority,
    body_markdown: str,
) -> tuple[str, str]:
    """构造带标准 YAML Frontmatter 头的正式提案 Markdown，返回 `(clean_title, full_markdown)`。"""
    clean_title = title.strip()[:150]
    if not clean_title:
        raise OpsChannelError(
            'invalid_arguments',
            '提案标题不能为空白。',
            required_action='请提供清晰的提案标题后重试。',
        )
    stripped_body = _FRONTMATTER_BLOCK_RE.sub('', body_markdown or '', count=1).strip()
    if not stripped_body:
        raise OpsChannelError(
            'invalid_arguments',
            '提案正文不能为空白。',
            required_action='请填写完整的提案分析依据、方案细节与验证建议后重试。',
        )

    frontmatter_dict = {
        'type': 'proposal',
        'title': clean_title,
        'category': category,
        'priority': priority,
    }
    yaml_header = _dump_frontmatter_yaml(frontmatter_dict)
    full_markdown = f'---\n{yaml_header}\n---\n\n{stripped_body}\n'
    return clean_title, full_markdown


class BrainChannelSyncSummary(BaseModel):
    """单轮下行消息后台拉取统计（不含正文与敏感凭据）。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    pulled: int = Field(ge=0)
    saved: int = Field(ge=0)
    duplicated: int = Field(ge=0)
    failed: int = Field(ge=0)
    skipped: bool = False


class PersistentOpsInbox:
    """持久化收件箱 + 同步内存镜像，同时满足 `InboxSource` 与异步 DB 原子消费契约。"""

    def __init__(self, repository: BrainChannelRepository) -> None:
        self._repo = repository
        self._cache_lock = threading.RLock()
        self._consume_lock = asyncio.Lock()
        self._cache: list[InboxIncomingMessage] = []

    async def _build_incoming_message(self, record: BrainChannelMessageRecord) -> InboxIncomingMessage:
        quoted_msg: InboxQuotedMessage | None = None
        if record.reply_to_message_id:
            quoted_record = await self._repo.get_message(record.reply_to_message_id)
            if quoted_record is not None:
                quoted_msg = InboxQuotedMessage(
                    message_id=quoted_record.message_id,
                    sent_at=quoted_record.sent_at,
                    sender_role='brain' if quoted_record.direction == 'outbound' else 'developer',
                    message_type=quoted_record.message_type,
                    title=quoted_record.title,
                    content=quoted_record.content,
                )

        sender: InboxMessageSender | None = None
        if record.sender_userid and record.sender_username:
            sender = InboxMessageSender(
                userid=record.sender_userid,
                username=record.sender_username,
            )

        attachments = tuple(
            InboxMessageAttachment(
                file_id=att.file_id,
                filename=att.filename,
                size_bytes=att.size_bytes,
                page_count=att.page_count,
            )
            for att in record.attachments
        )

        return InboxIncomingMessage(
            message_id=record.message_id,
            content=record.content,
            sent_at=record.sent_at,
            sender=sender,
            reply_to=quoted_msg,
            attachments=attachments,
        )

    async def sync_from_repository(self) -> int:
        """从持久化仓储全量对齐当前所有未读下行消息到同步镜像（用于启动恢复）。"""
        records = await self._repo.list_unread_inbound(limit=200)
        items = [await self._build_incoming_message(record) for record in records]
        with self._cache_lock:
            self._cache = items
            return len(self._cache)

    async def record_persisted_inbound(self, record: BrainChannelMessageRecord) -> bool:
        """在确认持久化落库后，幂等追加一条未读消息到同步镜像（先复核最新状态防并发重入）。"""
        async with self._consume_lock:
            latest = await self._repo.get_message(record.message_id)
            if latest is None or latest.inbox_status != 'unread':
                return False
            incoming = await self._build_incoming_message(latest)
            with self._cache_lock:
                if any(item.message_id == incoming.message_id for item in self._cache):
                    return False
                self._cache.append(incoming)
                return True

    def peek_unread(self) -> tuple[InboxIncomingMessage, ...]:
        """O(1) 同步只读快照当前未读消息，供 `before_request` 与 `finish_task` 守卫实时判定。"""
        with self._cache_lock:
            return tuple(self._cache)

    async def consume_unread(self) -> tuple[InboxIncomingMessage, ...]:
        """先在持久化仓储原子提交 `consumed`，再同步淘汰本地镜像并返还本批消息。"""
        async with self._consume_lock:
            records = await self._repo.consume_unread_inbound(limit=50)
            if not records:
                return ()
            items = tuple([await self._build_incoming_message(record) for record in records])
            consumed_ids = {item.message_id for item in items}
            with self._cache_lock:
                self._cache = [item for item in self._cache if item.message_id not in consumed_ids]
            return items

    async def requeue(self, message_ids: Sequence[str]) -> int:
        """仅用于服务关闭中断未启动或被取消的轮次，将消息退回 `unread` 并刷新镜像。"""
        async with self._consume_lock:
            count = await self._repo.requeue_inbound_messages(message_ids)
            await self.sync_from_repository()
            return count


class BrainOpsChannelService:
    """实现主 Agent 双向消息工具端口与 `middleware-service` 后台下行拉取循环。"""

    def __init__(
        self,
        *,
        repository: BrainChannelRepository,
        file_store: BrainChannelFileStore,
        session: MiddlewareTokenProvider,
        middleware_config: MiddlewareClientConfig,
        channel_config: BrainChannelConfig,
        client: MiddlewareClient | None = None,
        on_new_inbound: Callable[[], Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._repo = repository
        self._file_store = file_store
        self._session = session
        self._middleware_config = middleware_config
        self._channel_config = channel_config
        self._client = client
        self._owns_client = client is None
        self._on_new_inbound = on_new_inbound
        self._clock = clock

        self.inbox = PersistentOpsInbox(repository)
        self._interval_seconds = float(channel_config.poll_interval_seconds)
        self._sync_lock = asyncio.Lock()
        self._wake_up = asyncio.Event()
        self._trigger_requested = False
        self._task: asyncio.Task[None] | None = None
        self._closed = False
        self._last_summary: BrainChannelSyncSummary | None = None
        self._outbound_sent_count = 0

    @property
    def last_summary(self) -> BrainChannelSyncSummary | None:
        return self._last_summary

    @property
    def outbound_sent_count(self) -> int:
        """累计成功向中间件发布上行消息/提案的次数（用于零外部副作用重试判定）。"""
        return self._outbound_sent_count

    def set_on_new_inbound(self, callback: Callable[[], Any] | None) -> None:
        """注册新下行消息安全落库后的唤醒回调（通常绑定 `BrainRuntime.notify_new_messages`）。"""
        self._on_new_inbound = callback

    def trigger_now(self) -> None:
        """立即唤醒下行后台拉取循环。"""
        self._trigger_requested = True
        self._wake_up.set()

    def set_interval_seconds(self, seconds: float) -> None:
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('下行轮询间隔必须为正数秒')
        self._interval_seconds = float(seconds)
        self._wake_up.set()

    def _ensure_client(self) -> MiddlewareClient:
        if self._client is None:
            self._client = MiddlewareClient(
                str(self._middleware_config.base_url),
                timeout_seconds=self._middleware_config.request_timeout_seconds,
            )
            self._owns_client = True
        return self._client

    def _notify_new_inbound(self) -> None:
        callback = self._on_new_inbound
        if callback is None:
            return
        try:
            outcome = callback()
            if inspect.isawaitable(outcome):
                asyncio.create_task(outcome)
        except Exception as exc:
            logger.warning('唤醒主 Agent 回调执行异常：error_type=%s', type(exc).__name__)

    async def start(self) -> None:
        """启动后台下行消息拉取协程；通道禁用或中间件未配置时安全跳过。"""
        if self._closed:
            raise RuntimeError('主 Agent 消息通道服务已关闭')
        if self._task is not None:
            return
        if not self._channel_config.channel_enabled:
            logger.info('主 Agent 跨平台下行轮询已禁用')
            return
        if not self._middleware_config.enabled:
            logger.info('中间件未启用，暂不启动主 Agent 跨平台下行轮询')
            return
        self._task = asyncio.create_task(self._run(), name='brain-ops-channel-puller')

    async def sync_once(self) -> BrainChannelSyncSummary:
        """单飞拉取并安全持久化待接收开发者下行消息（附件下载校验与 DB 落库均完成后才 ack）。"""
        async with self._sync_lock:
            if self._closed or not self._middleware_config.enabled:
                summary = BrainChannelSyncSummary(pulled=0, saved=0, duplicated=0, failed=0, skipped=True)
                self._last_summary = summary
                return summary

            if self._session.get_access_token() is None:
                summary = BrainChannelSyncSummary(pulled=0, saved=0, duplicated=0, failed=0, skipped=True)
                self._last_summary = summary
                return summary

            client = self._ensure_client()
            pulled = saved = duplicated = failed = 0
            skipped = False

            for _ in range(self._channel_config.max_batch):
                if self._closed:
                    skipped = True
                    break
                req_token = self._session.get_access_token()
                if req_token is None:
                    skipped = True
                    break

                try:
                    async with asyncio.timeout(self._middleware_config.request_timeout_seconds):
                        pulled_item = await client.pull_agent_channel_to_app(token=req_token)
                except asyncio.CancelledError:
                    raise
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code == 401:
                        self._session.invalidate_access_token(req_token)
                    logger.warning('拉取下行消息失败：status=%s', exc.response.status_code)
                    failed += 1
                    skipped = True
                    break
                except Exception as exc:
                    logger.warning('拉取下行消息异常：error_type=%s', type(exc).__name__)
                    failed += 1
                    skipped = True
                    break

                if pulled_item is None:
                    break

                pulled += 1
                msg = pulled_item.message

                try:
                    existing = await self._repo.get_message(msg.message_id)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning(
                        '检查下行消息幂等状态失败：message_id=%s error_type=%s',
                        msg.message_id,
                        type(exc).__name__,
                    )
                    failed += 1
                    skipped = True
                    break

                if existing is not None:
                    duplicated += 1
                else:
                    saved_ok = await self._persist_pulled_message(client=client, msg=msg, req_token=req_token)
                    if not saved_ok:
                        failed += 1
                        skipped = True
                        break
                    saved += 1

                ack_token = self._session.get_access_token() or req_token
                try:
                    async with asyncio.timeout(self._middleware_config.request_timeout_seconds):
                        await client.ack_agent_channel_to_app(
                            token=ack_token,
                            message_id=msg.message_id,
                        )
                except asyncio.CancelledError:
                    raise
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code == 401:
                        self._session.invalidate_access_token(ack_token)
                    logger.warning(
                        '确认下行消息失败：message_id=%s status=%s',
                        msg.message_id,
                        exc.response.status_code,
                    )
                    failed += 1
                    skipped = True
                    break
                except Exception as exc:
                    logger.warning(
                        '确认下行消息异常：message_id=%s error_type=%s',
                        msg.message_id,
                        type(exc).__name__,
                    )
                    failed += 1
                    skipped = True
                    break

            summary = BrainChannelSyncSummary(
                pulled=pulled,
                saved=saved,
                duplicated=duplicated,
                failed=failed,
                skipped=skipped,
            )
            self._last_summary = summary
            if pulled > 0 or failed > 0:
                logger.info(
                    '完成一轮下行消息同步：pulled=%d saved=%d duplicated=%d failed=%d',
                    pulled,
                    saved,
                    duplicated,
                    failed,
                )
            return summary

    async def _persist_pulled_message(
        self,
        *,
        client: MiddlewareClient,
        msg: Any,
        req_token: Any,
    ) -> bool:
        """先流式下载并核验全部 PDF 附件与 SHA-256，再原子落库消息与附件，任一步失败均不 ack。"""
        now = _utc_now()
        att_snapshots: list[BrainChannelAttachmentSnapshot] = []
        att_records: list[BrainChannelAttachmentRecord] = []

        for att in msg.attachments:
            dl_token = self._session.get_access_token() or req_token
            try:
                async with asyncio.timeout(self._middleware_config.request_timeout_seconds):
                    downloaded = await client.download_agent_channel_pdf(
                        token=dl_token,
                        file_id=att.file_id,
                        filename=att.filename,
                        expected_sha256=att.sha256,
                        max_bytes=self._channel_config.max_file_bytes,
                    )
                stored = await self._file_store.save_pdf(
                    direction='inbound',
                    file_id=att.file_id,
                    content=downloaded.content,
                    expected_sha256=att.sha256,
                    max_bytes=self._channel_config.max_file_bytes,
                )
            except asyncio.CancelledError:
                raise
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 401:
                    self._session.invalidate_access_token(dl_token)
                logger.warning(
                    '下载下行 PDF 附件失败：message_id=%s file_id=%s status=%s',
                    msg.message_id,
                    att.file_id,
                    exc.response.status_code,
                )
                return False
            except Exception as exc:
                logger.warning(
                    '校验或落盘下行 PDF 附件失败：message_id=%s file_id=%s error_type=%s',
                    msg.message_id,
                    att.file_id,
                    type(exc).__name__,
                )
                return False

            att_snapshots.append(
                BrainChannelAttachmentSnapshot(
                    file_id=stored.file_id,
                    filename=att.filename,
                    size_bytes=stored.size_bytes,
                    sha256=stored.sha256,
                    page_count=stored.page_count,
                )
            )
            att_records.append(
                BrainChannelAttachmentRecord(
                    file_id=stored.file_id,
                    direction='inbound',
                    message_id=msg.message_id,
                    original_filename=att.filename,
                    rel_path=stored.rel_path,
                    mime_type='application/pdf',
                    size_bytes=stored.size_bytes,
                    sha256=stored.sha256,
                    page_count=stored.page_count,
                    created_at=now,
                )
            )

        record = BrainChannelMessageRecord(
            message_id=msg.message_id,
            direction='inbound',
            message_type='message',
            seq=msg.seq,
            title=None,
            content=msg.content,
            reply_to_message_id=msg.reply_to_message_id,
            sender_userid=msg.sender.userid if msg.sender is not None else None,
            sender_username=msg.sender.username if msg.sender is not None else None,
            attachments=tuple(att_snapshots),
            inbox_status='unread',
            sent_at=msg.sent_at,
            created_at=msg.created_at,
            consumed_at=None,
        )

        try:
            inserted = await self._repo.save_inbound_message(record, att_records)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                '落库下行消息失败：message_id=%s error_type=%s',
                msg.message_id,
                type(exc).__name__,
            )
            return False

        if inserted:
            await self.inbox.record_persisted_inbound(record)
            self._notify_new_inbound()
        return True

    def _validate_reply_to_id(self, reply_to_message_id: str | None) -> str | None:
        if reply_to_message_id is None:
            return None
        cleaned = reply_to_message_id.strip()
        if not cleaned:
            return None
        if _MESSAGE_ID_RE.fullmatch(cleaned) is None:
            raise OpsChannelError(
                'invalid_arguments',
                '引用的 reply_to_message_id 格式不合法（需为 8~128 位字母数字及 ._:-）。',
                required_action='请从上下文或 `list_recent_ops_messages` 复制完整的 `message_id`，或不传该字段。',
            )
        return cleaned

    def _require_ready_token(self) -> Any:
        if self._closed:
            raise OpsChannelError(
                'dependency_unavailable',
                '主 Agent 消息通道服务已关闭。',
                required_action='请结束本轮并等待系统重启恢复。',
            )
        if not self._middleware_config.enabled:
            raise OpsChannelError(
                'middleware_unavailable',
                'middleware-service 未启用，当前无法跨平台发送消息或提案。',
                required_action='请先检查 MiddlewareClientConfig 的 base_url 与 secret 配置。',
            )
        token = self._session.get_access_token()
        if token is None:
            raise OpsChannelError(
                'middleware_unavailable',
                '当前平台会话令牌尚未就绪，暂无法向中央指挥台发送消息。',
                required_action='可先将待发送要点记录到工作区，稍候重试发送。',
            )
        return token

    async def _prepare_and_upload_attachments(
        self,
        *,
        items: Sequence[MarkdownPdfAttachmentInput | Mapping[str, Any]],
        message_id: str,
        token: Any,
    ) -> tuple[list[str], list[BrainChannelAttachmentSnapshot], list[BrainChannelAttachmentRecord]]:
        if len(items) > AGENT_CHANNEL_MAX_ATTACHMENTS:
            raise OpsChannelError(
                'invalid_arguments',
                f'单条消息最多附带 {AGENT_CHANNEL_MAX_ATTACHMENTS} 份 PDF 附件。',
                required_action='请精简或合并附件数量后重试。',
            )

        client = self._ensure_client()
        file_ids: list[str] = []
        snapshots: list[BrainChannelAttachmentSnapshot] = []
        records: list[BrainChannelAttachmentRecord] = []
        now = _utc_now()

        for raw_item in items:
            # 统一规范化字典与模型入参，确保调用方传 dict 或 MarkdownPdfAttachmentInput 行为一致。
            item = (
                raw_item
                if isinstance(raw_item, MarkdownPdfAttachmentInput)
                else MarkdownPdfAttachmentInput.model_validate(raw_item)
            )
            safe_name = _normalize_pdf_filename(item.filename)
            if not item.markdown_content.strip():
                raise OpsChannelError(
                    'invalid_arguments',
                    f'附件 `{safe_name}` 的 Markdown 内容不能为空白。',
                    required_action='请补充有效的附件正文或移除空附件。',
                )
            try:
                pdf_bytes = await asyncio.to_thread(
                    render_markdown_to_pdf_bytes,
                    item.markdown_content,
                    title=None,
                )
            except Exception as exc:
                raise OpsChannelError(
                    'conversion_failed',
                    f'将附件 `{safe_name}` 转换为 PDF 失败。',
                    required_action='请简化复杂 Markdown 排版后重试。',
                ) from exc

            if len(pdf_bytes) > self._channel_config.max_file_bytes:
                raise OpsChannelError(
                    'file_too_large',
                    f'附件 `{safe_name}` 转换后的 PDF 体积超出上限。',
                    required_action='请拆分或精简该附件内容后重试。',
                )

            req_token = self._session.get_access_token() or token
            try:
                async with asyncio.timeout(self._middleware_config.request_timeout_seconds):
                    uploaded = await client.upload_agent_channel_pdf(
                        token=req_token,
                        filename=safe_name,
                        content=pdf_bytes,
                        max_bytes=self._channel_config.max_file_bytes,
                    )
            except asyncio.CancelledError:
                raise
            except httpx.HTTPStatusError as exc:
                raise self._map_http_error(exc, req_token=req_token, action='预上传 PDF 附件') from None
            except Exception as exc:
                logger.warning('预上传上行 PDF 附件异常：error_type=%s', type(exc).__name__)
                raise OpsChannelError(
                    'middleware_unavailable',
                    '跨平台预上传 PDF 附件失败，外部消息总线暂不可达。',
                    required_action='请稍后重试发送。',
                ) from exc

            stored = await self._file_store.save_pdf(
                direction='outbound',
                file_id=uploaded.file_id,
                content=pdf_bytes,
                expected_sha256=uploaded.sha256,
                max_bytes=self._channel_config.max_file_bytes,
            )
            file_ids.append(uploaded.file_id)
            snapshots.append(
                BrainChannelAttachmentSnapshot(
                    file_id=stored.file_id,
                    filename=safe_name,
                    size_bytes=stored.size_bytes,
                    sha256=stored.sha256,
                    page_count=stored.page_count,
                )
            )
            records.append(
                BrainChannelAttachmentRecord(
                    file_id=stored.file_id,
                    direction='outbound',
                    message_id=message_id,
                    original_filename=safe_name,
                    rel_path=stored.rel_path,
                    mime_type='application/pdf',
                    size_bytes=stored.size_bytes,
                    sha256=stored.sha256,
                    page_count=stored.page_count,
                    created_at=now,
                )
            )

        return file_ids, snapshots, records

    def _map_http_error(
        self,
        exc: httpx.HTTPStatusError,
        *,
        req_token: Any,
        action: str,
    ) -> OpsChannelError:
        status = exc.response.status_code
        if status == 401:
            self._session.invalidate_access_token(req_token)
            return OpsChannelError(
                'middleware_unavailable',
                f'{action}时平台会话令牌已失效。',
                required_action='系统将自动重新登录续期，请稍后重试发送。',
            )
        if status in (413, 422):
            return OpsChannelError(
                'invalid_arguments',
                f'{action}被拒绝（HTTP {status}），正文、Frontmatter 或附件参数不符合契约限制。',
                required_action='请精简正文或检查参数格式后重试。',
            )
        if status in (403, 404, 409):
            return OpsChannelError(
                'channel_rejected',
                f'{action}被中间件拒绝（HTTP {status}）。',
                required_action='请核对发送参数、引用 ID 或应用授权状态后重试。',
                retryable=False if status == 403 else True,
            )
        return OpsChannelError(
            'middleware_unavailable',
            f'{action}暂未成功（HTTP {status}），外部消息总线或存储暂不可用。',
            required_action='请稍后重试。',
        )

    async def _publish_and_persist(
        self,
        *,
        message_type: str,
        title: str | None,
        content: str,
        reply_to_message_id: str | None,
        markdown_attachments: Sequence[MarkdownPdfAttachmentInput | Mapping[str, Any]],
    ) -> OpsSendMessageResult:
        clean_reply_to = self._validate_reply_to_id(reply_to_message_id)
        if len(content.encode('utf-8')) > AGENT_CHANNEL_MAX_CONTENT_BYTES:
            raise OpsChannelError(
                'invalid_arguments',
                f'消息正文 UTF-8 字节数超过上限（{AGENT_CHANNEL_MAX_CONTENT_BYTES} 字节）。',
                required_action='请将长篇数据报告放入 `markdown_attachments`（自动转 PDF）并精简主正文后重试。',
            )

        token = self._require_ready_token()
        message_id = f'{self._channel_config.message_id_prefix}{uuid4().hex}'
        sent_at = _utc_now()
        file_ids, att_snapshots, att_records = await self._prepare_and_upload_attachments(
            items=markdown_attachments,
            message_id=message_id,
            token=token,
        )

        payload = AgentChannelToOpsPublishRequest(
            message_id=message_id,
            message_type=message_type,  # type: ignore[arg-type]
            content=content,
            attachment_file_ids=file_ids,
            reply_to_message_id=clean_reply_to,
            sent_at=sent_at,
        )
        client = self._ensure_client()
        publish_token = self._session.get_access_token() or token
        try:
            async with asyncio.timeout(self._middleware_config.request_timeout_seconds):
                published = await client.publish_agent_channel_to_ops(
                    token=publish_token,
                    payload=payload,
                )
        except asyncio.CancelledError:
            raise
        except httpx.HTTPStatusError as exc:
            raise self._map_http_error(exc, req_token=publish_token, action='上行发布消息') from None
        except Exception as exc:
            logger.warning('上行发布消息异常：error_type=%s', type(exc).__name__)
            raise OpsChannelError(
                'middleware_unavailable',
                '向中央指挥台发布消息失败，外部消息总线暂不可达。',
                required_action='请稍后重试发送。',
            ) from exc

        self._outbound_sent_count += 1
        record = BrainChannelMessageRecord(
            message_id=published.message_id,
            direction='outbound',
            message_type=message_type,  # type: ignore[arg-type]
            seq=published.seq,
            title=title,
            content=content,
            reply_to_message_id=clean_reply_to,
            sender_userid=None,
            sender_username=None,
            attachments=tuple(att_snapshots),
            inbox_status='sent',
            sent_at=sent_at,
            created_at=published.created_at,
            consumed_at=None,
        )
        try:
            await self._repo.save_outbound_message(record, att_records)
        except Exception as exc:
            logger.warning(
                '上行消息已发送但本地发件箱落库失败：message_id=%s error_type=%s',
                published.message_id,
                type(exc).__name__,
            )

        return OpsSendMessageResult(
            message_id=published.message_id,
            message_type=message_type,  # type: ignore[arg-type]
            title=title,
            reply_to_message_id=clean_reply_to,
            sent_at=sent_at,
            attachments=tuple(
                OpsAttachmentSummary(
                    file_id=item.file_id,
                    filename=item.filename,
                    size_bytes=item.size_bytes,
                    page_count=item.page_count,
                )
                for item in att_snapshots
            ),
        )

    async def send_message(
        self,
        *,
        content: str,
        reply_to_message_id: str | None = None,
        markdown_attachments: Sequence[MarkdownPdfAttachmentInput | Mapping[str, Any]] = (),
    ) -> OpsSendMessageResult:
        """向开发者发送常规消息或回复，支持可选引用 ID 与 Markdown→PDF 附件。"""
        if not content.strip() and not markdown_attachments:
            raise OpsChannelError(
                'invalid_arguments',
                '消息正文与 Markdown 附件不能同时为空。',
                required_action='请填写发送给开发者的正文，或至少附带一份待转 PDF 的报告。',
            )
        return await self._publish_and_persist(
            message_type='message',
            title=None,
            content=content,
            reply_to_message_id=reply_to_message_id,
            markdown_attachments=markdown_attachments,
        )

    async def list_proposal_drafts(self) -> tuple[ProposalDraftSummary, ...]:
        """列出本地草稿箱全部提案草稿（按更新时间倒序）。"""
        try:
            items = await self._file_store.list_proposal_drafts()
        except ValueError as exc:
            raise OpsChannelError('invalid_arguments', str(exc)) from None
        except Exception as exc:
            logger.warning('读取提案草稿列表失败：error_type=%s', type(exc).__name__)
            raise OpsChannelError(
                'storage_unavailable',
                '本地提案草稿存储暂不可读取。',
                required_action='请稍后重试。',
            ) from exc
        return tuple(
            ProposalDraftSummary(
                draft_id=d.draft_id,
                title=d.title,
                category=d.category,
                priority=d.priority,
                status=d.status,
                sent_message_id=d.sent_message_id,
                char_count=len(d.body_markdown.strip()),
                created_at=d.created_at,
                updated_at=d.updated_at,
            )
            for d in items
        )

    async def get_proposal_draft(self, draft_id: str) -> ProposalDraftDetail | None:
        """读取单个提案草稿完整元信息与 Markdown 正文。"""
        clean_id = draft_id.strip()
        if not clean_id or re.fullmatch(PROPOSAL_DRAFT_ID_PATTERN, clean_id) is None:
            raise OpsChannelError(
                'invalid_arguments',
                '草稿 draft_id 格式不合法（须为 3~64 位小写字母、数字、下划线或短横线）。',
                required_action='请从 `list_proposal_drafts` 复制完整的 `draft_id` 后重试。',
            )
        try:
            draft = await self._file_store.read_proposal_draft(clean_id)
        except Exception as exc:
            logger.warning('读取提案草稿失败：draft_id=%s error_type=%s', clean_id, type(exc).__name__)
            raise OpsChannelError(
                'storage_unavailable',
                '读取本地提案草稿失败。',
                required_action='请稍后重试。',
            ) from exc
        if draft is None:
            return None
        return self._to_draft_detail(draft)

    def _to_draft_detail(self, draft: StoredProposalDraft) -> ProposalDraftDetail:
        return ProposalDraftDetail(
            draft_id=draft.draft_id,
            title=draft.title,
            category=draft.category,
            priority=draft.priority,
            status=draft.status,
            sent_message_id=draft.sent_message_id,
            body_markdown=draft.body_markdown,
            char_count=len(draft.body_markdown.strip()),
            created_at=draft.created_at,
            updated_at=draft.updated_at,
        )

    async def save_proposal_draft(
        self,
        *,
        draft_id: str | None = None,
        title: str | None = None,
        category: OpsProposalCategory | None = None,
        priority: OpsProposalPriority | None = None,
        mode: ProposalDraftEditMode = 'overwrite',
        content: str | None = None,
        old_text: str | None = None,
        new_text: str | None = None,
    ) -> ProposalDraftDetail:
        """新建或修订本地提案草稿；每次修改自动复位为 `draft` 待发送状态。"""
        now = _utc_now()
        if draft_id is not None and draft_id.strip():
            target_id = draft_id.strip()
            if re.fullmatch(PROPOSAL_DRAFT_ID_PATTERN, target_id) is None:
                raise OpsChannelError(
                    'invalid_arguments',
                    'draft_id 格式不合法（仅允许 3~64 位小写字母、数字、下划线或短横线）。',
                    required_action='请修改 draft_id 格式或留空让系统自动生成。',
                )
        else:
            target_id = f'draft_{now:%Y%m%d}_{uuid4().hex[:8]}'

        existing = await self._file_store.read_proposal_draft(target_id)
        if existing is None:
            if mode != 'overwrite':
                raise OpsChannelError(
                    'invalid_arguments',
                    f'草稿 `{target_id}` 尚不存在，仅已存在的草稿支持 `{mode}` 编辑模式。',
                    required_action='请使用默认 `mode="overwrite"` 先创建该草稿，或先调用 `list_proposal_drafts` 核对 ID。',
                )
            clean_title = (title or '').strip()[:150]
            if not clean_title:
                raise OpsChannelError(
                    'invalid_arguments',
                    '新建提案草稿时必须提供非空白 `title`。',
                    required_action='请填写清晰的提案标题后重试。',
                )
            if category is None:
                raise OpsChannelError(
                    'invalid_arguments',
                    '新建提案草稿时必须指定提案类别 `category`（`capability_upgrade` / `business_adjustment` / `other`）。',
                    required_action='请选择三大类别之一后重试。',
                )
            clean_body = _FRONTMATTER_BLOCK_RE.sub('', content or '', count=1).strip()
            if not clean_body:
                raise OpsChannelError(
                    'invalid_arguments',
                    '新建提案草稿时必须提供非空白 `content` 正文。',
                    required_action='请补充提案正文后重试。',
                )
            resolved_priority: OpsProposalPriority = priority or 'medium'
            resolved_category: OpsProposalCategory = category
            created_at = now
        else:
            clean_title = title.strip()[:150] if isinstance(title, str) and title.strip() else existing.title
            if title is not None and not title.strip():
                raise OpsChannelError(
                    'invalid_arguments',
                    '传入的 `title` 不能为空白。',
                    required_action='如需保留原标题请省略 `title`，否则请提供非空白标题。',
                )
            resolved_category = category if category is not None else existing.category
            resolved_priority = priority if priority is not None else existing.priority
            created_at = existing.created_at

            if mode == 'overwrite':
                if content is None:
                    clean_body = existing.body_markdown.strip()
                else:
                    clean_body = _FRONTMATTER_BLOCK_RE.sub('', content, count=1).strip()
                    if not clean_body:
                        raise OpsChannelError(
                            'invalid_arguments',
                            '覆写模式下传入的 `content` 不能为空白。',
                            required_action='如需仅更新标题或分类，请省略 `content`；如需修改正文，请传入有效内容。',
                        )
            elif mode == 'append':
                addition = _FRONTMATTER_BLOCK_RE.sub('', content or '', count=1).strip()
                if not addition:
                    raise OpsChannelError(
                        'invalid_arguments',
                        '`mode="append"` 时必须提供非空白追加内容 `content`。',
                        required_action='请填写待追加的 Markdown 内容后重试。',
                    )
                base_body = existing.body_markdown.rstrip()
                clean_body = f'{base_body}\n\n{addition}'.strip() if base_body else addition
            else:
                if not old_text:
                    raise OpsChannelError(
                        'invalid_arguments',
                        '`mode="replace"` 时必须提供非空 `old_text`。',
                        required_action='请先调用 `read_proposal_draft` 查看原文并传入待替换片段。',
                    )
                if new_text is None:
                    raise OpsChannelError(
                        'invalid_arguments',
                        '`mode="replace"` 时必须提供 `new_text`（允许为空字符串以删除旧片段）。',
                        required_action='请补充 `new_text` 参数后重试。',
                    )
                hit_count = existing.body_markdown.count(old_text)
                if hit_count == 0:
                    raise OpsChannelError(
                        'invalid_arguments',
                        '未在草稿正文中找到与 `old_text` 完全匹配的片段。',
                        required_action='请调用 `read_proposal_draft` 核对原文空白与标点后精确重试。',
                    )
                if hit_count > 1:
                    raise OpsChannelError(
                        'invalid_arguments',
                        f'`old_text` 在草稿中出现了 {hit_count} 次，无法确定唯一替换位置。',
                        required_action='请扩大 `old_text` 前后上下文使之唯一匹配 1 处后重试。',
                    )
                replaced = existing.body_markdown.replace(old_text, new_text, 1).strip()
                if not replaced:
                    raise OpsChannelError(
                        'invalid_arguments',
                        '局部替换后草稿正文不能为空。',
                        required_action='请保留有效正文内容；如不再需要此草稿请调用 `delete_proposal_draft`。',
                    )
                clean_body = replaced

        draft = StoredProposalDraft(
            draft_id=target_id,
            title=clean_title,
            category=resolved_category,
            priority=resolved_priority,
            body_markdown=f'{clean_body}\n',
            status='draft',
            sent_message_id=None,
            created_at=created_at,
            updated_at=now,
        )
        try:
            saved = await self._file_store.write_proposal_draft(draft)
        except ValueError as exc:
            raise OpsChannelError(
                'invalid_arguments',
                str(exc),
                required_action='请精简草稿体积或删除不再需要的旧草稿后重试。',
            ) from None
        except Exception as exc:
            logger.warning('写入提案草稿失败：draft_id=%s error_type=%s', target_id, type(exc).__name__)
            raise OpsChannelError(
                'storage_unavailable',
                '写入本地提案草稿失败。',
                required_action='请稍后重试。',
            ) from exc
        return self._to_draft_detail(saved)

    async def delete_proposal_draft(self, draft_id: str) -> bool:
        """删除指定提案草稿文件。"""
        clean_id = draft_id.strip()
        if not clean_id or re.fullmatch(PROPOSAL_DRAFT_ID_PATTERN, clean_id) is None:
            raise OpsChannelError(
                'invalid_arguments',
                'draft_id 格式不合法。',
                required_action='请从 `list_proposal_drafts` 复制完整 `draft_id` 后重试。',
            )
        try:
            return await self._file_store.delete_proposal_draft(clean_id)
        except Exception as exc:
            logger.warning('删除提案草稿失败：draft_id=%s error_type=%s', clean_id, type(exc).__name__)
            raise OpsChannelError(
                'storage_unavailable',
                '删除本地提案草稿失败。',
                required_action='请稍后重试。',
            ) from exc

    async def send_proposal(
        self,
        *,
        draft_id: str,
        reply_to_message_id: str | None = None,
        markdown_attachments: Sequence[MarkdownPdfAttachmentInput | Mapping[str, Any]] = (),
    ) -> OpsSendMessageResult:
        """引用已定稿草稿（`draft_id`），拼装标准 YAML Frontmatter 并提交正式提案。"""
        clean_id = draft_id.strip()
        if not clean_id or re.fullmatch(PROPOSAL_DRAFT_ID_PATTERN, clean_id) is None:
            raise OpsChannelError(
                'invalid_arguments',
                'draft_id 格式不合法。',
                required_action='请先调用 `list_proposal_drafts` 查看可用草稿，或用 `save_proposal_draft` 起草提案。',
            )
        try:
            draft = await self._file_store.read_proposal_draft(clean_id)
        except Exception as exc:
            logger.warning('读取待发送提案草稿失败：draft_id=%s error_type=%s', clean_id, type(exc).__name__)
            raise OpsChannelError(
                'storage_unavailable',
                '读取待发送提案草稿失败。',
                required_action='请稍后重试。',
            ) from exc

        if draft is None:
            raise OpsChannelError(
                'invalid_arguments',
                f'未找到草稿 `{clean_id}`。',
                required_action='请先调用 `save_proposal_draft` 创建提案草稿，或调用 `list_proposal_drafts` 核对 ID。',
            )
        if draft.status == 'sent' and draft.sent_message_id:
            raise OpsChannelError(
                'invalid_arguments',
                f'草稿 `{clean_id}` 已作为正式提案 `{draft.sent_message_id}` 发送，为防重复投递已拦截本次发送。',
                required_action='如需提交修订版，请先调用 `save_proposal_draft` 修改草稿正文/标题（状态会自动重置为待发送）或新建一份草稿后再发送。',
            )

        clean_title, full_markdown = build_proposal_markdown(
            title=draft.title,
            category=draft.category,
            priority=draft.priority,
            body_markdown=draft.body_markdown,
        )
        result = await self._publish_and_persist(
            message_type='proposal',
            title=clean_title,
            content=full_markdown,
            reply_to_message_id=reply_to_message_id,
            markdown_attachments=markdown_attachments,
        )

        try:
            await self._file_store.write_proposal_draft(
                StoredProposalDraft(
                    draft_id=draft.draft_id,
                    title=draft.title,
                    category=draft.category,
                    priority=draft.priority,
                    body_markdown=draft.body_markdown,
                    status='sent',
                    sent_message_id=result.message_id,
                    created_at=draft.created_at,
                    updated_at=_utc_now(),
                )
            )
        except Exception as exc:
            logger.warning(
                '提案已发送但更新草稿已发送状态失败：draft_id=%s message_id=%s error_type=%s',
                clean_id,
                result.message_id,
                type(exc).__name__,
            )
        return result

    async def get_message_detail(self, message_id: str) -> OpsMessageDetail | None:
        """按 `message_id` 从本地持久化仓储查阅历史消息或提案完整原文。"""
        clean_id = message_id.strip()
        if not clean_id:
            return None
        try:
            record = await self._repo.get_message(clean_id)
        except BrainChannelStorageUnavailableError as exc:
            raise OpsChannelError(
                'storage_unavailable',
                '本地历史消息存储暂不可用，无法读取消息详情。',
                required_action='请稍后重试。',
            ) from exc
        if record is None:
            return None
        return OpsMessageDetail(
            message_id=record.message_id,
            direction=record.direction,
            message_type=record.message_type,
            title=record.title or extract_proposal_title(record.content),
            content=record.content,
            reply_to_message_id=record.reply_to_message_id,
            sender_username=record.sender_username,
            sent_at=record.sent_at,
            attachments=tuple(
                OpsAttachmentSummary(
                    file_id=item.file_id,
                    filename=item.filename,
                    size_bytes=item.size_bytes,
                    page_count=item.page_count,
                )
                for item in record.attachments
            ),
        )

    async def list_recent_messages(
        self,
        *,
        limit: int = 10,
        direction: OpsMessageDirectionFilter = 'all',
        message_type: OpsMessageTypeFilter = 'all',
    ) -> tuple[OpsMessageSummary, ...]:
        """只读列出近期与开发者往来记录。"""
        try:
            records = await self._repo.list_recent_messages(
                limit=limit,
                direction=None if direction == 'all' else direction,
                message_type=None if message_type == 'all' else message_type,
            )
        except BrainChannelStorageUnavailableError as exc:
            raise OpsChannelError(
                'storage_unavailable',
                '本地历史消息存储暂不可用，无法列出近期消息。',
                required_action='请稍后重试。',
            ) from exc

        results: list[OpsMessageSummary] = []
        for record in records:
            excerpt, truncated = render_quoted_excerpt(record.content, max_chars=120)
            if truncated and excerpt:
                excerpt = f'{excerpt}……'
            results.append(
                OpsMessageSummary(
                    message_id=record.message_id,
                    direction=record.direction,
                    message_type=record.message_type,
                    title=record.title or extract_proposal_title(record.content),
                    excerpt=excerpt,
                    reply_to_message_id=record.reply_to_message_id,
                    sender_username=record.sender_username,
                    sent_at=record.sent_at,
                    attachment_count=len(record.attachments),
                )
            )
        return tuple(results)

    async def has_attachment(self, file_id: str) -> bool:
        """校验 `file_id` 是否属于本通道已登记的有效 PDF 附件。"""
        clean_id = file_id.strip()
        if not clean_id:
            return False
        record = await self._repo.get_attachment(clean_id)
        return record is not None

    async def load_attachment_pdf(self, file_id: str) -> bytes:
        """读取本地已持久化通道 PDF 字节流供 `view_pdf` 分页渲染。"""
        clean_id = file_id.strip()
        if not clean_id:
            raise OpsChannelError(
                'file_unavailable',
                'PDF 附件 file_id 不能为空白。',
                required_action='请填入消息详情中的完整 `file_id`。',
            )
        record = await self._repo.get_attachment(clean_id)
        if record is None:
            raise OpsChannelError(
                'file_unavailable',
                '未找到该 `file_id` 对应的通道 PDF 附件。',
                required_action='请使用消息或提案正文中的完整 `file_id` 重试。',
            )
        return await self._file_store.read_pdf_bytes(record.rel_path)

    async def get_attachment_filename(self, file_id: str) -> str | None:
        clean_id = file_id.strip()
        if not clean_id:
            return None
        record = await self._repo.get_attachment(clean_id)
        return record.original_filename if record is not None else None

    async def _wait_for_token(self) -> bool:
        while not self._closed:
            if self._session.get_access_token() is not None:
                return True
            self._wake_up.clear()
            if self._session.get_access_token() is not None or self._closed:
                return not self._closed
            try:
                await asyncio.wait_for(self._wake_up.wait(), timeout=0.2)
            except TimeoutError:
                pass
        return False

    async def _sleep_interval(self, cycle_finished_at: float, *, retry_mode: bool) -> None:
        while not self._closed:
            if self._trigger_requested:
                self._trigger_requested = False
                return
            self._wake_up.clear()
            if self._trigger_requested:
                self._trigger_requested = False
                return
            base_interval = (
                min(self._channel_config.retry_interval_seconds, self._interval_seconds)
                if retry_mode
                else self._interval_seconds
            )
            remaining = (cycle_finished_at + base_interval) - self._clock()
            if remaining <= 0:
                return
            try:
                await asyncio.wait_for(self._wake_up.wait(), timeout=remaining)
            except TimeoutError:
                return

    async def _run(self) -> None:
        while not self._closed:
            if not await self._wait_for_token():
                return
            self._trigger_requested = False
            try:
                summary = await self.sync_once()
                retry_mode = summary.skipped
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning('主 Agent 下行消息拉取异常：error_type=%s', type(exc).__name__)
                retry_mode = True
            await self._sleep_interval(self._clock(), retry_mode=retry_mode)

    async def close(self) -> None:
        """优雅停止后台下行拉取循环并释放自建 HTTP 客户端。"""
        self._closed = True
        self._wake_up.set()
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        if self._client is not None:
            if self._owns_client:
                await self._client.close()
            self._client = None


__all__ = [
    'BrainChannelSyncSummary',
    'BrainOpsChannelService',
    'PersistentOpsInbox',
    'build_proposal_markdown',
    'extract_proposal_title',
]
