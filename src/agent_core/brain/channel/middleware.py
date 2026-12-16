"""middleware-service 平台会话与 `agent-channel` 双向消息/PDF 附件异步 HTTP 客户端。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import datetime
import hashlib
import logging
from pathlib import PurePath
import re
import time
from typing import Literal, Protocol

import httpx
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StrictStr,
    field_validator,
    model_validator,
)

from ..config import MiddlewareClientConfig

logger = logging.getLogger(__name__)

AGENT_CHANNEL_MESSAGE_ID_PATTERN = r'^[A-Za-z0-9][A-Za-z0-9._:-]{7,127}$'
AGENT_CHANNEL_MAX_CONTENT_BYTES = 256 * 1024
AGENT_CHANNEL_MAX_ATTACHMENTS = 5
AGENT_CHANNEL_DEFAULT_MAX_FILE_BYTES = 20 * 1024 * 1024

_MESSAGE_ID_RE = re.compile(AGENT_CHANNEL_MESSAGE_ID_PATTERN)
_SHA256_RE = re.compile(r'^[0-9a-f]{64}$')
_PROPOSAL_FRONTMATTER_RE = re.compile(r'^\s*---\r?\n.*?\r?\n---(?:\r?\n|$)', re.DOTALL)


class MiddlewareSessionResponse(BaseModel):
    """平台登录或心跳续期后的会话参数。"""

    model_config = ConfigDict(frozen=True, extra='ignore')

    code: str = Field(pattern=r'^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$')
    expires_in_seconds: int = Field(gt=0, strict=True)
    heartbeat_interval_seconds: int = Field(gt=0, strict=True)

    @model_validator(mode='after')
    def valid_interval(self) -> MiddlewareSessionResponse:
        if self.heartbeat_interval_seconds >= self.expires_in_seconds:
            raise ValueError('心跳间隔必须小于会话有效期')
        return self


class MiddlewareLoginResponse(MiddlewareSessionResponse):
    """平台登录响应（包含平台访问令牌）。"""

    access_token: SecretStr = Field(min_length=1)
    token_type: Literal['bearer']


def _normalize_pdf_filename(filename: str) -> str:
    """清洗并确保跨平台传输文件名以 `.pdf` 结尾，剥离路径片段。"""
    base = PurePath((filename or '').replace('\\', '/')).name.strip()
    if not base or base in ('.', '..'):
        base = 'attachment.pdf'
    if not base.lower().endswith('.pdf'):
        base = f'{base}.pdf'
    return base[:255]


def _require_aware_datetime(value: object, *, label: str) -> datetime:
    if isinstance(value, (int, float, bool)):
        raise ValueError(f'{label} 必须为带时区的 ISO-8601 字符串')
    return value  # type: ignore[return-value]


AgentChannelMessageType = Literal['message', 'proposal']


class AgentChannelSender(BaseModel):
    """ops-platform 下行消息携带的可选发送人信息。"""

    model_config = ConfigDict(frozen=True, extra='ignore')

    userid: StrictStr = Field(min_length=1, max_length=128)
    username: StrictStr = Field(min_length=1, max_length=200)

    @model_validator(mode='after')
    def _validate_non_blank(self) -> AgentChannelSender:
        if not self.userid.strip() or not self.username.strip():
            raise ValueError('发送人 userid 与 username 不能为空白')
        return self


class AgentChannelAttachment(BaseModel):
    """agent-channel 下行消息附带的纯 PDF 元数据。"""

    model_config = ConfigDict(frozen=True, extra='ignore')

    file_id: StrictStr = Field(min_length=1, max_length=128)
    filename: StrictStr = Field(min_length=1, max_length=255)
    mime_type: Literal['application/pdf']
    size_bytes: int = Field(ge=1, strict=True)
    sha256: StrictStr = Field(pattern=r'^[0-9a-fA-F]{64}$')

    @model_validator(mode='after')
    def _validate_non_blank(self) -> AgentChannelAttachment:
        if not self.file_id.strip() or not self.filename.strip():
            raise ValueError('附件 file_id 与 filename 不能为空白')
        return self


class AgentChannelToOpsPublishRequest(BaseModel):
    """向中间件 `to-ops/publish` 发布上行消息或正式 `proposal` 的请求体。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    message_id: StrictStr = Field(pattern=AGENT_CHANNEL_MESSAGE_ID_PATTERN)
    message_type: AgentChannelMessageType
    content: StrictStr
    attachment_file_ids: list[StrictStr] = Field(default_factory=list)
    reply_to_message_id: StrictStr | None = None
    sent_at: AwareDatetime

    @field_validator('sent_at', mode='before')
    @classmethod
    def _reject_numeric_sent_at(cls, value: object) -> object:
        return _require_aware_datetime(value, label='sent_at')

    @model_validator(mode='after')
    def _validate_publish_payload(self) -> AgentChannelToOpsPublishRequest:
        if len(self.content.encode('utf-8')) > AGENT_CHANNEL_MAX_CONTENT_BYTES:
            raise ValueError(f'消息正文 UTF-8 字节数不能超过 {AGENT_CHANNEL_MAX_CONTENT_BYTES} 字节')
        if len(self.attachment_file_ids) > AGENT_CHANNEL_MAX_ATTACHMENTS:
            raise ValueError(f'单条消息最多绑定 {AGENT_CHANNEL_MAX_ATTACHMENTS} 个 PDF 附件')
        cleaned_ids = [item.strip() for item in self.attachment_file_ids]
        if any(not item or item != raw for item, raw in zip(cleaned_ids, self.attachment_file_ids, strict=True)):
            raise ValueError('attachment_file_ids 不能包含空白或带首尾空白的 ID')
        if len(set(cleaned_ids)) != len(cleaned_ids):
            raise ValueError('attachment_file_ids 不能包含重复项')
        if self.reply_to_message_id is not None and _MESSAGE_ID_RE.fullmatch(self.reply_to_message_id) is None:
            raise ValueError('reply_to_message_id 格式不合法')

        has_attachments = len(cleaned_ids) > 0
        if self.message_type == 'proposal':
            if not self.content.strip():
                raise ValueError('proposal 正文不能为空白')
            if _PROPOSAL_FRONTMATTER_RE.match(self.content) is None:
                raise ValueError('proposal 正文必须以 --- YAML Frontmatter 块开头')
        elif not has_attachments and not self.content.strip():
            raise ValueError('message 无附件时正文不能为空白')
        return self


class AgentChannelToOpsPublishResponse(BaseModel):
    """向中间件 `to-ops/publish` 发布上行消息成功响应（201）。"""

    model_config = ConfigDict(frozen=True, extra='ignore')

    message_id: StrictStr = Field(pattern=AGENT_CHANNEL_MESSAGE_ID_PATTERN)
    source_platform_code: StrictStr = Field(min_length=1, max_length=64)
    seq: int = Field(ge=1, strict=True)
    status: Literal['published']
    duplicate: bool = Field(strict=True)
    attachment_count: int = Field(ge=0, strict=True)
    created_at: AwareDatetime


class AgentChannelDownstreamMessage(BaseModel):
    """`to-app/pull` 认领到的单条下行开发者消息。"""

    model_config = ConfigDict(frozen=True, extra='ignore')

    message_id: StrictStr = Field(pattern=AGENT_CHANNEL_MESSAGE_ID_PATTERN)
    target_platform_code: StrictStr = Field(min_length=1, max_length=64)
    seq: int = Field(ge=1, strict=True)
    message_type: Literal['message'] = 'message'
    content: StrictStr
    attachments: list[AgentChannelAttachment] = Field(default_factory=list)
    reply_to_message_id: StrictStr | None = None
    sender: AgentChannelSender | None = None
    sent_at: AwareDatetime
    created_at: AwareDatetime

    @model_validator(mode='after')
    def _validate_message(self) -> AgentChannelDownstreamMessage:
        if not self.content.strip() and not self.attachments:
            raise ValueError('下行消息正文与附件不能同时为空')
        if self.reply_to_message_id is not None and _MESSAGE_ID_RE.fullmatch(self.reply_to_message_id) is None:
            raise ValueError('下行消息引用的 reply_to_message_id 格式不合法')
        return self


class AgentChannelPullResponse(BaseModel):
    """`to-app/pull` 成功认领响应（200）。"""

    model_config = ConfigDict(frozen=True, extra='ignore')

    message: AgentChannelDownstreamMessage
    lease_expires_at: AwareDatetime


class AgentChannelAckResponse(BaseModel):
    """`to-app/ack` 确认移除下行消息响应（200）。"""

    model_config = ConfigDict(frozen=True, extra='ignore')

    message_id: StrictStr = Field(pattern=AGENT_CHANNEL_MESSAGE_ID_PATTERN)
    status: Literal['acknowledged']
    duplicate: bool = Field(strict=True)


class AgentChannelFileUploadResponse(BaseModel):
    """`files/upload` 预上传纯 PDF 附件响应（201）。"""

    model_config = ConfigDict(frozen=True, extra='ignore')

    file_id: StrictStr = Field(min_length=1, max_length=128)
    filename: StrictStr = Field(min_length=1, max_length=255)
    mime_type: Literal['application/pdf']
    size_bytes: int = Field(ge=1, strict=True)
    sha256: StrictStr = Field(pattern=r'^[0-9a-fA-F]{64}$')
    expires_at: AwareDatetime


class AgentChannelDownloadedFile(BaseModel):
    """`files/{file_id}` 流式下载并完成 SHA-256 校验后的 PDF 载荷。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    file_id: StrictStr = Field(min_length=1, max_length=128)
    filename: StrictStr = Field(min_length=1, max_length=255)
    content: bytes = Field(min_length=5)
    size_bytes: int = Field(ge=1, strict=True)
    sha256: StrictStr = Field(pattern=r'^[0-9a-f]{64}$')


class MiddlewareTokenProvider(Protocol):
    """平台会话令牌读取与失效通知契约（便于复用宿主全局中间件会话）。"""

    def get_access_token(self) -> SecretStr | None: ...

    def invalidate_access_token(self, token: SecretStr | None) -> None: ...


class MiddlewareClient:
    """`middleware-service` 精简异步 HTTP 客户端（会话 + `agent-channel` 接口）；不记录请求凭据与正文。"""

    def __init__(self, base_url: str, *, timeout_seconds: float = 40.0, transport=None) -> None:
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip('/') + '/',
            timeout=timeout_seconds,
            limits=httpx.Limits(keepalive_expiry=3.0),
            follow_redirects=False,
            trust_env=False,
            transport=transport,
        )

    async def _post_session(
        self,
        path: str,
        *,
        body: dict[str, str],
        model: type[MiddlewareSessionResponse],
        token: SecretStr | None = None,
    ):
        headers = {'Authorization': f'Bearer {token.get_secret_value()}'} if token else {}
        response = await self._http.post(path, json=body, headers=headers)
        response.raise_for_status()
        if response.status_code != 200:
            raise ValueError('中间件成功响应状态必须为 200')
        result = model.model_validate(response.json())
        if result.code != body['platform_code']:
            raise ValueError('中间件响应平台与请求不一致')
        return result

    async def login(self, platform_code: str, secret: SecretStr) -> MiddlewareLoginResponse:
        """使用平台代号与密钥换取平台访问令牌。"""
        return await self._post_session(
            'middleware-service/api/platform/login',
            body={'platform_code': platform_code, 'secret': secret.get_secret_value()},
            model=MiddlewareLoginResponse,
        )

    async def heartbeat(self, platform_code: str, token: SecretStr) -> MiddlewareSessionResponse:
        """发送平台心跳以续期平台会话。"""
        return await self._post_session(
            'middleware-service/api/platform/heartbeat',
            body={'platform_code': platform_code},
            token=token,
            model=MiddlewareSessionResponse,
        )

    async def publish_agent_channel_to_ops(
        self,
        *,
        token: SecretStr,
        payload: AgentChannelToOpsPublishRequest,
    ) -> AgentChannelToOpsPublishResponse:
        """向中间件 `agent-channel` 上行队列发布常规消息或正式 `proposal`。"""
        response = await self._http.post(
            'middleware-service/api/agent-channel/to-ops/publish',
            headers={'Authorization': f'Bearer {token.get_secret_value()}'},
            json=payload.model_dump(mode='json'),
        )
        response.raise_for_status()
        if response.status_code != 201:
            raise ValueError('agent-channel 上行发布成功响应必须为 201')
        result = AgentChannelToOpsPublishResponse.model_validate(response.json())
        if result.message_id != payload.message_id:
            raise ValueError('中间件返回的消息标识与上行请求不一致')
        return result

    async def pull_agent_channel_to_app(
        self,
        *,
        token: SecretStr,
    ) -> AgentChannelPullResponse | None:
        """从中间件 `to-app:{platform_code}` 下行队列认领 1 条开发者消息；空队列（204）返回 None。"""
        response = await self._http.post(
            'middleware-service/api/agent-channel/to-app/pull',
            headers={'Authorization': f'Bearer {token.get_secret_value()}'},
        )
        if response.status_code == 204:
            return None
        response.raise_for_status()
        if response.status_code != 200:
            raise ValueError('agent-channel 下行拉取必须返回 200 或 204')
        return AgentChannelPullResponse.model_validate(response.json())

    async def ack_agent_channel_to_app(
        self,
        *,
        token: SecretStr,
        message_id: str,
    ) -> AgentChannelAckResponse:
        """在本地持久化消息与 PDF 附件后，向中间件确认移除对应下行消息。"""
        response = await self._http.post(
            'middleware-service/api/agent-channel/to-app/ack',
            headers={'Authorization': f'Bearer {token.get_secret_value()}'},
            json={'message_id': message_id},
        )
        response.raise_for_status()
        if response.status_code != 200:
            raise ValueError('agent-channel 下行确认必须返回 200')
        result = AgentChannelAckResponse.model_validate(response.json())
        if result.message_id != message_id:
            raise ValueError('中间件下行确认返回的 message_id 与请求不一致')
        return result

    async def upload_agent_channel_pdf(
        self,
        *,
        token: SecretStr,
        filename: str,
        content: bytes,
        max_bytes: int = AGENT_CHANNEL_DEFAULT_MAX_FILE_BYTES,
    ) -> AgentChannelFileUploadResponse:
        """预上传纯 PDF 临时附件以获取 `file_id`；严格前置校验 `%PDF-` 魔数与体积。"""
        if max_bytes < 1:
            raise ValueError('max_bytes 必须为正整数')
        if not isinstance(content, (bytes, bytearray)) or len(content) == 0:
            raise ValueError('上传的 PDF 附件不能为空文件')
        raw_bytes = bytes(content)
        if len(raw_bytes) > max_bytes:
            raise ValueError(f'上传的 PDF 附件体积超出上限（{max_bytes} 字节）')
        if not raw_bytes.startswith(b'%PDF-'):
            raise ValueError('上传的附件内容缺少 %PDF- 文件头魔数')
        safe_name = _normalize_pdf_filename(filename)

        response = await self._http.post(
            'middleware-service/api/agent-channel/files/upload',
            headers={'Authorization': f'Bearer {token.get_secret_value()}'},
            files={'file': (safe_name, raw_bytes, 'application/pdf')},
        )
        response.raise_for_status()
        if response.status_code != 201:
            raise ValueError('agent-channel PDF 预上传成功响应必须为 201')
        return AgentChannelFileUploadResponse.model_validate(response.json())

    async def download_agent_channel_pdf(
        self,
        *,
        token: SecretStr,
        file_id: str,
        filename: str = '',
        expected_sha256: str | None = None,
        max_bytes: int = AGENT_CHANNEL_DEFAULT_MAX_FILE_BYTES,
    ) -> AgentChannelDownloadedFile:
        """流式下载已授权的临时 PDF 附件，强制限制体积并核验 `%PDF-` 魔数与 SHA-256。"""
        if not isinstance(file_id, str) or not file_id.strip():
            raise ValueError('下载 PDF 的 file_id 不能为空白')
        if max_bytes < 1:
            raise ValueError('max_bytes 必须为正整数')
        if expected_sha256 is not None and not _SHA256_RE.fullmatch(expected_sha256.lower()):
            raise ValueError('expected_sha256 必须为 64 位十六进制摘要')

        chunks: list[bytes] = []
        total_bytes = 0
        hasher = hashlib.sha256()

        async with self._http.stream(
            'GET',
            f'middleware-service/api/agent-channel/files/{file_id}',
            headers={'Authorization': f'Bearer {token.get_secret_value()}'},
        ) as response:
            response.raise_for_status()
            if response.status_code != 200:
                raise ValueError('agent-channel PDF 下载响应状态必须为 200')
            header_sha = (response.headers.get('X-File-Sha256') or '').strip().lower()
            if header_sha and not _SHA256_RE.fullmatch(header_sha):
                raise ValueError('中间件返回的 X-File-Sha256 响应头格式不合法')

            async for chunk in response.aiter_bytes():
                if not chunk:
                    continue
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise ValueError(f'下载的 PDF 附件体积超出本地安全上限（{max_bytes} 字节）')
                hasher.update(chunk)
                chunks.append(chunk)

        if total_bytes < 1:
            raise ValueError('下载的 PDF 附件为空文件')
        content = b''.join(chunks)
        if not content.startswith(b'%PDF-'):
            raise ValueError('下载的附件内容缺少 %PDF- 文件头魔数')

        actual_sha = hasher.hexdigest().lower()
        if header_sha and actual_sha != header_sha:
            raise ValueError('下载的 PDF 附件与响应头 X-File-Sha256 校验不一致')
        if expected_sha256 is not None and actual_sha != expected_sha256.lower():
            raise ValueError('下载的 PDF 附件与消息声明的 sha256 校验不一致')

        resolved_name = _normalize_pdf_filename(filename or f'{file_id}.pdf')
        return AgentChannelDownloadedFile(
            file_id=file_id,
            filename=resolved_name,
            content=content,
            size_bytes=total_bytes,
            sha256=actual_sha,
        )

    async def close(self) -> None:
        """关闭底层异步 HTTP 连接池。"""
        await self._http.aclose()


class MiddlewareSessionService:
    """维护本平台与 `middleware-service` 的单会话生命周期（后台登录、心跳续期与 401 重登）。"""

    def __init__(
        self,
        config: MiddlewareClientConfig,
        *,
        client: MiddlewareClient | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._client = client
        self._owns_client = client is None
        self._clock = clock
        self._task: asyncio.Task[None] | None = None
        self._token: SecretStr | None = None
        self._expires_at = 0.0
        self._heartbeat_interval: int | None = None
        self._wake_up = asyncio.Event()
        self._closed = False

    async def start(self) -> None:
        """启动后台平台会话协程；未完整配置时安全跳过。"""
        if self._closed:
            raise RuntimeError('中间件会话服务已关闭')
        if self._task is not None:
            return
        if not self._config.enabled:
            logger.info('中间件地址或密钥未配置，暂不启动平台连接')
            return
        self._task = asyncio.create_task(self._run(), name='brain-middleware-session')

    async def _run(self) -> None:
        cfg = self._config
        while True:
            self._wake_up.clear()
            token = self.get_access_token()
            stage = 'heartbeat' if token is not None else 'login'
            login_succeeded = False
            if stage == 'login':
                self._token = None
                self._expires_at = 0.0
            try:
                if self._client is None:
                    self._client = MiddlewareClient(
                        str(cfg.base_url),
                        timeout_seconds=cfg.request_timeout_seconds,
                    )
                    self._owns_client = True
                started = self._clock()
                async with asyncio.timeout(cfg.request_timeout_seconds):
                    if stage == 'login':
                        result = await self._client.login(cfg.platform_code, cfg.secret)
                        login_succeeded = True
                        token = result.access_token
                        self._heartbeat_interval = result.heartbeat_interval_seconds
                        if self._clock() >= started + result.expires_in_seconds:
                            started = self._clock()
                            result = await self._client.heartbeat(cfg.platform_code, token)
                    else:
                        result = await self._client.heartbeat(cfg.platform_code, token)
                self._heartbeat_interval = result.heartbeat_interval_seconds
                expires_at = started + result.expires_in_seconds
                if self._clock() >= expires_at:
                    raise TimeoutError('本次响应已超出可确认的会话有效期')
                if stage == 'heartbeat' and self._token != token:
                    continue
                if stage == 'login':
                    self._token = token
                    logger.info('中间件平台登录成功')
                self._expires_at = expires_at
                delay = max(0.0, min(float(result.heartbeat_interval_seconds), self._expires_at - self._clock()))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                if status == 401:
                    self.invalidate_access_token(token)
                logger.warning(
                    '中间件对接失败，将后台重试：stage=%s error_type=%s status=%s',
                    stage,
                    type(exc).__name__,
                    status,
                )
                delay = cfg.retry_interval_seconds
                credentials_rejected = stage == 'login' and not login_succeeded and status in (401, 403)
                if self._heartbeat_interval is not None and not credentials_rejected:
                    delay = min(delay, float(self._heartbeat_interval))
                if (stage == 'heartbeat' or login_succeeded) and status == 401:
                    delay = 0.0
                if self._token is not None:
                    delay = min(delay, max(0.0, self._expires_at - self._clock()))
            await self._wait_next_request(delay)

    async def _wait_next_request(self, delay: float) -> None:
        if delay <= 0:
            await asyncio.sleep(0)
            return
        try:
            await asyncio.wait_for(self._wake_up.wait(), timeout=delay)
        except TimeoutError:
            pass

    def get_access_token(self) -> SecretStr | None:
        """只读返回当前有效平台令牌；不打印或泄漏明文。"""
        if self._closed or self._token is None or self._clock() >= self._expires_at:
            return None
        return self._token

    def invalidate_access_token(self, token: SecretStr | None) -> None:
        """仅失效本次请求使用的令牌，避免迟到 401 误清已重登的新令牌。"""
        if token is not None and self._token == token:
            self._token = None
            self._expires_at = 0.0
            self._wake_up.set()

    async def close(self) -> None:
        """停止后台会话任务并按所有权清理自建 HTTP 客户端。"""
        self._closed = True
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        self._token = None
        self._expires_at = 0.0
        if self._client is not None:
            if self._owns_client:
                await self._client.close()
            self._client = None


__all__ = [
    'AGENT_CHANNEL_DEFAULT_MAX_FILE_BYTES',
    'AGENT_CHANNEL_MAX_ATTACHMENTS',
    'AGENT_CHANNEL_MAX_CONTENT_BYTES',
    'AGENT_CHANNEL_MESSAGE_ID_PATTERN',
    'AgentChannelAckResponse',
    'AgentChannelAttachment',
    'AgentChannelDownstreamMessage',
    'AgentChannelDownloadedFile',
    'AgentChannelFileUploadResponse',
    'AgentChannelMessageType',
    'AgentChannelPullResponse',
    'AgentChannelSender',
    'AgentChannelToOpsPublishRequest',
    'AgentChannelToOpsPublishResponse',
    'MiddlewareClient',
    'MiddlewareLoginResponse',
    'MiddlewareSessionResponse',
    'MiddlewareSessionService',
    'MiddlewareTokenProvider',
]
