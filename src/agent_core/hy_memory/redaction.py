"""`hy-memory` 三方日志脱敏工具；仅按显式作用域挂载，不修改宿主全局 root logger 策略。"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import logging
import re
import traceback
from urllib.parse import urlsplit

from ..infrastructure.mllm import build_api_base_url
from .config import HyMemoryConfig

_AEP_TOKEN_RE = re.compile(r'aep_[A-Za-z0-9_\-]{8,}')
_BEARER_TOKEN_RE = re.compile(r'Bearer\s+[A-Za-z0-9_\-\.=+/]{8,}')
_DEFAULT_LOGGER_NAMES: tuple[str, ...] = ('hy_memory',)


def _collect_url_variants(raw_url: str | None, out: set[str]) -> None:
    if not raw_url:
        return
    cleaned = raw_url.strip()
    if not cleaned:
        return
    out.add(cleaned)
    out.add(cleaned.rstrip('/'))
    try:
        out.add(build_api_base_url(cleaned))
        out.add(build_api_base_url(cleaned).rstrip('/'))
    except Exception:
        pass
    parts = urlsplit(cleaned)
    if parts.scheme and parts.netloc:
        out.add(f'{parts.scheme}://{parts.netloc}')
    if parts.netloc:
        out.add(parts.netloc)
    if parts.hostname:
        out.add(parts.hostname)


def extract_hy_memory_sensitive_values(config: HyMemoryConfig) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """提取配置中的显式密钥与地址/主机标识，并按长度降序去重以避免子串抢先替换。"""
    secret_set: set[str] = set()
    for raw_secret in (
        config.llm_api_key.get_secret_value(),
        config.embedding_api_key.get_secret_value(),
    ):
        cleaned = raw_secret.strip()
        if cleaned and cleaned.upper() != 'EMPTY':
            secret_set.add(cleaned)

    host_set: set[str] = set()
    _collect_url_variants(config.llm_base_url, host_set)
    _collect_url_variants(config.embedding_base_url, host_set)

    secrets = tuple(sorted(secret_set, key=len, reverse=True))
    hosts = tuple(sorted(host_set, key=len, reverse=True))
    return secrets, hosts


def redact_hy_memory_text(
    text: str,
    *,
    secrets: Iterable[str] = (),
    hosts: Iterable[str] = (),
) -> str:
    """将文本中的显式密钥、主机/URL 及常见令牌形态替换为固定脱敏占位。"""
    if not text:
        return text
    result = text
    # 先脱敏 Bearer 凭据形态，确保日志呈现一致的 Bearer <REDACTED> 占位。
    result = _BEARER_TOKEN_RE.sub('Bearer <REDACTED>', result)
    for secret in sorted((s for s in secrets if s), key=len, reverse=True):
        result = result.replace(secret, '<REDACTED_KEY>')
    for host in sorted((h for h in hosts if h), key=len, reverse=True):
        result = result.replace(host, '<REDACTED_HOST>')
    result = _AEP_TOKEN_RE.sub('<REDACTED_KEY>', result)
    return result


def redact_hy_memory_text_for_config(text: str, config: HyMemoryConfig) -> str:
    """基于 `HyMemoryConfig` 对任意文本执行脱敏。"""
    secrets, hosts = extract_hy_memory_sensitive_values(config)
    return redact_hy_memory_text(text, secrets=secrets, hosts=hosts)


def contains_hy_memory_sensitive_text(
    text: str,
    *,
    secrets: Iterable[str] = (),
    hosts: Iterable[str] = (),
) -> bool:
    """检查文本是否仍包含显式密钥、主机/URL 或常见令牌形态。"""
    if not text:
        return False
    if any(secret and secret in text for secret in secrets):
        return True
    if any(host and host in text for host in hosts):
        return True
    return bool(_AEP_TOKEN_RE.search(text) or _BEARER_TOKEN_RE.search(text))


class HyMemoryLogRedactionFilter(logging.Filter):
    """就地脱敏 `LogRecord` 正文与异常堆栈，防止三方 INFO 日志或堆栈泄露网关域名与凭据。"""

    def __init__(self, *, secrets: Iterable[str] = (), hosts: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets = tuple(sorted({s for s in secrets if s}, key=len, reverse=True))
        self._hosts = tuple(sorted({h for h in hosts if h}, key=len, reverse=True))

    @classmethod
    def from_config(cls, config: HyMemoryConfig) -> 'HyMemoryLogRedactionFilter':
        secrets, hosts = extract_hy_memory_sensitive_values(config)
        return cls(secrets=secrets, hosts=hosts)

    def _redact(self, value: str) -> str:
        return redact_hy_memory_text(value, secrets=self._secrets, hosts=self._hosts)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        record.msg = self._redact(rendered)
        record.args = None

        if record.exc_info:
            formatted_exc = ''.join(traceback.format_exception(*record.exc_info)).rstrip('\n')
            record.exc_text = self._redact(formatted_exc)
            record.exc_info = None
        elif record.exc_text:
            record.exc_text = self._redact(record.exc_text)
        return True


def install_hy_memory_log_redaction(
    config: HyMemoryConfig,
    *,
    logger_names: Sequence[str] = _DEFAULT_LOGGER_NAMES,
) -> list[tuple[logging.Handler, HyMemoryLogRedactionFilter]]:
    """将脱敏 Filter 挂载到指定 logger 现有 handlers 上（幂等去重，不改动全局 root logger）。

    说明：Python logging 子 logger 传播至父 logger 时只执行父 logger handler 上的 filter，
    因此必须挂在 handler 上才能拦截 `hy_memory.core.embed_service` 等子 logger 的输出。
    """
    redaction_filter = HyMemoryLogRedactionFilter.from_config(config)
    attachments: list[tuple[logging.Handler, HyMemoryLogRedactionFilter]] = []
    seen_handlers: set[int] = set()
    for logger_name in logger_names:
        target = logging.getLogger(logger_name)
        for handler in target.handlers:
            handler_id = id(handler)
            if handler_id in seen_handlers:
                continue
            seen_handlers.add(handler_id)
            existing = next(
                (
                    flt
                    for flt in handler.filters
                    if isinstance(flt, HyMemoryLogRedactionFilter)
                    and flt._secrets == redaction_filter._secrets
                    and flt._hosts == redaction_filter._hosts
                ),
                None,
            )
            if existing is None:
                handler.addFilter(redaction_filter)
                attachments.append((handler, redaction_filter))
    return attachments


def uninstall_hy_memory_log_redaction(
    attachments: Sequence[tuple[logging.Handler, HyMemoryLogRedactionFilter]],
) -> None:
    """移除先前挂载的脱敏 Filter，便于宿主按生命周期或测试清理。"""
    for handler, flt in attachments:
        handler.removeFilter(flt)


__all__ = [
    'HyMemoryLogRedactionFilter',
    'contains_hy_memory_sensitive_text',
    'extract_hy_memory_sensitive_values',
    'install_hy_memory_log_redaction',
    'redact_hy_memory_text',
    'redact_hy_memory_text_for_config',
    'uninstall_hy_memory_log_redaction',
]
