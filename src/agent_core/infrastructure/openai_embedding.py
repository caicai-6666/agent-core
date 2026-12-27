"""通用非 vLLM OpenAI-Compatible 向量模型客户端；严格遵循 /v1/embeddings 契约与错误分类。"""
from __future__ import annotations

import asyncio
from collections.abc import Sequence
import json
import logging
import math
from typing import Any, Literal

import httpx

from agent_core.config.openai_chat import join_endpoint_url
from agent_core.config.openai_embedding import OpenAIEmbeddingProfile, OpenAIEmbeddingSettings
from agent_core.core.prompt.embedding import render_text_embedding_input
from agent_core.infrastructure.model_concurrency import get_model_request_limiter
from agent_core.vectors import validate_vector

logger = logging.getLogger(__name__)
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_MAX_RETRY_AFTER_SECONDS = 5.0


class EmbeddingError(RuntimeError):
    """向量模型调用异常基类；消息不携带输入正文、服务地址或凭据。"""


class EmbeddingRequestError(EmbeddingError):
    """参数、协议、响应校验或不可重试的 4xx/重定向错误。"""


class EmbeddingUnavailableError(EmbeddingError):
    """网络连接、超时、限流或服务临时不可用错误。"""


class EmbeddingProviderNotReadyError(EmbeddingUnavailableError):
    """向量模型服务或指定模型不存在（HTTP 404），不自动重试。"""


def build_embedding_url(base_url: str, embeddings_path: str = '/v1/embeddings') -> str:
    """安全拼接向量接口地址，自动消除重叠路径前缀。"""
    return join_endpoint_url(base_url, embeddings_path)


def _extract_error_code(raw_body: str | dict[str, Any]) -> str:
    data: Any = raw_body
    if isinstance(raw_body, str):
        try:
            data = json.loads(raw_body)
        except ValueError:
            return ''
    if not isinstance(data, dict):
        return ''
    error = data.get('error')
    if isinstance(error, dict) and isinstance(error.get('code'), str):
        return error['code'].strip()
    if isinstance(data.get('code'), str):
        return data['code'].strip()
    return ''


def _sanitize_log_error_code(profile: OpenAIEmbeddingProfile, error_code: str) -> str:
    """日志仅记录 Profile 白名单内已知安全错误码，防止未知服务端回显泄露敏感信息。"""
    if not error_code:
        return 'none'
    if error_code in profile.retryable_error_codes or error_code in profile.request_error_codes:
        return error_code
    return 'unknown'


def _classify_embedding_error(
    *,
    profile: OpenAIEmbeddingProfile,
    status_code: int,
    error_code: str,
) -> tuple[EmbeddingError, bool]:
    """先锁定重定向/404/401/403 硬边界，再按 Profile 错误码与可重试状态码归类，返回 (异常, 是否可重试)。"""
    if status_code in _REDIRECT_STATUS_CODES:
        return EmbeddingRequestError('向量模型接口不允许 HTTP 重定向'), False
    if status_code == 404:
        return EmbeddingProviderNotReadyError('向量模型服务或模型尚未准备好'), False
    if status_code in (401, 403):
        if error_code and error_code in profile.request_error_codes:
            return EmbeddingRequestError(f'向量模型接口拒绝了请求：{error_code}'), False
        return EmbeddingRequestError('向量模型接口鉴权或权限校验失败'), False
    if error_code and error_code in profile.retryable_error_codes:
        return EmbeddingUnavailableError(f'向量模型服务暂不可用：{error_code}'), True
    if error_code and error_code in profile.request_error_codes:
        return EmbeddingRequestError(f'向量模型接口拒绝了请求：{error_code}'), False
    if status_code in _RETRYABLE_STATUS_CODES:
        return EmbeddingUnavailableError('向量模型服务暂不可用'), True
    return EmbeddingRequestError('向量模型接口拒绝了请求'), False


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        delay = float(header_value.strip())
    except ValueError:
        return None
    if not math.isfinite(delay) or delay < 0:
        return None
    return min(delay, _MAX_RETRY_AFTER_SECONDS)


def _parse_embedding_response(
    raw: Any,
    *,
    expected_count: int,
    expected_dimensions: int,
) -> list[list[float]]:
    if not isinstance(raw, dict):
        raise EmbeddingRequestError('向量模型响应不是合法的 JSON 对象')
    data = raw.get('data')
    if not isinstance(data, list) or len(data) != expected_count:
        raise EmbeddingRequestError('向量模型返回数量与请求不一致')
    for item in data:
        if not isinstance(item, dict) or type(item.get('index')) is not int:
            raise EmbeddingRequestError('向量模型返回项缺少合法整数 index')
    ordered = sorted(data, key=lambda item: item['index'])
    if [item['index'] for item in ordered] != list(range(expected_count)):
        raise EmbeddingRequestError('向量模型返回 index 不连续或存在重复')

    # 通用接口可省略 usage；一旦响应包含 usage 字段，则必须严格提供两个非负整数计数。
    if 'usage' in raw:
        usage = raw['usage']
        if not isinstance(usage, dict):
            raise EmbeddingRequestError('向量模型 usage 字段类型不合法')
        for field in ('prompt_tokens', 'total_tokens'):
            if field not in usage or type(usage[field]) is not int or usage[field] < 0:
                raise EmbeddingRequestError('向量模型 usage 计数不合法')

    vectors: list[list[float]] = []
    for item in ordered:
        vector = item.get('embedding')
        if not isinstance(vector, list):
            raise EmbeddingRequestError('向量模型返回项缺少 embedding 数组')
        try:
            validate_vector(vector, expected_dimensions)
            converted = [float(value) for value in vector]
            if not all(math.isfinite(value) for value in converted):
                raise ValueError('embedding overflow to non-finite float')
        except (ValueError, OverflowError):
            raise EmbeddingRequestError('向量模型返回的维度、数值或非零约束不合法') from None
        vectors.append(converted)
    return vectors


class OpenAIEmbeddingClient:
    """与 OpenAIChatClient 平行的向量模型客户端，满足 EmbeddingProvider 协议。"""

    def __init__(
        self,
        settings: OpenAIEmbeddingSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        retry_base_delay: float = 0.2,
    ) -> None:
        if not isinstance(settings, OpenAIEmbeddingSettings):
            raise TypeError('settings 必须为 OpenAIEmbeddingSettings 实例')
        if (
            type(retry_base_delay) not in (int, float)
            or not math.isfinite(retry_base_delay)
            or retry_base_delay < 0
        ):
            raise ValueError('retry_base_delay 必须为非负有限数值')
        self.settings = settings
        self._retry_base_delay = float(retry_base_delay)
        self._closed = False
        self._client = httpx.AsyncClient(
            timeout=settings.timeout_seconds,
            trust_env=False,
            follow_redirects=False,
            transport=transport,
        )

    @property
    def space_id(self) -> str:
        return self.settings.space_id

    @property
    def dimensions(self) -> int:
        return self.settings.dimensions

    async def __aenter__(self) -> 'OpenAIEmbeddingClient':
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await self._client.aclose()

    def format_inputs(
        self,
        texts: Sequence[str],
        *,
        purpose: Literal['query', 'document'],
    ) -> list[str]:
        """按配置的 input_format 渲染查询或文档文本；不在服务端侧静默改写。"""
        if purpose not in ('query', 'document'):
            raise ValueError('purpose 必须为 "query" 或 "document"')
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise TypeError('texts 必须为字符串序列')
        if not texts:
            return []
        formatted: list[str] = []
        mode = self.settings.input_format
        instruction = self.settings.query_instruction.strip()
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError('待向量化的文本不能为空或仅含空白')
            if mode == 'vllm_chatml':
                formatted.append(render_text_embedding_input(text))
            elif mode == 'qwen_instruct':
                if purpose == 'query':
                    formatted.append(f'Instruct: {instruction}\nQuery: {text}')
                else:
                    formatted.append(self.settings.document_prefix + text)
            else:
                prefix = self.settings.query_prefix if purpose == 'query' else self.settings.document_prefix
                formatted.append(prefix + text)
        return formatted

    def build_request_payload(self, formatted_texts: Sequence[str]) -> dict[str, Any]:
        """严格按 Profile 白名单构建 `/v1/embeddings` 请求体。"""
        if isinstance(formatted_texts, (str, bytes)) or not isinstance(formatted_texts, Sequence) or not formatted_texts:
            raise ValueError('formatted_texts 必须为非空字符串序列')
        payload: dict[str, Any] = {
            'model': self.settings.model,
            'input': list(formatted_texts),
        }
        if self.settings.profile.send_encoding_format:
            payload['encoding_format'] = 'float'
        if self.settings.send_dimensions:
            payload['dimensions'] = self.settings.dimensions
        if self.settings.user is not None:
            payload['user'] = self.settings.user
        return payload

    async def embed(
        self,
        texts: list[str],
        *,
        purpose: Literal['query', 'document'],
    ) -> list[list[float]]:
        if self._closed:
            raise EmbeddingRequestError('向量模型客户端已关闭')
        formatted = self.format_inputs(texts, purpose=purpose)
        if not formatted:
            return []
        batch_size = self.settings.effective_batch_size
        results: list[list[float]] = []
        for start in range(0, len(formatted), batch_size):
            batch = formatted[start:start + batch_size]
            results.extend(await self._embed_batch(batch))
        return results

    async def _embed_batch(self, formatted_batch: list[str]) -> list[list[float]]:
        url = build_embedding_url(str(self.settings.base_url), self.settings.profile.embeddings_path)
        payload = self.build_request_payload(formatted_batch)
        headers: dict[str, str] = {
            'Content-Type': 'application/json',
            'Accept': 'application/json',
        }
        api_key = self.settings.api_key.get_secret_value()
        if api_key:
            headers['Authorization'] = f'Bearer {api_key}'

        max_retries = self.settings.max_retries
        for attempt in range(1, max_retries + 1):
            retry_delay: float | None = None
            try:
                async with (
                    asyncio.timeout(self.settings.timeout_seconds),
                    get_model_request_limiter('embedding', self.settings.max_concurrent_requests),
                ):
                    response = await self._client.post(url, headers=headers, json=payload)
                if response.status_code != 200:
                    error_code = _extract_error_code(response.text[:8192])
                    error, retryable = _classify_embedding_error(
                        profile=self.settings.profile,
                        status_code=response.status_code,
                        error_code=error_code,
                    )
                    should_retry = retryable and attempt < max_retries
                    safe_code = _sanitize_log_error_code(self.settings.profile, error_code)
                    logger.warning(
                        '向量模型请求失败：attempt=%s/%s status=%s code=%s retry=%s',
                        attempt,
                        max_retries,
                        response.status_code,
                        safe_code,
                        should_retry,
                    )
                    if not should_retry:
                        raise error
                    parsed_after = (
                        _parse_retry_after(response.headers.get('Retry-After'))
                        if response.status_code in (429, 503)
                        else None
                    )
                    retry_delay = parsed_after if parsed_after is not None else self._retry_base_delay * attempt
                else:
                    try:
                        raw = response.json()
                    except ValueError:
                        raise EmbeddingRequestError('向量模型响应不是合法的 JSON 对象') from None
                    return _parse_embedding_response(
                        raw,
                        expected_count=len(formatted_batch),
                        expected_dimensions=self.settings.dimensions,
                    )
            except (EmbeddingRequestError, EmbeddingUnavailableError):
                raise
            except (httpx.TimeoutException, TimeoutError, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
                should_retry = attempt < max_retries
                logger.warning(
                    '向量模型连接异常：attempt=%s/%s type=%s retry=%s',
                    attempt,
                    max_retries,
                    type(exc).__name__,
                    should_retry,
                )
                if not should_retry:
                    raise EmbeddingUnavailableError('向量模型连接失败或请求超时') from None
                retry_delay = self._retry_base_delay * attempt
            except httpx.HTTPError:
                raise EmbeddingRequestError('向量模型请求协议异常') from None

            # 在信号量之外等待重试退避，避免阻塞其他并发向量请求。
            if retry_delay is not None and retry_delay > 0:
                await asyncio.sleep(retry_delay)

        raise EmbeddingUnavailableError('向量模型服务暂不可用')


__all__ = [
    'EmbeddingError',
    'EmbeddingProviderNotReadyError',
    'EmbeddingRequestError',
    'EmbeddingUnavailableError',
    'OpenAIEmbeddingClient',
    'build_embedding_url',
]
