"""通用网关 /v1/tokenize 分词客户端；与 vllm_tokenizer 平行，支持对话、单文本与批量计数。"""
from __future__ import annotations

import asyncio
from collections.abc import Sequence
from copy import deepcopy
import json
import logging
from typing import Any

import httpx

from agent_core.config.mllm import MLLMGenerationSettings
from agent_core.config.openai_chat import OpenAIChatSettings, join_endpoint_url
from agent_core.infrastructure.vllm_tokenizer import TokenizationError, TokenizationUnavailable

logger = logging.getLogger(__name__)


def build_gateway_tokenize_url(base_url: str, tokenize_path: str = '/v1/tokenize') -> str:
    """安全拼接网关 tokenize 地址，自动消除重叠路径前缀。"""
    return join_endpoint_url(base_url, tokenize_path)


def _extract_tokenize_error_code(response: httpx.Response) -> str:
    try:
        data = json.loads(response.text[:8192])
    except ValueError:
        return ''
    if isinstance(data, dict):
        err = data.get('error')
        if isinstance(err, dict) and isinstance(err.get('code'), str):
            return err['code'].strip()
    return ''


def _sanitize_tools_for_tokenize(tools: list[dict[str, Any]] | None, *, supports_strict: bool) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    copied = deepcopy(tools)
    if not supports_strict:
        for item in copied:
            if isinstance(item, dict) and isinstance(item.get('function'), dict):
                item['function'].pop('strict', None)
    return copied


async def _post_tokenize(
    payload: dict[str, Any],
    settings: OpenAIChatSettings,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    tokenize_path = settings.profile.tokenize_path
    if not tokenize_path:
        raise TokenizationError('当前模型 Profile 未启用网关分词接口')
    url = build_gateway_tokenize_url(str(settings.base_url), tokenize_path)
    api_key = settings.api_key.get_secret_value()
    headers = {'Authorization': f'Bearer {api_key}'} if api_key else {}
    # /v1/tokenize 为只读轻量 CPU 接口，不占用推理侧 'mllm' 并发信号量。
    try:
        async with httpx.AsyncClient(
            timeout=settings.timeout_seconds,
            transport=transport,
            follow_redirects=False,
            trust_env=False,
        ) as client:
            for attempt in range(1, 4):
                try:
                    response = await client.post(url, headers=headers, json={'model': settings.model, **payload})
                    if response.status_code != 200:
                        error_code = _extract_tokenize_error_code(response)
                        transient = (
                            response.status_code in {429, 502, 503, 504}
                            or error_code in settings.profile.retryable_error_codes
                        )
                        logger.warning(
                            '网关分词请求失败：attempt=%s/3 status=%s code=%s retry=%s',
                            attempt,
                            response.status_code,
                            error_code,
                            transient and attempt < 3,
                        )
                        if not transient:
                            raise TokenizationError('网关分词接口拒绝了请求')
                        if attempt == 3:
                            raise TokenizationUnavailable('网关分词服务暂时不可用')
                        await asyncio.sleep(0.2 * attempt)
                        continue
                    data = response.json()
                    if not isinstance(data, dict):
                        raise TokenizationError('网关分词接口返回格式无效')
                    return data
                except (httpx.NetworkError, httpx.TimeoutException, httpx.RemoteProtocolError) as exc:
                    logger.warning(
                        '网关分词连接异常：attempt=%s/3 type=%s retry=%s',
                        attempt,
                        type(exc).__name__,
                        attempt < 3,
                    )
                    if attempt == 3:
                        raise TokenizationUnavailable('网关分词服务暂时不可用') from None
                    await asyncio.sleep(0.2 * attempt)
    except (TokenizationError, TokenizationUnavailable):
        raise
    except (httpx.HTTPError, ValueError):
        raise TokenizationError('网关分词接口请求失败或响应无效') from None
    raise TokenizationUnavailable('网关分词服务暂时不可用')


async def count_gateway_chat_tokens(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    settings: OpenAIChatSettings,
    *,
    generation: MLLMGenerationSettings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    """按对话模式调用网关 /v1/tokenize，与 /v1/chat/completions 字段口径一致。"""
    payload: dict[str, Any] = {
        'messages': deepcopy(messages),
        'add_generation_prompt': True,
    }
    sanitized_tools = _sanitize_tools_for_tokenize(tools, supports_strict=settings.profile.supports_tool_strict)
    if sanitized_tools:
        payload['tools'] = sanitized_tools
    if settings.profile.thinking_mode != 'none':
        selected = generation or settings.generation
        selected = MLLMGenerationSettings.model_validate(selected.model_dump())
        payload['enable_thinking'] = bool(selected.enable_thinking)
    data = await _post_tokenize(payload, settings, transport=transport)
    count = data.get('count')
    if type(count) is not int or count < 0:
        raise TokenizationError('网关分词接口返回了无效的 count')
    return count


async def count_gateway_text_tokens(
    text: str,
    settings: OpenAIChatSettings,
    *,
    add_special_tokens: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    """按单段纯文本模式调用网关 /v1/tokenize。"""
    if not isinstance(text, str):
        raise TypeError('text 必须为字符串')
    data = await _post_tokenize(
        {'text': text, 'add_special_tokens': bool(add_special_tokens)},
        settings,
        transport=transport,
    )
    count = data.get('count')
    if type(count) is not int or count < 0:
        raise TokenizationError('网关分词接口返回了无效的 count')
    return count


async def count_gateway_texts_tokens(
    texts: Sequence[str],
    settings: OpenAIChatSettings,
    *,
    add_special_tokens: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[int]:
    """按批量纯文本模式调用网关 /v1/tokenize；不支持批量时逐条回退。"""
    items = list(texts)
    if not items:
        return []
    if any(not isinstance(item, str) for item in items):
        raise TypeError('texts 必须为字符串序列')
    if not settings.profile.supports_batch_tokenize:
        return [
            await count_gateway_text_tokens(
                item,
                settings,
                add_special_tokens=add_special_tokens,
                transport=transport,
            )
            for item in items
        ]
    data = await _post_tokenize(
        {'texts': items, 'add_special_tokens': bool(add_special_tokens)},
        settings,
        transport=transport,
    )
    counts = data.get('counts')
    if (
        not isinstance(counts, list)
        or len(counts) != len(items)
        or any(type(value) is not int or value < 0 for value in counts)
    ):
        raise TokenizationError('网关分词接口返回了无效的 counts 列表')
    if 'total_count' in data:
        total = data['total_count']
        if type(total) is not int or total != sum(counts):
            raise TokenizationError('网关分词接口返回的 total_count 与 counts 不一致')
    return list(counts)


class GatewayTokenCounter:
    """可注入 Models.count_tokens 的网关分词器；同时提供 count_text / count_texts 供 Core 复用。"""

    def __init__(
        self,
        settings: OpenAIChatSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not isinstance(settings, OpenAIChatSettings):
            raise TypeError('settings 必须为 OpenAIChatSettings 实例')
        self.settings = settings
        self._transport = transport

    async def __call__(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        generation: MLLMGenerationSettings | None,
    ) -> int:
        return await count_gateway_chat_tokens(
            messages,
            tools,
            self.settings,
            generation=generation,
            transport=self._transport,
        )

    async def count_text(self, text: str) -> int:
        return await count_gateway_text_tokens(text, self.settings, transport=self._transport)

    async def count_texts(self, texts: Sequence[str]) -> list[int]:
        return await count_gateway_texts_tokens(texts, self.settings, transport=self._transport)


def gateway_counter(
    settings: OpenAIChatSettings,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> GatewayTokenCounter:
    """构建网关 /v1/tokenize 计数器实例。"""
    return GatewayTokenCounter(settings, transport=transport)


__all__ = [
    'GatewayTokenCounter',
    'build_gateway_tokenize_url',
    'count_gateway_chat_tokens',
    'count_gateway_text_tokens',
    'count_gateway_texts_tokens',
    'gateway_counter',
]
