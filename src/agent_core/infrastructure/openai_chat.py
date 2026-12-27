"""通用非 vLLM OpenAI-Compatible 推理客户端；严格遵循 Profile 字段白名单。"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from copy import deepcopy
import json
import logging
from typing import Any

import httpx

from agent_core.config.mllm import MLLMGenerationSettings
from agent_core.config.openai_chat import OpenAIChatProfile, OpenAIChatSettings, join_endpoint_url
from agent_core.infrastructure.mllm import (
    MLLMCompletion,
    MLLMProviderNotReadyError,
    MLLMRequestError,
    MLLMUnavailableError,
    _completion,
)
from agent_core.infrastructure.model_concurrency import get_model_request_limiter

logger = logging.getLogger(__name__)
UsageObserver = Callable[[list[dict[str, Any]], list[dict[str, Any]] | None, int], None]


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


def _classify_gateway_error(
    *,
    profile: OpenAIChatProfile,
    status_code: int | None,
    error_code: str,
) -> MLLMRequestError | MLLMUnavailableError:
    """优先按 Profile 声明的错误码映射，其次按 HTTP 状态码兜底；绝不携带原文或凭据。"""
    if error_code and error_code in profile.retryable_error_codes:
        return MLLMUnavailableError(f'模型服务暂不可用：{error_code}')
    if error_code and error_code in profile.request_error_codes:
        return MLLMRequestError(f'模型接口拒绝了请求：{error_code}')
    if status_code == 404:
        return MLLMProviderNotReadyError('模型服务或模型尚未准备好')
    if status_code is not None and (status_code >= 500 or status_code in (408, 409, 429)):
        return MLLMUnavailableError('模型服务暂不可用')
    return MLLMRequestError('模型接口拒绝了请求')


def _inject_json_schema_prompt(messages: list[dict[str, Any]], schema: dict[str, Any]) -> list[dict[str, Any]]:
    """当目标网关不支持 response_format 时，在本次请求副本中追加紧凑 JSON Schema 输出约束。"""
    compact_schema = json.dumps(schema, ensure_ascii=False, separators=(',', ':'))
    instruction = (
        'JSON 输出要求：仅输出一个符合以下 JSON Schema 的合法 JSON 对象，'
        '不要调用工具，不要使用 Markdown 代码块围栏，也不要输出任何解释文字：\n'
        f'{compact_schema}'
    )
    updated = deepcopy(messages)
    if updated and updated[0].get('role') == 'system' and isinstance(updated[0].get('content'), str):
        updated[0]['content'] = updated[0]['content'].rstrip() + '\n\n' + instruction
    else:
        updated.insert(0, {'role': 'system', 'content': instruction})
    return updated


class OpenAIChatClient:
    """与 MLLMClient 平行的 OpenAI-Compatible 客户端，按 Profile 精确裁剪请求字段。"""

    def __init__(
        self,
        settings: OpenAIChatSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        usage_observer: UsageObserver | None = None,
    ) -> None:
        if not isinstance(settings, OpenAIChatSettings):
            raise TypeError('settings 必须为 OpenAIChatSettings 实例')
        if usage_observer is not None and not callable(usage_observer):
            raise TypeError('usage_observer 必须可调用或为 None')
        self.settings = settings
        self._usage_observer = usage_observer
        self._closed = False
        self._client = httpx.AsyncClient(
            timeout=settings.timeout_seconds,
            trust_env=False,
            follow_redirects=False,
            transport=transport,
        )

    async def __aenter__(self) -> 'OpenAIChatClient':
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await self._client.aclose()

    def build_request_payload(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = 'auto',
        generation: MLLMGenerationSettings | None = None,
        stream: bool = True,
        json_schema: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]] | None]:
        """按 Profile 白名单生成请求体及实际发送的 messages/tools 副本。"""
        if not messages or not isinstance(messages, list):
            raise ValueError('模型消息不能为空')
        current = generation or self.settings.generation
        if not isinstance(current, MLLMGenerationSettings):
            raise ValueError('生成配置类型不合法')
        current = MLLMGenerationSettings.model_validate(current.model_dump())
        if current.max_completion_tokens >= self.settings.context_window_tokens:
            raise ValueError('最大生成长度必须小于上下文窗口')

        profile = self.settings.profile
        req_messages = deepcopy(messages)
        if json_schema is not None:
            if tools or not isinstance(json_schema, dict) or not json_schema:
                raise ValueError('JSON 约束生成必须提供非空 Schema 且不能同时启用工具')

        payload: dict[str, Any] = {
            'model': self.settings.model,
            profile.max_tokens_field: current.max_completion_tokens,
            'stream': bool(stream),
        }

        if profile.thinking_mode == 'enable_thinking':
            payload['enable_thinking'] = bool(current.enable_thinking)
        elif profile.thinking_mode == 'thinking_object':
            payload['thinking'] = {'type': 'enabled' if current.enable_thinking else 'disabled'}

        for field_name in ('temperature', 'top_p', 'presence_penalty', 'seed'):
            if field_name in profile.allowed_sampling_fields:
                value = getattr(current, field_name)
                if value is not None:
                    payload[field_name] = value

        sanitized_tools: list[dict[str, Any]] | None = None
        if tools:
            sanitized_tools = deepcopy(tools)
            if not profile.supports_tool_strict:
                for item in sanitized_tools:
                    if isinstance(item, dict) and isinstance(item.get('function'), dict):
                        item['function'].pop('strict', None)
            payload['tools'] = sanitized_tools
            payload['tool_choice'] = deepcopy(tool_choice)
            if profile.supports_parallel_tool_calls:
                payload['parallel_tool_calls'] = False

        if json_schema is not None:
            if profile.supports_json_schema:
                payload['response_format'] = {
                    'type': 'json_schema',
                    'json_schema': {
                        'name': 'structured_output',
                        'strict': True,
                        'schema': deepcopy(json_schema),
                    },
                }
            else:
                req_messages = _inject_json_schema_prompt(req_messages, json_schema)

        payload['messages'] = req_messages
        if stream and profile.supports_stream_options_usage:
            payload['stream_options'] = {'include_usage': True}
        return payload, req_messages, sanitized_tools

    def _notify_usage(
        self,
        req_messages: list[dict[str, Any]],
        sanitized_tools: list[dict[str, Any]] | None,
        usage: dict[str, Any],
    ) -> None:
        if self._usage_observer is None or not isinstance(usage, dict):
            return
        prompt_tokens = usage.get('prompt_tokens')
        if type(prompt_tokens) is not int or prompt_tokens < 0:
            return
        try:
            self._usage_observer(req_messages, sanitized_tools, prompt_tokens)
        except Exception as error:
            logger.warning('用量校准回调执行失败：%s', type(error).__name__)

    async def create_chat_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] = 'auto',
        generation: MLLMGenerationSettings | None = None,
        stream: bool = False,
        on_delta: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        on_tool_delta: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
        json_schema: dict[str, Any] | None = None,
        on_raw_chunk: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> MLLMCompletion:
        _ = chat_template_kwargs  # 非 vLLM 网关不接受模板参数；思考开关统一由 Profile 映射。
        if self._closed:
            raise MLLMRequestError('模型客户端已关闭')
        streaming = bool(
            stream or on_delta is not None or on_tool_delta is not None or on_raw_chunk is not None
        )
        payload, req_messages, sanitized_tools = self.build_request_payload(
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            generation=generation,
            stream=streaming,
            json_schema=json_schema,
        )
        url = join_endpoint_url(str(self.settings.base_url), self.settings.profile.chat_completions_path)
        headers: dict[str, str] = {
            'Content-Type': 'application/json',
            'Accept': 'text/event-stream' if streaming else 'application/json',
        }
        api_key = self.settings.api_key.get_secret_value()
        if api_key:
            headers['Authorization'] = f'Bearer {api_key}'

        try:
            async with (
                asyncio.timeout(self.settings.timeout_seconds),
                get_model_request_limiter('mllm', self.settings.max_concurrent_requests),
            ):
                if streaming:
                    completion = await self._stream_request(
                        url=url,
                        headers=headers,
                        payload=payload,
                        on_delta=on_delta,
                        on_raw_chunk=on_raw_chunk,
                        on_tool_delta=on_tool_delta,
                    )
                else:
                    response = await self._client.post(url, headers=headers, json=payload)
                    if response.status_code != 200:
                        error_code = _extract_error_code(response.text[:8192])
                        raise _classify_gateway_error(
                            profile=self.settings.profile,
                            status_code=response.status_code,
                            error_code=error_code,
                        ) from None
                    try:
                        raw = response.json()
                    except ValueError:
                        raise MLLMRequestError('模型响应不是合法的 JSON 对象') from None
                    if not isinstance(raw, dict):
                        raise MLLMRequestError('模型响应不是合法的 JSON 对象')
                    completion = _completion(raw)
        except (MLLMRequestError, MLLMUnavailableError):
            raise
        except (httpx.TimeoutException, TimeoutError, httpx.NetworkError, httpx.RemoteProtocolError):
            raise MLLMUnavailableError('模型连接失败或请求超时') from None
        except httpx.HTTPError:
            raise MLLMRequestError('模型请求协议异常') from None

        self._notify_usage(req_messages, sanitized_tools, completion.usage)
        return completion

    async def _stream_request(
        self,
        *,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        on_delta: Callable[[dict[str, Any]], Awaitable[None]] | None,
        on_raw_chunk: Callable[[dict[str, Any]], Awaitable[None]] | None,
        on_tool_delta: Callable[[dict[str, Any]], Awaitable[None]] | None,
    ) -> MLLMCompletion:
        chunks: list[dict[str, Any]] = []
        message: dict[str, Any] = {'role': 'assistant', 'content': None}
        calls: dict[int, dict[str, Any]] = {}
        finish: str | None = None
        identity: dict[str, Any] = {}
        usage: dict[str, Any] = {}

        async with self._client.stream('POST', url, headers=headers, json=payload) as response:
            if response.status_code != 200:
                body = (await response.aread()).decode('utf-8', 'replace')[:8192]
                error_code = _extract_error_code(body)
                raise _classify_gateway_error(
                    profile=self.settings.profile,
                    status_code=response.status_code,
                    error_code=error_code,
                ) from None

            async for line in response.aiter_lines():
                stripped = line.strip()
                if not stripped.startswith('data:'):
                    continue
                data_text = stripped[5:].strip()
                if not data_text:
                    continue
                if data_text == '[DONE]':
                    break
                try:
                    raw = json.loads(data_text)
                except ValueError:
                    raise MLLMRequestError('模型流式响应 JSON 不合法') from None
                if not isinstance(raw, dict):
                    raise MLLMRequestError('模型流式响应分片结构不合法')
                chunks.append(raw)
                if on_raw_chunk is not None:
                    # 审计回调先于解析，便于异常断流后保留已接收的原始证据。
                    await on_raw_chunk(deepcopy(raw))
                if raw.get('error'):
                    error_code = _extract_error_code(raw)
                    raise _classify_gateway_error(
                        profile=self.settings.profile,
                        status_code=None,
                        error_code=error_code,
                    ) from None
                for field_name in ('id', 'model'):
                    if raw.get(field_name) is not None:
                        if field_name in identity and identity[field_name] != raw[field_name]:
                            raise MLLMRequestError('流式响应身份不一致')
                        identity[field_name] = raw[field_name]
                if raw.get('usage') is not None:
                    usage = raw['usage']
                choices = raw.get('choices')
                if choices == []:
                    continue  # include_usage 允许末尾用量分片不包含候选。
                if finish is not None:
                    raise MLLMRequestError('流式响应结束后仍返回了内容')
                if (
                    not isinstance(choices, list)
                    or len(choices) != 1
                    or not isinstance(choices[0], dict)
                    or choices[0].get('index', 0) != 0
                ):
                    raise MLLMRequestError('流式响应候选不合法')
                choice = choices[0]
                delta = choice.get('delta')
                if not isinstance(delta, dict) or delta.get('role') not in (None, 'assistant'):
                    raise MLLMRequestError('流式助手消息不合法')
                for field_name in ('content', 'reasoning', 'reasoning_content', 'refusal'):
                    value = delta.get(field_name)
                    if value is not None:
                        if not isinstance(value, str):
                            raise MLLMRequestError('流式文本字段不合法')
                        message[field_name] = (message.get(field_name) or '') + value
                tool_calls = delta.get('tool_calls')
                if tool_calls is not None and not isinstance(tool_calls, list):
                    raise MLLMRequestError('流式工具列表类型不合法')
                for call in tool_calls or ():
                    if not isinstance(call, dict):
                        raise MLLMRequestError('流式工具调用类型不合法')
                    index = call.get('index')
                    if type(index) is not int or index < 0:
                        raise MLLMRequestError('流式工具索引不合法')
                    target = calls.setdefault(
                        index,
                        {'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}},
                    )
                    if call.get('type') not in (None, 'function'):
                        raise MLLMRequestError('流式工具类型不合法')
                    if call.get('id') is not None:
                        if not isinstance(call['id'], str):
                            raise MLLMRequestError('流式工具标识不合法')
                        target['id'] += call['id']
                    function = call.get('function') or {}
                    if not isinstance(function, dict):
                        raise MLLMRequestError('流式工具参数类型不合法')
                    for field_name in ('name', 'arguments'):
                        value = function.get(field_name)
                        if value is not None:
                            if not isinstance(value, str):
                                raise MLLMRequestError('流式工具参数不合法')
                            target['function'][field_name] += value
                if choice.get('finish_reason') is not None:
                    if finish is not None:
                        raise MLLMRequestError('流式响应重复结束')
                    finish = choice['finish_reason']
                if on_tool_delta is not None:
                    # 向预览层传入累计工具快照，保持与 MLLMClient 一致。
                    await on_tool_delta(deepcopy({
                        'content': message.get('content'),
                        'refusal': message.get('refusal'),
                        'tool_calls': [calls[index] for index in sorted(calls)],
                    }))
                if on_delta is not None:
                    await on_delta(deepcopy(delta))

        if finish is None:
            raise MLLMUnavailableError('模型流式响应未完整结束')
        if calls:
            if sorted(calls) != list(range(len(calls))):
                raise MLLMRequestError('流式工具序号不连续')
            message['tool_calls'] = [calls[index] for index in sorted(calls)]
        raw_response = {
            **identity,
            'choices': [{'index': 0, 'finish_reason': finish, 'message': message}],
            'usage': usage,
        }
        return _completion(raw_response, chunks)


__all__ = ['OpenAIChatClient', 'UsageObserver']
