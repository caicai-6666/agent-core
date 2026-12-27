"""零外部依赖的本地保守 Token 计数器；支持响应 usage 动态校准与自定义 tokenizer 注入。"""
from __future__ import annotations

from collections.abc import Callable, Sequence
import json
from math import ceil, isfinite
from typing import Any

_CALIBRATION_MIN = 0.85
_CALIBRATION_MAX = 2.0


def _estimate_string_tokens(text: str) -> int:
    """区分 ASCII 与非 ASCII/CJK 字符做保守折算，避免系统性低估中文上下文。"""
    if not text:
        return 0
    ascii_count = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_count = len(text) - ascii_count
    return ceil(ascii_count / 3.2 + non_ascii_count * 1.1)


class LocalTokenCounter:
    """可注入 Models.count_tokens 的零依赖保守计数器（无 /tokenize 端点时的兜底方案）。"""

    def __init__(
        self,
        *,
        tokenizer: Callable[[str], int] | None = None,
        safety_margin: float = 1.15,
        calibrate_with_usage: bool = True,
        per_message_overhead: int = 8,
        framing_overhead: int = 128,
        image_tokens: int = 1024,
    ) -> None:
        if tokenizer is not None and not callable(tokenizer):
            raise TypeError('tokenizer 必须可调用或为 None')
        if (
            isinstance(safety_margin, bool)
            or not isinstance(safety_margin, (int, float))
            or not isfinite(safety_margin)
            or safety_margin < 1.0
        ):
            raise ValueError('safety_margin 必须为 >= 1.0 的有限数值')
        if type(calibrate_with_usage) is not bool:
            raise TypeError('calibrate_with_usage 必须为布尔值')
        if type(per_message_overhead) is not int or per_message_overhead < 0:
            raise ValueError('per_message_overhead 必须为非负整数')
        if type(framing_overhead) is not int or framing_overhead < 0:
            raise ValueError('framing_overhead 必须为非负整数')
        if type(image_tokens) is not int or image_tokens < 0:
            raise ValueError('image_tokens 必须为非负整数')

        self._tokenizer = tokenizer
        self.safety_margin = float(safety_margin)
        self.calibrate_with_usage = calibrate_with_usage
        self.per_message_overhead = per_message_overhead
        self.framing_overhead = framing_overhead
        self.image_tokens = image_tokens
        self._calibration_factor = 1.0

    @property
    def calibration_factor(self) -> float:
        return self._calibration_factor

    def _count_raw_text(self, text: str) -> int:
        if not text:
            return 0
        if self._tokenizer is not None:
            value = self._tokenizer(text)
            if type(value) is not int or value < 0:
                raise ValueError('自定义 tokenizer 必须返回非负整数')
            return value
        return _estimate_string_tokens(text)

    def _estimate_content_raw(self, content: Any) -> int:
        if content is None:
            return 0
        if isinstance(content, str):
            return self._count_raw_text(content)
        if isinstance(content, list):
            total = 0
            for block in content:
                if not isinstance(block, dict):
                    total += self._count_raw_text(json.dumps(block, ensure_ascii=False))
                    continue
                block_type = block.get('type')
                if block_type == 'text' and isinstance(block.get('text'), str):
                    total += self._count_raw_text(block['text'])
                elif block_type == 'image_url':
                    total += self.image_tokens
                else:
                    total += self._count_raw_text(json.dumps(block, ensure_ascii=False))
            return total
        return self._count_raw_text(json.dumps(content, ensure_ascii=False))

    def _estimate_chat_raw(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> int:
        total = self.framing_overhead
        for message in messages:
            total += self.per_message_overhead
            if not isinstance(message, dict):
                total += self._count_raw_text(json.dumps(message, ensure_ascii=False))
                continue
            total += self._estimate_content_raw(message.get('content'))
            for extra_key in ('reasoning', 'reasoning_content', 'refusal'):
                extra_val = message.get(extra_key)
                if isinstance(extra_val, str) and extra_val:
                    total += self._count_raw_text(extra_val)
            tool_calls = message.get('tool_calls')
            if tool_calls:
                total += self._count_raw_text(json.dumps(tool_calls, ensure_ascii=False))
        if tools:
            total += self._count_raw_text(json.dumps(tools, ensure_ascii=False))
        return total

    def observe_usage(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        actual_prompt_tokens: int,
    ) -> None:
        """根据实际返回的 usage.prompt_tokens 以 EMA 动态更新保守校准因子。"""
        if not self.calibrate_with_usage:
            return
        if type(actual_prompt_tokens) is not int or actual_prompt_tokens <= 0:
            return
        raw_estimate = self._estimate_chat_raw(messages, tools)
        if raw_estimate <= 0:
            return
        ratio = actual_prompt_tokens / raw_estimate
        clamped_ratio = max(_CALIBRATION_MIN, min(_CALIBRATION_MAX, ratio))
        self._calibration_factor = 0.7 * self._calibration_factor + 0.3 * clamped_ratio

    async def __call__(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        generation: Any,
    ) -> int:
        _ = generation
        raw = self._estimate_chat_raw(messages, tools)
        return ceil(raw * self._calibration_factor * self.safety_margin)

    async def count_text(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError('text 必须为字符串')
        raw = self._count_raw_text(text)
        return ceil(raw * self._calibration_factor * self.safety_margin)

    async def count_texts(self, texts: Sequence[str]) -> list[int]:
        return [await self.count_text(item) for item in texts]


def local_token_counter(
    *,
    tokenizer: Callable[[str], int] | None = None,
    safety_margin: float = 1.15,
    calibrate_with_usage: bool = True,
    per_message_overhead: int = 8,
    framing_overhead: int = 128,
    image_tokens: int = 1024,
) -> LocalTokenCounter:
    """构建零外部依赖的本地保守 token 计数器实例。"""
    return LocalTokenCounter(
        tokenizer=tokenizer,
        safety_margin=safety_margin,
        calibrate_with_usage=calibrate_with_usage,
        per_message_overhead=per_message_overhead,
        framing_overhead=framing_overhead,
        image_tokens=image_tokens,
    )


__all__ = ['LocalTokenCounter', 'local_token_counter']
