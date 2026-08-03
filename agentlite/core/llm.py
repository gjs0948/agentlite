from __future__ import annotations

import asyncio
import time
from typing import Any, AsyncIterator, Callable, Iterator

import openai
from openai import AsyncOpenAI, OpenAI

from .config import Config
from .message import Message

_THINKING_KEYWORDS = ("reasoner", "o1", "o3", "thinking")

_RETRYABLE_EXCEPTIONS = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.InternalServerError,
)


class LLMClient:
    def __init__(self, config: Config | None = None) -> None:
        self.config = config or Config()
        common = dict(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            timeout=self.config.request_timeout,
            max_retries=0,  # our own retry logic controls retries
        )
        self._client = OpenAI(**common)
        self._async_client = AsyncOpenAI(**common)

    def _is_thinking_model(self, model: str) -> bool:
        model_lower = model.lower()
        return any(kw in model_lower for kw in _THINKING_KEYWORDS)

    # ---------- retry helpers ----------

    def _retry(self, func: Callable[[], Any]) -> Any:
        attempts = self.config.retry_attempts
        backoff = self.config.retry_backoff_seconds
        for attempt in range(attempts):
            try:
                return func()
            except _RETRYABLE_EXCEPTIONS:
                if attempt == attempts - 1:
                    raise
                time.sleep(backoff * (2 ** attempt))
        return func()  # pragma: no cover

    async def _aretry(self, coro_factory: Callable[[], Any]) -> Any:
        attempts = self.config.retry_attempts
        backoff = self.config.retry_backoff_seconds
        for attempt in range(attempts):
            try:
                return await coro_factory()
            except _RETRYABLE_EXCEPTIONS:
                if attempt == attempts - 1:
                    raise
                await asyncio.sleep(backoff * (2 ** attempt))
        return await coro_factory()  # pragma: no cover

    # ---------- sync ----------

    def chat(self, messages: list[Message]) -> str:
        def _call() -> Any:
            return self._client.chat.completions.create(
                model=self.config.model,
                messages=[m.to_dict() for m in messages],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )

        response = self._retry(_call)
        return response.choices[0].message.content or ""

    def chat_with_tools(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        def _call() -> Any:
            return self._client.chat.completions.create(
                model=self.config.model,
                messages=[m.to_dict() for m in messages],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                **({"tools": tools} if tools else {}),
            )

        return _extract_response(self._retry(_call), self._is_thinking_model(self.config.model))

    def stream_invoke(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Sync streaming. Yields {'type': 'delta', 'content': str} per chunk,
        {'type': 'thinking', 'content': str} for reasoning (thinking models),
        then a final {'type': 'done', 'content', 'tool_calls', 'usage'} event."""
        stream = self._retry(lambda: self._client.chat.completions.create(
            model=self.config.model,
            messages=[m.to_dict() for m in messages],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            stream=True,
            **({"tools": tools} if tools else {}),
        ))

        full_content = ""
        reasoning_content = ""
        tool_calls: dict[int, dict[str, str]] = {}
        usage: dict[str, int] | None = None
        is_thinking = self._is_thinking_model(self.config.model)

        for chunk in stream:
            if getattr(chunk, "usage", None) is not None:
                usage = _usage_to_dict(chunk.usage)
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                full_content += delta.content
                yield {"type": "delta", "content": delta.content}
            if is_thinking:
                reason_delta = getattr(delta, "reasoning_content", None)
                if reason_delta:
                    reasoning_content += reason_delta
                    yield {"type": "thinking", "content": reason_delta}
            if delta.tool_calls:
                for tc in delta.tool_calls:
                    idx = tc.index
                    entry = tool_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc.id:
                        entry["id"] = tc.id
                    if tc.function and tc.function.name:
                        entry["name"] = tc.function.name
                    if tc.function and tc.function.arguments:
                        entry["arguments"] += tc.function.arguments

        calls = [
            {"id": v["id"], "name": v["name"], "arguments": v["arguments"]}
            for v in tool_calls.values()
        ]
        result: dict[str, Any] = {"type": "done", "content": full_content, "tool_calls": calls}
        if reasoning_content:
            result["reasoning_content"] = reasoning_content
        if usage:
            result["usage"] = usage
        yield result

    # ---------- async ----------

    async def achat(self, messages: list[Message]) -> str:
        async def _call() -> Any:
            return await self._async_client.chat.completions.create(
                model=self.config.model,
                messages=[m.to_dict() for m in messages],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )

        response = await self._aretry(_call)
        return response.choices[0].message.content or ""

    async def achat_with_tools(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        async def _call() -> Any:
            return await self._async_client.chat.completions.create(
                model=self.config.model,
                messages=[m.to_dict() for m in messages],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                **({"tools": tools} if tools else {}),
            )

        return _extract_response(await self._aretry(_call), self._is_thinking_model(self.config.model))

    async def astream_invoke(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Async streaming. Yields {'type': 'delta'|'thinking', 'content': str} chunks,
        then a final {'type': 'done', 'content', 'tool_calls', 'usage'} event."""
        stream = await self._aretry(lambda: self._async_client.chat.completions.create(
            model=self.config.model,
            messages=[m.to_dict() for m in messages],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            stream=True,
            **({"tools": tools} if tools else {}),
        ))

        full_content = ""
        reasoning_content = ""
        tool_calls: dict[int, dict[str, str]] = {}
        usage: dict[str, int] | None = None
        is_thinking = self._is_thinking_model(self.config.model)

        async for chunk in stream:
            if getattr(chunk, "usage", None) is not None:
                usage = _usage_to_dict(chunk.usage)
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                full_content += delta.content
                yield {"type": "delta", "content": delta.content}
            if is_thinking:
                reason_delta = getattr(delta, "reasoning_content", None)
                if reason_delta:
                    reasoning_content += reason_delta
                    yield {"type": "thinking", "content": reason_delta}
            if delta.tool_calls:
                for tc in delta.tool_calls:
                    idx = tc.index
                    entry = tool_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc.id:
                        entry["id"] = tc.id
                    if tc.function and tc.function.name:
                        entry["name"] = tc.function.name
                    if tc.function and tc.function.arguments:
                        entry["arguments"] += tc.function.arguments

        calls = [
            {"id": v["id"], "name": v["name"], "arguments": v["arguments"]}
            for v in tool_calls.values()
        ]
        result: dict[str, Any] = {"type": "done", "content": full_content, "tool_calls": calls}
        if reasoning_content:
            result["reasoning_content"] = reasoning_content
        if usage:
            result["usage"] = usage
        yield result


def _usage_to_dict(usage: Any) -> dict[str, int]:
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
        "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
        "total_tokens": getattr(usage, "total_tokens", 0) or 0,
    }


def _extract_response(response: Any, is_thinking: bool = False) -> dict[str, Any]:
    choice = response.choices[0].message
    result: dict[str, Any] = {"content": choice.content or "", "tool_calls": []}
    if choice.tool_calls:
        for tc in choice.tool_calls:
            result["tool_calls"].append({
                "id": tc.id,
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            })
    if getattr(response, "usage", None) is not None:
        result["usage"] = _usage_to_dict(response.usage)
    if is_thinking:
        reasoning = getattr(choice, "reasoning_content", None)
        if reasoning:
            result["reasoning_content"] = reasoning
    return result
