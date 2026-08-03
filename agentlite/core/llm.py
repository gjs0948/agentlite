# mypy: disable-error-code="call-overload,arg-type,misc"
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import openai
from openai import AsyncOpenAI, OpenAI

from .adapters import BaseAdapter, create_adapter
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
        self._adapter: BaseAdapter | None = create_adapter(self.config)
        if self._adapter is not None:
            return
        self._client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            timeout=self.config.request_timeout,
            max_retries=0,  # our own retry logic controls retries
        )
        self._async_client = AsyncOpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            timeout=self.config.request_timeout,
            max_retries=0,
        )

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
        if self._adapter is not None:
            return self._adapter.chat(messages)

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
        tool_choice: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self._adapter is not None:
            return self._adapter.chat_with_tools(messages, tools=tools, tool_choice=tool_choice)

        def _call() -> Any:
            return self._client.chat.completions.create(
                model=self.config.model,
                messages=[m.to_dict() for m in messages],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                tools=tools,
                tool_choice=tool_choice,
            )

        return _extract_response(self._retry(_call), self._is_thinking_model(self.config.model))

    def chat_json(
        self,
        messages: list[Message],
        instruction: str = "Respond with a single valid JSON object only.",
    ) -> dict[str, Any]:
        """Structured output: forces the model to return JSON (native on OpenAI)."""
        msgs = messages + [Message.system(instruction)]
        if self._adapter is not None:
            return json.loads(self._adapter.chat(msgs))

        def _call() -> Any:
            return self._client.chat.completions.create(
                model=self.config.model,
                messages=[m.to_dict() for m in msgs],
                temperature=0.1,
                max_tokens=self.config.max_tokens,
                response_format={"type": "json_object"},
            )

        response = self._retry(_call)
        content = response.choices[0].message.content or "{}"
        return json.loads(content)

    def stream_invoke(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Sync streaming. Yields {'type': 'delta', 'content': str} per chunk,
        {'type': 'thinking', 'content': str} for reasoning (thinking models),
        then a final {'type': 'done', 'content', 'tool_calls', 'usage'} event."""
        if self._adapter is not None:
            yield from self._adapter.stream_invoke(messages, tools=tools)
            return

        stream = self._retry(lambda: self._client.chat.completions.create(
            model=self.config.model,
            messages=[m.to_dict() for m in messages],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            stream=True,
            tools=tools,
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
        if self._adapter is not None:
            return await self._adapter.achat(messages)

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
        tool_choice: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self._adapter is not None:
            return await self._adapter.achat_with_tools(messages, tools=tools, tool_choice=tool_choice)

        async def _call() -> Any:
            return await self._async_client.chat.completions.create(
                model=self.config.model,
                messages=[m.to_dict() for m in messages],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                tools=tools,
                tool_choice=tool_choice,
            )

        return _extract_response(await self._aretry(_call), self._is_thinking_model(self.config.model))

    async def achat_json(
        self,
        messages: list[Message],
        instruction: str = "Respond with a single valid JSON object only.",
    ) -> dict[str, Any]:
        msgs = messages + [Message.system(instruction)]
        if self._adapter is not None:
            return json.loads(await self._adapter.achat(msgs))

        async def _call() -> Any:
            return await self._async_client.chat.completions.create(
                model=self.config.model,
                messages=[m.to_dict() for m in msgs],
                temperature=0.1,
                max_tokens=self.config.max_tokens,
                response_format={"type": "json_object"},
            )

        response = await self._aretry(_call)
        return json.loads(response.choices[0].message.content or "{}")

    async def astream_invoke(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Async streaming. Yields {'type': 'delta'|'thinking', 'content': str} chunks,
        then a final {'type': 'done', 'content', 'tool_calls', 'usage'} event."""
        if self._adapter is not None:
            async for ev in self._adapter.astream_invoke(messages, tools=tools):
                yield ev
            return

        stream = await self._aretry(lambda: self._async_client.chat.completions.create(
            model=self.config.model,
            messages=[m.to_dict() for m in messages],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            stream=True,
            tools=tools,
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
