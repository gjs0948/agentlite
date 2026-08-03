from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

from .config import Config
from .message import Message, MessageRole


class BaseAdapter:
    """Common retry/usage helpers shared by non-OpenAI adapters."""

    provider = "base"

    def __init__(self, config: Config) -> None:
        self.config = config

    def _retry(self, func: Callable[[], Any]) -> Any:
        attempts = self.config.retry_attempts
        backoff = self.config.retry_backoff_seconds
        for attempt in range(attempts):
            try:
                return func()
            except Exception:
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
            except Exception:
                if attempt == attempts - 1:
                    raise
                await asyncio.sleep(backoff * (2 ** attempt))
        return await coro_factory()  # pragma: no cover

    def _usage(self, input_tokens: int, output_tokens: int) -> dict[str, int]:
        return {
            "prompt_tokens": input_tokens or 0,
            "completion_tokens": output_tokens or 0,
            "total_tokens": (input_tokens or 0) + (output_tokens or 0),
        }

    # ---------- interface ----------

    def chat(self, messages: list[Message]) -> str:  # pragma: no cover - override
        raise NotImplementedError

    def chat_with_tools(self, messages: list[Message], tools=None, tool_choice=None) -> dict[str, Any]:
        raise NotImplementedError

    def stream_invoke(self, messages: list[Message], tools=None) -> Iterator[dict[str, Any]]:
        raise NotImplementedError

    async def achat(self, messages: list[Message]) -> str:  # pragma: no cover - override
        raise NotImplementedError

    async def achat_with_tools(self, messages: list[Message], tools=None, tool_choice=None) -> dict[str, Any]:
        raise NotImplementedError

    async def astream_invoke(self, messages: list[Message], tools=None) -> AsyncIterator[dict[str, Any]]:
        raise NotImplementedError
        yield {}  # pragma: no cover - makes this an async generator


class AnthropicAdapter(BaseAdapter):
    provider = "anthropic"

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        try:
            import anthropic
        except ImportError as e:
            raise ImportError("Provider 'anthropic' requires: uv add anthropic") from e
        self._anthropic = anthropic
        self._client = anthropic.Anthropic(api_key=config.api_key, timeout=config.request_timeout)
        self._async_client = anthropic.AsyncAnthropic(api_key=config.api_key, timeout=config.request_timeout)

    # ---------- message conversion ----------

    def _to_anthropic(self, messages: list[Message]) -> tuple[str, list[dict]]:
        system_parts = [m.content for m in messages if m.role == MessageRole.SYSTEM]
        converted: list[dict] = []
        for m in messages:
            if m.role == MessageRole.SYSTEM:
                continue
            if m.role == MessageRole.USER:
                converted.append({"role": "user", "content": m.content})
            elif m.role == MessageRole.ASSISTANT:
                content: list[Any] = [{"type": "text", "text": m.content}] if m.content else []
                for tc in m.tool_calls or []:
                    content.append({
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["function"]["name"],
                        "input": json.loads(tc["function"]["arguments"] or "{}"),
                    })
                converted.append({"role": "assistant", "content": content})
            elif m.role == MessageRole.TOOL:
                converted.append({
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}],
                })
        return "\n".join(system_parts), converted

    def _to_tool_schema(self, tools: list[dict]) -> list[dict]:
        result = []
        for t in tools:
            fn = t["function"]
            result.append({
                "name": fn["name"],
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
            })
        return result

    def _extract(self, resp: Any) -> dict[str, Any]:
        content = ""
        tool_calls: list[dict] = []
        for block in resp.content:
            if block.type == "text":
                content += block.text
            elif block.type == "tool_use":
                tool_calls.append({
                    "id": block.id,
                    "name": block.name,
                    "arguments": json.dumps(block.input, ensure_ascii=False),
                })
        result: dict[str, Any] = {"content": content, "tool_calls": tool_calls}
        result["usage"] = self._usage(
            getattr(resp.usage, "input_tokens", 0),
            getattr(resp.usage, "output_tokens", 0),
        )
        return result

    def chat(self, messages: list[Message]) -> str:
        system, msgs = self._to_anthropic(messages)

        def _call():
            return self._client.messages.create(
                model=self.config.model,
                max_tokens=self.config.max_tokens,
                system=system,
                messages=msgs,
            )

        resp = self._retry(_call)
        return "".join(b.text for b in resp.content if b.type == "text")

    def chat_with_tools(self, messages, tools=None, tool_choice=None) -> dict[str, Any]:
        system, msgs = self._to_anthropic(messages)
        kwargs: dict[str, Any] = dict(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            system=system,
            messages=msgs,
        )
        if tools:
            kwargs["tools"] = self._to_tool_schema(tools)
            kwargs["tool_choice"] = tool_choice or {"type": "auto"}

        def _call():
            return self._client.messages.create(**kwargs)

        return self._extract(self._retry(_call))

    def stream_invoke(self, messages: list[Message], tools=None) -> Iterator[dict[str, Any]]:
        system, msgs = self._to_anthropic(messages)
        kwargs: dict[str, Any] = dict(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            system=system,
            messages=msgs,
            stream=True,
        )
        if tools:
            kwargs["tools"] = self._to_tool_schema(tools)

        stream = self._retry(lambda: self._client.messages.create(**kwargs))
        content = ""
        tool_calls: dict[int, dict[str, Any]] = {}
        for event in stream:
            if event.type == "content_block_delta" and event.delta.type == "text_delta":
                content += event.delta.text
                yield {"type": "delta", "content": event.delta.text}
            elif event.type == "content_block_start" and event.content_block.type == "tool_use":
                idx = event.index
                tool_calls[idx] = {"id": event.content_block.id, "name": event.content_block.name, "arguments": ""}
            elif event.type == "content_block_delta" and event.delta.type == "input_json_delta":
                if event.index in tool_calls:
                    tool_calls[event.index]["arguments"] += event.delta.partial_json

        calls = [v for _, v in sorted(tool_calls.items())]
        yield {"type": "done", "content": content, "tool_calls": calls}

    async def achat(self, messages: list[Message]) -> str:
        system, msgs = self._to_anthropic(messages)

        async def _call():
            return await self._async_client.messages.create(
                model=self.config.model, max_tokens=self.config.max_tokens, system=system, messages=msgs,
            )

        resp = await self._aretry(_call)
        return "".join(b.text for b in resp.content if b.type == "text")

    async def achat_with_tools(self, messages, tools=None, tool_choice=None) -> dict[str, Any]:
        system, msgs = self._to_anthropic(messages)
        kwargs: dict[str, Any] = dict(
            model=self.config.model, max_tokens=self.config.max_tokens, system=system, messages=msgs,
        )
        if tools:
            kwargs["tools"] = self._to_tool_schema(tools)
            kwargs["tool_choice"] = tool_choice or {"type": "auto"}

        async def _call():
            return await self._async_client.messages.create(**kwargs)

        return self._extract(await self._aretry(_call))

    async def astream_invoke(self, messages: list[Message], tools=None) -> AsyncIterator[dict[str, Any]]:
        system, msgs = self._to_anthropic(messages)
        kwargs: dict[str, Any] = dict(
            model=self.config.model, max_tokens=self.config.max_tokens, system=system, messages=msgs, stream=True,
        )
        if tools:
            kwargs["tools"] = self._to_tool_schema(tools)

        stream = await self._aretry(lambda: self._async_client.messages.create(**kwargs))
        content = ""
        tool_calls: dict[int, dict[str, Any]] = {}
        async for event in stream:
            if event.type == "content_block_delta" and event.delta.type == "text_delta":
                content += event.delta.text
                yield {"type": "delta", "content": event.delta.text}
            elif event.type == "content_block_start" and event.content_block.type == "tool_use":
                idx = event.index
                tool_calls[idx] = {"id": event.content_block.id, "name": event.content_block.name, "arguments": ""}
            elif event.type == "content_block_delta" and event.delta.type == "input_json_delta":
                if event.index in tool_calls:
                    tool_calls[event.index]["arguments"] += event.delta.partial_json
        calls = [v for _, v in sorted(tool_calls.items())]
        yield {"type": "done", "content": content, "tool_calls": calls}


class GeminiAdapter(BaseAdapter):
    provider = "gemini"

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        try:
            from google import genai
        except ImportError as e:
            raise ImportError("Provider 'gemini' requires: uv add google-genai") from e
        self._genai = genai
        self._client = genai.Client(api_key=config.api_key)

    def _to_gemini(self, messages: list[Message]) -> list[dict]:
        converted: list[dict] = []
        for m in messages:
            if m.role == MessageRole.SYSTEM:
                continue
            if m.role == MessageRole.TOOL:
                converted.append({
                    "role": "user",
                    "parts": [{
                        "functionResponse": {
                            "name": m.name or "unknown",
                            "response": {"result": m.content},
                        }
                    }],
                })
            elif m.role == MessageRole.ASSISTANT and m.tool_calls:
                parts: list[Any] = []
                if m.content:
                    parts.append({"text": m.content})
                for tc in m.tool_calls:
                    parts.append({
                        "functionCall": {
                            "name": tc["function"]["name"],
                            "args": json.loads(tc["function"]["arguments"] or "{}"),
                        }
                    })
                converted.append({"role": "model", "parts": parts})
            else:
                role = "user" if m.role == MessageRole.USER else "model"
                converted.append({"role": role, "parts": [{"text": m.content}]})
        return converted

    def _to_tool_schema(self, tools: list[dict]) -> list[dict]:
        return [{
            "function_declarations": [
                {
                    "name": t["function"]["name"],
                    "description": t["function"].get("description", ""),
                    "parameters": t["function"].get("parameters", {"type": "object", "properties": {}}),
                }
                for t in tools
            ]
        }]

    def _extract(self, resp: Any) -> dict[str, Any]:
        content = ""
        tool_calls: list[dict] = []
        if resp and getattr(resp, "candidates", None):
            parts = resp.candidates[0].content.parts
            for part in parts:
                if getattr(part, "text", None):
                    content += part.text
                if getattr(part, "function_call", None):
                    fc = part.function_call
                    tool_calls.append({
                        "id": fc.name,
                        "name": fc.name,
                        "arguments": json.dumps({k: v for k, v in fc.args.items()}, ensure_ascii=False),
                    })
        usage = getattr(resp, "usage_metadata", None)
        result: dict[str, Any] = {"content": content, "tool_calls": tool_calls}
        if usage is not None:
            result["usage"] = self._usage(
                getattr(usage, "prompt_token_count", 0),
                getattr(usage, "candidates_token_count", 0),
            )
        return result

    def chat(self, messages: list[Message]) -> str:
        resp = self._retry(lambda: self._client.models.generate_content(
            model=self.config.model,
            contents=self._to_gemini(messages),
        ))
        return self._extract(resp)["content"]

    def chat_with_tools(self, messages, tools=None, tool_choice=None) -> dict[str, Any]:
        config: dict[str, Any] = {}
        if tools:
            config["tools"] = self._to_tool_schema(tools)
        resp = self._retry(lambda: self._client.models.generate_content(
            model=self.config.model,
            contents=self._to_gemini(messages),
            config=config,
        ))
        return self._extract(resp)

    async def achat(self, messages: list[Message]) -> str:
        resp = await self._aretry(lambda: self._client.aio.models.generate_content(
            model=self.config.model,
            contents=self._to_gemini(messages),
        ))
        return self._extract(resp)["content"]

    async def achat_with_tools(self, messages, tools=None, tool_choice=None) -> dict[str, Any]:
        config: dict[str, Any] = {}
        if tools:
            config["tools"] = self._to_tool_schema(tools)
        resp = await self._aretry(lambda: self._client.aio.models.generate_content(
            model=self.config.model,
            contents=self._to_gemini(messages),
            config=config,
        ))
        return self._extract(resp)

    def stream_invoke(self, messages: list[Message], tools=None) -> Iterator[dict[str, Any]]:
        config: dict[str, Any] = {}
        if tools:
            config["tools"] = self._to_tool_schema(tools)
        stream = self._retry(lambda: self._client.models.generate_content_stream(
            model=self.config.model,
            contents=self._to_gemini(messages),
            config=config,
        ))
        full = ""
        for chunk in stream:
            if getattr(chunk, "text", None):
                full += chunk.text
                yield {"type": "delta", "content": chunk.text}
        yield {"type": "done", "content": full, "tool_calls": []}

    async def astream_invoke(self, messages: list[Message], tools=None) -> AsyncIterator[dict[str, Any]]:
        config: dict[str, Any] = {}
        if tools:
            config["tools"] = self._to_tool_schema(tools)
        stream = await self._aretry(lambda: self._client.aio.models.generate_content_stream(
            model=self.config.model,
            contents=self._to_gemini(messages),
            config=config,
        ))
        full = ""
        async for chunk in stream:
            if getattr(chunk, "text", None):
                full += chunk.text
                yield {"type": "delta", "content": chunk.text}
        yield {"type": "done", "content": full, "tool_calls": []}


def create_adapter(config: Config) -> BaseAdapter | None:
    provider = (config.provider or "openai").lower()
    if provider == "anthropic":
        return AnthropicAdapter(config)
    if provider == "gemini":
        return GeminiAdapter(config)
    return None
