from __future__ import annotations

from typing import Any, AsyncIterator

from openai import AsyncOpenAI, OpenAI

from .config import Config
from .message import Message

_THINKING_KEYWORDS = ("reasoner", "o1", "o3", "thinking")


class LLMClient:
    def __init__(self, config: Config | None = None) -> None:
        self.config = config or Config()
        self._client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
        )
        self._async_client = AsyncOpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
        )

    def _is_thinking_model(self, model: str) -> bool:
        model_lower = model.lower()
        return any(kw in model_lower for kw in _THINKING_KEYWORDS)

    def chat(self, messages: list[Message]) -> str:
        response = self._client.chat.completions.create(
            model=self.config.model,
            messages=[m.to_dict() for m in messages],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        content = response.choices[0].message.content
        return content or ""

    def chat_with_tools(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return _extract_response(
            self._client.chat.completions.create(
                model=self.config.model,
                messages=[m.to_dict() for m in messages],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                **({"tools": tools} if tools else {}),
            ),
            self._is_thinking_model(self.config.model),
        )

    async def achat(self, messages: list[Message]) -> str:
        response = await self._async_client.chat.completions.create(
            model=self.config.model,
            messages=[m.to_dict() for m in messages],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        content = response.choices[0].message.content
        return content or ""

    async def achat_with_tools(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return _extract_response(
            await self._async_client.chat.completions.create(
                model=self.config.model,
                messages=[m.to_dict() for m in messages],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                **({"tools": tools} if tools else {}),
            ),
            self._is_thinking_model(self.config.model),
        )

    async def astream_invoke(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Streams LLM output. Yields {'type': 'delta', 'content': str} per chunk,
        {'type': 'thinking', 'content': str} per reasoning chunk (thinking models),
        then a final {'type': 'done', 'content': str, 'tool_calls': [...]} event."""
        stream = await self._async_client.chat.completions.create(
            model=self.config.model,
            messages=[m.to_dict() for m in messages],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            stream=True,
            **({"tools": tools} if tools else {}),
        )

        full_content = ""
        reasoning_content = ""
        tool_calls: dict[int, dict[str, str]] = {}
        is_thinking = self._is_thinking_model(self.config.model)

        async for chunk in stream:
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
        yield result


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
    if is_thinking:
        reasoning = getattr(choice, "reasoning_content", None)
        if reasoning:
            result["reasoning_content"] = reasoning
    return result
