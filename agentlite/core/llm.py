from __future__ import annotations

from typing import Any, AsyncIterator

from openai import AsyncOpenAI, OpenAI

from .config import Config
from .message import Message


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
        return _extract_response(self._client.chat.completions.create(
            model=self.config.model,
            messages=[m.to_dict() for m in messages],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            **({"tools": tools} if tools else {}),
        ))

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
        return _extract_response(await self._async_client.chat.completions.create(
            model=self.config.model,
            messages=[m.to_dict() for m in messages],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            **({"tools": tools} if tools else {}),
        ))

    async def astream_invoke(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Streams LLM output. Yields {'type': 'delta', 'content': str} per chunk,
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
        tool_calls: dict[int, dict[str, str]] = {}

        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                full_content += delta.content
                yield {"type": "delta", "content": delta.content}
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
        yield {"type": "done", "content": full_content, "tool_calls": calls}


def _extract_response(response: Any) -> dict[str, Any]:
    choice = response.choices[0].message
    result: dict[str, Any] = {"content": choice.content or "", "tool_calls": []}
    if choice.tool_calls:
        for tc in choice.tool_calls:
            result["tool_calls"].append({
                "id": tc.id,
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            })
    return result
