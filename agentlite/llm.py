from __future__ import annotations

from typing import Any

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
