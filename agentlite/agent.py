from __future__ import annotations

import json
import sys
from typing import Any, Optional

from .config import Config
from .llm import LLMClient
from .memory import Memory
from .message import Message, MessageRole
from .tool_registry import ToolRegistry
from .tool_response import ToolResponse
from .truncator import ObservationTruncator


def _safe_print(*args: Any, **kwargs: Any) -> None:
    try:
        print(*args, **kwargs)
    except UnicodeEncodeError:
        safe_args = [
            str(a).encode(sys.stdout.encoding or "utf-8", errors="replace").decode(sys.stdout.encoding or "utf-8")
            if isinstance(a, str) else a
            for a in args
        ]
        print(*safe_args, **kwargs)


def _to_openai_tool_calls(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for tc in tool_calls:
        result.append({
            "id": tc["id"],
            "type": "function",
            "function": {
                "name": tc["name"],
                "arguments": tc["arguments"],
            },
        })
    return result


class SimpleAgent:
    def __init__(
        self,
        name: str = "assistant",
        llm: LLMClient | None = None,
        config: Config | None = None,
        tool_registry: ToolRegistry | None = None,
        system_prompt: str = "You are a helpful assistant.",
        max_tool_iterations: int = 5,
    ) -> None:
        self.name = name
        self.config = config or Config()
        self.llm = llm or LLMClient(self.config)
        self.tool_registry = tool_registry or ToolRegistry()
        self.system_prompt = system_prompt
        self.max_tool_iterations = max_tool_iterations

        self._system_message = Message.system(system_prompt)
        self.memory = Memory()
        self.truncator = ObservationTruncator()

    def run(self, user_input: str) -> str:
        self.memory.build_compressible_messages(self.llm.chat)

        user_msg = Message.user(user_input)
        self.memory.add(user_msg)

        messages = self.memory.build_messages(self._system_message)

        tool_schemas = self.tool_registry.get_schemas()
        has_tools = len(tool_schemas) > 0

        for _ in range(self.max_tool_iterations):
            if has_tools:
                response = self.llm.chat_with_tools(messages, tools=tool_schemas)
            else:
                response = self.llm.chat_with_tools(messages)

            if response["tool_calls"]:
                tool_results = self._execute_tool_calls(response["tool_calls"])
                openai_tool_calls = _to_openai_tool_calls(response["tool_calls"])
                assistant_msg = Message.assistant(
                    content=response["content"] or "",
                    tool_calls=openai_tool_calls,
                )
                self.memory.add(assistant_msg)
                messages.append(assistant_msg)

                for tool_result in tool_results:
                    self.memory.add(tool_result)
                    messages.append(tool_result)
            else:
                final = response["content"]
                self.memory.add(Message.assistant(final))
                return final

        final = self.llm.chat(messages)
        self.memory.add(Message.assistant(final))
        return final

    def _execute_tool_calls(
        self, tool_calls: list[dict]
    ) -> list[Message]:
        results: list[Message] = []
        for tc in tool_calls:
            name = tc["name"]
            args = json.loads(tc["arguments"])
            if self.config.debug:
                _safe_print(f"[Tool] {name}({args})")
            tool_resp = self.tool_registry.execute(name, **args)
            if tool_resp.is_success:
                trunc = self.truncator.truncate(name, tool_resp.text)
                if trunc.truncated:
                    tool_resp = ToolResponse.partial(trunc.preview)
            result_text = tool_resp.format_for_llm()
            if self.config.debug:
                _safe_print(f"[Tool Result] {result_text[:200]}")
            results.append(
                Message.tool(
                    content=result_text,
                    tool_call_id=tc["id"],
                    name=name,
                )
            )
        return results

    def clear_history(self) -> None:
        self.memory.clear()

    @property
    def history(self) -> list[Message]:
        return self.memory.get_messages()
