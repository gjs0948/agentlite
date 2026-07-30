from __future__ import annotations

import json
from typing import Optional

from .config import Config
from .llm import LLMClient
from .message import Message, MessageRole
from .tool_registry import ToolRegistry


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

        self._history: list[Message] = []
        self._system_message = Message.system(system_prompt)

    def run(self, user_input: str) -> str:
        user_msg = Message.user(user_input)
        self._history.append(user_msg)

        messages = self._build_messages()

        tool_schemas = self.tool_registry.get_schemas()
        has_tools = len(tool_schemas) > 0

        for _ in range(self.max_tool_iterations):
            if has_tools:
                response = self.llm.chat_with_tools(messages, tools=tool_schemas)
            else:
                response = self.llm.chat_with_tools(messages)

            if response["tool_calls"]:
                tool_results = self._execute_tool_calls(response["tool_calls"])
                assistant_msg = Message.assistant(
                    content=response["content"] or ""
                )
                self._history.append(assistant_msg)
                messages.append(assistant_msg)

                for tool_result in tool_results:
                    self._history.append(tool_result)
                    messages.append(tool_result)
            else:
                final = response["content"]
                self._history.append(Message.assistant(final))
                return final

        final = self.llm.chat(messages)
        self._history.append(Message.assistant(final))
        return final

    def _build_messages(self) -> list[Message]:
        return [self._system_message] + list(self._history)

    def _execute_tool_calls(
        self, tool_calls: list[dict]
    ) -> list[Message]:
        results: list[Message] = []
        for tc in tool_calls:
            name = tc["name"]
            args = json.loads(tc["arguments"])
            if self.config.debug:
                print(f"[Tool] {name}({args})")
            result_text = self.tool_registry.execute(name, **args)
            if self.config.debug:
                print(f"[Tool Result] {result_text[:200]}")
            results.append(
                Message.tool(
                    content=result_text,
                    tool_call_id=tc["id"],
                    name=name,
                )
            )
        return results

    def clear_history(self) -> None:
        self._history.clear()

    @property
    def history(self) -> list[Message]:
        return list(self._history)
