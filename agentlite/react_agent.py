from __future__ import annotations

import json
from typing import Optional

from .agent import SimpleAgent
from .config import Config
from .llm import LLMClient
from .message import Message, MessageRole
from .tool_registry import ToolRegistry


class ReActAgent(SimpleAgent):
    THOUGHT_TOOL_NAME = "thought"
    FINISH_TOOL_NAME = "finish"

    _THOUGHT_SCHEMA = {
        "type": "function",
        "function": {
            "name": THOUGHT_TOOL_NAME,
            "description": (
                "Record your reasoning process. Use this to think through "
                "the problem step by step before taking action. "
                "You can call this multiple times to refine your thinking."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reasoning": {
                        "type": "string",
                        "description": "Your step-by-step reasoning about the problem.",
                    }
                },
                "required": ["reasoning"],
            },
        },
    }

    _FINISH_SCHEMA = {
        "type": "function",
        "function": {
            "name": FINISH_TOOL_NAME,
            "description": (
                "Return the final answer to the user. Call this when you "
                "have a complete answer or when you determine the task "
                "cannot be completed with available tools."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": "The final answer to present to the user.",
                    }
                },
                "required": ["answer"],
            },
        },
    }

    def __init__(
        self,
        name: str = "assistant",
        llm: LLMClient | None = None,
        config: Config | None = None,
        tool_registry: ToolRegistry | None = None,
        system_prompt: str = "You are a helpful assistant.",
        max_steps: int = 10,
    ) -> None:
        super().__init__(
            name=name,
            llm=llm,
            config=config,
            tool_registry=tool_registry,
            system_prompt=system_prompt,
        )
        self.max_steps = max_steps
        self._thoughts: list[str] = []

    def run(self, user_input: str) -> str:
        self.memory.build_compressible_messages(self.llm.chat)
        self._thoughts.clear()

        user_msg = Message.user(user_input)
        self.memory.add(user_msg)

        messages = self.memory.build_messages(self._system_message)
        tool_schemas = self._all_schemas()

        for step in range(self.max_steps):
            if self.config.debug:
                print(f"\n--- Step {step + 1}/{self.max_steps} ---")

            response = self.llm.chat_with_tools(messages, tools=tool_schemas)

            if not response["tool_calls"]:
                final = response["content"]
                self.memory.add(Message.assistant(final))
                return final

            handled_thought = False
            handled_finish = False
            new_messages: list[Message] = []

            for tc in response["tool_calls"]:
                name = tc["name"]

                if name == self.THOUGHT_TOOL_NAME:
                    args = json.loads(tc["arguments"])
                    reasoning = args.get("reasoning", "")
                    self._thoughts.append(reasoning)
                    if self.config.debug:
                        print(f"[Thought] {reasoning[:200]}")
                    new_messages.append(
                        Message.tool(
                            content="Thought recorded.",
                            tool_call_id=tc["id"],
                            name=self.THOUGHT_TOOL_NAME,
                        )
                    )
                    handled_thought = True

                elif name == self.FINISH_TOOL_NAME:
                    args = json.loads(tc["arguments"])
                    answer = args.get("answer", "")
                    if self.config.debug:
                        print(f"[Finish] {answer[:200]}")
                    self.memory.add(Message.assistant(answer))
                    return answer

                else:
                    args = json.loads(tc["arguments"])
                    if self.config.debug:
                        print(f"[Action] {name}({args})")
                    result_text = self.tool_registry.execute(name, **args)
                    if self.config.debug:
                        print(f"[Observation] {result_text[:200]}")
                    new_messages.append(
                        Message.tool(
                            content=result_text,
                            tool_call_id=tc["id"],
                            name=name,
                        )
                    )

            if handled_thought and not handled_finish:
                if response["content"]:
                    self.memory.add(Message.assistant(response["content"]))
                self.memory.add_messages(new_messages)
                messages.append(Message.assistant(response["content"] or ""))
                messages.extend(new_messages)
            elif not handled_finish:
                if response["content"]:
                    self.memory.add(Message.assistant(response["content"]))
                self.memory.add_messages(new_messages)
                messages.append(Message.assistant(response["content"] or ""))
                messages.extend(new_messages)

        final = self.llm.chat(messages)
        self.memory.add(Message.assistant(final))
        return final

    def _all_schemas(self) -> list[dict]:
        schemas = [self._THOUGHT_SCHEMA, self._FINISH_SCHEMA]
        schemas.extend(self.tool_registry.get_schemas())
        return schemas

    @property
    def thoughts(self) -> list[str]:
        return list(self._thoughts)
