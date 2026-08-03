from __future__ import annotations

import json
from typing import Optional

from ..core.agent import SimpleAgent
from ..core.config import Config
from ..core.llm import LLMClient
from ..core.message import Message
from ..tools.registry import ToolRegistry


class PlanSolveAgent(SimpleAgent):
    """Agent that first generates a plan, then executes each step."""

    _PLAN_TOOL_SCHEMA = {
        "type": "function",
        "function": {
            "name": "generate_plan",
            "description": "Generate a step-by-step plan to solve the problem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Ordered list of steps to execute.",
                    }
                },
                "required": ["steps"],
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
    ) -> None:
        super().__init__(
            name=name,
            llm=llm,
            config=config,
            tool_registry=tool_registry,
            system_prompt=system_prompt,
        )
        self._plan: list[str] = []
        self._step_results: list[dict] = []

    def run(self, user_input: str) -> str:
        self._plan.clear()
        self._step_results.clear()

        self._plan = self._planner(user_input)

        for i, step in enumerate(self._plan):
            result = self._executor(user_input, self._plan[:i + 1], self._step_results)
            self._step_results.append({"step": step, "result": result})

        return self._synthesize(user_input)

    def _planner(self, question: str) -> list[str]:
        prompt = (
            f"Problem: {question}\n\n"
            "Generate a step-by-step plan to solve this problem. "
            "Use the generate_plan tool to output your plan."
        )
        msgs = [
            Message.system("You are a strategic planner. Break problems into clear steps."),
            Message.user(prompt),
        ]
        resp = self.llm.chat_with_tools(msgs, tools=[self._PLAN_TOOL_SCHEMA])

        if resp["tool_calls"]:
            args = json.loads(resp["tool_calls"][0]["arguments"])
            return args.get("steps", [])
        return [resp["content"]]

    def _executor(self, question: str, remaining_steps: list[str], history: list[dict]) -> str:
        history_text = ""
        for h in history:
            history_text += f"Step: {h['step']}\nResult: {h['result']}\n\n"

        prompt = (
            f"Original problem: {question}\n\n"
            f"Full plan:\n{chr(10).join(f'{j+1}. {s}' for j, s in enumerate(self._plan))}\n\n"
            f"Completed steps:\n{history_text}\n"
            f"Current step to execute: {remaining_steps[-1]}\n\n"
            "Execute this step. You may use available tools if needed."
        )
        msgs = [
            self._system_message,
            Message.user(prompt),
        ]

        tool_schemas = self.tool_registry.get_schemas()
        for _ in range(self.max_tool_iterations):
            if tool_schemas:
                resp = self.llm.chat_with_tools(msgs, tools=tool_schemas)
            else:
                resp = self.llm.chat_with_tools(msgs)

            if not resp["tool_calls"]:
                return resp["content"]

            openai_tc = []
            for tc in resp["tool_calls"]:
                openai_tc.append({
                    "id": tc["id"],
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": tc["arguments"]},
                })
                args = json.loads(tc["arguments"])
                tool_resp = self.tool_registry.execute(tc["name"], **args)
                msgs.append(Message.assistant("", tool_calls=openai_tc))
                msgs.append(Message.tool(
                    content=tool_resp.format_for_llm(),
                    tool_call_id=tc["id"],
                    name=tc["name"],
                ))

        return self.llm.chat(msgs)

    def _synthesize(self, question: str) -> str:
        history_text = ""
        for h in self._step_results:
            history_text += f"Step: {h['step']}\nResult: {h['result']}\n\n"

        prompt = (
            f"Original problem: {question}\n\n"
            f"Execution results:\n{history_text}\n"
            "Synthesize a final, comprehensive answer based on all step results above."
        )
        return self.llm.chat([
            self._system_message,
            Message.user(prompt),
        ])

    @property
    def plan(self) -> list[str]:
        return list(self._plan)

    @property
    def step_results(self) -> list[dict]:
        return list(self._step_results)
