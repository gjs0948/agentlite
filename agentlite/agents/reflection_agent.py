from __future__ import annotations

from typing import Optional

from ..core.agent import SimpleAgent
from ..core.config import Config
from ..core.llm import LLMClient
from ..core.message import Message
from ..tools.registry import ToolRegistry


class ReflectionAgent(SimpleAgent):
    """Agent that iteratively improves its answer through self-reflection."""

    def __init__(
        self,
        name: str = "assistant",
        llm: LLMClient | None = None,
        config: Config | None = None,
        tool_registry: ToolRegistry | None = None,
        system_prompt: str = "You are a helpful assistant.",
        max_iterations: int = 3,
    ) -> None:
        super().__init__(
            name=name,
            llm=llm,
            config=config,
            tool_registry=tool_registry,
            system_prompt=system_prompt,
        )
        self.max_iterations = max_iterations
        self._reflect_trajectory: list[dict] = []

    def run(self, user_input: str) -> str:
        self._reflect_trajectory.clear()

        current_answer = self._execute(user_input)
        self._reflect_trajectory.append({"phase": "execute", "content": current_answer})

        for i in range(self.max_iterations):
            feedback = self._reflect(user_input, current_answer)
            self._reflect_trajectory.append({"phase": "reflect", "content": feedback})

            if "无需改进" in feedback or "no improvement needed" in feedback.lower():
                break

            current_answer = self._refine(user_input, current_answer, feedback)
            self._reflect_trajectory.append({"phase": "refine", "content": current_answer})

        return current_answer

    def _execute(self, user_input: str) -> str:
        msgs = [
            self._system_message,
            Message.user(user_input),
        ]
        return self.llm.chat(msgs)

    def _reflect(self, task: str, answer: str) -> str:
        prompt = (
            "You are a critical reviewer. Analyze the following answer and identify "
            "any issues, errors, or areas for improvement. Be specific.\n\n"
            f"Task: {task}\n\n"
            f"Answer to review:\n{answer}\n\n"
            "Provide your critique (if the answer is already perfect, say '无需改进'):"
        )
        msgs = [
            Message.system("You are a strict quality reviewer."),
            Message.user(prompt),
        ]
        return self.llm.chat(msgs)

    def _refine(self, task: str, answer: str, feedback: str) -> str:
        prompt = (
            f"Original task: {task}\n\n"
            f"Previous answer:\n{answer}\n\n"
            f"Critique and suggestions for improvement:\n{feedback}\n\n"
            "Please provide an improved answer that addresses all the feedback:"
        )
        msgs = [
            self._system_message,
            Message.user(prompt),
        ]
        return self.llm.chat(msgs)

    @property
    def trajectory(self) -> list[dict]:
        return list(self._reflect_trajectory)
