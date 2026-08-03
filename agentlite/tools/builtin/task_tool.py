from __future__ import annotations

import time
from collections.abc import Callable

from ...core.agent import SimpleAgent
from ..base import Tool, ToolParameter
from ..filter import FullAccessFilter, ReadOnlyFilter, ToolFilter
from ..response import ToolResponse


class TaskTool(Tool):
    """Delegates a subtask to a sub-agent with context isolation."""

    name = "task"
    description = (
        "Delegate a subtask to a sub-agent. Parameters: task (subtask description), "
        "agent_type (simple|react|reflection|plan), tool_filter (none|readonly|full), "
        "max_steps (optional limit). The sub-agent runs in an isolated context."
    )

    def __init__(
        self,
        agent_factory: Callable[[str], SimpleAgent],
        tool_registry=None,
        config=None,
    ) -> None:
        self.agent_factory = agent_factory
        self.tool_registry = tool_registry
        self.config = config

    def get_parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(name="task", type="string", description="Detailed subtask description."),
            ToolParameter(
                name="agent_type",
                type="string",
                description="simple | react | reflection | plan",
                required=False,
            ),
            ToolParameter(
                name="tool_filter",
                type="string",
                description="none | readonly | full",
                required=False,
            ),
            ToolParameter(
                name="max_steps",
                type="integer",
                description="Override the max steps/iterations limit.",
                required=False,
            ),
        ]

    def _create_tool_filter(self, filter_type: str) -> ToolFilter | None:
        ft = (filter_type or "none").lower()
        if ft == "readonly":
            return ReadOnlyFilter()
        if ft == "full":
            return FullAccessFilter()
        return None

    def execute(  # type: ignore[override]
        self,
        task: str,
        agent_type: str = "react",
        tool_filter: str = "none",
        max_steps: int | None = None,
    ) -> ToolResponse:
        if not task or not task.strip():
            return ToolResponse.error("INVALID_PARAM", "task must be a non-empty string.")

        start = time.time()
        try:
            subagent = self.agent_factory(agent_type.lower())
        except ValueError as e:
            return ToolResponse.error("INVALID_PARAM", str(e))

        try:
            result = subagent.run_as_subagent(
                task=task,
                tool_filter=self._create_tool_filter(tool_filter),
            )
        except Exception as e:
            return ToolResponse.error("EXECUTION_ERROR", f"Sub-agent failed: {e}")

        elapsed_ms = int((time.time() - start) * 1000)
        return ToolResponse.success(
            text=f"[SubAgent-{agent_type}] 任务完成\n\n{result.content}",
            data={"agent_type": agent_type, "tool_filter": tool_filter, "time_ms": elapsed_ms},
        )
