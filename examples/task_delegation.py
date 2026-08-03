"""TaskTool: agent delegates a subtask to a sub-agent.

Usage: uv run python examples/task_delegation.py
"""

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from agentlite import (
    CalculatorTool,
    Config,
    LLMClient,
    ReActAgent,
    SimpleAgent,
    ToolRegistry,
)


def make_subagent(agent_type: str) -> SimpleAgent:
    """Factory for sub-agents created by TaskTool."""
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    if agent_type == "react":
        return ReActAgent(llm=LLMClient(), tool_registry=registry)
    return SimpleAgent(llm=LLMClient(), tool_registry=registry)


def main():
    from agentlite.tools.builtin.task_tool import TaskTool

    registry = ToolRegistry()
    registry.register(TaskTool(agent_factory=make_subagent))

    agent = ReActAgent(
        llm=LLMClient(),
        tool_registry=registry,
        config=Config(debug=True),
        system_prompt=(
            "You are a project manager. For complex computations, "
            "delegate the subtask using the `task` tool instead of doing it yourself."
        ),
    )
    print(agent.run("请帮我计算 123 * 456 的结果"))


if __name__ == "__main__":
    main()
