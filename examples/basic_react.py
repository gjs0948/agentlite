"""Basic ReAct agent with a calculator tool.

Usage: uv run python examples/basic_react.py
"""

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from agentlite import CalculatorTool, Config, LLMClient, ReActAgent, ToolRegistry


def main():
    registry = ToolRegistry()
    registry.register(CalculatorTool())

    agent = ReActAgent(
        llm=LLMClient(),
        tool_registry=registry,
        config=Config(debug=True),
        system_prompt="You are a math assistant. Use the calculator tool for all arithmetic.",
    )

    result = agent.run("What is (15 * 27) + (64 / 8)?")
    print(f"\nFinal: {result}")


if __name__ == "__main__":
    main()
