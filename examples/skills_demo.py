"""Skills: load domain knowledge on demand via SkillTool.

Usage: uv run python examples/skills_demo.py
"""

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from agentlite import Config, LLMClient, ReActAgent, ToolRegistry
from agentlite.skills.loader import SkillLoader
from agentlite.tools.builtin.skill_tool import SkillTool


def main():
    loader = SkillLoader(skills_dir="skills")
    print("Available skills:", loader.list_skills())

    registry = ToolRegistry()
    registry.register(SkillTool(skill_loader=loader))

    agent = ReActAgent(
        llm=LLMClient(),
        tool_registry=registry,
        config=Config(debug=True),
        system_prompt=(
            "You are a math assistant. When asked about arithmetic best practices, "
            "load the math-tips skill using the skill tool."
        ),
    )
    print(agent.run("给我一些数学计算的技巧"))


if __name__ == "__main__":
    main()
