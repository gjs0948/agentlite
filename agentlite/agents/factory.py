from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..core.agent import SimpleAgent
from ..core.config import Config
from ..core.llm import LLMClient
from ..tools.registry import ToolRegistry
from .plan_solve_agent import PlanSolveAgent
from .react_agent import ReActAgent
from .reflection_agent import ReflectionAgent

_AGENT_TYPES = {
    "simple": SimpleAgent,
    "react": ReActAgent,
    "reflection": ReflectionAgent,
    "plan": PlanSolveAgent,
}


def create_agent(
    agent_type: str = "react",
    llm: LLMClient | None = None,
    config: Config | None = None,
    tool_registry: ToolRegistry | None = None,
    system_prompt: str = "You are a helpful assistant.",
    **kwargs: Any,
) -> SimpleAgent:
    """Factory: create an agent by type name.

    Supported types: simple | react | reflection | plan
    """
    key = agent_type.lower()
    if key not in _AGENT_TYPES:
        raise ValueError(f"Unknown agent type '{agent_type}'. Available: {', '.join(_AGENT_TYPES)}")
    cls = _AGENT_TYPES[key]
    return cls(
        llm=llm,
        config=config,
        tool_registry=tool_registry,
        system_prompt=system_prompt,
        **kwargs,
    )


def default_subagent_factory(
    llm: LLMClient | None = None,
    config: Config | None = None,
    tool_registry: ToolRegistry | None = None,
) -> Callable[[str], SimpleAgent]:
    """Returns a factory for TaskTool: agent_type -> fresh sub-agent."""
    def factory(agent_type: str) -> SimpleAgent:
        return create_agent(
            agent_type,
            llm=llm,
            config=config,
            tool_registry=tool_registry,
        )
    return factory
