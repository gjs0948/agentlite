from unittest.mock import MagicMock, patch

import pytest
from agentlite.agents.factory import create_agent, default_subagent_factory
from agentlite.agents.react_agent import ReActAgent
from agentlite.agents.reflection_agent import ReflectionAgent
from agentlite.agents.plan_solve_agent import PlanSolveAgent
from agentlite.core.agent import SimpleAgent
from agentlite.core.llm import LLMClient


class TestCreateAgent:
    def test_simple(self):
        with patch("agentlite.core.llm.OpenAI"):
            agent = create_agent("simple")
            assert isinstance(agent, SimpleAgent)

    def test_react(self):
        with patch("agentlite.core.llm.OpenAI"):
            agent = create_agent("react")
            assert isinstance(agent, ReActAgent)

    def test_reflection(self):
        with patch("agentlite.core.llm.OpenAI"):
            agent = create_agent("reflection")
            assert isinstance(agent, ReflectionAgent)

    def test_plan(self):
        with patch("agentlite.core.llm.OpenAI"):
            agent = create_agent("plan")
            assert isinstance(agent, PlanSolveAgent)

    def test_case_insensitive(self):
        with patch("agentlite.core.llm.OpenAI"):
            assert isinstance(create_agent("ReAct"), ReActAgent)

    def test_unknown_type(self):
        with pytest.raises(ValueError):
            create_agent("alien")

    def test_passes_kwargs(self):
        with patch("agentlite.core.llm.OpenAI"):
            agent = create_agent("react", max_steps=3)
            assert agent.max_steps == 3


class TestDefaultSubagentFactory:
    def test_returns_fresh_agents(self):
        with patch("agentlite.core.llm.OpenAI"):
            factory = default_subagent_factory()
            a1 = factory("react")
            a2 = factory("react")
            assert isinstance(a1, ReActAgent)
            assert a1 is not a2
