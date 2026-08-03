from unittest.mock import MagicMock, patch

import pytest
from agentlite.core.config import Config
from agentlite.agents.reflection_agent import ReflectionAgent
from agentlite.agents.plan_solve_agent import PlanSolveAgent


class TestReflectionAgent:
    def test_execute_and_return(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_llm = MagicMock()
            mock_llm.chat.return_value = "An answer that is already perfect. 无需改进"

            agent = ReflectionAgent(llm=mock_llm)
            result = agent.run("What is Python?")
            assert "An answer" in result
            assert len(agent.trajectory) == 2  # execute + reflect

    def test_refine_loop(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_llm = MagicMock()
            mock_llm.chat.side_effect = [
                "Initial answer: Python is a snake.",
                "The answer is incorrect. Python is a programming language.",
                "Python is a high-level programming language.",
                "无需改进",
            ]

            agent = ReflectionAgent(llm=mock_llm)
            result = agent.run("What is Python?")
            assert "programming language" in result
            assert len(agent.trajectory) == 4  # execute + reflect + refine + reflect


class TestPlanSolveAgent:
    def test_generates_plan_and_executes(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.side_effect = [
                {
                    "content": "",
                    "tool_calls": [
                        {"id": "p1", "name": "generate_plan",
                         "arguments": '{"steps": ["Step 1: research", "Step 2: write"]}'},
                    ],
                },
                {"content": "Research result: Python is popular.", "tool_calls": []},
                {"content": "Writing complete.", "tool_calls": []},
            ]
            mock_llm.chat.return_value = "Final synthesis: Python is a popular language."

            agent = PlanSolveAgent(llm=mock_llm)
            result = agent.run("Tell me about Python")

            assert "Python" in result
            assert len(agent.plan) == 2
            assert len(agent.step_results) == 2

    def test_plan_without_tools(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.return_value = {
                "content": "Just do it yourself.",
                "tool_calls": [],
            }

            agent = PlanSolveAgent(llm=mock_llm)
            result = agent.run("Simple task")
            assert len(agent.plan) == 1
