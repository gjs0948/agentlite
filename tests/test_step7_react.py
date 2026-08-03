from unittest.mock import MagicMock, patch

import pytest
from agentlite.core.config import Config
from agentlite.agents.react_agent import ReActAgent
from agentlite.tools.builtin.calculator import CalculatorTool
from agentlite.tools.registry import ToolRegistry


class TestReActAgent:
    def test_direct_answer_no_tools(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.return_value = {
                "content": "Hello! How can I help you?",
                "tool_calls": [],
            }

            agent = ReActAgent(llm=mock_llm)
            result = agent.run("Hi")

            assert result == "Hello! How can I help you?"
            assert len(agent.thoughts) == 0

    def test_thought_then_finish(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.side_effect = [
                {
                    "content": "",
                    "tool_calls": [
                        {"id": "t1", "name": "thought", "arguments": '{"reasoning": "The user asks about 2+2. This is simple arithmetic."}'},
                    ],
                },
                {
                    "content": "The answer is 4.",
                    "tool_calls": [
                        {"id": "t2", "name": "finish", "arguments": '{"answer": "2 + 2 = 4"}'},
                    ],
                },
            ]

            agent = ReActAgent(llm=mock_llm, config=Config(api_key="sk-test", debug=True))
            result = agent.run("What is 2+2?")

            assert result == "2 + 2 = 4"
            assert len(agent.thoughts) == 1
            assert "This is simple arithmetic" in agent.thoughts[0]

    def test_thought_action_observation_finish(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.side_effect = [
                {
                    "content": "",
                    "tool_calls": [
                        {"id": "t1", "name": "thought", "arguments": '{"reasoning": "I need to calculate 2+2 using the calculator."}'},
                    ],
                },
                {
                    "content": "",
                    "tool_calls": [
                        {"id": "t2", "name": "calculator", "arguments": '{"expression": "2+2"}'},
                    ],
                },
                {
                    "content": "Now I know the result.",
                    "tool_calls": [
                        {"id": "t3", "name": "finish", "arguments": '{"answer": "2 + 2 = 4"}'},
                    ],
                },
            ]

            registry = ToolRegistry()
            registry.register(CalculatorTool())

            agent = ReActAgent(llm=mock_llm, tool_registry=registry)
            result = agent.run("What is 2+2?")

            assert result == "2 + 2 = 4"
            assert len(agent.thoughts) >= 1

    def test_finish_directly(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.return_value = {
                "content": "",
                "tool_calls": [
                    {"id": "t1", "name": "finish", "arguments": '{"answer": "I cannot answer that question."}'},
                ],
            }

            agent = ReActAgent(llm=mock_llm)
            result = agent.run("What is the meaning of life?")

            assert result == "I cannot answer that question."
            assert len(agent.thoughts) == 0

    def test_max_steps_reached(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.return_value = {
                "content": "",
                "tool_calls": [
                    {"id": "t1", "name": "thought", "arguments": '{"reasoning": "Still thinking..."}'},
                ],
            }
            mock_llm.chat.return_value = "Sorry, I ran out of steps."

            agent = ReActAgent(llm=mock_llm, max_steps=2)
            result = agent.run("Complex problem")

            assert mock_llm.chat_with_tools.call_count == 2
            assert mock_llm.chat.called
            assert result == "Sorry, I ran out of steps."

    def test_all_schemas_includes_thought_and_finish(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.return_value = {
                "content": "ok", "tool_calls": []
            }

            registry = ToolRegistry()
            registry.register(CalculatorTool())

            agent = ReActAgent(llm=mock_llm, tool_registry=registry)
            schemas = agent._all_schemas()

            names = [s["function"]["name"] for s in schemas]
            assert "thought" in names
            assert "finish" in names
            assert "calculator" in names

    def test_thoughts_reset_per_run(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.side_effect = [
                {
                    "content": "",
                    "tool_calls": [
                        {"id": "t1", "name": "thought", "arguments": '{"reasoning": "First run."}'},
                    ],
                },
                {
                    "content": "",
                    "tool_calls": [
                        {"id": "t2", "name": "finish", "arguments": '{"answer": "Done."}'},
                    ],
                },
                {
                    "content": "",
                    "tool_calls": [
                        {"id": "t3", "name": "thought", "arguments": '{"reasoning": "Second run."}'},
                    ],
                },
                {
                    "content": "",
                    "tool_calls": [
                        {"id": "t4", "name": "finish", "arguments": '{"answer": "Done again."}'},
                    ],
                },
            ]

            agent = ReActAgent(llm=mock_llm)
            agent.run("First question")
            assert len(agent.thoughts) == 1

            agent.run("Second question")
            assert len(agent.thoughts) == 1
            assert agent.thoughts[0] == "Second run."
