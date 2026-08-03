from unittest.mock import MagicMock, patch

import pytest
from agentlite.core.agent import SimpleAgent
from agentlite.core.config import Config
from agentlite.core.llm import LLMClient
from agentlite.core.message import Message, MessageRole
from agentlite.tools.builtin.calculator import CalculatorTool
from agentlite.tools.registry import ToolRegistry


@pytest.fixture
def mock_llm():
    cfg = Config(api_key="sk-test")
    with patch("agentlite.core.llm.OpenAI"):
        return LLMClient(cfg)


class TestSimpleAgent:
    def test_basic_chat_no_tools(self):
        with patch("agentlite.core.agent.LLMClient") as mock_llm_cls:
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.return_value = {
                "content": "Hello! How can I help?",
                "tool_calls": [],
            }
            mock_llm_cls.return_value = mock_llm

            agent = SimpleAgent(llm=mock_llm)
            result = agent.run("Hi")

            assert result == "Hello! How can I help?"
            assert len(agent.history) == 2

    def test_single_tool_call(self):
        with patch("agentlite.core.agent.LLMClient") as mock_llm_cls:
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.side_effect = [
                {
                    "content": "",
                    "tool_calls": [
                        {"id": "call_1", "name": "calculator", "arguments": '{"expression": "2+2"}'}
                    ],
                },
                {
                    "content": "2 + 2 equals 4.",
                    "tool_calls": [],
                },
            ]
            mock_llm_cls.return_value = mock_llm

            registry = ToolRegistry()
            registry.register(CalculatorTool())

            agent = SimpleAgent(llm=mock_llm, tool_registry=registry)
            result = agent.run("What is 2+2?")

            assert result == "2 + 2 equals 4."
            assert len(agent.history) >= 4

    def test_max_iterations_reached(self):
        with patch("agentlite.core.agent.LLMClient") as mock_llm_cls:
            mock_llm = MagicMock()
            tool_calls_response = {
                "content": "",
                "tool_calls": [
                    {"id": "call_1", "name": "calculator", "arguments": '{"expression": "1+1"}'}
                ],
            }
            mock_llm.chat_with_tools.return_value = tool_calls_response
            mock_llm.chat.return_value = "Forced final answer."
            mock_llm_cls.return_value = mock_llm

            registry = ToolRegistry()
            registry.register(CalculatorTool())

            agent = SimpleAgent(llm=mock_llm, tool_registry=registry, max_tool_iterations=2)
            result = agent.run("Calculate something")

            assert mock_llm.chat_with_tools.call_count == 2
            assert mock_llm.chat.called
            assert result == "Forced final answer."

    def test_debug_mode_output(self, caplog):
        import logging
        caplog.set_level(logging.DEBUG, logger="agentlite")
        with patch("agentlite.core.agent.LLMClient") as mock_llm_cls:
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.side_effect = [
                {
                    "content": "",
                    "tool_calls": [
                        {"id": "call_1", "name": "calculator", "arguments": '{"expression": "2+2"}'}
                    ],
                },
                {"content": "4", "tool_calls": []},
            ]
            mock_llm_cls.return_value = mock_llm

            registry = ToolRegistry()
            registry.register(CalculatorTool())

            agent = SimpleAgent(
                llm=mock_llm,
                tool_registry=registry,
                config=Config(api_key="sk-test", debug=True),
            )
            agent.run("2+2")

            assert "[Tool] calculator" in caplog.text
            assert "[Tool Result] 4" in caplog.text

    def test_clear_history(self):
        with patch("agentlite.core.agent.LLMClient") as mock_llm_cls:
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.return_value = {
                "content": "ok", "tool_calls": []
            }
            mock_llm_cls.return_value = mock_llm

            agent = SimpleAgent(llm=mock_llm)
            agent.run("Hello")
            assert len(agent.history) == 2
            agent.clear_history()
            assert len(agent.history) == 0

    def test_system_prompt_included(self):
        with patch("agentlite.core.agent.LLMClient") as mock_llm_cls:
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.return_value = {
                "content": "ok", "tool_calls": []
            }
            mock_llm_cls.return_value = mock_llm

            agent = SimpleAgent(llm=mock_llm, system_prompt="You are a math tutor.")
            agent.run("help")

            call_messages = mock_llm.chat_with_tools.call_args[0][0]
            assert call_messages[0].role == MessageRole.SYSTEM
            assert call_messages[0].content == "You are a math tutor."
