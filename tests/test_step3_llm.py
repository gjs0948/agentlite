from unittest.mock import MagicMock, patch

import pytest
from agentlite.core.config import Config
from agentlite.core.llm import LLMClient
from agentlite.core.message import Message


class TestLLMClient:
    def test_chat_returns_content(self):
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content="Hello, world!"))
        ]

        cfg = Config(api_key="sk-test")
        with patch("agentlite.core.llm.OpenAI") as mock_openai_cls:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_response
            mock_openai_cls.return_value = mock_client

            llm = LLMClient(cfg)
            result = llm.chat([Message.user("Hi")])
            assert result == "Hello, world!"

    def test_chat_with_tools_returns_content(self):
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(content="The answer is 42", tool_calls=None)
            )
        ]

        cfg = Config(api_key="sk-test")
        with patch("agentlite.core.llm.OpenAI") as mock_openai_cls:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_response
            mock_openai_cls.return_value = mock_client

            llm = LLMClient(cfg)
            result = llm.chat_with_tools([Message.user("2+2")])
            assert result["content"] == "The answer is 42"
            assert result["tool_calls"] == []

    def test_chat_with_tools_handles_tool_calls(self):
        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_tool_call = MagicMock()
        mock_tool_call.id = "call_1"
        mock_tool_call.function.name = "calculator"
        mock_tool_call.function.arguments = '{"expression": "2+2"}'
        mock_choice.message.content = None
        mock_choice.message.tool_calls = [mock_tool_call]
        mock_response.choices = [mock_choice]

        cfg = Config(api_key="sk-test")
        with patch("agentlite.core.llm.OpenAI") as mock_openai_cls:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_response
            mock_openai_cls.return_value = mock_client

            llm = LLMClient(cfg)
            tools = [{"type": "function", "function": {"name": "calculator", "parameters": {}}}]
            result = llm.chat_with_tools([Message.user("2+2")], tools=tools)

            assert result["content"] == ""
            assert len(result["tool_calls"]) == 1
            assert result["tool_calls"][0]["name"] == "calculator"
            assert result["tool_calls"][0]["arguments"] == '{"expression": "2+2"}'

    def test_chat_passes_config_params(self):
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content="ok"))
        ]

        cfg = Config(api_key="sk-test", model="gpt-4o", temperature=0.5, max_tokens=1024)
        with patch("agentlite.core.llm.OpenAI") as mock_openai_cls:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_response
            mock_openai_cls.return_value = mock_client

            llm = LLMClient(cfg)
            llm.chat([Message.user("Hi")])

            call_kwargs = mock_client.chat.completions.create.call_args.kwargs
            assert call_kwargs["model"] == "gpt-4o"
            assert call_kwargs["temperature"] == 0.5
            assert call_kwargs["max_tokens"] == 1024
