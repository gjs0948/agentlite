import asyncio
from unittest.mock import MagicMock, patch

import pytest
from agentlite.core.adapters import AnthropicAdapter, GeminiAdapter, create_adapter
from agentlite.core.config import Config
from agentlite.core.llm import LLMClient
from agentlite.core.message import Message


class TestAdapterSelection:
    def test_default_is_openai(self):
        with patch("agentlite.core.llm.OpenAI"):
            client = LLMClient(Config(api_key="k"))
            assert client._adapter is None

    def test_anthropic_selected(self):
        with patch.dict("sys.modules", {"anthropic": MagicMock()}):
            cfg = Config(api_key="k", provider="anthropic")
            client = LLMClient(cfg)
            assert isinstance(client._adapter, AnthropicAdapter)

    def test_gemini_selected(self):
        with patch.dict("sys.modules", {"google": MagicMock(), "google.genai": MagicMock()}):
            cfg = Config(api_key="k", provider="gemini")
            client = LLMClient(cfg)
            assert isinstance(client._adapter, GeminiAdapter)

    def test_missing_sdk_raises_clear_error(self):
        with patch.dict("sys.modules", {"anthropic": None}):
            with pytest.raises(ImportError, match="anthropic"):
                AnthropicAdapter(Config(api_key="k", provider="anthropic"))


class TestToolChoice:
    def test_tool_choice_passed_to_api(self):
        with patch("agentlite.core.llm.OpenAI") as mock_cls:
            mock_client = MagicMock()
            resp = MagicMock()
            resp.choices = [MagicMock(message=MagicMock(content="ok", tool_calls=None))]
            resp.usage = None
            mock_client.chat.completions.create.return_value = resp
            mock_cls.return_value = mock_client

            llm = LLMClient(Config(api_key="k"))
            tools = [{"type": "function", "function": {"name": "calc", "parameters": {}}}]
            llm.chat_with_tools(
                [Message.user("hi")], tools=tools,
                tool_choice={"type": "function", "function": {"name": "calc"}},
            )
            kwargs = mock_client.chat.completions.create.call_args.kwargs
            assert kwargs["tool_choice"]["function"]["name"] == "calc"


class TestChatJson:
    def test_returns_parsed_dict(self):
        with patch("agentlite.core.llm.OpenAI") as mock_cls:
            mock_client = MagicMock()
            resp = MagicMock()
            resp.choices = [MagicMock(message=MagicMock(content='{"city": "Beijing"}', tool_calls=None))]
            mock_client.chat.completions.create.return_value = resp
            mock_cls.return_value = mock_client

            llm = LLMClient(Config(api_key="k"))
            result = llm.chat_json([Message.user("weather?")])
            assert result == {"city": "Beijing"}
            kwargs = mock_client.chat.completions.create.call_args.kwargs
            assert kwargs["response_format"] == {"type": "json_object"}

    def test_async_chat_json(self):
        with patch("agentlite.core.llm.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()

            async def create(**kwargs):
                return MagicMock(
                    choices=[MagicMock(message=MagicMock(content='{"ok": true}'))]
                )

            mock_client.chat.completions.create.side_effect = create
            mock_cls.return_value = mock_client

            llm = LLMClient(Config(api_key="k"))
            result = asyncio.run(llm.achat_json([Message.user("q")]))
            assert result == {"ok": True}
