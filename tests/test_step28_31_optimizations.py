import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import openai
import pytest

from agentlite.agents.react_agent import ReActAgent
from agentlite.core.agent import SimpleAgent
from agentlite.core.config import Config
from agentlite.core.llm import LLMClient, _extract_response
from agentlite.tools.builtin.calculator import CalculatorTool
from agentlite.tools.registry import ToolRegistry


def make_response(content=None, tool_calls=None, usage=None):
    mock_resp = MagicMock()
    mock_choice = MagicMock()
    msg = MagicMock()
    msg.content = content
    msg.tool_calls = tool_calls
    mock_choice.message = msg
    mock_resp.choices = [mock_choice]
    mock_resp.usage = None
    if usage:
        mock_resp.usage = SimpleNamespace(**usage)
    return mock_resp


class TestRetry:
    def test_retries_then_succeeds(self):
        cfg = Config(api_key="sk-test", retry_attempts=3, retry_backoff_seconds=0)
        with patch("agentlite.core.llm.OpenAI") as mock_cls:
            mock_client = MagicMock()
            responses = [openai.RateLimitError("rate", response=MagicMock(), body=None),
                         make_response(content="ok")]
            mock_client.chat.completions.create.side_effect = responses
            mock_cls.return_value = mock_client

            llm = LLMClient(cfg)
            from agentlite.core.message import Message
            assert llm.chat([Message.user("hi")]) == "ok"
            assert mock_client.chat.completions.create.call_count == 2

    def test_gives_up_after_max_attempts(self):
        cfg = Config(api_key="sk-test", retry_attempts=2, retry_backoff_seconds=0)
        with patch("agentlite.core.llm.OpenAI") as mock_cls:
            mock_client = MagicMock()
            mock_client.chat.completions.create.side_effect = openai.RateLimitError(
                "rate", response=MagicMock(), body=None
            )
            mock_cls.return_value = mock_client

            llm = LLMClient(cfg)
            from agentlite.core.message import Message
            with pytest.raises(openai.RateLimitError):
                llm.chat([Message.user("hi")])
            assert mock_client.chat.completions.create.call_count == 2

    def test_async_retry(self):
        cfg = Config(api_key="sk-test", retry_attempts=2, retry_backoff_seconds=0)
        with patch("agentlite.core.llm.AsyncOpenAI") as mock_cls:
            mock_client = MagicMock()

            async def create(*a, **k):
                raise openai.RateLimitError("rate", response=MagicMock(), body=None)

            mock_client.chat.completions.create.side_effect = create
            mock_cls.return_value = mock_client

            llm = LLMClient(cfg)
            from agentlite.core.message import Message
            with pytest.raises(openai.RateLimitError):
                asyncio.run(llm.achat([Message.user("hi")]))
            assert mock_client.chat.completions.create.call_count == 2


class TestUsage:
    def test_extract_response_usage(self):
        resp = make_response(content="answer", usage={
            "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
        })
        result = _extract_response(resp)
        assert result["usage"] == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

    def test_no_usage_when_absent(self):
        resp = make_response(content="answer")
        result = _extract_response(resp)
        assert "usage" not in result

    def test_usage_logged_to_trace(self):
        import json
        import os
        from tempfile import TemporaryDirectory

        with patch("agentlite.core.llm.OpenAI"):
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.return_value = {
                "content": "ok", "tool_calls": [],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
            with TemporaryDirectory() as tmp:
                agent = SimpleAgent(
                    llm=mock_llm,
                    config=Config(api_key="sk-test", trace_enabled=True, trace_dir=tmp),
                )
                agent.run("hi")
                trace_file = os.path.join(tmp, [f for f in os.listdir(tmp) if f.endswith(".jsonl")][0])
                with open(trace_file) as f:
                    lines = [json.loads(line) for line in f.readlines()]
                model_events = [e for e in lines if e["event"] == "model_output"]
                assert model_events[0]["payload"]["usage"]["total_tokens"] == 15


class TestRunStream:
    def test_simple_agent_sync_stream(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_llm = MagicMock()

            def fake_stream(*a, **k):
                yield {"type": "delta", "content": "Hello"}
                yield {"type": "delta", "content": " world"}
                yield {"type": "done", "content": "Hello world", "tool_calls": []}

            mock_llm.stream_invoke = fake_stream
            agent = SimpleAgent(llm=mock_llm)

            chunks = list(agent.run_stream("hi"))
            assert chunks == ["Hello", " world", "Hello world"]

    def test_react_agent_sync_stream_with_tools(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_llm = MagicMock()
            rounds = iter([
                [
                    {"type": "done", "content": "", "tool_calls": [
                        {"id": "t1", "name": "calculator", "arguments": '{"expression": "2+2"}'},
                    ]},
                ],
                [
                    {"type": "delta", "content": "The answer"},
                    {"type": "delta", "content": " is 4"},
                    {"type": "done", "content": "The answer is 4", "tool_calls": []},
                ],
            ])

            def fake_stream(*a, **k):
                return iter(next(rounds, [{"type": "done", "content": "?", "tool_calls": []}]))

            mock_llm.stream_invoke = fake_stream
            registry = ToolRegistry()
            registry.register(CalculatorTool())

            agent = ReActAgent(llm=mock_llm, tool_registry=registry)
            out = "".join(agent.run_stream("What is 2+2?"))
            assert "[Action]" in out
            assert "[Observation]" in out
            assert "The answer is 4" in out


class TestAutoSave:
    def test_saves_on_error(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.side_effect = RuntimeError("boom")

            agent = SimpleAgent(
                llm=mock_llm,
                config=Config(api_key="sk-test", auto_save_session=True),
            )
            agent.session_store = MagicMock()

            with pytest.raises(RuntimeError):
                agent.run("hi")
            agent.session_store.save.assert_called_once()

    def test_no_save_when_disabled(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.side_effect = RuntimeError("boom")

            agent = SimpleAgent(
                llm=mock_llm,
                config=Config(api_key="sk-test", auto_save_session=False),
            )
            agent.session_store = MagicMock()

            with pytest.raises(RuntimeError):
                agent.run("hi")
            agent.session_store.save.assert_not_called()

    def test_success_no_save(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_llm = MagicMock()
            mock_llm.chat_with_tools.return_value = {"content": "ok", "tool_calls": []}

            agent = SimpleAgent(
                llm=mock_llm,
                config=Config(api_key="sk-test", auto_save_session=True),
            )
            agent.session_store = MagicMock()

            assert agent.run("hi") == "ok"
            agent.session_store.save.assert_not_called()
