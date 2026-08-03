from unittest.mock import MagicMock, patch

import pytest
from agentlite.core.llm import LLMClient


def make_response(content=None, tool_calls=None, reasoning=None):
    mock_resp = MagicMock()
    mock_choice = MagicMock()
    msg = MagicMock()
    msg.content = content
    msg.tool_calls = tool_calls
    if reasoning is not None:
        msg.reasoning_content = reasoning
    mock_choice.message = msg
    mock_resp.choices = [mock_choice]
    return mock_resp


class TestThinkingModel:
    def test_detection(self):
        with patch("agentlite.core.llm.OpenAI"):
            client = LLMClient()
            assert client._is_thinking_model("deepseek-reasoner")
            assert client._is_thinking_model("o1-preview")
            assert client._is_thinking_model("gpt-4o-mini") is False

    def test_extracts_reasoning_for_thinking_model(self):
        from agentlite.core.llm import _extract_response

        resp = make_response(content="answer", reasoning="let me think...")
        result = _extract_response(resp, is_thinking=True)
        assert result["reasoning_content"] == "let me think..."

    def test_no_reasoning_for_normal_model(self):
        from agentlite.core.llm import _extract_response

        resp = make_response(content="answer", reasoning="let me think...")
        result = _extract_response(resp, is_thinking=False)
        assert "reasoning_content" not in result
        assert result["content"] == "answer"
