import asyncio
from unittest.mock import MagicMock, patch

import pytest

from agentlite.core.agent import SimpleAgent
from agentlite.core.concurrency import arun_concurrently, run_concurrently
from agentlite.core.config import Config


def make_agent():
    with patch("agentlite.core.llm.OpenAI"):
        return SimpleAgent(llm=MagicMock(), config=Config(api_key="k"))


class TestConcurrency:
    def test_async_concurrent(self):
        a1 = make_agent()
        a2 = make_agent()

        async def respond1(*a, **k):
            await asyncio.sleep(0.01)
            return {"content": "answer1", "tool_calls": []}

        async def respond2(*a, **k):
            return {"content": "answer2", "tool_calls": []}

        a1.llm.achat_with_tools.side_effect = respond1
        a2.llm.achat_with_tools.side_effect = respond2

        results = asyncio.run(arun_concurrently([(a1, "q1"), (a2, "q2")]))
        assert results == ["answer1", "answer2"]

    def test_sync_wrapper(self):
        a1 = make_agent()
        a2 = make_agent()

        async def respond1(*a, **k):
            return {"content": "r1", "tool_calls": []}

        async def respond2(*a, **k):
            return {"content": "r2", "tool_calls": []}

        a1.llm.achat_with_tools.side_effect = respond1
        a2.llm.achat_with_tools.side_effect = respond2

        results = run_concurrently([(a1, "q1"), (a2, "q2")])
        assert results == ["r1", "r2"]

    def test_exception_propagation(self):
        a1 = make_agent()

        async def boom(*a, **k):
            raise RuntimeError("failed")

        a1.llm.achat_with_tools.side_effect = boom
        with pytest.raises(RuntimeError):
            asyncio.run(arun_concurrently([(a1, "q")]))
