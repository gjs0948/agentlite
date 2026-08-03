import asyncio
from unittest.mock import MagicMock, patch

import pytest
from agentlite.core.agent import SimpleAgent
from agentlite.core.lifecycle import AgentEvent, EventType, ExecutionContext


class TestLifecycle:
    def test_event_create(self):
        ev = AgentEvent.create(EventType.AGENT_START, "test", input_text="hi")
        assert ev.type == EventType.AGENT_START
        assert ev.agent_name == "test"
        assert ev.data["input_text"] == "hi"
        assert ev.timestamp > 0

    def test_event_to_dict(self):
        ev = AgentEvent.create(EventType.TOOL_CALL, "agent", tool_name="calc")
        d = ev.to_dict()
        assert d["type"] == "tool_call"
        assert d["data"]["tool_name"] == "calc"

    def test_execution_context(self):
        ctx = ExecutionContext(input_text="task")
        ctx.increment_step()
        ctx.add_tokens(100)
        ctx.set_metadata("k", "v")
        assert ctx.current_step == 1
        assert ctx.total_tokens == 100
        assert ctx.get_metadata("k") == "v"


class TestAgentHooks:
    def test_arun_invokes_hooks(self):
        with patch("agentlite.core.llm.OpenAI") as mock_openai_cls:
            mock_llm = MagicMock()

            async def respond(*a, **k):
                return {"content": "final answer", "tool_calls": []}
            mock_llm.achat_with_tools.side_effect = respond
            mock_openai_cls.return_value = mock_llm

            agent = SimpleAgent(llm=mock_llm)
            events: list[EventType] = []

            async def on_start(ev: AgentEvent) -> None:
                events.append(ev.type)

            async def on_finish(ev: AgentEvent) -> None:
                events.append(ev.type)

            async def main() -> str:
                return await agent.arun("hi", on_start=on_start, on_finish=on_finish)

            result = asyncio.run(main())
            assert result == "final answer"
            assert EventType.AGENT_START in events
            assert EventType.AGENT_FINISH in events

    def test_arun_error_hook(self):
        with patch("agentlite.core.llm.OpenAI") as mock_openai_cls:
            mock_llm = MagicMock()
            async def boom(*a, **k):
                raise RuntimeError("llm exploded")
            mock_llm.achat_with_tools.side_effect = boom
            mock_openai_cls.return_value = mock_llm

            agent = SimpleAgent(llm=mock_llm)
            errors: list[str] = []

            async def on_error(ev: AgentEvent) -> None:
                errors.append(ev.data.get("error", ""))

            async def main():
                try:
                    await agent.arun("hi", on_error=on_error)
                except RuntimeError:
                    pass

            asyncio.run(main())
            assert errors == ["llm exploded"]

    def test_hook_timeout_does_not_crash(self):
        with patch("agentlite.core.llm.OpenAI") as mock_openai_cls:
            mock_llm = MagicMock()
            async def slow(*a, **k):
                await asyncio.sleep(10)
                return {"content": "late", "tool_calls": []}
            mock_llm.achat_with_tools.side_effect = slow
            mock_openai_cls.return_value = mock_llm

            from agentlite.core.config import Config
            agent = SimpleAgent(llm=mock_llm, config=Config(api_key="sk-test", hook_timeout_seconds=0.1))

            async def on_start(ev: AgentEvent) -> None:
                await asyncio.sleep(5)

            async def main() -> str:
                return await agent.arun("hi", on_start=on_start)

            result = asyncio.run(main())
            assert result == "late"
