import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest
from agentlite.core.agent import SimpleAgent
from agentlite.core.streaming import (
    StreamBuffer,
    StreamEvent,
    StreamEventType,
    stream_to_json,
    stream_to_sse,
)
from agentlite.agents.react_agent import ReActAgent
from agentlite.core.config import Config


class TestStreamEvent:
    def test_create_and_dict(self):
        ev = StreamEvent.create(StreamEventType.LLM_CHUNK, "agent", chunk="hi")
        d = ev.to_dict()
        assert d["type"] == "llm_chunk"
        assert d["data"]["chunk"] == "hi"

    def test_to_sse(self):
        ev = StreamEvent.create(StreamEventType.AGENT_START, "agent", input_text="hi")
        sse = ev.to_sse()
        assert sse.startswith("event: agent_start\ndata: ")
        assert sse.endswith("\n\n")


class TestStreamBuffer:
    def test_add_get_clear(self):
        buf = StreamBuffer(max_buffer_size=2)
        buf.add(StreamEvent.create(StreamEventType.LLM_CHUNK, "a"))
        buf.add(StreamEvent.create(StreamEventType.LLM_CHUNK, "a"))
        buf.add(StreamEvent.create(StreamEventType.AGENT_FINISH, "a"))
        assert len(buf.get_all()) == 2  # oldest dropped
        assert buf.get_all()[-1].type == StreamEventType.AGENT_FINISH
        buf.clear()
        assert len(buf.get_all()) == 0


class TestStreamConverters:
    async def _gen(self):
        yield StreamEvent.create(StreamEventType.LLM_CHUNK, "a", chunk="x")
        yield StreamEvent.create(StreamEventType.ERROR, "a", error="boom")

    def test_stream_to_json(self):
        async def run():
            lines = []
            async for line in stream_to_json(self._gen()):
                lines.append(json.loads(line))
            return lines

        events = asyncio.run(run())
        assert len(events) == 2
        assert events[0]["type"] == "llm_chunk"


class TestAgentStream:
    def test_simple_agent_stream(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_llm = MagicMock()

            async def fake_stream(*a, **k):
                yield {"type": "delta", "content": "Hello"}
                yield {"type": "delta", "content": " world"}
                yield {"type": "done", "content": "Hello world", "tool_calls": []}

            mock_llm.astream_invoke = fake_stream
            agent = SimpleAgent(llm=mock_llm)

            async def run():
                types = []
                chunks = []
                async for ev in agent.arun_stream("hi"):
                    types.append(ev.type)
                    if ev.type == StreamEventType.LLM_CHUNK:
                        chunks.append(ev.data["chunk"])
                return types, chunks

            types, chunks = asyncio.run(run())
            assert StreamEventType.AGENT_START in types
            assert StreamEventType.AGENT_FINISH in types
            assert "".join(chunks) == "Hello world"

    def test_react_agent_stream_with_thought(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_llm = MagicMock()

            async def fake_stream(*a, **k):
                yield {"type": "delta", "content": ""}
                yield {
                    "type": "done",
                    "content": "",
                    "tool_calls": [
                        {"id": "t1", "name": "thought", "arguments": '{"reasoning": "thinking..."}'},
                        {"id": "t2", "name": "finish", "arguments": '{"answer": "answer!"}'},
                    ],
                }

            mock_llm.astream_invoke = fake_stream
            agent = ReActAgent(llm=mock_llm)

            async def run():
                types = []
                async for ev in agent.arun_stream("question"):
                    types.append(ev.type)
                return types

            types = asyncio.run(run())
            assert StreamEventType.THINKING in types
            assert StreamEventType.AGENT_FINISH in types
