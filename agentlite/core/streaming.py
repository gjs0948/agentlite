from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class StreamEventType(Enum):
    AGENT_START = "agent_start"
    AGENT_FINISH = "agent_finish"
    STEP_START = "step_start"
    STEP_FINISH = "step_finish"
    TOOL_CALL_START = "tool_call_start"
    TOOL_CALL_FINISH = "tool_call_finish"
    LLM_CHUNK = "llm_chunk"
    THINKING = "thinking"
    ERROR = "error"


@dataclass
class StreamEvent:
    type: StreamEventType
    timestamp: float
    agent_name: str
    data: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(cls, event_type: StreamEventType, agent_name: str, **data: Any) -> StreamEvent:
        return cls(type=event_type, timestamp=time.time(), agent_name=agent_name, data=data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type.value,
            "timestamp": self.timestamp,
            "agent_name": self.agent_name,
            "data": self.data,
        }

    def to_sse(self) -> str:
        """SSE wire format: two lines per event, ending with blank line."""
        payload = json.dumps(self.to_dict(), ensure_ascii=False)
        return f"event: {self.type.value}\ndata: {payload}\n\n"


class StreamBuffer:
    def __init__(self, max_buffer_size: int = 100) -> None:
        self.max_buffer_size = max_buffer_size
        self._events: list[StreamEvent] = []

    def add(self, event: StreamEvent) -> None:
        self._events.append(event)
        if len(self._events) > self.max_buffer_size:
            self._events.pop(0)

    def get_all(self) -> list[StreamEvent]:
        return list(self._events)

    def clear(self) -> None:
        self._events.clear()

    def filter_by_type(self, event_type: StreamEventType) -> list[StreamEvent]:
        return [e for e in self._events if e.type == event_type]


async def stream_to_sse(
    stream: AsyncIterator[StreamEvent],
    include_types: set[StreamEventType] | None = None,
) -> AsyncIterator[str]:
    async for event in stream:
        if include_types is None or event.type in include_types:
            yield event.to_sse()


async def stream_to_json(
    stream: AsyncIterator[StreamEvent],
    include_types: set[StreamEventType] | None = None,
) -> AsyncIterator[str]:
    async for event in stream:
        if include_types is None or event.type in include_types:
            yield json.dumps(event.to_dict(), ensure_ascii=False) + "\n"
