"""Async agent with streaming output and lifecycle hooks.

Usage: uv run python examples/streaming_demo.py
"""

import asyncio
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from agentlite import LLMClient, ReActAgent
from agentlite.core.lifecycle import AgentEvent, EventType
from agentlite.core.streaming import StreamEventType, stream_to_sse


async def on_step(event: AgentEvent) -> None:
    if event.type == EventType.TOOL_CALL:
        print(f"\n[HOOK] calling tools: {event.data.get('tool_names')}")


async def main():
    agent = ReActAgent(llm=LLMClient())

    print("--- lifecycle hooks ---")
    result = await agent.arun("Say hello in one sentence.", on_step=on_step)
    print(f"\nResult: {result}")

    print("\n--- SSE stream (LLM chunks only) ---")
    async for line in stream_to_sse(
        agent.arun_stream("Say goodbye in one sentence."),
        include_types={StreamEventType.LLM_CHUNK},
    ):
        print(line, end="")


if __name__ == "__main__":
    asyncio.run(main())
