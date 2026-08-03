from __future__ import annotations

import asyncio

from .agent import SimpleAgent


async def arun_concurrently(
    tasks: list[tuple[SimpleAgent, str]],
    return_exceptions: bool = False,
) -> list[str | BaseException]:
    """Run multiple agents concurrently (async). Each task is (agent, user_input)."""
    results = await asyncio.gather(
        *(agent.arun(task) for agent, task in tasks),
        return_exceptions=return_exceptions,
    )
    return list(results)


def run_concurrently(
    tasks: list[tuple[SimpleAgent, str]],
    return_exceptions: bool = False,
) -> list[str | BaseException]:
    """Run multiple agents concurrently (sync wrapper)."""
    return asyncio.run(arun_concurrently(tasks, return_exceptions=return_exceptions))
