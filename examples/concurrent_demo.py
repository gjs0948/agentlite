"""Run multiple agents concurrently.

Usage: uv run python examples/concurrent_demo.py
"""

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from agentlite import create_agent
from agentlite.core.concurrency import run_concurrently


def main():
    tasks = [
        (create_agent("simple", system_prompt="You answer in one short sentence."), "用一句话介绍 Python"),
        (create_agent("simple", system_prompt="You answer in one short sentence."), "用一句话介绍 Rust"),
        (create_agent("simple", system_prompt="You answer in one short sentence."), "用一句话介绍 Go"),
    ]

    print("Running 3 agents concurrently...\n")
    results = run_concurrently(tasks)
    for (agent, task), result in zip(tasks, results):
        print(f"[{task}] -> {result}")


if __name__ == "__main__":
    main()
