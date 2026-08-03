from __future__ import annotations

import argparse
import sys

from .agents.factory import create_agent
from .core.config import Config
from .core.logging import setup_logging


def _safe_print(*args: object, end: str = "\n") -> None:
    try:
        print(*args, end=end)
    except UnicodeEncodeError:
        safe = [str(a).encode("utf-8", errors="replace").decode("utf-8") for a in args]
        print(*safe, end=end)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentlite",
        description="Interactive REPL for the agentlite agent framework.",
    )
    parser.add_argument("--agent", default="react", choices=["simple", "react", "reflection", "plan"],
                        help="Agent type (default: react)")
    parser.add_argument("--system", default="You are a helpful assistant.",
                        help="System prompt")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = Config(debug=args.debug)
    setup_logging(level=10 if args.debug else 20, log_file=cfg.log_file)

    try:
        agent = create_agent(args.agent, config=cfg, system_prompt=args.system)
    except ValueError as e:
        _safe_print(f"Error: {e}")
        return 1

    _safe_print(f"agentlite REPL — agent type: {args.agent} (type /exit to quit)")
    _safe_print("=" * 50)

    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            _safe_print("\nBye!")
            return 0

        if not user_input:
            continue
        if user_input in ("/exit", "/quit"):
            _safe_print("Bye!")
            return 0
        if user_input == "/clear":
            agent.clear_history()
            _safe_print("[history cleared]")
            continue

        _safe_print("\nAgent> ", end="")
        try:
            result = agent.run(user_input)
        except Exception as e:  # noqa: BLE001 - REPL should not crash
            _safe_print(f"\n[error] {type(e).__name__}: {e}")
            continue
        _safe_print(f"{result}\n")


if __name__ == "__main__":
    raise SystemExit(main())
