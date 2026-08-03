from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TraceEvent:
    event: str
    timestamp: float = field(default_factory=time.time)
    payload: dict[str, Any] = field(default_factory=dict)


class TraceLogger:
    def __init__(
        self,
        output_dir: str = "traces",
        sanitize: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sanitize = sanitize

        ts = time.strftime("%Y%m%d-%H%M%S")
        self._jsonl_path = self.output_dir / f"trace_{ts}.jsonl"
        self._html_path = self.output_dir / f"trace_{ts}.html"
        self._events: list[TraceEvent] = []
        self._start_time = time.time()

        self._jsonl_file = open(self._jsonl_path, "w", encoding="utf-8")  # noqa: SIM115 - kept open for streaming writes
        self._html_file = open(self._html_path, "w", encoding="utf-8")  # noqa: SIM115 - kept open for streaming writes
        self._write_html_header()

    def log_event(self, event: str, payload: dict[str, Any] | None = None) -> None:
        data = payload or {}
        if self.sanitize:
            data = self._sanitize(data)
        ev = TraceEvent(event=event, payload=data)
        self._events.append(ev)

        ev_dict = {"event": ev.event, "timestamp": ev.timestamp, "payload": ev.payload}
        self._jsonl_file.write(json.dumps(ev_dict, ensure_ascii=False) + "\n")
        self._jsonl_file.flush()
        self._write_html_event(ev)

    def finalize(self) -> None:
        stats = self._compute_stats()
        self._write_html_footer(stats)
        self._jsonl_file.close()
        self._html_file.close()

    def _sanitize(self, data: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for k, v in data.items():
            if isinstance(v, str):
                v = re.sub(r"(sk-[a-zA-Z0-9_-]{20,})", "sk-***REDACTED***", v)
                v = re.sub(r"(Bearer\s+)[a-zA-Z0-9._-]+", r"\1***REDACTED***", v)
                home = os.path.expanduser("~")
                if home in v:
                    v = v.replace(home, "~")
            result[k] = v
        return result

    def _compute_stats(self) -> dict[str, Any]:
        total_tokens = 0
        tool_calls: dict[str, int] = {}
        errors: list[str] = []

        for ev in self._events:
            if "usage" in ev.payload:
                total_tokens += ev.payload.get("usage", {}).get("total_tokens", 0)
            if ev.event == "tool_call":
                name = ev.payload.get("tool_name", "unknown")
                tool_calls[name] = tool_calls.get(name, 0) + 1
            if ev.event == "error":
                errors.append(ev.payload.get("message", ""))

        return {
            "duration_seconds": round(time.time() - self._start_time, 2),
            "total_events": len(self._events),
            "total_tokens": total_tokens,
            "tool_calls": tool_calls,
            "errors": errors,
        }

    def _write_html_header(self) -> None:
        self._html_file.write(
            '<!DOCTYPE html><html><head><meta charset="UTF-8"><title>Trace</title>'
            '<style>body{font:14px monospace;background:#1e1e1e;color:#d4d4d4;padding:20px}'
            '.e{margin:4px 0;padding:8px;border-radius:4px;border-left:4px solid}'
            '.session_start,.session_end{border-color:#6a9955}'
            '.message_written{border-color:#569cd6}'
            '.model_output{border-color:#9cdcfe}'
            '.tool_call{border-color:#c586c0}'
            '.tool_result{border-color:#ce9178}'
            '.error{border-color:#f44747}'
            '.ts{color:#808080;font-size:11px}.k{color:#9cdcfe}.v{color:#ce9178}'
            'details{margin:4px 0}summary{cursor:pointer;color:#569cd6}'
            '.stats{margin-top:20px;padding:12px;background:#252526;border-radius:4px}'
            '</style></head><body><h2>Agent Trace</h2>'
        )

    def _write_html_event(self, ev: TraceEvent) -> None:
        ts_str = time.strftime("%H:%M:%S", time.localtime(ev.timestamp))
        payload_str = json.dumps(ev.payload, ensure_ascii=False, indent=2)
        self._html_file.write(
            f'<div class="e {ev.event}">'
            f'<span class="ts">[{ts_str}]</span> '
            f'<b>{ev.event}</b>'
            f'<details><summary>detail</summary><pre>{payload_str}</pre></details>'
            f'</div>\n'
        )
        self._html_file.flush()

    def _write_html_footer(self, stats: dict[str, Any]) -> None:
        stats_str = json.dumps(stats, ensure_ascii=False, indent=2)
        self._html_file.write(
            f'<div class="stats"><h3>Session Statistics</h3><pre>{stats_str}</pre></div>'
            '</body></html>'
        )

    def __enter__(self) -> TraceLogger:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            self.log_event("error", {
                "type": exc_type.__name__,
                "message": str(exc_val),
            })
        self.finalize()
