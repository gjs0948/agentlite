from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..tools.response import ToolResponse


@dataclass
class TruncationResult:
    truncated: bool
    preview: str
    full_output_path: str | None = None
    original_lines: int = 0
    kept_lines: int = 0
    original_bytes: int = 0
    kept_bytes: int = 0


class ObservationTruncator:
    def __init__(
        self,
        max_lines: int = 2000,
        max_bytes: int = 51200,
        direction: str = "head",
        output_dir: str = "tool-output",
    ) -> None:
        self.max_lines = max_lines
        self.max_bytes = max_bytes
        self.direction = direction
        self.output_dir = Path(output_dir)

    def truncate(self, tool_name: str, output: str) -> TruncationResult:
        lines = output.splitlines(keepends=True)
        byte_size = len(output.encode("utf-8"))

        needs_truncation = len(lines) > self.max_lines or byte_size > self.max_bytes

        if not needs_truncation:
            return TruncationResult(
                truncated=False,
                preview=output,
                original_lines=len(lines),
                kept_lines=len(lines),
                original_bytes=byte_size,
                kept_bytes=byte_size,
            )

        if self.direction == "head":
            kept = lines[:self.max_lines]
        elif self.direction == "tail":
            kept = lines[-self.max_lines:]
        elif self.direction == "head_tail":
            half = self.max_lines // 2
            kept = lines[:half] + ["...(中间省略)...\n"] + lines[-half:]
        else:
            kept = lines[:self.max_lines]

        preview = "".join(kept)
        preview_bytes = len(preview.encode("utf-8"))

        if preview_bytes > self.max_bytes:
            preview = preview.encode("utf-8")[:self.max_bytes].decode("utf-8", errors="replace")

        full_path = self._save_full_output(tool_name, output)

        return TruncationResult(
            truncated=True,
            preview=preview,
            full_output_path=full_path,
            original_lines=len(lines),
            kept_lines=len(kept),
            original_bytes=byte_size,
            kept_bytes=preview_bytes,
        )

    def _save_full_output(self, tool_name: str, output: str) -> str:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        safe_name = tool_name.replace("/", "_").replace("\\", "_")
        ts = time.strftime("%Y%m%d-%H%M%S")
        filename = f"{safe_name}_{ts}_{os.urandom(4).hex()}.json"
        filepath = self.output_dir / filename
        data = {
            "tool_name": tool_name,
            "timestamp": ts,
            "output": output,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return str(filepath)
