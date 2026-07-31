from __future__ import annotations

import time
from typing import Any

from .tool_response import ToolResponse


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_timeout: float = 300.0,
        enabled: bool = True,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.enabled = enabled
        self._failures: dict[str, int] = {}
        self._open_timestamps: dict[str, float] = {}

    def is_open(self, tool_name: str) -> bool:
        if not self.enabled:
            return False
        if tool_name not in self._open_timestamps:
            return False
        elapsed = time.time() - self._open_timestamps[tool_name]
        if elapsed > self.recovery_timeout:
            self._close(tool_name)
            return False
        return True

    def record_result(self, tool_name: str, response: ToolResponse) -> None:
        if not self.enabled:
            return
        if response.is_error:
            self._on_failure(tool_name)
        else:
            self._on_success(tool_name)

    def _on_failure(self, tool_name: str) -> None:
        count = self._failures.get(tool_name, 0) + 1
        self._failures[tool_name] = count
        if count >= self.failure_threshold:
            self._open_timestamps[tool_name] = time.time()

    def _on_success(self, tool_name: str) -> None:
        self._failures[tool_name] = 0

    def _close(self, tool_name: str) -> None:
        self._open_timestamps.pop(tool_name, None)
        self._failures[tool_name] = 0

    def open(self, tool_name: str) -> None:
        self._open_timestamps[tool_name] = time.time()

    def close(self, tool_name: str) -> None:
        self._close(tool_name)

    def get_status(self, tool_name: str) -> dict[str, Any]:
        is_op = self.is_open(tool_name)
        status: dict[str, Any] = {
            "tool": tool_name,
            "state": "open" if is_op else "closed",
            "failure_count": self._failures.get(tool_name, 0),
        }
        if is_op and tool_name in self._open_timestamps:
            elapsed = time.time() - self._open_timestamps[tool_name]
            status["open_since"] = self._open_timestamps[tool_name]
            status["recover_in_seconds"] = max(0, self.recovery_timeout - elapsed)
        return status
