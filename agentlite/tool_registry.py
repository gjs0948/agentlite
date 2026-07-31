from __future__ import annotations

from typing import Any

from .circuit_breaker import CircuitBreaker
from .tool import Tool
from .tool_response import ToolResponse


class ToolRegistry:
    def __init__(self, circuit_breaker: CircuitBreaker | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        self.circuit_breaker = circuit_breaker or CircuitBreaker(enabled=False)

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def get_schemas(self) -> list[dict[str, Any]]:
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def execute(self, name: str, **kwargs: Any) -> ToolResponse:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResponse.error("TOOL_NOT_FOUND", f"Tool '{name}' not found.")

        if self.circuit_breaker.is_open(name):
            return ToolResponse.error(
                "CIRCUIT_OPEN",
                f"Circuit breaker is open for '{name}'. Too many consecutive failures.",
            )

        response = tool.execute(**kwargs)
        self.circuit_breaker.record_result(name, response)
        return response

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)
