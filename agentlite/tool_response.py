from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolResponse:
    status: str
    text: str
    data: dict[str, Any] = field(default_factory=dict)
    error_info: dict[str, Any] | None = None

    @classmethod
    def success(cls, text: str, data: dict[str, Any] | None = None) -> ToolResponse:
        return cls(status="success", text=text, data=data or {})

    @classmethod
    def partial(cls, text: str, data: dict[str, Any] | None = None) -> ToolResponse:
        return cls(status="partial", text=text, data=data or {})

    @classmethod
    def error(cls, code: str, message: str) -> ToolResponse:
        return cls(status="error", text=message, error_info={"code": code, "message": message})

    @property
    def is_success(self) -> bool:
        return self.status == "success"

    @property
    def is_partial(self) -> bool:
        return self.status == "partial"

    @property
    def is_error(self) -> bool:
        return self.status == "error"

    def format_for_llm(self) -> str:
        if self.status == "error":
            code = (self.error_info or {}).get("code", "UNKNOWN")
            return f"[Error: {code}] {self.text}"
        elif self.status == "partial":
            return f"[Partial] {self.text}"
        return self.text
