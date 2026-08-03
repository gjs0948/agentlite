from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .response import ToolResponse


class ToolParameter:
    def __init__(
        self,
        name: str,
        type: str,
        description: str,
        required: bool = True,
    ) -> None:
        self.name = name
        self.type = type
        self.description = description
        self.required = required


class Tool(ABC):
    name: str = ""
    description: str = ""

    @abstractmethod
    def get_parameters(self) -> list[ToolParameter]:
        ...

    @abstractmethod
    def execute(self, **kwargs: Any) -> ToolResponse:
        ...

    def to_openai_schema(self) -> dict[str, Any]:
        params = self.get_parameters()
        properties: dict[str, Any] = {}
        required: list[str] = []

        for p in params:
            properties[p.name] = {
                "type": p.type,
                "description": p.description,
            }
            if p.required:
                required.append(p.name)

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }

