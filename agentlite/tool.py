from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any

from .tool_response import ToolResponse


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


class CalculatorTool(Tool):
    name = "calculator"
    description = "Evaluate a mathematical expression. Supports +, -, *, /, **, %, //, and math functions (sqrt, sin, cos, log, etc.)."

    _SAFE_GLOBALS = {
        "__builtins__": {},
        "abs": abs, "round": round, "min": min, "max": max,
        "sum": sum, "pow": pow, "int": int, "float": float,
        "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
        "tan": math.tan, "log": math.log, "log10": math.log10,
        "exp": math.exp, "pi": math.pi, "e": math.e,
        "ceil": math.ceil, "floor": math.floor,
        "radians": math.radians, "degrees": math.degrees,
    }

    def get_parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(
                name="expression",
                type="string",
                description="The mathematical expression to evaluate, e.g. '2 + 3 * 4' or 'sqrt(16) + sin(pi/2)'",
                required=True,
            )
        ]

    def execute(self, expression: str) -> ToolResponse:
        try:
            result = eval(expression, {"__builtins__": {}}, self._SAFE_GLOBALS)
            return ToolResponse.success(str(result))
        except Exception as e:
            return ToolResponse.error("EVAL_ERROR", f"Error evaluating expression: {e}")
