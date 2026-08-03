from __future__ import annotations

import math

from ..base import Tool, ToolParameter
from ..response import ToolResponse


class CalculatorTool(Tool):
    name = "calculator"
    description = (
        "Evaluate a mathematical expression. Supports +, -, *, /, **, %, //, "
        "and math functions (sqrt, sin, cos, log, etc.)."
    )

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

    def execute(self, expression: str) -> ToolResponse:  # type: ignore[override]
        try:
            result = eval(expression, {"__builtins__": {}}, self._SAFE_GLOBALS)
            return ToolResponse.success(str(result))
        except Exception as e:
            return ToolResponse.error("EVAL_ERROR", f"Error evaluating expression: {e}")
