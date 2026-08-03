import json
import math

import pytest
from agentlite.tools.base import Tool, ToolParameter
from agentlite.tools.builtin.calculator import CalculatorTool
from agentlite.tools.registry import ToolRegistry
from agentlite.tools.response import ToolResponse


class MockTool(Tool):
    name = "mock_tool"
    description = "A mock tool for testing."

    def get_parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(name="x", type="number", description="First number"),
            ToolParameter(name="y", type="number", description="Second number", required=False),
        ]

    def execute(self, x: float = 0, y: float = 0) -> ToolResponse:
        return ToolResponse.success(str(x + y))


class TestTool:
    def test_to_openai_schema(self):
        schema = MockTool().to_openai_schema()
        assert schema["type"] == "function"
        func = schema["function"]
        assert func["name"] == "mock_tool"
        assert "x" in func["parameters"]["properties"]
        assert "y" in func["parameters"]["properties"]
        assert "x" in func["parameters"]["required"]
        assert "y" not in func["parameters"]["required"]


class TestToolResponse:
    def test_success(self):
        r = ToolResponse.success("ok", {"count": 5})
        assert r.status == "success"
        assert r.text == "ok"
        assert r.data == {"count": 5}
        assert r.is_success
        assert not r.is_error

    def test_partial(self):
        r = ToolResponse.partial("truncated")
        assert r.status == "partial"
        assert r.is_partial

    def test_error(self):
        r = ToolResponse.error("TIMEOUT", "Connection failed")
        assert r.status == "error"
        assert r.is_error
        assert r.error_info == {"code": "TIMEOUT", "message": "Connection failed"}

    def test_format_for_llm_success(self):
        r = ToolResponse.success("42")
        assert r.format_for_llm() == "42"

    def test_format_for_llm_error(self):
        r = ToolResponse.error("EVAL_ERROR", "division by zero")
        assert "[Error: EVAL_ERROR]" in r.format_for_llm()

    def test_format_for_llm_partial(self):
        r = ToolResponse.partial("truncated...")
        assert "[Partial]" in r.format_for_llm()


class TestCalculatorTool:
    @pytest.mark.parametrize(
        "expression,expected",
        [
            ("2 + 3", "5"),
            ("10 - 4", "6"),
            ("3 * 7", "21"),
            ("8 / 2", "4.0"),
            ("2 ** 3", "8"),
            ("sqrt(16)", "4.0"),
            ("sin(pi/2)", "1.0"),
            ("abs(-5)", "5"),
            ("round(3.14159, 2)", "3.14"),
        ],
    )
    def test_valid_expressions(self, expression, expected):
        calc = CalculatorTool()
        result = calc.execute(expression=expression)
        assert result.text == expected
        assert result.is_success

    def test_invalid_expression(self):
        calc = CalculatorTool()
        result = calc.execute(expression="__import__('os').system('dir')")
        assert result.is_error
        assert "Error" in result.text

    def test_division_by_zero(self):
        calc = CalculatorTool()
        result = calc.execute(expression="1/0")
        assert result.is_error
        assert "Error" in result.text


class TestToolRegistry:
    def test_register_and_get(self):
        registry = ToolRegistry()
        tool = MockTool()
        registry.register(tool)
        assert registry.get("mock_tool") is tool

    def test_get_nonexistent(self):
        registry = ToolRegistry()
        assert registry.get("nonexistent") is None

    def test_execute_registered_tool(self):
        registry = ToolRegistry()
        registry.register(MockTool())
        result = registry.execute("mock_tool", x=5.0, y=3.0)
        assert isinstance(result, ToolResponse)
        assert result.text == "8.0"
        assert result.is_success

    def test_execute_nonexistent_tool(self):
        registry = ToolRegistry()
        result = registry.execute("nonexistent")
        assert result.is_error
        assert "not found" in result.text

    def test_contains(self):
        registry = ToolRegistry()
        registry.register(MockTool())
        assert "mock_tool" in registry
        assert "nonexistent" not in registry

    def test_get_schemas(self):
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        schemas = registry.get_schemas()
        assert len(schemas) == 1
        assert schemas[0]["function"]["name"] == "calculator"

    def test_list_tools(self):
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        registry.register(MockTool())
        assert len(registry.list_tools()) == 2

    def test_len(self):
        registry = ToolRegistry()
        assert len(registry) == 0
        registry.register(CalculatorTool())
        assert len(registry) == 1
