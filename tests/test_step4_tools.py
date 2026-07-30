import json
import math

import pytest
from agentlite.tool import CalculatorTool, Tool, ToolParameter
from agentlite.tool_registry import ToolRegistry


class MockTool(Tool):
    name = "mock_tool"
    description = "A mock tool for testing."

    def get_parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(name="x", type="number", description="First number"),
            ToolParameter(name="y", type="number", description="Second number", required=False),
        ]

    def execute(self, x: float = 0, y: float = 0) -> str:
        return f"{x + y}"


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
        assert result == expected

    def test_invalid_expression(self):
        calc = CalculatorTool()
        result = calc.execute(expression="__import__('os').system('dir')")
        assert result.startswith("Error")

    def test_division_by_zero(self):
        calc = CalculatorTool()
        result = calc.execute(expression="1/0")
        assert "Error" in result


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
        assert result == "8.0"

    def test_execute_nonexistent_tool(self):
        registry = ToolRegistry()
        result = registry.execute("nonexistent")
        assert "not found" in result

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
