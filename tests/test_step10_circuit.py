import time

import pytest
from agentlite.tools.circuit_breaker import CircuitBreaker
from agentlite.tools.base import Tool, ToolParameter
from agentlite.tools.registry import ToolRegistry
from agentlite.tools.response import ToolResponse


class FaultyTool(Tool):
    name = "faulty"
    description = "Always fails."

    def get_parameters(self) -> list[ToolParameter]:
        return []

    def execute(self, **kwargs) -> ToolResponse:
        return ToolResponse.error("ALWAYS_FAIL", "Simulated failure")


class TestCircuitBreaker:
    def test_initial_state_closed(self):
        cb = CircuitBreaker()
        assert not cb.is_open("any_tool")

    def test_opens_after_threshold_failures(self):
        cb = CircuitBreaker(failure_threshold=2)
        cb.record_result("t", ToolResponse.error("ERR", "fail"))
        assert not cb.is_open("t")
        cb.record_result("t", ToolResponse.error("ERR", "fail again"))
        assert cb.is_open("t")

    def test_success_resets_count(self):
        cb = CircuitBreaker(failure_threshold=2)
        cb.record_result("t", ToolResponse.error("ERR", "fail"))
        cb.record_result("t", ToolResponse.success("ok"))
        cb.record_result("t", ToolResponse.error("ERR", "fail"))
        assert not cb.is_open("t")

    def test_recovery_after_timeout(self):
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.01)
        cb.record_result("t", ToolResponse.error("ERR", "fail"))
        assert cb.is_open("t")
        time.sleep(0.02)
        assert not cb.is_open("t")

    def test_disabled_never_opens(self):
        cb = CircuitBreaker(failure_threshold=1, enabled=False)
        for _ in range(10):
            cb.record_result("t", ToolResponse.error("ERR", "fail"))
        assert not cb.is_open("t")

    def test_manual_open_close(self):
        cb = CircuitBreaker()
        cb.open("t")
        assert cb.is_open("t")
        cb.close("t")
        assert not cb.is_open("t")

    def test_get_status(self):
        cb = CircuitBreaker(failure_threshold=3)
        cb.record_result("t", ToolResponse.error("ERR", "fail"))
        status = cb.get_status("t")
        assert status["state"] == "closed"
        assert status["failure_count"] == 1

    def test_per_tool_isolation(self):
        cb = CircuitBreaker(failure_threshold=2)
        cb.record_result("tool_a", ToolResponse.error("ERR", "fail"))
        cb.record_result("tool_a", ToolResponse.error("ERR", "fail"))
        assert cb.is_open("tool_a")
        assert not cb.is_open("tool_b")


class TestToolRegistryWithCircuitBreaker:
    def test_blocks_execution_when_open(self):
        cb = CircuitBreaker(failure_threshold=1, enabled=True)
        registry = ToolRegistry(circuit_breaker=cb)
        registry.register(FaultyTool())

        registry.execute("faulty")
        result = registry.execute("faulty")
        assert result.is_error
        assert result.error_info["code"] == "CIRCUIT_OPEN"
