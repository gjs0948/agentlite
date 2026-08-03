from unittest.mock import MagicMock, patch

import pytest
from agentlite.core.agent import SimpleAgent
from agentlite.tools.builtin.task_tool import TaskTool
from agentlite.tools.filter import ReadOnlyFilter, FullAccessFilter


class TestTaskTool:
    def test_delegates_task(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_sub = MagicMock(spec=SimpleAgent)
            mock_sub.run_as_subagent.return_value = MagicMock(content="sub result")

            factory = MagicMock(return_value=mock_sub)
            tool = TaskTool(agent_factory=factory)

            resp = tool.execute(task="count the files", agent_type="react")
            assert resp.is_success
            assert "sub result" in resp.text
            factory.assert_called_once_with("react")
            mock_sub.run_as_subagent.assert_called_once_with(
                task="count the files",
                tool_filter=None,
            )

    def test_empty_task_error(self):
        tool = TaskTool(agent_factory=MagicMock())
        resp = tool.execute(task="")
        assert resp.is_error
        assert resp.error_info["code"] == "INVALID_PARAM"

    def test_unknown_agent_type_error(self):
        factory = MagicMock(side_effect=ValueError("unknown type"))
        tool = TaskTool(agent_factory=factory)
        resp = tool.execute(task="do something", agent_type="weird")
        assert resp.is_error
        assert resp.error_info["code"] == "INVALID_PARAM"

    def test_filter_mapping(self):
        tool = TaskTool(agent_factory=MagicMock())
        assert isinstance(tool._create_tool_filter("readonly"), ReadOnlyFilter)
        assert isinstance(tool._create_tool_filter("full"), FullAccessFilter)
        assert tool._create_tool_filter("none") is None

    def test_readonly_filter_applied(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_sub = MagicMock(spec=SimpleAgent)
            mock_sub.run_as_subagent.return_value = MagicMock(content="ok")
            factory = MagicMock(return_value=mock_sub)
            tool = TaskTool(agent_factory=factory)

            tool.execute(task="read something", tool_filter="readonly")
            call_kwargs = mock_sub.run_as_subagent.call_args.kwargs
            assert isinstance(call_kwargs["tool_filter"], ReadOnlyFilter)

    def test_exception_maps_to_error(self):
        with patch("agentlite.core.llm.OpenAI"):
            mock_sub = MagicMock(spec=SimpleAgent)
            mock_sub.run_as_subagent.side_effect = RuntimeError("boom")
            tool = TaskTool(agent_factory=MagicMock(return_value=mock_sub))

            resp = tool.execute(task="do it")
            assert resp.is_error
            assert resp.error_info["code"] == "EXECUTION_ERROR"
