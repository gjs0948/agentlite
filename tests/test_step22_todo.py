import json
import os
from tempfile import TemporaryDirectory

import pytest
from agentlite.tools.builtin.todo_write import TodoItem, TodoList, TodoWriteTool


class TestTodoItem:
    def test_auto_timestamps(self):
        item = TodoItem(content="do x")
        assert item.created_at
        assert item.updated_at == item.created_at


class TestTodoList:
    def test_stats(self):
        tl = TodoList(todos=[
            TodoItem(content="a", status="completed"),
            TodoItem(content="b", status="in_progress"),
            TodoItem(content="c", status="pending"),
        ])
        stats = tl.get_stats()
        assert stats == {"total": 3, "completed": 1, "in_progress": 1, "pending": 2}


class TestTodoWriteTool:
    def test_create(self):
        tool = TodoWriteTool(persistence_dir="memory/todos")
        resp = tool.execute(
            summary="my plan",
            todos='[{"content": "write docs", "status": "in_progress"}, {"content": "test"}]',
            action="create",
        )
        assert resp.is_success
        assert "进行中" in resp.text
        assert tool.current_todos.get_stats()["total"] == 2

    def test_invalid_todos(self):
        tool = TodoWriteTool()
        resp = tool.execute(todos='{"not": "a list"}')
        assert resp.is_error
        assert resp.error_info["code"] == "INVALID_PARAM"

    def test_two_in_progress_rejected(self):
        tool = TodoWriteTool()
        resp = tool.execute(todos='[{"content": "a", "status": "in_progress"}, {"content": "b", "status": "in_progress"}]')
        assert resp.is_error
        assert "in_progress" in resp.text

    def test_clear(self):
        tool = TodoWriteTool()
        tool.execute(todos='[{"content": "a"}]')
        resp = tool.execute(action="clear")
        assert resp.is_success
        assert tool.current_todos.get_stats()["total"] == 0

    def test_all_done_recap(self):
        tool = TodoWriteTool()
        resp = tool.execute(todos='[{"content": "a", "status": "completed"}]')
        assert "所有任务已完成" in resp.text

    def test_persistence(self):
        with TemporaryDirectory() as tmp:
            tool = TodoWriteTool(persistence_dir=tmp)
            tool.execute(todos='[{"content": "persist me"}]')
            saved = os.listdir(tmp)
            assert any(f.startswith("todoList-") for f in saved)

            tool2 = TodoWriteTool(persistence_dir=tmp)
            loaded = tool2.load_todos(os.path.join(tmp, saved[0]))
            assert loaded
            assert tool2.current_todos.todos[0].content == "persist me"
