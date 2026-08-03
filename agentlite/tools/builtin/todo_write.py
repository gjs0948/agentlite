from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..base import Tool, ToolParameter
from ..response import ToolResponse


@dataclass
class TodoItem:
    content: str
    status: str = "pending"
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        now = datetime.now().isoformat()
        if not self.created_at:
            self.created_at = now
        if not self.updated_at:
            self.updated_at = now


@dataclass
class TodoList:
    summary: str = ""
    todos: list[TodoItem] = field(default_factory=list)

    def get_in_progress(self) -> TodoItem | None:
        for t in self.todos:
            if t.status == "in_progress":
                return t
        return None

    def get_pending(self, limit: int = 5) -> list[TodoItem]:
        return [t for t in self.todos if t.status == "pending"][:limit]

    def get_completed(self) -> list[TodoItem]:
        return [t for t in self.todos if t.status == "completed"]

    def get_stats(self) -> dict[str, int]:
        total = len(self.todos)
        completed = len(self.get_completed())
        return {
            "total": total,
            "completed": completed,
            "in_progress": len([t for t in self.todos if t.status == "in_progress"]),
            "pending": total - completed,
        }


class TodoWriteTool(Tool):
    name = "todo_write"
    description = (
        "Manage a todo list. Actions: create (new list), update (replace list), "
        "clear (empty the list). Each todo item: {'content': str, 'status': "
        "'pending'|'in_progress'|'completed'}. At most one item may be 'in_progress'."
    )

    def __init__(self, persistence_dir: str = "memory/todos") -> None:
        self.persistence_dir = Path(persistence_dir)
        self.persistence_dir.mkdir(parents=True, exist_ok=True)
        self.current_todos = TodoList()

    def get_parameters(self) -> list[ToolParameter]:
        return [
            ToolParameter(name="summary", type="string", description="Brief summary of the todo list."),
            ToolParameter(
                name="todos",
                type="string",
                description='JSON array of {"content": str, "status": str} objects.',
            ),
            ToolParameter(
                name="action",
                type="string",
                description="create | update | clear",
                required=False,
            ),
        ]

    def execute(  # type: ignore[override]
        self,
        summary: str = "",
        todos: str = "[]",
        action: str = "create",
    ) -> ToolResponse:
        if action == "clear":
            self.current_todos = TodoList(summary="")
            recap = "🗑️ 待办列表已清空."
            self._persist()
            return ToolResponse.success(recap, data={"action": action, "stats": self.current_todos.get_stats()})

        try:
            todo_dicts = json.loads(todos) if isinstance(todos, str) else todos
        except json.JSONDecodeError:
            return ToolResponse.error("INVALID_PARAM", "todos must be a valid JSON array.")

        if not isinstance(todo_dicts, list):
            return ToolResponse.error("INVALID_PARAM", "todos must be a list.")

        items: list[TodoItem] = []
        in_progress_count = 0
        for td in todo_dicts:
            if not isinstance(td, dict) or not td.get("content"):
                return ToolResponse.error("INVALID_PARAM", "Each todo must have non-empty 'content'.")
            status = td.get("status", "pending")
            if status not in ("pending", "in_progress", "completed"):
                return ToolResponse.error("INVALID_PARAM", f"Invalid status: {status}")
            if status == "in_progress":
                in_progress_count += 1
            items.append(TodoItem(content=td["content"], status=status))

        if in_progress_count > 1:
            return ToolResponse.error("INVALID_PARAM", "At most one todo can be 'in_progress'.")

        self.current_todos = TodoList(summary=summary, todos=items)
        recap = self._generate_recap()
        self._persist()
        return ToolResponse.success(recap, data={"action": action, "stats": self.current_todos.get_stats()})

    def _generate_recap(self) -> str:
        stats = self.current_todos.get_stats()
        in_progress = self.current_todos.get_in_progress()
        pending = self.current_todos.get_pending(limit=3)

        parts: list[str] = []
        if in_progress:
            parts.append(f"进行中: {in_progress.content}.")
        if pending:
            parts.append("待处理: " + "; ".join(t.content for t in pending) + ".")
        if stats["total"] == 0:
            return "📋 待办列表为空."

        if stats["pending"] > 3:
            parts.append(f"还有 {stats['pending'] - 3} 个待办...")

        head = f"📋 [{stats['completed']}/{stats['total']}]"
        if stats["pending"] == 0 and stats["total"] > 0:
            head = f"✅ [{stats['completed']}/{stats['total']}] 所有任务已完成！"
        return head + " " + " ".join(parts)

    def _persist(self) -> None:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        filepath = self.persistence_dir / f"todoList-{timestamp}.json"
        data = {
            "summary": self.current_todos.summary,
            "todos": [
                {"content": t.content, "status": t.status, "created_at": t.created_at, "updated_at": t.updated_at}
                for t in self.current_todos.todos
            ],
        }
        temp_path = filepath.with_suffix(".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        temp_path.replace(filepath)

    def load_todos(self, filepath: str) -> bool:
        path = Path(filepath)
        if not path.exists():
            return False
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.current_todos = TodoList(
            summary=data.get("summary", ""),
            todos=[TodoItem(**t) for t in data.get("todos", [])],
        )
        return True
