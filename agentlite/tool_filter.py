from __future__ import annotations

from abc import ABC, abstractmethod


class ToolFilter(ABC):
    @abstractmethod
    def is_allowed(self, tool_name: str) -> bool:
        ...

    def filter(self, all_tools: list[str]) -> list[str]:
        return [t for t in all_tools if self.is_allowed(t)]


class ReadOnlyFilter(ToolFilter):
    _ALLOWED = {"read", "readtool", "ls", "lstool", "glob", "globtool", "grep", "greptool", "skill", "skilltool"}

    def __init__(self, additional_allowed: list[str] | None = None) -> None:
        allowed = set(self._ALLOWED)
        if additional_allowed:
            allowed.update(t.lower() for t in additional_allowed)
        self._allowed_set = allowed

    def is_allowed(self, tool_name: str) -> bool:
        return tool_name.lower() in self._allowed_set


class FullAccessFilter(ToolFilter):
    _DENIED = {"bash", "bashtool", "terminal", "terminaltool", "execute", "executetool"}

    def __init__(self, additional_denied: list[str] | None = None) -> None:
        denied = set(self._DENIED)
        if additional_denied:
            denied.update(t.lower() for t in additional_denied)
        self._denied_set = denied

    def is_allowed(self, tool_name: str) -> bool:
        return tool_name.lower() not in self._denied_set


class CustomFilter(ToolFilter):
    def __init__(self, entries: list[str], mode: str = "whitelist") -> None:
        self._entries = set(e.lower() for e in entries)
        self._mode = mode

    def is_allowed(self, tool_name: str) -> bool:
        if self._mode == "whitelist":
            return tool_name.lower() in self._entries
        return tool_name.lower() not in self._entries
