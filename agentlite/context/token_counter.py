from __future__ import annotations

from typing import Any

from ..core.message import Message

try:
    import tiktoken
except ImportError:
    tiktoken = None  # type: ignore[assignment]


class TokenCounter:
    """Accurate token counting via tiktoken with character heuristic fallback."""

    _ROLE_OVERHEAD = 4

    def __init__(self, model: str = "gpt-4") -> None:
        self.model = model
        self._encoding = self._get_encoding(model)
        self._cache: dict[str, int] = {}
        self._hits = 0
        self._misses = 0

    def _get_encoding(self, model: str) -> Any:
        if tiktoken is None:
            return None
        try:
            return tiktoken.encoding_for_model(model)
        except KeyError:
            return tiktoken.get_encoding("cl100k_base")
        except Exception:
            return None

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        if self._encoding is not None:
            try:
                return len(self._encoding.encode(text))
            except Exception:
                return max(1, len(text) // 4)
        chinese_chars = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
        other_chars = len(text) - chinese_chars
        other_tokens = max(1, other_chars // 4) if other_chars > 0 else 0
        return chinese_chars + other_tokens

    def count_message(self, msg: Message) -> int:
        cache_key = f"{msg.role}:{msg.content}"
        if cache_key in self._cache:
            self._hits += 1
            return self._cache[cache_key]
        self._misses += 1
        count = self.count_text(msg.content) + self._ROLE_OVERHEAD
        self._cache[cache_key] = count
        return count

    def count_messages(self, messages: list[Message]) -> int:
        return sum(self.count_message(m) for m in messages)

    def clear_cache(self) -> None:
        self._cache.clear()

    def get_cache_stats(self) -> dict[str, int]:
        return {"cache_size": len(self._cache), "hits": self._hits, "misses": self._misses}
