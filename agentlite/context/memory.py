from __future__ import annotations

from ..core.message import Message, MessageRole


class TokenCounter:
    """Simple token estimator. Chinese ~1 char/token, others ~4 chars/token."""

    @staticmethod
    def count(text: str) -> int:
        if not text:
            return 0
        chinese_chars = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
        other_chars = len(text) - chinese_chars
        other_tokens = max(1, other_chars // 4) if other_chars > 0 else 0
        return chinese_chars + other_tokens

    @staticmethod
    def count_messages(messages: list[Message]) -> int:
        total = 0
        for m in messages:
            total += TokenCounter.count(m.content)
            total += 4
        return total


class Memory:
    def __init__(
        self,
        max_tokens: int = 100_000,
        compression_threshold: float = 0.8,
        min_retain_rounds: int = 5,
    ) -> None:
        self._messages: list[Message] = []
        self._summary: str = ""
        self.max_tokens = max_tokens
        self.compression_threshold = compression_threshold
        self.min_retain_rounds = min_retain_rounds
        self._user_indices: list[int] = []

    def add(self, message: Message) -> None:
        self._messages.append(message)
        if message.role == MessageRole.USER:
            self._user_indices.append(len(self._messages) - 1)

    def add_messages(self, messages: list[Message]) -> None:
        for m in messages:
            self.add(m)

    def get_messages(self) -> list[Message]:
        return list(self._messages)

    def clear(self) -> None:
        self._messages.clear()
        self._user_indices.clear()
        self._summary = ""

    def _get_rounds(self) -> int:
        rounds = 0
        for m in self._messages:
            if m.role == MessageRole.USER:
                rounds += 1
        return rounds

    def needs_compression(self) -> bool:
        total = TokenCounter.count_messages(self._messages)
        return total > int(self.max_tokens * self.compression_threshold)

    def _rounds_exceed_min(self) -> bool:
        return self._get_rounds() > self.min_retain_rounds

    def build_compressible_messages(self, llm_chat_fn) -> None:
        if not self.needs_compression() or not self._rounds_exceed_min():
            return

        retain_from = max(0, len(self._user_indices) - self.min_retain_rounds)
        if retain_from >= len(self._user_indices):
            return

        cutoff = self._user_indices[retain_from]
        old_msgs = self._messages[:cutoff]

        if old_msgs and llm_chat_fn:
            summary = self._generate_summary(old_msgs, llm_chat_fn)
            if summary:
                self._summary = summary

        self._messages = self._messages[cutoff:]
        self._user_indices = [
            idx - cutoff for idx in self._user_indices if idx >= cutoff
        ]

    def _generate_summary(self, messages: list[Message], llm_chat_fn) -> str:
        conversation = "\n".join(
            f"{m.role}: {m.content}" for m in messages
        )
        prompt = (
            "Summarize the following conversation in 2-3 sentences, "
            "capturing key topics, decisions, and context:\n\n"
            f"{conversation}\n\nSummary:"
        )
        try:
            result = llm_chat_fn([Message.user(prompt)])
            return result
        except Exception:
            return ""

    def build_messages(self, system_message: Message) -> list[Message]:
        result: list[Message] = [system_message]
        if self._summary:
            result.append(Message.system(f"[Previous conversation summary]: {self._summary}"))
        result.extend(self._messages)
        return result

    @property
    def token_count(self) -> int:
        return TokenCounter.count_messages(self._messages)
