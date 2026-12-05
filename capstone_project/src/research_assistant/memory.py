"""Short-term conversation memory (sliding window of turns)."""
from __future__ import annotations

from typing import Dict, List, Optional


class ConversationMemory:
    def __init__(self, max_turns: int = 5):
        self.max_turns = max_turns
        self.turns: List[Dict[str, str]] = []

    def add(self, user: str, assistant: str) -> None:
        self.turns.append({"user": user, "assistant": assistant})
        self.turns = self.turns[-self.max_turns:]

    def last_user(self) -> Optional[str]:
        return self.turns[-1]["user"] if self.turns else None

    def as_messages(self) -> List[Dict[str, str]]:
        msgs: List[Dict[str, str]] = []
        for t in self.turns:
            msgs.append({"role": "user", "content": t["user"]})
            msgs.append({"role": "assistant", "content": t["assistant"]})
        return msgs

    def clear(self) -> None:
        self.turns.clear()
