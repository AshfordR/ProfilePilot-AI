from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import time
from typing import Callable, Literal


Role = Literal["user", "assistant"]
Message = dict[str, str]


@dataclass
class Conversation:
    updated_at: float
    messages: list[Message] = field(default_factory=list)


class ConversationStore:
    """Bounded, process-local chat context with idle expiration."""

    def __init__(
        self,
        *,
        ttl_seconds: int = 1800,
        max_messages: int = 12,
        max_conversations: int = 1000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_messages = max(2, max_messages - max_messages % 2)
        self.max_conversations = max_conversations
        self.clock = clock
        self._conversations: OrderedDict[str, Conversation] = OrderedDict()

    def history(self, conversation_id: str) -> list[Message]:
        now = self.clock()
        self._purge_expired(now)
        conversation = self._conversations.get(conversation_id)
        if conversation is None:
            return []
        conversation.updated_at = now
        self._conversations.move_to_end(conversation_id)
        return [message.copy() for message in conversation.messages]

    def append_turn(self, conversation_id: str, question: str, answer: str) -> None:
        now = self.clock()
        self._purge_expired(now)
        conversation = self._conversations.get(conversation_id)
        if conversation is None:
            while len(self._conversations) >= self.max_conversations:
                self._conversations.popitem(last=False)
            conversation = Conversation(updated_at=now)
            self._conversations[conversation_id] = conversation

        conversation.messages.extend(
            [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        )
        conversation.messages = conversation.messages[-self.max_messages :]
        conversation.updated_at = now
        self._conversations.move_to_end(conversation_id)

    def _purge_expired(self, now: float) -> None:
        expired = [
            conversation_id
            for conversation_id, conversation in self._conversations.items()
            if now - conversation.updated_at >= self.ttl_seconds
        ]
        for conversation_id in expired:
            del self._conversations[conversation_id]
