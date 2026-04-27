"""
Message bus — how agents talk to each other.
Simple pub/sub with an in-memory queue. Good enough for a single-process setup.
If you ever need multi-process, swap this for Redis pub/sub (still free on Redis Cloud).
"""

import asyncio
import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional
from dataclasses import dataclass, field
from loguru import logger


class MessageType(str, Enum):
    TASK = "task"
    RESULT = "result"
    STATUS = "status"
    ERROR = "error"
    APPROVAL_REQUEST = "approval_request"
    APPROVAL_RESPONSE = "approval_response"
    LOG = "log"


@dataclass
class Message:
    type: MessageType
    sender: str
    content: Any
    recipient: Optional[str] = None  # None = broadcast
    message_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: datetime = field(default_factory=datetime.utcnow)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "message_id": self.message_id,
            "type": self.type.value,
            "sender": self.sender,
            "recipient": self.recipient,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
        }


class MessageBus:
    """
    In-memory pub/sub. Agents subscribe to message types and get called when
    a matching message arrives. Callbacks can be sync or async — both work.
    """

    def __init__(self):
        self._subscribers: dict[str, list[Callable]] = {}
        self._history: list[Message] = []
        self._callbacks_by_agent: dict[str, list[Callable]] = {}

        # async queue for streaming updates to the UI
        self._update_queue: asyncio.Queue = None

    def subscribe(self, agent_name: str, callback: Callable, message_types: list[MessageType] = None):
        """Register an agent to receive messages. If no types specified, gets everything."""
        if message_types is None:
            # subscribe to all types
            message_types = list(MessageType)

        for msg_type in message_types:
            key = msg_type.value
            if key not in self._subscribers:
                self._subscribers[key] = []
            self._subscribers[key].append((agent_name, callback))

        logger.debug(f"{agent_name} subscribed to {[t.value for t in message_types]}")

    def unsubscribe(self, agent_name: str):
        """Remove all subscriptions for an agent."""
        for key in self._subscribers:
            self._subscribers[key] = [
                (name, cb) for name, cb in self._subscribers[key] if name != agent_name
            ]

    async def publish(self, message: Message) -> None:
        """
        Publish a message. All matching subscribers get notified.
        Messages are also stored in history so the orchestrator can review them.
        """
        self._history.append(message)

        logger.debug(
            f"[{message.sender}] → [{message.recipient or 'ALL'}] "
            f"({message.type.value}): {str(message.content)[:100]}"
        )

        # push to UI queue if someone's listening
        if self._update_queue:
            try:
                self._update_queue.put_nowait(message.to_dict())
            except asyncio.QueueFull:
                pass  # UI is slow, just drop it — not critical

        # notify subscribers
        subscribers = self._subscribers.get(message.type.value, [])
        for agent_name, callback in subscribers:
            # skip if message has a specific recipient and it's not this agent
            if message.recipient and message.recipient != agent_name:
                continue

            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(message)
                else:
                    callback(message)
            except Exception as e:
                logger.error(f"Subscriber {agent_name} crashed handling message: {e}")

    def get_history(self, message_type: MessageType = None, sender: str = None) -> list[Message]:
        """Filter the message history. Useful for agents to catch up on what happened."""
        filtered = self._history

        if message_type:
            filtered = [m for m in filtered if m.type == message_type]
        if sender:
            filtered = [m for m in filtered if m.sender == sender]

        return filtered

    def set_update_queue(self, queue: asyncio.Queue):
        """Connect to a queue so the UI can stream updates in real time."""
        self._update_queue = queue

    def clear_history(self):
        """Fresh start for a new task."""
        self._history = []
        logger.debug("Message bus history cleared")

    @property
    def message_count(self) -> int:
        return len(self._history)
