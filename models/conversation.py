"""Conversation management with context and memory."""
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..config.settings import settings


@dataclass(frozen=True)
class Message:
    """A single conversation message."""
    role: str
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    model_id: str | None = None


@dataclass
class Conversation:
    """Manages conversation history and context."""
    messages: list[Message] = field(default_factory=list)
    model_id: str | None = None
    system_prompt: str = field(default_factory=lambda: settings.system_prompt)

    def add_message(self, role: str, content: str, model_id: str | None = None) -> Message:
        """Add a message to the conversation."""
        message = Message(role=role, content=content, model_id=model_id)
        self.messages.append(message)
        return message

    def get_context_messages(self, max_messages: int | None = None) -> list[dict[str, str]]:
        """Get messages formatted for API context."""
        limit = max_messages or settings.max_context_messages
        context = [{"role": "system", "content": self.system_prompt}]
        recent = self.messages[-limit:] if limit > 0 else self.messages
        context.extend(
            {"role": msg.role, "content": msg.content} for msg in recent
        )
        return context

    def clear(self, keep_system: bool = True) -> None:
        """Clear conversation history."""
        if keep_system:
            system_msgs = [m for m in self.messages if m.role == "system"]
            self.messages = system_msgs
        else:
            self.messages = []

    def save(self, path: Path | None = None) -> None:
        """Save conversation to file."""
        if path is None:
            path = settings.data_dir / f"conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        data = {
            "model_id": self.model_id,
            "system_prompt": self.system_prompt,
            "messages": [
                {
                    "role": m.role,
                    "content": m.content,
                    "timestamp": m.timestamp.isoformat(),
                    "model_id": m.model_id,
                }
                for m in self.messages
            ],
        }
        path.write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: Path) -> "Conversation":
        """Load conversation from file."""
        data = json.loads(path.read_text())
        conv = cls(
            model_id=data.get("model_id"),
            system_prompt=data.get("system_prompt", settings.system_prompt),
        )
        for msg_data in data.get("messages", []):
            conv.messages.append(Message(
                role=msg_data["role"],
                content=msg_data["content"],
                timestamp=datetime.fromisoformat(msg_data["timestamp"]),
                model_id=msg_data.get("model_id"),
            ))
        return conv


class ConversationManager:
    """Manages multiple conversations with persistence."""

    def __init__(self) -> None:
        self.current: Conversation | None = None
        self.history: list[Path] = []

    def new_conversation(self, model_id: str | None = None) -> Conversation:
        """Start a new conversation."""
        self.current = Conversation(model_id=model_id)
        return self.current

    def list_saved(self) -> list[Path]:
        """List saved conversation files."""
        return sorted(settings.data_dir.glob("conversation_*.json"), reverse=True)

    def load_latest(self) -> Conversation | None:
        """Load the most recent conversation."""
        saved = self.list_saved()
        if saved:
            self.current = Conversation.load(saved[0])
            return self.current
        return None
