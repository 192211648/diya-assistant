"""Tests for conversation management."""
import tempfile
from pathlib import Path

import pytest

from diya_assistant.config.settings import settings
from diya_assistant.models.conversation import (
    Conversation,
    ConversationManager,
    Message,
)


class TestMessage:
    """Tests for Message dataclass."""

    def test_message_creation(self):
        msg = Message(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"
        assert msg.timestamp is not None
        assert msg.model_id is None

    def test_message_with_model(self):
        msg = Message(role="assistant", content="Hi there", model_id="tinyllama:1.1b")
        assert msg.model_id == "tinyllama:1.1b"


class TestConversation:
    """Tests for Conversation class."""

    def test_new_conversation(self):
        conv = Conversation()
        assert len(conv.messages) == 0
        assert conv.system_prompt == settings.system_prompt

    def test_add_message(self):
        conv = Conversation()
        msg = conv.add_message("user", "Hello")
        assert len(conv.messages) == 1
        assert msg.content == "Hello"
        assert msg.role == "user"

    def test_get_context_messages(self):
        conv = Conversation()
        conv.add_message("user", "Hello")
        conv.add_message("assistant", "Hi there")
        conv.add_message("user", "How are you?")

        context = conv.get_context_messages(max_messages=2)
        # System + 2 recent messages
        assert len(context) == 3
        assert context[0]["role"] == "system"
        assert context[1]["role"] == "assistant"
        assert context[2]["role"] == "user"

    def test_clear_conversation(self):
        conv = Conversation()
        conv.add_message("user", "Hello")
        conv.add_message("assistant", "Hi")
        conv.clear(keep_system=True)
        # Should keep system messages only (but we don't add them explicitly in tests)
        assert len(conv.messages) == 0

    def test_save_and_load(self):
        conv = Conversation()
        conv.add_message("user", "Hello")
        conv.add_message("assistant", "Hi there")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_conv.json"
            conv.save(path)

            loaded = Conversation.load(path)
            assert loaded.model_id == conv.model_id
            assert loaded.system_prompt == conv.system_prompt
            assert len(loaded.messages) == 2
            assert loaded.messages[0].content == "Hello"
            assert loaded.messages[1].content == "Hi there"


class TestConversationManager:
    """Tests for ConversationManager class."""

    def test_new_conversation(self):
        manager = ConversationManager()
        conv = manager.new_conversation("test-model")
        assert conv is manager.current
        assert conv.model_id == "test-model"

    def test_list_saved_empty(self):
        manager = ConversationManager()
        saved = manager.list_saved()
        assert isinstance(saved, list)
        # Should be empty in temp dir


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
