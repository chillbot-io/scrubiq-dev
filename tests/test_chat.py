"""Tests for mixins/chat.py - ChatMixin for LLM interactions.

Tests follow hardcore principle:
- No pytest.skip() - fail if dependencies unavailable
- Real ChiefResident integration where needed
- Meaningful assertions on actual behavior
"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from chief_resident.config import Config
from chief_resident.core import ChiefResident
from chief_resident.types import PrivacyMode


@pytest.fixture
def temp_dir():
    """Create temporary directory."""
    with tempfile.TemporaryDirectory() as td:
        yield Path(td)


@pytest.fixture
def config(temp_dir):
    """Create test configuration."""
    return Config(data_dir=temp_dir)


@pytest.fixture
def chief_resident(config):
    """Create unlocked ChiefResident instance."""
    cr = ChiefResident(config)
    # Create vault and unlock
    cr.create_vault("123456")
    cr.unlock("123456")
    yield cr
    cr.close()


class TestBuildLLMMessages:
    """Test _build_llm_messages functionality."""

    def test_includes_system_prompt(self, chief_resident):
        """Built messages include system prompt."""
        messages = chief_resident._build_llm_messages(
            conv_id=None,
            new_message_redacted="Hello"
        )

        # First message should be system
        assert messages[0]["role"] == "system"
        assert len(messages[0]["content"]) > 0

    def test_includes_new_user_message(self, chief_resident):
        """Built messages include the new user message."""
        messages = chief_resident._build_llm_messages(
            conv_id=None,
            new_message_redacted="Test message"
        )

        # Last message should be user's new message
        assert messages[-1]["role"] == "user"
        assert messages[-1]["content"] == "Test message"

    def test_includes_conversation_history(self, chief_resident):
        """Built messages include conversation history."""
        # Create conversation with history
        conv = chief_resident.create_conversation("Test")
        chief_resident._conversations.add_message(
            conv_id=conv.id,
            role="user",
            content="First message",
            redacted_content="First message",
        )
        chief_resident._conversations.add_message(
            conv_id=conv.id,
            role="assistant",
            content="Response",
            redacted_content="Response",
        )

        messages = chief_resident._build_llm_messages(
            conv_id=conv.id,
            new_message_redacted="Second message"
        )

        # Should have system + history + new message
        assert len(messages) >= 4
        # Check history is included
        roles = [m["role"] for m in messages]
        assert "assistant" in roles


class TestGenerateTitle:
    """Test conversation title generation."""

    def test_fallback_without_llm(self, chief_resident):
        """Falls back to truncated message when no LLM."""
        # Ensure no LLM client
        chief_resident._llm_client = None

        title = chief_resident.generate_title(
            user_message="This is a very long message that should be truncated"
        )

        assert len(title) <= 50  # Default max length
        assert "This is" in title

    def test_truncates_long_messages(self, chief_resident):
        """Long messages are truncated."""
        chief_resident._llm_client = None

        long_message = "x" * 200
        title = chief_resident.generate_title(long_message, max_length=30)

        assert len(title) <= 30

    def test_handles_both_messages(self, chief_resident):
        """Uses both user and assistant messages for context."""
        # Mock LLM client
        mock_client = MagicMock()
        mock_client.is_available.return_value = True
        mock_response = MagicMock()
        mock_response.success = True
        mock_response.text = "Test Title"
        mock_client.chat.return_value = mock_response
        chief_resident._llm_client = mock_client

        title = chief_resident.generate_title(
            user_message="User asks about medication",
            assistant_response="The medication information is..."
        )

        # Should have called LLM
        assert mock_client.chat.called
        # Call should include both messages in context
        call_args = mock_client.chat.call_args
        prompt_content = call_args[1]["messages"][0]["content"]
        assert "User" in prompt_content or "medication" in prompt_content


class TestChat:
    """Test end-to-end chat functionality."""

    def test_requires_unlock(self, config, temp_dir):
        """Chat requires unlocked session."""
        cr = ChiefResident(config)
        cr.create_vault("123456")
        # Don't unlock

        with pytest.raises(RuntimeError):
            cr.chat("Hello")

        cr.close()

    def test_creates_conversation_if_none(self, chief_resident):
        """Chat creates new conversation if none specified."""
        # Mock minimal LLM behavior
        chief_resident._llm_client = None
        chief_resident._gateway = None

        result = chief_resident.chat("Hello")

        assert result.conversation_id is not None
        assert len(result.conversation_id) > 0

    def test_redacts_user_message(self, chief_resident):
        """User message is redacted before sending to LLM."""
        chief_resident._llm_client = None
        chief_resident._gateway = None

        result = chief_resident.chat(
            "My name is John Smith and my SSN is 123-45-6789"
        )

        # Original should contain PHI
        assert "John Smith" in result.request_text
        # Redacted should have tokens
        assert "John Smith" not in result.redacted_request
        assert "[" in result.redacted_request  # Token

    def test_returns_error_when_no_provider(self, chief_resident):
        """Returns error message when no LLM provider configured."""
        chief_resident._llm_client = None
        chief_resident._gateway = None

        result = chief_resident.chat("Hello")

        assert result.error is not None
        assert "provider" in result.error.lower() or "api_key" in result.error.lower()

    def test_stores_messages_in_conversation(self, chief_resident):
        """Messages are stored in conversation history."""
        chief_resident._llm_client = None
        chief_resident._gateway = None

        result = chief_resident.chat("Test message")

        # Get conversation messages
        messages = chief_resident._conversations.get_messages(result.conversation_id)

        # Should have at least the user message
        assert len(messages) >= 1
        user_msgs = [m for m in messages if m.role == "user"]
        assert len(user_msgs) == 1

    def test_uses_existing_conversation(self, chief_resident):
        """Chat uses existing conversation when ID provided."""
        chief_resident._llm_client = None
        chief_resident._gateway = None

        # Create conversation first
        conv = chief_resident.create_conversation("Test Conv")

        result = chief_resident.chat("Hello", conversation_id=conv.id)

        assert result.conversation_id == conv.id


class TestSearchConversations:
    """Test conversation search functionality."""

    def test_requires_unlock(self, config, temp_dir):
        """Search requires unlocked session."""
        cr = ChiefResident(config)
        cr.create_vault("123456")
        # Don't unlock

        with pytest.raises(RuntimeError):
            cr.search_conversations("test")

        cr.close()

    def test_returns_empty_without_memory(self, chief_resident):
        """Returns empty list when no memory store."""
        # Remove memory store
        if hasattr(chief_resident, '_memory'):
            chief_resident._memory = None

        results = chief_resident.search_conversations("test")

        assert results == []


class TestGetMemoryContext:
    """Test memory context retrieval."""

    def test_returns_empty_without_memory(self, chief_resident):
        """Returns empty string when no memory store."""
        if hasattr(chief_resident, '_memory'):
            chief_resident._memory = None

        context = chief_resident._get_memory_context()

        assert context == ""

    def test_handles_memory_errors(self, chief_resident):
        """Gracefully handles errors from memory store."""
        mock_memory = MagicMock()
        mock_memory.get_memories_for_context.side_effect = Exception("DB error")
        chief_resident._memory = mock_memory

        # Should not raise, just return empty
        context = chief_resident._get_memory_context()
        assert context == ""


class TestGetCrossConversationContext:
    """Test cross-conversation context retrieval."""

    def test_excludes_specified_conversation(self, chief_resident):
        """Excludes specified conversation from context."""
        # Create conversations
        conv1 = chief_resident.create_conversation("Conv 1")
        conv2 = chief_resident.create_conversation("Conv 2")

        # Add messages
        chief_resident._conversations.add_message(
            conv_id=conv1.id,
            role="user",
            content="Message in conv1",
            redacted_content="Message in conv1",
        )
        chief_resident._conversations.add_message(
            conv_id=conv2.id,
            role="user",
            content="Message in conv2",
            redacted_content="Message in conv2",
        )

        context = chief_resident._get_cross_conversation_context(
            exclude_conv_id=conv1.id
        )

        # Should not include conv1 messages
        for msg in context:
            assert "conv1" not in msg["content"].lower()

    def test_returns_only_redacted_content(self, chief_resident):
        """Only returns redacted content, not original."""
        conv = chief_resident.create_conversation("Test")
        chief_resident._conversations.add_message(
            conv_id=conv.id,
            role="user",
            content="John Smith SSN 123-45-6789",
            redacted_content="[PATIENT_1] SSN [SSN_1]",
        )

        context = chief_resident._get_cross_conversation_context()

        # Should only have redacted content
        for msg in context:
            assert "John Smith" not in msg["content"]
            assert "123-45-6789" not in msg["content"]


class TestChatResult:
    """Test ChatResult structure."""

    def test_chat_result_fields(self, chief_resident):
        """ChatResult has all expected fields."""
        chief_resident._llm_client = None
        chief_resident._gateway = None

        result = chief_resident.chat("Hello")

        assert hasattr(result, 'request_text')
        assert hasattr(result, 'redacted_request')
        assert hasattr(result, 'response_text')
        assert hasattr(result, 'restored_response')
        assert hasattr(result, 'model')
        assert hasattr(result, 'conversation_id')
        assert hasattr(result, 'spans')

    def test_chat_result_contains_spans(self, chief_resident):
        """ChatResult includes detected spans."""
        chief_resident._llm_client = None
        chief_resident._gateway = None

        result = chief_resident.chat("My SSN is 123-45-6789")

        assert result.spans is not None
        assert len(result.spans) > 0
        # Should have SSN span
        ssn_spans = [s for s in result.spans if "SSN" in s.entity_type]
        assert len(ssn_spans) > 0


class TestModelsLoading:
    """Test MODELS_LOADING state handling."""

    def test_chat_raises_during_loading(self, chief_resident):
        """Chat raises error when models are loading."""
        chief_resident._llm_loading = True

        with pytest.raises(RuntimeError, match="MODELS_LOADING"):
            chief_resident.chat("Hello")

        # Reset
        chief_resident._llm_loading = False


class TestGatewayFallback:
    """Test gateway client fallback."""

    def test_uses_gateway_when_no_direct_client(self, chief_resident):
        """Uses gateway when direct LLM client unavailable."""
        chief_resident._llm_client = None

        mock_gateway = MagicMock()
        mock_response = MagicMock()
        mock_response.success = True
        mock_response.text = "Gateway response"
        mock_response.model = "test-model"
        mock_response.provider = "gateway"
        mock_response.tokens_used = 100
        mock_response.latency_ms = 500
        mock_response.error = None
        mock_gateway.chat.return_value = mock_response
        chief_resident._gateway = mock_gateway

        result = chief_resident.chat("Hello")

        assert mock_gateway.chat.called
        assert result.response_text == "Gateway response"
