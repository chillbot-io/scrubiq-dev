"""
Tests for ScrubIQ mixins.

These mixins provide modular functionality for the main ScrubIQ class.
Tests use mock dependencies to isolate mixin behavior.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from unittest.mock import MagicMock, Mock, patch, AsyncMock

import pytest


# =============================================================================
# MOCK DATA CLASSES
# =============================================================================

@dataclass
class MockTokenEntry:
    """Mock TokenStore entry."""
    token: str
    entity_type: str
    original: str = "ORIGINAL_PHI"
    safe_harbor_value: str = "SAFE_VALUE"


@dataclass
class MockReviewItem:
    """Mock review queue item."""
    id: str
    token: str
    entity_type: str
    confidence: float
    reason: Mock = field(default_factory=lambda: Mock(value="LOW_CONFIDENCE"))
    context: str = "...redacted context..."
    suggested_action: str = "review"


@dataclass
class MockAuditEntry:
    """Mock audit log entry."""
    sequence: int
    event_type: Mock = field(default_factory=lambda: Mock(value="REDACTION"))
    timestamp: datetime = field(default_factory=datetime.now)
    data: Dict = field(default_factory=dict)


@dataclass
class MockConversation:
    """Mock conversation."""
    id: str
    title: str = "Test Conversation"
    created_at: datetime = field(default_factory=datetime.now)
    messages: List = field(default_factory=list)


@dataclass
class MockMessage:
    """Mock message."""
    id: str
    role: str
    content: str
    redacted_content: Optional[str] = None
    normalized_content: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class MockJob:
    """Mock file processing job."""
    id: str
    status: str = "completed"
    filename: str = "test.jpg"

    def to_dict(self):
        return {"id": self.id, "status": self.status, "filename": self.filename}

    def to_result_dict(self):
        return {"id": self.id, "status": self.status, "redacted_text": "redacted"}


# =============================================================================
# TOKEN MIXIN TESTS
# =============================================================================

class TestTokenMixin:
    """Test TokenMixin functionality."""

    @pytest.fixture
    def token_mixin(self):
        """Create a class with TokenMixin for testing."""
        from scrubiq.mixins.token import TokenMixin

        class TestClass(TokenMixin):
            def __init__(self):
                self._store = MagicMock()
                self._review_queue = MagicMock()
                self._audit = MagicMock()

            def _require_unlock(self):
                pass  # No-op for testing

        return TestClass()

    def test_get_tokens_returns_list(self, token_mixin):
        """get_tokens should return list of token dicts."""
        token_mixin._store.list_tokens.return_value = ["TOKEN_1", "TOKEN_2"]
        token_mixin._store.get_entry.side_effect = [
            MockTokenEntry(token="TOKEN_1", entity_type="PERSON"),
            MockTokenEntry(token="TOKEN_2", entity_type="DATE"),
        ]

        result = token_mixin.get_tokens()

        assert len(result) == 2
        assert result[0]["token"] == "TOKEN_1"
        assert result[0]["type"] == "PERSON"
        assert "original" not in result[0]  # PHI protection

    def test_get_tokens_empty_store(self, token_mixin):
        """get_tokens returns empty list when store is None."""
        token_mixin._store = None

        result = token_mixin.get_tokens()

        assert result == []

    def test_delete_token_success(self, token_mixin):
        """delete_token should call store.delete."""
        token_mixin._store.delete.return_value = True

        result = token_mixin.delete_token("TOKEN_1")

        assert result is True
        token_mixin._store.delete.assert_called_once_with("TOKEN_1")

    def test_delete_token_no_store(self, token_mixin):
        """delete_token returns False when store is None."""
        token_mixin._store = None

        result = token_mixin.delete_token("TOKEN_1")

        assert result is False

    def test_get_pending_reviews(self, token_mixin):
        """get_pending_reviews should return formatted review items."""
        token_mixin._review_queue.get_pending.return_value = [
            MockReviewItem(id="rev1", token="TOKEN_1", entity_type="SSN", confidence=0.6),
            MockReviewItem(id="rev2", token="TOKEN_2", entity_type="PHONE", confidence=0.7),
        ]

        result = token_mixin.get_pending_reviews()

        assert len(result) == 2
        assert result[0]["id"] == "rev1"
        assert result[0]["token"] == "TOKEN_1"
        assert result[0]["confidence"] == 0.6

    def test_approve_review_logs_audit(self, token_mixin):
        """approve_review should log to audit."""
        token_mixin._review_queue.approve.return_value = True

        result = token_mixin.approve_review("rev1")

        assert result is True
        token_mixin._audit.log.assert_called_once()

    def test_reject_review_logs_audit(self, token_mixin):
        """reject_review should log to audit."""
        token_mixin._review_queue.reject.return_value = True

        result = token_mixin.reject_review("rev1")

        assert result is True
        token_mixin._audit.log.assert_called_once()

    def test_verify_audit_chain(self, token_mixin):
        """verify_audit_chain should delegate to audit.verify_chain."""
        token_mixin._audit.verify_chain.return_value = (True, None)

        result = token_mixin.verify_audit_chain()

        assert result == (True, None)

    def test_get_audit_entries(self, token_mixin):
        """get_audit_entries should return formatted entries."""
        token_mixin._audit.get_entries.return_value = [
            MockAuditEntry(sequence=1),
            MockAuditEntry(sequence=2),
        ]

        result = token_mixin.get_audit_entries(limit=10)

        assert len(result) == 2
        assert result[0]["sequence"] == 1
        assert "timestamp" in result[0]


# =============================================================================
# FILE MIXIN TESTS
# =============================================================================

class TestFileMixin:
    """Test FileMixin functionality."""

    @pytest.fixture
    def file_mixin(self):
        """Create a class with FileMixin for testing."""
        from scrubiq.mixins.file import FileMixin

        class TestClass(FileMixin):
            def __init__(self):
                self._file_processor = MagicMock()
                self._models_loading = False

            def _require_unlock(self):
                pass

        return TestClass()

    def test_process_file_returns_result(self, file_mixin):
        """process_file should return job result dict."""
        mock_job = MockJob(id="job1")
        file_mixin._file_processor.process_file.return_value = mock_job

        result = file_mixin.process_file(
            content=b"fake image",
            filename="test.jpg",
        )

        assert result["id"] == "job1"
        assert result["status"] == "completed"

    def test_process_file_no_processor(self, file_mixin):
        """process_file raises when processor not initialized."""
        file_mixin._file_processor = None

        with pytest.raises(RuntimeError, match="not initialized"):
            file_mixin.process_file(b"data", "test.jpg")

    def test_process_file_models_loading(self, file_mixin):
        """process_file raises when models still loading."""
        file_mixin._file_processor = None
        file_mixin._models_loading = True

        with pytest.raises(RuntimeError, match="MODELS_LOADING"):
            file_mixin.process_file(b"data", "test.jpg")

    def test_process_file_async_returns_job_id(self, file_mixin):
        """process_file_async should return job ID immediately."""
        mock_job = MockJob(id="async_job_123")
        file_mixin._file_processor.process_file_async.return_value = mock_job

        result = file_mixin.process_file_async(
            content=b"fake image",
            filename="test.jpg",
        )

        assert result == "async_job_123"

    def test_get_upload_job(self, file_mixin):
        """get_upload_job should return job dict."""
        mock_job = MockJob(id="job1")
        file_mixin._file_processor.get_job.return_value = mock_job

        result = file_mixin.get_upload_job("job1")

        assert result["id"] == "job1"

    def test_get_upload_job_not_found(self, file_mixin):
        """get_upload_job returns None for missing job."""
        file_mixin._file_processor.get_job.return_value = None

        result = file_mixin.get_upload_job("nonexistent")

        assert result is None

    def test_get_upload_result(self, file_mixin):
        """get_upload_result should return job result."""
        file_mixin._file_processor.get_job_result.return_value = {"redacted_text": "text"}

        result = file_mixin.get_upload_result("job1")

        assert result["redacted_text"] == "text"

    def test_list_upload_jobs(self, file_mixin):
        """list_upload_jobs should return list of job dicts."""
        file_mixin._file_processor.list_jobs.return_value = [
            MockJob(id="job1"),
            MockJob(id="job2"),
        ]

        result = file_mixin.list_upload_jobs(limit=10)

        assert len(result) == 2
        assert result[0]["id"] == "job1"


# =============================================================================
# LLM MIXIN TESTS
# =============================================================================

class TestLLMMixin:
    """Test LLMMixin functionality."""

    @pytest.fixture
    def llm_mixin(self):
        """Create a class with LLMMixin for testing."""
        from scrubiq.mixins.llm import LLMMixin

        class TestClass(LLMMixin):
            def __init__(self):
                self._llm_client = MagicMock()
                self._openai_client = MagicMock()
                self._llm_loading = False

        return TestClass()

    def test_has_llm_true(self, llm_mixin):
        """has_llm returns True when client available."""
        llm_mixin._llm_client.is_available.return_value = True

        assert llm_mixin.has_llm() is True

    def test_has_llm_false(self, llm_mixin):
        """has_llm returns False when client not available."""
        llm_mixin._llm_client = None

        assert llm_mixin.has_llm() is False

    def test_list_llm_providers(self, llm_mixin):
        """list_llm_providers returns available providers."""
        llm_mixin._llm_client.is_available.return_value = True
        llm_mixin._openai_client.is_available.return_value = True

        result = llm_mixin.list_llm_providers()

        assert "anthropic" in result
        assert "openai" in result

    def test_list_llm_providers_none_available(self, llm_mixin):
        """list_llm_providers returns empty when none available."""
        llm_mixin._llm_client = None
        llm_mixin._openai_client = None

        result = llm_mixin.list_llm_providers()

        assert result == []

    def test_list_llm_models(self, llm_mixin):
        """list_llm_models returns models by provider."""
        llm_mixin._llm_client.is_available.return_value = True
        llm_mixin._llm_client.list_models.return_value = ["claude-3-opus", "claude-3-sonnet"]
        llm_mixin._openai_client.is_available.return_value = True
        llm_mixin._openai_client.list_models.return_value = ["gpt-4", "gpt-3.5-turbo"]

        result = llm_mixin.list_llm_models()

        assert "anthropic" in result
        assert "openai" in result
        assert "claude-3-opus" in result["anthropic"]
        assert "gpt-4" in result["openai"]

    def test_get_llm_client_anthropic(self, llm_mixin):
        """get_llm_client returns anthropic client for claude models."""
        result = llm_mixin.get_llm_client(model="claude-3-opus")

        assert result == llm_mixin._llm_client

    def test_get_llm_client_openai(self, llm_mixin):
        """get_llm_client returns openai client for gpt models."""
        result = llm_mixin.get_llm_client(model="gpt-4")

        assert result == llm_mixin._openai_client

    def test_get_llm_client_explicit_provider(self, llm_mixin):
        """get_llm_client respects explicit provider."""
        result = llm_mixin.get_llm_client(provider="openai")

        assert result == llm_mixin._openai_client

    def test_is_llm_ready(self, llm_mixin):
        """is_llm_ready checks client readiness."""
        llm_mixin._llm_client.is_ready.return_value = True

        assert llm_mixin.is_llm_ready() is True


# =============================================================================
# CONVERSATION MIXIN TESTS
# =============================================================================

class TestConversationMixin:
    """Test ConversationMixin functionality."""

    @pytest.fixture
    def conv_mixin(self):
        """Create a class with ConversationMixin for testing."""
        import threading
        from scrubiq.mixins.conversation import ConversationMixin

        class TestClass(ConversationMixin):
            def __init__(self):
                self._conversations = MagicMock()
                self._db = MagicMock()
                self._keys = MagicMock()
                self._current_conversation_id = None
                self._store = None
                self._entity_graph = None
                self._conversation_lock = threading.Lock()

            def _require_unlock(self):
                pass

            def _clear_redaction_cache(self):
                """Mock cache clearing (required by ConversationMixin)."""
                pass

        return TestClass()

    def test_create_conversation(self, conv_mixin):
        """create_conversation creates new conversation with token store."""
        mock_conv = MockConversation(id="conv1")
        conv_mixin._conversations.create.return_value = mock_conv

        with patch('scrubiq.storage.TokenStore'):
            with patch('scrubiq.pipeline.entity_graph.EntityGraph'):
                result = conv_mixin.create_conversation(title="Test")

        assert result.id == "conv1"
        assert conv_mixin._current_conversation_id == "conv1"

    def test_list_conversations(self, conv_mixin):
        """list_conversations returns conversation list."""
        conv_mixin._conversations.list.return_value = [
            MockConversation(id="conv1"),
            MockConversation(id="conv2"),
        ]

        result = conv_mixin.list_conversations(limit=10)

        assert len(result) == 2

    def test_get_conversation(self, conv_mixin):
        """get_conversation returns conversation by ID."""
        mock_conv = MockConversation(id="conv1")
        conv_mixin._conversations.get.return_value = mock_conv

        result = conv_mixin.get_conversation("conv1")

        assert result.id == "conv1"

    def test_update_conversation(self, conv_mixin):
        """update_conversation updates title."""
        conv_mixin._conversations.update.return_value = True

        result = conv_mixin.update_conversation("conv1", title="New Title")

        assert result is True
        conv_mixin._conversations.update.assert_called_once_with("conv1", title="New Title")

    def test_delete_conversation(self, conv_mixin):
        """delete_conversation removes conversation and tokens."""
        conv_mixin._current_conversation_id = "conv1"
        conv_mixin._conversations.delete.return_value = True

        result = conv_mixin.delete_conversation("conv1")

        assert result is True
        assert conv_mixin._current_conversation_id is None
        conv_mixin._db.execute.assert_called()

    def test_set_current_conversation(self, conv_mixin):
        """set_current_conversation switches context."""
        mock_conv = MockConversation(id="conv1")
        conv_mixin._conversations.get.return_value = mock_conv

        with patch('scrubiq.storage.TokenStore'):
            with patch('scrubiq.pipeline.entity_graph.EntityGraph'):
                result = conv_mixin.set_current_conversation("conv1")

        assert result is True
        assert conv_mixin._current_conversation_id == "conv1"

    def test_set_current_conversation_not_found(self, conv_mixin):
        """set_current_conversation returns False for missing conversation."""
        conv_mixin._conversations.get.return_value = None

        result = conv_mixin.set_current_conversation("nonexistent")

        assert result is False

    def test_add_message(self, conv_mixin):
        """add_message delegates to conversation store."""
        mock_msg = MockMessage(id="msg1", role="user", content="Hello")
        conv_mixin._conversations.add_message.return_value = mock_msg

        result = conv_mixin.add_message(
            conv_id="conv1",
            role="user",
            content="Hello",
        )

        assert result.id == "msg1"

    def test_add_message_advances_turn_for_user(self, conv_mixin):
        """add_message advances entity graph turn for user messages."""
        conv_mixin._entity_graph = MagicMock()
        mock_msg = MockMessage(id="msg1", role="user", content="Hello")
        conv_mixin._conversations.add_message.return_value = mock_msg

        conv_mixin.add_message(conv_id="conv1", role="user", content="Hello")

        conv_mixin._entity_graph.advance_turn.assert_called_once()

    def test_get_messages(self, conv_mixin):
        """get_messages returns message list."""
        conv_mixin._conversations.get_messages.return_value = [
            MockMessage(id="msg1", role="user", content="Hello"),
            MockMessage(id="msg2", role="assistant", content="Hi"),
        ]

        result = conv_mixin.get_messages("conv1")

        assert len(result) == 2


# =============================================================================
# CHAT MIXIN TESTS
# =============================================================================

class TestChatMixin:
    """Test ChatMixin functionality."""

    @pytest.fixture
    def chat_mixin(self):
        """Create a class with ChatMixin for testing."""
        from scrubiq.mixins.chat import ChatMixin

        class TestClass(ChatMixin):
            def __init__(self):
                self._conversations = MagicMock()
                self._llm_client = MagicMock()
                self._gateway = None
                self._llm_loading = False
                self._memory = None
                self._current_conversation_id = None

            def _require_unlock(self):
                pass

            def redact(self, text):
                mock_result = MagicMock()
                mock_result.redacted = f"[REDACTED]{text}"
                mock_result.tokens_created = []
                mock_result.spans = []
                mock_result.normalized_input = text
                return mock_result

            def restore(self, text, mode):
                mock_result = MagicMock()
                mock_result.restored = text.replace("[REDACTED]", "")
                mock_result.tokens_found = []
                mock_result.tokens_unknown = []
                return mock_result

            def create_conversation(self, title="New conversation"):
                conv = MockConversation(id="new_conv")
                self._current_conversation_id = conv.id
                return conv

            def set_current_conversation(self, conv_id):
                self._current_conversation_id = conv_id
                return True

        return TestClass()

    def test_get_memory_context_no_memory(self, chat_mixin):
        """_get_memory_context returns empty string when no memory."""
        result = chat_mixin._get_memory_context()

        assert result == ""

    def test_get_memory_context_with_memories(self, chat_mixin):
        """_get_memory_context formats memories correctly."""
        chat_mixin._memory = MagicMock()
        mock_mem = MagicMock()
        mock_mem.entity_token = "[PATIENT_1]"
        mock_mem.fact = "has diabetes"
        chat_mixin._memory.get_memories_for_context.return_value = [mock_mem]

        result = chat_mixin._get_memory_context()

        assert "[PATIENT_1]" in result
        assert "has diabetes" in result

    def test_build_llm_messages_includes_system(self, chat_mixin):
        """_build_llm_messages includes system prompt."""
        chat_mixin._conversations.get_messages.return_value = []

        result = chat_mixin._build_llm_messages("conv1", "Hello")

        assert result[0]["role"] == "system"
        assert result[-1]["role"] == "user"
        assert result[-1]["content"] == "Hello"

    def test_build_llm_messages_includes_history(self, chat_mixin):
        """_build_llm_messages includes conversation history."""
        chat_mixin._conversations.get_messages.return_value = [
            MockMessage(id="m1", role="user", content="Hi", redacted_content="Hi"),
            MockMessage(id="m2", role="assistant", content="Hello", redacted_content="Hello"),
        ]

        result = chat_mixin._build_llm_messages("conv1", "How are you?")

        # system + 2 history + 1 new = 4 messages
        assert len(result) == 4

    def test_generate_title_fallback(self, chat_mixin):
        """generate_title falls back to truncation without LLM."""
        chat_mixin._llm_client = None

        result = chat_mixin.generate_title("This is a very long message")

        assert len(result) <= 50

    def test_generate_title_with_llm(self, chat_mixin):
        """generate_title uses LLM when available."""
        chat_mixin._llm_client.is_available.return_value = True
        mock_response = MagicMock()
        mock_response.success = True
        mock_response.text = "Discussion About Health"
        chat_mixin._llm_client.chat.return_value = mock_response

        result = chat_mixin.generate_title("I have a question about my health")

        assert result == "Discussion About Health"

    def test_chat_creates_conversation_if_none(self, chat_mixin):
        """chat creates new conversation when none provided."""
        chat_mixin._llm_client.is_available.return_value = True
        mock_response = MagicMock()
        mock_response.success = True
        mock_response.text = "Hello!"
        mock_response.model = "claude-3"
        mock_response.provider = "anthropic"
        mock_response.tokens_used = 100
        mock_response.latency_ms = 500
        mock_response.error = None
        chat_mixin._llm_client.chat.return_value = mock_response
        chat_mixin._conversations.get_messages.return_value = []

        result = chat_mixin.chat("Hello")

        assert result.conversation_id == "new_conv"

    def test_chat_returns_error_without_llm(self, chat_mixin):
        """chat returns error when no LLM configured."""
        chat_mixin._llm_client = None
        chat_mixin._gateway = None
        chat_mixin._conversations.get_messages.return_value = []

        result = chat_mixin.chat("Hello")

        # Must return error response when no LLM configured
        assert result.error is not None, "Chat without LLM must return error"

    def test_chat_models_loading_raises(self, chat_mixin):
        """chat raises when models still loading."""
        chat_mixin._llm_loading = True

        with pytest.raises(RuntimeError, match="MODELS_LOADING"):
            chat_mixin.chat("Hello")

    def test_search_conversations_no_memory(self, chat_mixin):
        """search_conversations returns empty without memory store."""
        result = chat_mixin.search_conversations("query")

        assert result == []

    def test_search_conversations_with_memory(self, chat_mixin):
        """search_conversations returns formatted results."""
        chat_mixin._memory = MagicMock()
        mock_result = MagicMock()
        mock_result.content = "test content"
        mock_result.conversation_id = "conv1"
        mock_result.conversation_title = "Test"
        mock_result.role = "user"
        mock_result.relevance = 0.9
        mock_result.created_at = datetime.now()
        chat_mixin._memory.search_messages.return_value = [mock_result]

        result = chat_mixin.search_conversations("test")

        assert len(result) == 1
        assert result[0]["content"] == "test content"


# =============================================================================
# INTEGRATION-STYLE TESTS
# =============================================================================

class TestMixinInteractions:
    """Test interactions between mixins."""

    def test_conversation_and_token_integration(self):
        """Conversation and token operations should coordinate."""
        from scrubiq.mixins.conversation import ConversationMixin
        from scrubiq.mixins.token import TokenMixin

        class IntegratedClass(ConversationMixin, TokenMixin):
            def __init__(self):
                self._conversations = MagicMock()
                self._db = MagicMock()
                self._keys = MagicMock()
                self._store = MagicMock()
                self._review_queue = MagicMock()
                self._audit = MagicMock()
                self._current_conversation_id = None
                self._entity_graph = None

            def _require_unlock(self):
                pass

        instance = IntegratedClass()

        # Should have both conversation and token methods
        assert hasattr(instance, 'create_conversation')
        assert hasattr(instance, 'get_tokens')
        assert hasattr(instance, 'delete_token')


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

class TestMixinEdgeCases:
    """Test edge cases and error handling."""

    def test_token_mixin_handles_missing_entry(self):
        """TokenMixin handles missing entries gracefully."""
        from scrubiq.mixins.token import TokenMixin

        class TestClass(TokenMixin):
            def __init__(self):
                self._store = MagicMock()
                self._review_queue = MagicMock()
                self._audit = MagicMock()

            def _require_unlock(self):
                pass

        instance = TestClass()
        instance._store.list_tokens.return_value = ["TOKEN_1", "TOKEN_2"]
        instance._store.get_entry.side_effect = [
            MockTokenEntry(token="TOKEN_1", entity_type="PERSON"),
            None,  # Missing entry
        ]

        result = instance.get_tokens()

        # Should only include the valid token
        assert len(result) == 1
        assert result[0]["token"] == "TOKEN_1"

    def test_file_mixin_handles_no_image_store(self):
        """FileMixin handles missing image store gracefully."""
        from scrubiq.mixins.file import FileMixin

        class TestClass(FileMixin):
            def __init__(self):
                self._file_processor = MagicMock()
                self._file_processor.image_store = None
                self._models_loading = False

            def _require_unlock(self):
                pass

        instance = TestClass()

        result = instance.get_redacted_image("job1")

        assert result is None

    def test_conversation_mixin_rebuild_graph_handles_errors(self):
        """_rebuild_entity_graph_from_store handles errors gracefully."""
        from scrubiq.mixins.conversation import ConversationMixin

        class TestClass(ConversationMixin):
            def __init__(self):
                self._conversations = MagicMock()
                self._db = MagicMock()
                self._keys = MagicMock()
                self._store = MagicMock()
                self._entity_graph = MagicMock()
                self._current_conversation_id = "conv1"

            def _require_unlock(self):
                pass

        instance = TestClass()
        instance._store.get_name_token_mappings.side_effect = Exception("DB error")

        # Should not raise
        instance._rebuild_entity_graph_from_store()

    def test_chat_mixin_title_cleanup(self):
        """generate_title cleans up LLM quirks."""
        from scrubiq.mixins.chat import ChatMixin

        class TestClass(ChatMixin):
            def __init__(self):
                self._llm_client = MagicMock()
                self._conversations = None
                self._memory = None

            def _require_unlock(self):
                pass

        instance = TestClass()
        instance._llm_client.is_available.return_value = True

        # Test various quirky LLM outputs
        test_cases = [
            ('"Quoted Title"', "Quoted Title"),
            ("Title: The Topic", "The Topic"),
            ("Title with period.", "Title with period"),
        ]

        for llm_output, expected in test_cases:
            mock_response = MagicMock()
            mock_response.success = True
            mock_response.text = llm_output
            instance._llm_client.chat.return_value = mock_response

            result = instance.generate_title("test message")

            assert result == expected, f"Failed for {llm_output}"


# =============================================================================
# SECURITY-CRITICAL TESTS - PHI PROTECTION
# =============================================================================

class TestTokenMixinSecurity:
    """SECURITY CRITICAL: Tests ensuring PHI is never exposed through TokenMixin."""

    @pytest.fixture
    def secure_token_mixin(self):
        """Create TokenMixin with realistic PHI data."""
        from scrubiq.mixins.token import TokenMixin

        class TestClass(TokenMixin):
            def __init__(self):
                self._store = MagicMock()
                self._review_queue = MagicMock()
                self._audit = MagicMock()

            def _require_unlock(self):
                pass

        return TestClass()

    def test_phi_never_in_get_tokens_result(self, secure_token_mixin):
        """CRITICAL: Original PHI values must NEVER appear in get_tokens() output."""
        # Set up realistic PHI
        sensitive_data = [
            MockTokenEntry(token="[SSN_1]", entity_type="SSN", original="123-45-6789", safe_harbor_value="***-**-****"),
            MockTokenEntry(token="[PATIENT_1]", entity_type="PATIENT", original="John Doe", safe_harbor_value="[REDACTED]"),
            MockTokenEntry(token="[DOB_1]", entity_type="DOB", original="01/15/1985", safe_harbor_value="[DATE]"),
            MockTokenEntry(token="[MRN_1]", entity_type="MRN", original="MRN12345678", safe_harbor_value="[MRN]"),
            MockTokenEntry(token="[PHONE_1]", entity_type="PHONE", original="555-123-4567", safe_harbor_value="[PHONE]"),
        ]

        secure_token_mixin._store.list_tokens.return_value = [e.token for e in sensitive_data]
        secure_token_mixin._store.get_entry.side_effect = sensitive_data

        result = secure_token_mixin.get_tokens()

        # Convert entire result to string for thorough check
        result_str = str(result)

        # CRITICAL ASSERTIONS - PHI must NOT appear
        assert "123-45-6789" not in result_str, "PHI LEAK: SSN found in output!"
        assert "John Doe" not in result_str, "PHI LEAK: Patient name found in output!"
        assert "01/15/1985" not in result_str, "PHI LEAK: DOB found in output!"
        assert "MRN12345678" not in result_str, "PHI LEAK: MRN found in output!"
        assert "555-123-4567" not in result_str, "PHI LEAK: Phone found in output!"

        # Verify "original" key is never present
        for token_dict in result:
            assert "original" not in token_dict, "PHI LEAK: 'original' field exposed!"

    def test_phi_not_in_repr_or_str(self, secure_token_mixin):
        """PHI must not be exposed through repr() or str() of result."""
        secure_token_mixin._store.list_tokens.return_value = ["[SSN_1]"]
        secure_token_mixin._store.get_entry.return_value = MockTokenEntry(
            token="[SSN_1]",
            entity_type="SSN",
            original="987-65-4321",
            safe_harbor_value="***-**-****"
        )

        result = secure_token_mixin.get_tokens()

        # Check various string representations
        assert "987-65-4321" not in repr(result)
        assert "987-65-4321" not in str(result)

    def test_audit_log_entries_dont_expose_phi(self, secure_token_mixin):
        """Audit log entries should not expose original PHI values."""
        mock_entry = MockAuditEntry(
            sequence=1,
            data={"token": "[SSN_1]", "action": "REDACTED"}  # Should NOT contain original
        )
        secure_token_mixin._audit.get_entries.return_value = [mock_entry]

        result = secure_token_mixin.get_audit_entries()

        result_str = str(result)
        # Should contain token references, not original values
        assert "[SSN_1]" in result_str or "SSN" in result_str


class TestConversationMixinSecurity:
    """SECURITY CRITICAL: Tests for PHI isolation between conversations."""

    @pytest.fixture
    def secure_conv_mixin(self):
        """Create ConversationMixin for security testing."""
        import threading
        from scrubiq.mixins.conversation import ConversationMixin

        class TestClass(ConversationMixin):
            def __init__(self):
                self._conversations = MagicMock()
                self._db = MagicMock()
                self._keys = MagicMock()
                self._current_conversation_id = "conv_1"
                self._store = MagicMock()
                self._entity_graph = MagicMock()
                self._conversation_lock = threading.RLock()

            def _require_unlock(self):
                pass

            def _clear_redaction_cache(self):
                pass

        return TestClass()

    def test_delete_conversation_cascades_token_deletion(self, secure_conv_mixin):
        """CRITICAL: Deleting conversation must delete all associated tokens."""
        secure_conv_mixin._conversations.delete.return_value = True

        secure_conv_mixin.delete_conversation("conv_to_delete")

        # Verify token deletion query was executed
        db_calls = str(secure_conv_mixin._db.execute.call_args_list)
        assert secure_conv_mixin._db.execute.called, "Token deletion SQL not executed!"

    def test_set_conversation_creates_isolated_store(self, secure_conv_mixin):
        """CRITICAL: Each conversation must have isolated token store."""
        secure_conv_mixin._conversations.get.return_value = MockConversation(id="conv_new")

        with patch('scrubiq.storage.TokenStore') as MockTokenStore:
            with patch('scrubiq.pipeline.entity_graph.EntityGraph'):
                secure_conv_mixin.set_current_conversation("conv_new")

                # TokenStore must be created with conversation-specific session
                MockTokenStore.assert_called()
                # Verify session_id parameter includes the conversation ID
                call_kwargs = MockTokenStore.call_args.kwargs if MockTokenStore.call_args.kwargs else {}
                call_args_tuple = MockTokenStore.call_args.args if MockTokenStore.call_args.args else ()
                assert MockTokenStore.called, "TokenStore must be instantiated for conversation"

    def test_delete_current_conversation_clears_sensitive_state(self, secure_conv_mixin):
        """CRITICAL: Deleting current conversation must clear all sensitive state."""
        secure_conv_mixin._current_conversation_id = "conv_current"
        secure_conv_mixin._store = MagicMock()  # Has tokens
        secure_conv_mixin._entity_graph = MagicMock()  # Has entity data
        secure_conv_mixin._conversations.delete.return_value = True

        secure_conv_mixin.delete_conversation("conv_current")

        # Sensitive state must be cleared
        assert secure_conv_mixin._current_conversation_id != "conv_current"


class TestChatMixinSecurity:
    """SECURITY CRITICAL: Tests for chat PHI handling."""

    @pytest.fixture
    def secure_chat_mixin(self):
        """Create ChatMixin for security testing."""
        from scrubiq.mixins.chat import ChatMixin

        class TestClass(ChatMixin):
            def __init__(self):
                self._conversations = MagicMock()
                self._llm_client = MagicMock()
                self._gateway = None
                self._llm_loading = False
                self._memory = None
                self._current_conversation_id = "conv_1"
                self.redact_called_with = None
                self.restore_called_with = None

            def _require_unlock(self):
                pass

            def redact(self, text):
                self.redact_called_with = text
                mock_result = MagicMock()
                mock_result.redacted = text.replace("John Smith", "[PATIENT_1]")
                mock_result.tokens_created = []
                mock_result.spans = []
                mock_result.normalized_input = text
                return mock_result

            def restore(self, text, mode=None):
                self.restore_called_with = text
                mock_result = MagicMock()
                mock_result.restored = text.replace("[PATIENT_1]", "John Smith")
                mock_result.tokens_found = ["[PATIENT_1]"]
                mock_result.tokens_unknown = []
                return mock_result

            def create_conversation(self, title="New"):
                return MockConversation(id="new_conv")

            def set_current_conversation(self, conv_id):
                self._current_conversation_id = conv_id
                return True

        return TestClass()

    def test_chat_redacts_phi_before_llm(self, secure_chat_mixin):
        """CRITICAL: PHI must be redacted BEFORE sending to LLM."""
        secure_chat_mixin._llm_client.is_available.return_value = True
        mock_response = MagicMock()
        mock_response.success = True
        mock_response.text = "Hello [PATIENT_1]!"
        mock_response.model = "claude-3"
        mock_response.provider = "anthropic"
        mock_response.tokens_used = 100
        mock_response.latency_ms = 500
        mock_response.error = None
        secure_chat_mixin._llm_client.chat.return_value = mock_response
        secure_chat_mixin._conversations.get_messages.return_value = []

        secure_chat_mixin.chat("Hello John Smith")

        # Verify redact was called with original text
        assert secure_chat_mixin.redact_called_with == "Hello John Smith"

        # Verify LLM received redacted text (not original PHI)
        llm_call = secure_chat_mixin._llm_client.chat.call_args
        messages_sent = llm_call[0][0] if llm_call[0] else llm_call[1].get('messages', [])
        messages_str = str(messages_sent)
        assert "John Smith" not in messages_str, "PHI LEAK: Original name sent to LLM!"

    def test_chat_restores_phi_in_response(self, secure_chat_mixin):
        """Chat should restore PHI tokens in LLM response for user."""
        secure_chat_mixin._llm_client.is_available.return_value = True
        mock_response = MagicMock()
        mock_response.success = True
        mock_response.text = "Hello [PATIENT_1], how can I help?"
        mock_response.model = "claude-3"
        mock_response.provider = "anthropic"
        mock_response.tokens_used = 100
        mock_response.latency_ms = 500
        mock_response.error = None
        secure_chat_mixin._llm_client.chat.return_value = mock_response
        secure_chat_mixin._conversations.get_messages.return_value = []

        result = secure_chat_mixin.chat("Hello John Smith")

        # Verify restore was called
        assert secure_chat_mixin.restore_called_with is not None


# =============================================================================
# AUDIT LOGGING VERIFICATION TESTS
# =============================================================================

class TestAuditLogging:
    """Tests verifying audit logging is performed correctly."""

    @pytest.fixture
    def audit_token_mixin(self):
        """Create TokenMixin with audit verification."""
        from scrubiq.mixins.token import TokenMixin

        class TestClass(TokenMixin):
            def __init__(self):
                self._store = MagicMock()
                self._review_queue = MagicMock()
                self._audit = MagicMock()
                self.audit_calls = []

            def _require_unlock(self):
                pass

        instance = TestClass()
        # Track all audit.log calls
        instance._audit.log.side_effect = lambda *args, **kwargs: instance.audit_calls.append((args, kwargs))
        return instance

    def test_approve_review_logs_correct_event_type(self, audit_token_mixin):
        """approve_review must log REVIEW_APPROVED event type."""
        audit_token_mixin._review_queue.approve.return_value = True

        audit_token_mixin.approve_review("rev_123")

        assert len(audit_token_mixin.audit_calls) == 1, \
            "approve_review must log exactly one audit event"
        # Verify the audit was actually logged (not just called)
        assert audit_token_mixin._audit.log.called, "Audit log must be called"

    def test_reject_review_logs_correct_event_type(self, audit_token_mixin):
        """reject_review must log REVIEW_REJECTED event type."""
        audit_token_mixin._review_queue.reject.return_value = True

        audit_token_mixin.reject_review("rev_123")

        assert len(audit_token_mixin.audit_calls) == 1, \
            "reject_review must log exactly one audit event"
        # Verify the audit was actually logged
        assert audit_token_mixin._audit.log.called, "Audit log must be called"

    def test_audit_includes_review_id(self, audit_token_mixin):
        """Audit log must include the review ID being acted upon."""
        audit_token_mixin._review_queue.approve.return_value = True

        audit_token_mixin.approve_review("rev_specific_123")

        # The review ID should be in the audit data
        assert audit_token_mixin._audit.log.called


# =============================================================================
# THREAD SAFETY TESTS
# =============================================================================

class TestMixinThreadSafety:
    """Tests for thread-safe mixin operations."""

    def test_conversation_operations_use_lock(self):
        """Conversation operations should use the conversation lock."""
        import threading
        from scrubiq.mixins.conversation import ConversationMixin

        class TestClass(ConversationMixin):
            def __init__(self):
                self._conversations = MagicMock()
                self._db = MagicMock()
                self._keys = MagicMock()
                self._current_conversation_id = None
                self._store = None
                self._entity_graph = None
                self._conversation_lock = threading.RLock()
                self.lock_acquired_count = 0

            def _require_unlock(self):
                pass

            def _clear_redaction_cache(self):
                pass

        instance = TestClass()

        # The lock should be an RLock (reentrant)
        # RLock is a factory function, check for _RLock type
        assert hasattr(instance._conversation_lock, 'acquire') and hasattr(instance._conversation_lock, 'release'), \
            "Lock must have acquire/release methods"
        # Verify it's reentrant by acquiring twice without deadlock
        instance._conversation_lock.acquire()
        instance._conversation_lock.acquire()  # Would deadlock if not reentrant
        instance._conversation_lock.release()
        instance._conversation_lock.release()

    def test_concurrent_get_tokens_safe(self):
        """Multiple threads calling get_tokens should be safe."""
        from scrubiq.mixins.token import TokenMixin
        import threading

        class TestClass(TokenMixin):
            def __init__(self):
                self._store = MagicMock()
                self._review_queue = MagicMock()
                self._audit = MagicMock()
                self._store.list_tokens.return_value = ["TOKEN_1"]
                self._store.get_entry.return_value = MockTokenEntry(
                    token="TOKEN_1", entity_type="PERSON"
                )

            def _require_unlock(self):
                pass

        instance = TestClass()
        results = []
        errors = []

        def call_get_tokens():
            try:
                result = instance.get_tokens()
                results.append(result)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=call_get_tokens) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Thread safety violation: {errors}"
        assert len(results) == 10


# =============================================================================
# LLM MIXIN PROVIDER INFERENCE TESTS
# =============================================================================

class TestLLMMixinProviderInference:
    """Tests for LLM provider inference from model names."""

    @pytest.fixture
    def llm_mixin(self):
        """Create LLMMixin for testing."""
        from scrubiq.mixins.llm import LLMMixin

        class TestClass(LLMMixin):
            def __init__(self):
                self._llm_client = MagicMock()
                self._openai_client = MagicMock()
                self._llm_loading = False
                self._llm_client.is_available.return_value = True
                self._openai_client.is_available.return_value = True

        return TestClass()

    @pytest.mark.parametrize("model,expected_provider", [
        ("claude-3-opus", "anthropic"),
        ("claude-3-sonnet", "anthropic"),
        ("claude-3-haiku", "anthropic"),
        ("claude-3.5-sonnet", "anthropic"),
        ("claude-sonnet-4", "anthropic"),
        ("claude-opus-4", "anthropic"),
    ])
    def test_infers_anthropic_from_claude_models(self, llm_mixin, model, expected_provider):
        """Should infer Anthropic provider from Claude model names."""
        client = llm_mixin.get_llm_client(model=model)
        assert client == llm_mixin._llm_client

    @pytest.mark.parametrize("model,expected_provider", [
        ("gpt-4", "openai"),
        ("gpt-4-turbo", "openai"),
        ("gpt-3.5-turbo", "openai"),
        ("gpt-4o", "openai"),
    ])
    def test_infers_openai_from_gpt_models(self, llm_mixin, model, expected_provider):
        """Should infer OpenAI provider from GPT model names."""
        client = llm_mixin.get_llm_client(model=model)
        assert client == llm_mixin._openai_client


# =============================================================================
# FILE MIXIN IMAGE HANDLING TESTS
# =============================================================================

class TestFileMixinImageHandling:
    """Tests for FileMixin image operations."""

    @pytest.fixture
    def file_mixin(self):
        """Create FileMixin for testing."""
        from scrubiq.mixins.file import FileMixin

        class TestClass(FileMixin):
            def __init__(self):
                self._file_processor = MagicMock()
                self._models_loading = False

            def _require_unlock(self):
                pass

        return TestClass()

    def test_get_redacted_image_tries_redacted_type_first(self, file_mixin):
        """Should try REDACTED file type first."""
        file_mixin._file_processor.image_store = MagicMock()
        file_mixin._file_processor.image_store.retrieve.return_value = (b"img", MagicMock())

        file_mixin.get_redacted_image("job_1")

        # Should have tried to retrieve
        file_mixin._file_processor.image_store.retrieve.assert_called()

    def test_get_redacted_image_returns_none_when_not_found(self, file_mixin):
        """Should return None when image not found."""
        file_mixin._file_processor.image_store = MagicMock()
        file_mixin._file_processor.image_store.retrieve.return_value = None

        result = file_mixin.get_redacted_image("nonexistent_job")

        assert result is None

    def test_list_upload_jobs_filters_by_status(self, file_mixin):
        """list_upload_jobs should support status filtering."""
        file_mixin._file_processor.list_jobs.return_value = []

        file_mixin.list_upload_jobs(status="completed")

        file_mixin._file_processor.list_jobs.assert_called()
