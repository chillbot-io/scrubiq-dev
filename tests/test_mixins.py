"""
Tests for ChiefResident mixins.

These mixins provide modular functionality for the main ChiefResident class.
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
        from chief_resident.mixins.token import TokenMixin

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
        from chief_resident.mixins.file import FileMixin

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
        from chief_resident.mixins.llm import LLMMixin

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
        from chief_resident.mixins.conversation import ConversationMixin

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

        with patch('chief_resident.storage.TokenStore'):
            with patch('chief_resident.pipeline.entity_graph.EntityGraph'):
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

        with patch('chief_resident.storage.TokenStore'):
            with patch('chief_resident.pipeline.entity_graph.EntityGraph'):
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
        from chief_resident.mixins.chat import ChatMixin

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

        assert "error" in result.__dict__ or result.error is not None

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
        from chief_resident.mixins.conversation import ConversationMixin
        from chief_resident.mixins.token import TokenMixin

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
        from chief_resident.mixins.token import TokenMixin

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
        from chief_resident.mixins.file import FileMixin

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
        from chief_resident.mixins.conversation import ConversationMixin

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
        from chief_resident.mixins.chat import ChatMixin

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
