"""
Storage Memory Tests - Comprehensive Coverage
=============================================

Tests for chief_resident/storage/memory.py - memory storage and retrieval.

Key functionality tested:
- PHI validation helpers
- Memory dataclass
- MemoryStore operations
- Full-text search
- Context retrieval

Run with: pytest tests/test_storage_memory.py -v
"""

import pytest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from chief_resident.storage.memory import (
    Memory,
    SearchResult,
    MemoryStore,
    _contains_raw_phi,
    _validate_memory_fact,
)


# =============================================================================
# PHI VALIDATION TESTS
# =============================================================================

class TestContainsRawPhi:
    """Test _contains_raw_phi helper."""

    def test_detects_ssn_dashed(self):
        """Should detect SSN with dashes."""
        result = _contains_raw_phi("Patient SSN is 123-45-6789")
        assert result == "SSN"

    def test_detects_ssn_spaced(self):
        """Should detect SSN with spaces."""
        result = _contains_raw_phi("SSN: 123 45 6789")
        assert result == "SSN"

    def test_detects_email(self):
        """Should detect email addresses."""
        result = _contains_raw_phi("Contact: john.doe@example.com")
        assert result == "EMAIL"

    def test_detects_phone(self):
        """Should detect phone numbers."""
        result = _contains_raw_phi("Call me at (555) 123-4567")
        assert result == "PHONE"

        result = _contains_raw_phi("Phone: 555-123-4567")
        assert result == "PHONE"

    def test_detects_mrn(self):
        """Should detect MRN patterns."""
        result = _contains_raw_phi("MRN: 123456789")
        assert result == "MRN"

        result = _contains_raw_phi("Patient MRN#12345678")
        assert result == "MRN"

    def test_detects_credit_card(self):
        """Should detect credit card numbers."""
        result = _contains_raw_phi("Card: 4111-1111-1111-1111")
        assert result == "CREDIT_CARD"

    def test_returns_none_for_clean_text(self):
        """Should return None for text without PHI."""
        result = _contains_raw_phi("The patient [NAME_1] was seen today.")
        assert result is None

    def test_returns_none_for_tokens(self):
        """Should return None for tokenized PHI."""
        result = _contains_raw_phi("Patient [SSN_1] has token [NAME_1]")
        assert result is None


class TestValidateMemoryFact:
    """Test _validate_memory_fact helper."""

    def test_valid_fact_with_tokens(self):
        """Should accept valid facts with tokens."""
        # Should not raise
        _validate_memory_fact("[NAME_1] is allergic to penicillin")
        _validate_memory_fact("Patient prefers morning appointments")

    def test_empty_fact_raises(self):
        """Should raise for empty fact."""
        with pytest.raises(ValueError, match="cannot be empty"):
            _validate_memory_fact("")

    def test_whitespace_only_raises(self):
        """Should raise for whitespace-only fact."""
        with pytest.raises(ValueError, match="cannot be empty"):
            _validate_memory_fact("   \n\t  ")

    def test_raw_ssn_raises(self):
        """Should raise for raw SSN."""
        with pytest.raises(ValueError, match="contains raw SSN"):
            _validate_memory_fact("Patient SSN is 123-45-6789")

    def test_raw_email_raises(self):
        """Should raise for raw email."""
        with pytest.raises(ValueError, match="contains raw EMAIL"):
            _validate_memory_fact("Email patient at john@example.com")


# =============================================================================
# MEMORY DATACLASS TESTS
# =============================================================================

class TestMemoryDataclass:
    """Test Memory dataclass."""

    def test_create_memory(self):
        """Should create memory with required fields."""
        memory = Memory(
            id="mem-123",
            conversation_id="conv-456",
            entity_token="[NAME_1]",
            fact="[NAME_1] is allergic to penicillin",
            category="medical",
            confidence=0.9,
            source_message_id="msg-789",
        )

        assert memory.id == "mem-123"
        assert memory.entity_token == "[NAME_1]"
        assert memory.fact == "[NAME_1] is allergic to penicillin"
        assert memory.category == "medical"

    def test_to_dict(self):
        """Should convert to dict."""
        memory = Memory(
            id="mem-123",
            conversation_id="conv-456",
            entity_token="[NAME_1]",
            fact="Patient prefers email",
            category="preference",
            confidence=0.85,
            source_message_id=None,
        )

        data = memory.to_dict()

        assert data["id"] == "mem-123"
        assert data["entity_token"] == "[NAME_1]"
        assert data["category"] == "preference"
        assert "created_at" in data

    def test_default_created_at(self):
        """Should have default created_at timestamp."""
        memory = Memory(
            id="mem-1",
            conversation_id="conv-1",
            entity_token=None,
            fact="General fact",
            category="action",
            confidence=0.8,
            source_message_id=None,
        )

        assert memory.created_at is not None
        assert isinstance(memory.created_at, datetime)


# =============================================================================
# SEARCH RESULT TESTS
# =============================================================================

class TestSearchResult:
    """Test SearchResult dataclass."""

    def test_create_search_result(self):
        """Should create search result."""
        result = SearchResult(
            content="Patient discussed symptoms",
            conversation_id="conv-123",
            conversation_title="Follow-up Visit",
            role="user",
            relevance=0.95,
            created_at=datetime.now(timezone.utc),
        )

        assert result.content == "Patient discussed symptoms"
        assert result.relevance == 0.95
        assert result.role == "user"


# =============================================================================
# MEMORY STORE TESTS
# =============================================================================

class TestMemoryStore:
    """Test MemoryStore class."""

    @pytest.fixture
    def mock_db(self):
        """Create mock database."""
        db = MagicMock()
        db.fetchone.return_value = {"name": "messages_fts"}  # FTS exists
        db.fetchall.return_value = []
        db.execute.return_value = MagicMock(rowcount=1)
        db.conn = MagicMock()
        return db

    @pytest.fixture
    def store(self, mock_db):
        """Create MemoryStore with mock db."""
        return MemoryStore(mock_db)

    def test_init_checks_fts(self, mock_db):
        """Should check for FTS table on init."""
        store = MemoryStore(mock_db)
        mock_db.fetchone.assert_called()

    def test_add_memory(self, store, mock_db):
        """Should add memory to database."""
        memory = store.add_memory(
            conversation_id="conv-123",
            entity_token="[NAME_1]",
            fact="[NAME_1] prefers morning appointments",
            category="preference",
            confidence=0.9,
            source_message_id="msg-456",
        )

        mock_db.execute.assert_called()
        assert memory.conversation_id == "conv-123"
        assert memory.fact == "[NAME_1] prefers morning appointments"

    def test_add_memory_validates_phi(self, store):
        """Should validate fact doesn't contain raw PHI."""
        with pytest.raises(ValueError):
            store.add_memory(
                conversation_id="conv-123",
                entity_token=None,
                fact="Patient SSN is 123-45-6789",
                category="medical",
                confidence=0.9,
            )

    def test_get_memories(self, store, mock_db):
        """Should get memories with filters."""
        mock_db.fetchall.return_value = [
            {
                "id": "mem-1",
                "conversation_id": "conv-1",
                "entity_token": "[NAME_1]",
                "fact": "Allergic to penicillin",
                "category": "medical",
                "confidence": 0.9,
                "source_message_id": None,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        ]

        memories = store.get_memories(entity_token="[NAME_1]")

        assert len(memories) == 1
        assert memories[0].entity_token == "[NAME_1]"

    def test_get_memories_by_category(self, store, mock_db):
        """Should filter by category."""
        mock_db.fetchall.return_value = []

        memories = store.get_memories(category="medical")

        assert isinstance(memories, list)

    def test_search_messages(self, store, mock_db):
        """Should search messages."""
        mock_db.fetchall.return_value = []

        results = store.search_messages("symptoms")

        assert isinstance(results, list)

    def test_search_messages_empty_query(self, store, mock_db):
        """Should return empty for empty query."""
        results = store.search_messages("")
        assert results == []

    def test_get_recent_context(self, store, mock_db):
        """Should get recent context."""
        mock_db.fetchall.return_value = []

        context = store.get_recent_context(limit=10)

        assert isinstance(context, list)

    def test_delete_memory(self, store, mock_db):
        """Should delete memory by ID."""
        mock_db.execute.return_value.rowcount = 1

        result = store.delete_memory("mem-123")

        assert result is True

    def test_delete_nonexistent_memory(self, store, mock_db):
        """Should return False for nonexistent memory."""
        mock_db.execute.return_value.rowcount = 0

        result = store.delete_memory("nonexistent")

        assert result is False

    def test_count_memories(self, store, mock_db):
        """Should count total memories."""
        mock_db.fetchone.return_value = {"n": 42}

        count = store.count_memories()

        assert count == 42

    def test_get_memory_stats(self, store, mock_db):
        """Should get memory statistics."""
        mock_db.fetchone.return_value = {"n": 10}
        mock_db.fetchall.return_value = []

        stats = store.get_memory_stats()

        assert "total" in stats
        assert "by_category" in stats
        assert "top_entities" in stats


# =============================================================================
# MEMORY CATEGORIES TESTS
# =============================================================================

class TestMemoryCategories:
    """Test memory categorization."""

    @pytest.fixture
    def store(self):
        """Create store with mock db."""
        db = MagicMock()
        db.fetchone.return_value = {"name": "messages_fts"}
        db.conn = MagicMock()
        return MemoryStore(db)

    def test_medical_category(self, store):
        """Should accept medical category."""
        # Should not raise
        store.add_memory(
            conversation_id="conv-1",
            entity_token="[NAME_1]",
            fact="[NAME_1] has type 2 diabetes",
            category="medical",
            confidence=0.95,
        )

    def test_preference_category(self, store):
        """Should accept preference category."""
        store.add_memory(
            conversation_id="conv-1",
            entity_token="[NAME_1]",
            fact="[NAME_1] prefers email contact",
            category="preference",
            confidence=0.85,
        )

    def test_relationship_category(self, store):
        """Should accept relationship category."""
        store.add_memory(
            conversation_id="conv-1",
            entity_token="[NAME_1]",
            fact="[NAME_1] is [NAME_2]'s spouse",
            category="relationship",
            confidence=0.9,
        )

    def test_general_default_category(self, store):
        """Should default to general category."""
        memory = store.add_memory(
            conversation_id="conv-1",
            fact="General information about the visit",
            confidence=0.8,
        )

        assert memory.category == "general"
