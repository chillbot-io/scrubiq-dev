"""
Storage Audit Tests - Comprehensive Coverage
============================================

Tests for chief_resident/storage/audit.py - hash-chained audit log.

Key functionality tested:
- Hash chain computation
- Audit log operations
- Log verification
- Specialized event logging

Run with: pytest tests/test_storage_audit.py -v
"""

import pytest
import hashlib
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch
from contextlib import contextmanager

from chief_resident.storage.audit import AuditLog
from chief_resident.types import AuditEventType


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def mock_db():
    """Create mock database."""
    db = MagicMock()
    # Return dict with max_seq for sequence queries
    db.fetchone.return_value = {"max_seq": None, "entry_hash": None}
    db.fetchall.return_value = []
    db.conn = MagicMock()

    @contextmanager
    def mock_transaction():
        yield

    db.transaction = mock_transaction
    return db


@pytest.fixture
def audit_log(mock_db):
    """Create AuditLog with mock db."""
    return AuditLog(mock_db, session_id="test-session-123")


# =============================================================================
# INITIALIZATION TESTS
# =============================================================================

class TestAuditLogInit:
    """Test AuditLog initialization."""

    def test_hashes_session_id(self, mock_db):
        """Should hash session ID for privacy."""
        log = AuditLog(mock_db, session_id="my-secret-session")

        # Session ID should be hashed, not stored as-is
        assert log._session_id != "my-secret-session"
        assert len(log._session_id) == 16  # Truncated hash

    def test_session_hash_deterministic(self, mock_db):
        """Same session ID should produce same hash."""
        log1 = AuditLog(mock_db, session_id="session-123")
        log2 = AuditLog(mock_db, session_id="session-123")

        assert log1._session_id == log2._session_id

    def test_different_sessions_different_hashes(self, mock_db):
        """Different session IDs should produce different hashes."""
        log1 = AuditLog(mock_db, session_id="session-1")
        log2 = AuditLog(mock_db, session_id="session-2")

        assert log1._session_id != log2._session_id


# =============================================================================
# HASH COMPUTATION TESTS
# =============================================================================

class TestHashComputation:
    """Test hash computation."""

    def test_compute_hash_deterministic(self, audit_log):
        """Same inputs should produce same hash."""
        hash1 = audit_log._compute_hash(
            sequence=1,
            event_type="PHI_DETECTED",
            timestamp="2024-01-01T00:00:00Z",
            data_json='{"count":5}',
            prev_hash="GENESIS",
        )
        hash2 = audit_log._compute_hash(
            sequence=1,
            event_type="PHI_DETECTED",
            timestamp="2024-01-01T00:00:00Z",
            data_json='{"count":5}',
            prev_hash="GENESIS",
        )

        assert hash1 == hash2

    def test_compute_hash_changes_with_sequence(self, audit_log):
        """Different sequence should change hash."""
        hash1 = audit_log._compute_hash(1, "TEST", "ts", "{}", "prev")
        hash2 = audit_log._compute_hash(2, "TEST", "ts", "{}", "prev")

        assert hash1 != hash2

    def test_compute_hash_changes_with_data(self, audit_log):
        """Different data should change hash."""
        hash1 = audit_log._compute_hash(1, "TEST", "ts", '{"a":1}', "prev")
        hash2 = audit_log._compute_hash(1, "TEST", "ts", '{"a":2}', "prev")

        assert hash1 != hash2

    def test_compute_hash_changes_with_prev_hash(self, audit_log):
        """Different prev_hash should change hash."""
        hash1 = audit_log._compute_hash(1, "TEST", "ts", "{}", "hash1")
        hash2 = audit_log._compute_hash(1, "TEST", "ts", "{}", "hash2")

        assert hash1 != hash2


# =============================================================================
# LOG ENTRY TESTS
# =============================================================================

class TestLogEntry:
    """Test log entry creation."""

    def test_log_creates_entry(self, audit_log, mock_db):
        """Should create audit entry."""
        # Setup: first call for max_seq, second for last_hash
        mock_db.fetchone.side_effect = [
            {"max_seq": None},  # No max sequence -> sequence 1
            None,  # No last hash -> GENESIS
        ]

        entry = audit_log.log(
            AuditEventType.PHI_DETECTED,
            {"detection_count": 5},
        )

        assert entry.sequence == 1
        assert entry.event_type == AuditEventType.PHI_DETECTED
        assert entry.prev_hash == "GENESIS"
        mock_db.conn.execute.assert_called()

    def test_log_returns_entry_with_hash(self, audit_log, mock_db):
        """Log should return entry with computed hash."""
        mock_db.fetchone.side_effect = [
            {"max_seq": None},
            None,
        ]
        entry = audit_log.log(AuditEventType.PHI_DETECTED, {"count": 1})

        assert entry.entry_hash is not None
        assert len(entry.entry_hash) == 64  # SHA-256 hex


# =============================================================================
# SPECIALIZED LOG METHODS TESTS
# =============================================================================

class TestSpecializedLogMethods:
    """Test specialized logging methods."""

    def test_log_detection(self, audit_log, mock_db):
        """Should log PHI detection with hash."""
        mock_db.fetchone.side_effect = [{"max_seq": None}, None]
        mock_span = MagicMock()
        mock_span.entity_type = "NAME"
        mock_span.detector = "transformer"

        entry = audit_log.log_detection(
            input_text="Patient John Smith arrived",
            spans=[mock_span],
            processing_time_ms=45.5,
        )

        assert entry.event_type == AuditEventType.PHI_DETECTED
        assert "input_hash" in entry.data
        assert entry.data["detection_count"] == 1
        assert "NAME" in entry.data["entity_types"]

    def test_log_detection_hashes_input(self, audit_log, mock_db):
        """Should hash input text, not store raw."""
        mock_db.fetchone.side_effect = [{"max_seq": None}, None]
        entry = audit_log.log_detection(
            input_text="Sensitive PHI text",
            spans=[],
            processing_time_ms=10.0,
        )

        # Should have hash, not raw text
        assert "input_hash" in entry.data
        assert "Sensitive PHI text" not in str(entry.data)

    def test_log_redaction(self, audit_log, mock_db):
        """Should log PHI redaction."""
        mock_db.fetchone.side_effect = [{"max_seq": None}, None]
        entry = audit_log.log_redaction(
            input_text="Patient John Smith",
            output_text="Patient [NAME_1]",
            tokens=["[NAME_1]"],
        )

        assert entry.event_type == AuditEventType.PHI_REDACTED
        assert "input_hash" in entry.data
        assert "output_hash" in entry.data
        assert entry.data["tokens_assigned"] == ["[NAME_1]"]

    def test_log_restoration(self, audit_log, mock_db):
        """Should log PHI restoration."""
        mock_db.fetchone.side_effect = [{"max_seq": None}, None]
        entry = audit_log.log_restoration(
            tokens_restored=["[NAME_1]", "[SSN_1]"],
            unknown_tokens=["[UNKNOWN_1]"],
        )

        assert entry.event_type == AuditEventType.PHI_RESTORED
        assert entry.data["restoration_count"] == 2
        assert len(entry.data["unknown_tokens"]) == 1

    def test_log_error(self, audit_log, mock_db):
        """Should log error with component info."""
        mock_db.fetchone.side_effect = [{"max_seq": None}, None]
        entry = audit_log.log_error(
            error_type="ValidationError",
            component="detector.patterns",
            message="Invalid regex pattern",
            phi_exposed=False,
        )

        assert entry.event_type == AuditEventType.ERROR
        assert entry.data["error_type"] == "ValidationError"
        assert entry.data["component"] == "detector.patterns"
        assert entry.data["phi_exposed"] is False

    def test_log_error_with_phi_exposure(self, audit_log, mock_db):
        """Should flag PHI exposure in errors."""
        mock_db.fetchone.side_effect = [{"max_seq": None}, None]
        entry = audit_log.log_error(
            error_type="ProcessingError",
            component="processor",
            message="Failed to redact",
            phi_exposed=True,
        )

        assert entry.data["phi_exposed"] is True


# =============================================================================
# VERIFICATION TESTS
# =============================================================================

class TestVerification:
    """Test audit log verification."""

    def test_verify_empty_log(self, audit_log, mock_db):
        """Empty log should verify successfully."""
        mock_db.fetchall.return_value = []

        is_valid, error = audit_log.verify_chain()

        assert is_valid is True
        assert error is None

    def test_verify_single_entry(self, audit_log, mock_db):
        """Single entry with GENESIS prev_hash should verify."""
        entry_hash = audit_log._compute_hash(
            1, "PHI_DETECTED", "2024-01-01T00:00:00Z", '{"count":1}', "GENESIS"
        )

        mock_db.fetchall.return_value = [
            {
                "sequence": 1,
                "event_type": "PHI_DETECTED",
                "timestamp": "2024-01-01T00:00:00Z",
                "data": '{"count":1}',
                "prev_hash": "GENESIS",
                "entry_hash": entry_hash,
            }
        ]

        is_valid, error = audit_log.verify_chain()

        assert is_valid is True

    def test_verify_detects_tampering(self, audit_log, mock_db):
        """Should detect tampered data."""
        # Create entry with wrong hash
        mock_db.fetchall.return_value = [
            {
                "sequence": 1,
                "event_type": "PHI_DETECTED",
                "timestamp": "2024-01-01T00:00:00Z",
                "data": '{"count":1}',
                "prev_hash": "GENESIS",
                "entry_hash": "TAMPERED_HASH_VALUE",
            }
        ]

        is_valid, error = audit_log.verify_chain()

        assert is_valid is False
        assert error is not None

    def test_verify_detects_chain_break(self, audit_log, mock_db):
        """Should detect broken hash chain."""
        hash1 = audit_log._compute_hash(
            1, "TEST", "ts1", "{}", "GENESIS"
        )

        mock_db.fetchall.return_value = [
            {
                "sequence": 1,
                "event_type": "TEST",
                "timestamp": "ts1",
                "data": "{}",
                "prev_hash": "GENESIS",
                "entry_hash": hash1,
            },
            {
                "sequence": 2,
                "event_type": "TEST",
                "timestamp": "ts2",
                "data": "{}",
                "prev_hash": "WRONG_PREVIOUS_HASH",  # Chain broken
                "entry_hash": "some_hash",
            }
        ]

        is_valid, error = audit_log.verify_chain()

        assert is_valid is False

    def test_verify_detects_sequence_gap(self, audit_log, mock_db):
        """Should detect gaps in sequence."""
        hash1 = audit_log._compute_hash(
            1, "TEST", "ts1", "{}", "GENESIS"
        )

        mock_db.fetchall.return_value = [
            {
                "sequence": 1,
                "event_type": "TEST",
                "timestamp": "ts1",
                "data": "{}",
                "prev_hash": "GENESIS",
                "entry_hash": hash1,
            },
            {
                "sequence": 3,  # Gap - missing sequence 2
                "event_type": "TEST",
                "timestamp": "ts3",
                "data": "{}",
                "prev_hash": hash1,
                "entry_hash": "hash3",
            }
        ]

        is_valid, error = audit_log.verify_chain()

        assert is_valid is False


# =============================================================================
# QUERY TESTS
# =============================================================================

class TestQueries:
    """Test audit log queries."""

    def test_get_entries(self, audit_log, mock_db):
        """Should retrieve entries."""
        mock_db.fetchall.return_value = []

        entries = audit_log.get_entries(limit=100)

        assert isinstance(entries, list)

    def test_get_entries_with_event_type(self, audit_log, mock_db):
        """Should filter by event type."""
        mock_db.fetchall.return_value = []

        entries = audit_log.get_entries(event_type=AuditEventType.PHI_DETECTED)

        assert isinstance(entries, list)

    def test_get_entries_with_since(self, audit_log, mock_db):
        """Should filter by timestamp."""
        mock_db.fetchall.return_value = []

        since = datetime.now(timezone.utc)
        entries = audit_log.get_entries(since=since)

        assert isinstance(entries, list)

    def test_count(self, audit_log, mock_db):
        """Should count total entries."""
        mock_db.fetchone.return_value = {"n": 42}

        count = audit_log.count()

        assert count == 42


# =============================================================================
# SIZE AND RETENTION TESTS
# =============================================================================

class TestSizeAndRetention:
    """Test size and retention methods."""

    def test_size_bytes(self, audit_log, mock_db):
        """Should estimate size in bytes."""
        mock_db.fetchone.return_value = {"n": 100}

        size = audit_log.size_bytes()

        assert size == 100 * 500  # 500 bytes per entry estimate

    def test_get_oldest_timestamp(self, audit_log, mock_db):
        """Should get oldest timestamp."""
        mock_db.fetchone.return_value = {"timestamp": "2024-01-01T00:00:00Z"}

        oldest = audit_log.get_oldest_timestamp()

        assert oldest is not None
        assert isinstance(oldest, datetime)

    def test_get_oldest_timestamp_empty_log(self, audit_log, mock_db):
        """Should return None for empty log."""
        mock_db.fetchone.return_value = None

        oldest = audit_log.get_oldest_timestamp()

        assert oldest is None

    def test_get_retention_status(self, audit_log, mock_db):
        """Should get retention status."""
        # Order: oldest_timestamp -> past_retention -> count -> count (for size_bytes)
        mock_db.fetchone.side_effect = [
            {"timestamp": "2020-01-01T00:00:00Z"},  # get_oldest_timestamp
            {"n": 10},  # past retention count query
            {"n": 100},  # count() for total_entries
            {"n": 100},  # count() again via size_bytes
        ]

        status = audit_log.get_retention_status(retention_days=365)

        assert "total_entries" in status
        assert "oldest_entry" in status
        assert "entries_past_retention" in status
        assert "retention_days" in status

    def test_get_retention_status_empty_log(self, audit_log, mock_db):
        """Should handle empty log."""
        mock_db.fetchone.return_value = None  # No oldest timestamp

        status = audit_log.get_retention_status()

        assert status["total_entries"] == 0
        assert status["oldest_entry"] is None
