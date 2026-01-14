"""
Storage Audit Tests - Comprehensive Coverage
============================================

Tests for chief_resident/storage/audit.py - hash-chained audit log.

Key functionality tested:
- Hash chain computation
- Audit log operations
- Log verification
- Specialized event logging
- Concurrent access safety
- Data integrity

HARDENED: Uses real SQLite database instead of mocks to verify actual behavior.

Run with: pytest tests/test_storage_audit.py -v
"""

import pytest
import hashlib
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

from chief_resident.storage.audit import AuditLog
from chief_resident.storage.database import Database
from chief_resident.types import AuditEventType


# =============================================================================
# FIXTURES - Real Database
# =============================================================================

@pytest.fixture
def temp_db_path():
    """Create temporary database path."""
    with tempfile.TemporaryDirectory() as td:
        yield Path(td) / "test_audit.db"


@pytest.fixture
def real_db(temp_db_path):
    """Create real SQLite database for testing."""
    db = Database(temp_db_path)
    db.connect()
    yield db
    db.close()


@pytest.fixture
def audit_log(real_db):
    """Create AuditLog with real database."""
    return AuditLog(real_db, session_id="test-session-123")


# =============================================================================
# INITIALIZATION TESTS
# =============================================================================

class TestAuditLogInit:
    """Test AuditLog initialization."""

    def test_hashes_session_id(self, real_db):
        """Should hash session ID for privacy."""
        log = AuditLog(real_db, session_id="my-secret-session")

        # Session ID should be hashed, not stored as-is
        assert log._session_id != "my-secret-session"
        assert len(log._session_id) == 16  # Truncated hash

    def test_session_hash_deterministic(self, real_db):
        """Same session ID should produce same hash."""
        log1 = AuditLog(real_db, session_id="session-123")
        log2 = AuditLog(real_db, session_id="session-123")

        assert log1._session_id == log2._session_id

    def test_different_sessions_different_hashes(self, real_db):
        """Different session IDs should produce different hashes."""
        log1 = AuditLog(real_db, session_id="session-1")
        log2 = AuditLog(real_db, session_id="session-2")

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
    """Test log entry creation with REAL database."""

    def test_log_creates_entry(self, audit_log, real_db):
        """Should create audit entry in database."""
        entry = audit_log.log(
            AuditEventType.PHI_DETECTED,
            {"detection_count": 5},
        )

        assert entry.sequence == 1
        assert entry.event_type == AuditEventType.PHI_DETECTED
        assert entry.prev_hash == "GENESIS"

        # HARDENED: Verify entry actually exists in database
        row = real_db.fetchone(
            "SELECT * FROM audit_log WHERE sequence = ?", (1,)
        )
        assert row is not None, "Entry not found in database!"
        assert row["event_type"] == "PHI_DETECTED"
        assert row["prev_hash"] == "GENESIS"

    def test_log_returns_entry_with_hash(self, audit_log):
        """Log should return entry with computed hash."""
        entry = audit_log.log(AuditEventType.PHI_DETECTED, {"count": 1})

        assert entry.entry_hash is not None
        assert len(entry.entry_hash) == 64  # SHA-256 hex

    def test_sequential_entries_chain_correctly(self, audit_log, real_db):
        """Multiple entries should form a valid hash chain."""
        entry1 = audit_log.log(AuditEventType.PHI_DETECTED, {"count": 1})
        entry2 = audit_log.log(AuditEventType.PHI_REDACTED, {"count": 2})
        entry3 = audit_log.log(AuditEventType.PHI_RESTORED, {"count": 3})

        # Verify chain links
        assert entry1.prev_hash == "GENESIS"
        assert entry2.prev_hash == entry1.entry_hash
        assert entry3.prev_hash == entry2.entry_hash

        # Verify in database
        rows = real_db.fetchall("SELECT * FROM audit_log ORDER BY sequence")
        assert len(rows) == 3
        assert rows[0]["prev_hash"] == "GENESIS"
        assert rows[1]["prev_hash"] == rows[0]["entry_hash"]
        assert rows[2]["prev_hash"] == rows[1]["entry_hash"]


# =============================================================================
# SPECIALIZED LOG METHODS TESTS
# =============================================================================

class TestSpecializedLogMethods:
    """Test specialized logging methods with REAL database."""

    def test_log_detection(self, audit_log, real_db):
        """Should log PHI detection with hash."""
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

        # HARDENED: Verify data persisted correctly
        row = real_db.fetchone("SELECT data FROM audit_log WHERE sequence = 1")
        assert row is not None
        import json
        stored_data = json.loads(row["data"])
        assert stored_data["detection_count"] == 1

    def test_log_detection_hashes_input(self, audit_log, real_db):
        """Should hash input text, not store raw PHI."""
        entry = audit_log.log_detection(
            input_text="Sensitive PHI text with SSN 123-45-6789",
            spans=[],
            processing_time_ms=10.0,
        )

        # Should have hash, not raw text
        assert "input_hash" in entry.data
        assert "Sensitive PHI text" not in str(entry.data)
        assert "123-45-6789" not in str(entry.data)

        # HARDENED: Verify PHI not stored in database
        row = real_db.fetchone("SELECT data FROM audit_log WHERE sequence = 1")
        assert "123-45-6789" not in row["data"], "PHI leaked to audit log!"

    def test_log_redaction(self, audit_log, real_db):
        """Should log PHI redaction."""
        entry = audit_log.log_redaction(
            input_text="Patient John Smith",
            output_text="Patient [NAME_1]",
            tokens=["[NAME_1]"],
        )

        assert entry.event_type == AuditEventType.PHI_REDACTED
        assert "input_hash" in entry.data
        assert "output_hash" in entry.data
        assert entry.data["tokens_assigned"] == ["[NAME_1]"]

        # HARDENED: Verify stored in database
        row = real_db.fetchone("SELECT * FROM audit_log WHERE sequence = 1")
        assert row["event_type"] == "PHI_REDACTED"

    def test_log_restoration(self, audit_log):
        """Should log PHI restoration."""
        entry = audit_log.log_restoration(
            tokens_restored=["[NAME_1]", "[SSN_1]"],
            unknown_tokens=["[UNKNOWN_1]"],
        )

        assert entry.event_type == AuditEventType.PHI_RESTORED
        assert entry.data["restoration_count"] == 2
        assert len(entry.data["unknown_tokens"]) == 1

    def test_log_error(self, audit_log, real_db):
        """Should log error with component info."""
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

        # HARDENED: Verify persisted
        row = real_db.fetchone("SELECT * FROM audit_log WHERE event_type = 'ERROR'")
        assert row is not None

    def test_log_error_with_phi_exposure(self, audit_log):
        """Should flag PHI exposure in errors."""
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
    """Test audit log verification with REAL database."""

    def test_verify_empty_log(self, audit_log):
        """Empty log should verify successfully."""
        is_valid, error = audit_log.verify_chain()

        assert is_valid is True
        assert error is None

    def test_verify_single_entry(self, audit_log):
        """Single entry with GENESIS prev_hash should verify."""
        # Create a real entry
        audit_log.log(AuditEventType.PHI_DETECTED, {"count": 1})

        is_valid, error = audit_log.verify_chain()

        assert is_valid is True
        assert error is None

    def test_verify_multiple_entries(self, audit_log):
        """Multiple valid entries should verify."""
        audit_log.log(AuditEventType.PHI_DETECTED, {"count": 1})
        audit_log.log(AuditEventType.PHI_REDACTED, {"count": 2})
        audit_log.log(AuditEventType.PHI_RESTORED, {"count": 3})

        is_valid, error = audit_log.verify_chain()

        assert is_valid is True
        assert error is None

    def test_verify_detects_tampering(self, audit_log, real_db):
        """Should detect tampered data."""
        # Create a real entry
        audit_log.log(AuditEventType.PHI_DETECTED, {"count": 1})

        # TAMPER with the entry_hash directly in database
        real_db.execute(
            "UPDATE audit_log SET entry_hash = ? WHERE sequence = 1",
            ("TAMPERED_HASH_VALUE",)
        )

        is_valid, error = audit_log.verify_chain()

        assert is_valid is False
        assert error is not None
        assert "mismatch" in error.lower()

    def test_verify_detects_data_tampering(self, audit_log, real_db):
        """Should detect if data field is modified."""
        audit_log.log(AuditEventType.PHI_DETECTED, {"count": 1})

        # TAMPER with the data field
        real_db.execute(
            "UPDATE audit_log SET data = ? WHERE sequence = 1",
            ('{"count":999}',)  # Changed from 1 to 999
        )

        is_valid, error = audit_log.verify_chain()

        assert is_valid is False, "Tampering should be detected!"

    def test_verify_detects_chain_break(self, audit_log, real_db):
        """Should detect broken hash chain."""
        audit_log.log(AuditEventType.PHI_DETECTED, {"count": 1})
        audit_log.log(AuditEventType.PHI_REDACTED, {"count": 2})

        # TAMPER: break the chain by changing prev_hash of second entry
        real_db.execute(
            "UPDATE audit_log SET prev_hash = ? WHERE sequence = 2",
            ("WRONG_PREVIOUS_HASH",)
        )

        is_valid, error = audit_log.verify_chain()

        assert is_valid is False
        assert "chain broken" in error.lower() or "mismatch" in error.lower()

    def test_verify_detects_sequence_gap(self, audit_log, real_db):
        """Should detect gaps in sequence."""
        audit_log.log(AuditEventType.PHI_DETECTED, {"count": 1})
        audit_log.log(AuditEventType.PHI_REDACTED, {"count": 2})

        # TAMPER: delete middle entry to create gap
        # (Update sequence 2 to be sequence 3)
        real_db.execute(
            "UPDATE audit_log SET sequence = 3 WHERE sequence = 2"
        )

        is_valid, error = audit_log.verify_chain()

        assert is_valid is False
        # The verification might detect this as a gap or as a hash mismatch
        # (since the prev_hash won't match correctly after reordering)
        assert "gap" in error.lower() or "mismatch" in error.lower()


# =============================================================================
# QUERY TESTS
# =============================================================================

class TestQueries:
    """Test audit log queries with REAL database."""

    def test_get_entries(self, audit_log):
        """Should retrieve entries."""
        # Create some entries
        audit_log.log(AuditEventType.PHI_DETECTED, {"count": 1})
        audit_log.log(AuditEventType.PHI_REDACTED, {"count": 2})

        entries = audit_log.get_entries(limit=100)

        assert isinstance(entries, list)
        assert len(entries) == 2

    def test_get_entries_with_event_type(self, audit_log):
        """Should filter by event type."""
        audit_log.log(AuditEventType.PHI_DETECTED, {"count": 1})
        audit_log.log(AuditEventType.PHI_REDACTED, {"count": 2})
        audit_log.log(AuditEventType.PHI_DETECTED, {"count": 3})

        entries = audit_log.get_entries(event_type=AuditEventType.PHI_DETECTED)

        assert len(entries) == 2
        assert all(e.event_type == AuditEventType.PHI_DETECTED for e in entries)

    def test_get_entries_with_limit(self, audit_log):
        """Should respect limit parameter."""
        for i in range(10):
            audit_log.log(AuditEventType.PHI_DETECTED, {"count": i})

        entries = audit_log.get_entries(limit=3)

        assert len(entries) == 3

    def test_get_entries_returns_newest_first(self, audit_log):
        """Should return entries in descending order (newest first)."""
        audit_log.log(AuditEventType.PHI_DETECTED, {"count": 1})
        audit_log.log(AuditEventType.PHI_DETECTED, {"count": 2})
        audit_log.log(AuditEventType.PHI_DETECTED, {"count": 3})

        entries = audit_log.get_entries()

        # Newest (highest sequence) should be first
        assert entries[0].sequence == 3
        assert entries[1].sequence == 2
        assert entries[2].sequence == 1

    def test_count(self, audit_log):
        """Should count total entries."""
        assert audit_log.count() == 0

        audit_log.log(AuditEventType.PHI_DETECTED, {"count": 1})
        assert audit_log.count() == 1

        audit_log.log(AuditEventType.PHI_DETECTED, {"count": 2})
        assert audit_log.count() == 2


# =============================================================================
# SIZE AND RETENTION TESTS
# =============================================================================

class TestSizeAndRetention:
    """Test size and retention methods with REAL database."""

    def test_size_bytes(self, audit_log):
        """Should estimate size in bytes."""
        # Empty log
        assert audit_log.size_bytes() == 0

        # Add entries
        for i in range(10):
            audit_log.log(AuditEventType.PHI_DETECTED, {"count": i})

        size = audit_log.size_bytes()
        assert size == 10 * 500  # 500 bytes per entry estimate

    def test_get_oldest_timestamp(self, audit_log):
        """Should get oldest timestamp."""
        audit_log.log(AuditEventType.PHI_DETECTED, {"count": 1})

        oldest = audit_log.get_oldest_timestamp()

        assert oldest is not None
        assert isinstance(oldest, datetime)

    def test_get_oldest_timestamp_empty_log(self, audit_log):
        """Should return None for empty log."""
        oldest = audit_log.get_oldest_timestamp()
        assert oldest is None

    def test_get_retention_status(self, audit_log):
        """Should get retention status."""
        # Add some entries
        audit_log.log(AuditEventType.PHI_DETECTED, {"count": 1})
        audit_log.log(AuditEventType.PHI_REDACTED, {"count": 2})

        status = audit_log.get_retention_status(retention_days=365)

        assert "total_entries" in status
        assert status["total_entries"] == 2
        assert "oldest_entry" in status
        assert "entries_past_retention" in status
        assert "retention_days" in status
        assert status["retention_days"] == 365

    def test_get_retention_status_empty_log(self, audit_log):
        """Should handle empty log."""
        status = audit_log.get_retention_status()

        assert status["total_entries"] == 0
        assert status["oldest_entry"] is None


# =============================================================================
# CONCURRENCY TESTS - NEW
# =============================================================================

class TestConcurrency:
    """Test thread-safe audit logging."""

    def test_concurrent_logging_no_duplicates(self, real_db):
        """Concurrent logs should not create duplicate sequences."""
        audit_log = AuditLog(real_db, session_id="concurrent-test")
        errors = []

        def log_entries(thread_id):
            try:
                for i in range(5):
                    audit_log.log(
                        AuditEventType.PHI_DETECTED,
                        {"thread": thread_id, "iteration": i}
                    )
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=log_entries, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Concurrent logging errors: {errors}"

        # Should have exactly 20 entries (4 threads × 5 entries)
        assert audit_log.count() == 20

        # All sequences should be unique
        rows = real_db.fetchall("SELECT sequence FROM audit_log")
        sequences = [r["sequence"] for r in rows]
        assert len(sequences) == len(set(sequences)), "Duplicate sequences found!"

    def test_concurrent_logging_chain_valid(self, real_db):
        """Hash chain should be valid after concurrent writes."""
        audit_log = AuditLog(real_db, session_id="chain-test")

        def log_entries(thread_id):
            for i in range(3):
                audit_log.log(
                    AuditEventType.PHI_DETECTED,
                    {"thread": thread_id, "iteration": i}
                )

        threads = [threading.Thread(target=log_entries, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Chain should still be valid despite concurrent writes
        is_valid, error = audit_log.verify_chain()
        assert is_valid, f"Chain invalid after concurrent writes: {error}"
