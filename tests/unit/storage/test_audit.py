"""
Chief Resident - Audit Log Unit Tests
======================================

Tests for hash-chained audit log functionality.
Security-critical: Audit integrity is required for HIPAA compliance.
"""

import json
import hashlib
import pytest
from datetime import datetime, timedelta
from unittest.mock import Mock, MagicMock, patch


class TestAuditLogCreation:
    """Tests for audit log initialization."""
    
    @pytest.fixture
    def mock_db(self):
        """Create a mock database."""
        db = Mock()
        db.fetchone = Mock(return_value=None)
        db.fetchall = Mock(return_value=[])
        db.conn = Mock()
        db.conn.execute = Mock()
        db.transaction = MagicMock()
        return db
    
    @pytest.fixture
    def audit_log(self, mock_db):
        """Create an AuditLog instance."""
        from chief_resident.storage.audit import AuditLog
        return AuditLog(mock_db, "test_session_123")
    
    def test_audit_log_creation(self, audit_log):
        """Audit log should initialize correctly."""
        assert audit_log._session_id == "test_session_123"


class TestHashComputation:
    """Tests for audit entry hash computation."""
    
    @pytest.fixture
    def mock_db(self):
        db = Mock()
        db.fetchone = Mock(return_value=None)
        db.fetchall = Mock(return_value=[])
        db.conn = Mock()
        db.conn.execute = Mock()
        db.transaction = MagicMock()
        return db
    
    @pytest.fixture
    def audit_log(self, mock_db):
        from chief_resident.storage.audit import AuditLog
        return AuditLog(mock_db, "test_session")
    
    def test_hash_computation_deterministic(self, audit_log):
        """Same inputs should produce same hash."""
        hash1 = audit_log._compute_hash(
            sequence=1,
            event_type="PHI_DETECTED",
            timestamp="2025-01-01T00:00:00Z",
            data_json='{"count":5}',
            prev_hash="GENESIS"
        )
        
        hash2 = audit_log._compute_hash(
            sequence=1,
            event_type="PHI_DETECTED",
            timestamp="2025-01-01T00:00:00Z",
            data_json='{"count":5}',
            prev_hash="GENESIS"
        )
        
        assert hash1 == hash2
    
    def test_hash_changes_with_sequence(self, audit_log):
        """Different sequence should produce different hash."""
        hash1 = audit_log._compute_hash(1, "EVENT", "2025-01-01T00:00:00Z", "{}", "GENESIS")
        hash2 = audit_log._compute_hash(2, "EVENT", "2025-01-01T00:00:00Z", "{}", "GENESIS")
        
        assert hash1 != hash2
    
    def test_hash_changes_with_data(self, audit_log):
        """Different data should produce different hash."""
        hash1 = audit_log._compute_hash(1, "EVENT", "2025-01-01T00:00:00Z", '{"a":1}', "GENESIS")
        hash2 = audit_log._compute_hash(1, "EVENT", "2025-01-01T00:00:00Z", '{"a":2}', "GENESIS")
        
        assert hash1 != hash2
    
    def test_hash_changes_with_prev_hash(self, audit_log):
        """Different prev_hash should produce different hash (chain integrity)."""
        hash1 = audit_log._compute_hash(1, "EVENT", "2025-01-01T00:00:00Z", "{}", "GENESIS")
        hash2 = audit_log._compute_hash(1, "EVENT", "2025-01-01T00:00:00Z", "{}", "abc123")
        
        assert hash1 != hash2
    
    def test_hash_is_sha256(self, audit_log):
        """Hash should be SHA-256 format."""
        hash_value = audit_log._compute_hash(1, "EVENT", "2025-01-01T00:00:00Z", "{}", "GENESIS")
        
        # SHA-256 produces 64 hex characters
        assert len(hash_value) == 64
        assert all(c in '0123456789abcdef' for c in hash_value)


class TestLogging:
    """Tests for audit event logging."""
    
    @pytest.fixture
    def mock_db(self):
        db = Mock()
        db.fetchone = Mock(side_effect=[
            {"max_seq": 0},  # For _get_next_sequence
            None,  # For _get_last_hash (no previous entries)
        ])
        db.fetchall = Mock(return_value=[])
        db.conn = Mock()
        db.conn.execute = Mock()
        
        # Make transaction context manager work
        db.transaction = MagicMock()
        db.transaction.return_value.__enter__ = Mock()
        db.transaction.return_value.__exit__ = Mock(return_value=False)
        return db
    
    @pytest.fixture
    def audit_log(self, mock_db):
        from chief_resident.storage.audit import AuditLog
        return AuditLog(mock_db, "test_session")
    
    def test_log_event(self, audit_log, mock_db):
        """Logging should create entry with correct fields."""
        from chief_resident.types import AuditEventType
        
        # Reset side_effect for this test
        mock_db.fetchone = Mock(side_effect=[
            {"max_seq": 0},  # _get_next_sequence
            None,  # _get_last_hash
        ])
        
        entry = audit_log.log(AuditEventType.PHI_DETECTED, {"count": 5})
        
        assert entry.sequence == 1
        assert entry.event_type == AuditEventType.PHI_DETECTED
        assert entry.session_id == "test_session"
        assert entry.data == {"count": 5}
        assert entry.prev_hash == "GENESIS"
        assert len(entry.entry_hash) == 64
    
    def test_log_detection(self, audit_log, mock_db):
        """log_detection should record PHI detection event."""
        from chief_resident.types import Span, Tier
        
        mock_db.fetchone = Mock(side_effect=[
            {"max_seq": 0},
            None,
        ])
        
        spans = [
            Span(start=0, end=10, text="John Smith", entity_type="NAME",
                 confidence=0.9, detector="pattern", tier=Tier.PATTERN),
        ]
        
        entry = audit_log.log_detection(
            input_text="Patient John Smith",
            spans=spans,
            processing_time_ms=50.5
        )
        
        assert entry.data["detection_count"] == 1
        assert "NAME" in entry.data["entity_types"]
        assert entry.data["processing_time_ms"] == 50.5
    
    def test_log_redaction(self, audit_log, mock_db):
        """log_redaction should record redaction event."""
        mock_db.fetchone = Mock(side_effect=[
            {"max_seq": 0},
            None,
        ])
        
        entry = audit_log.log_redaction(
            input_text="Patient John Smith",
            output_text="Patient [NAME_1]",
            tokens=["NAME_1"]
        )
        
        assert entry.data["token_count"] == 1
        assert "NAME_1" in entry.data["tokens_assigned"]
        # Verify input_hash is present (not the actual text)
        assert "input_hash" in entry.data
        assert len(entry.data["input_hash"]) == 32  # 128-bit hash (32 hex chars)
    
    def test_log_restoration(self, audit_log, mock_db):
        """log_restoration should record restoration event."""
        mock_db.fetchone = Mock(side_effect=[
            {"max_seq": 0},
            None,
        ])
        
        entry = audit_log.log_restoration(
            tokens_restored=["NAME_1", "SSN_1"],
            unknown_tokens=["FAKE_1"]
        )
        
        assert entry.data["restoration_count"] == 2
        assert "NAME_1" in entry.data["tokens_restored"]
        assert "FAKE_1" in entry.data["unknown_tokens"]
    
    def test_log_error(self, audit_log, mock_db):
        """log_error should record error event without PHI."""
        mock_db.fetchone = Mock(side_effect=[
            {"max_seq": 0},
            None,
        ])
        
        entry = audit_log.log_error(
            error_type="ValidationError",
            component="detector",
            message="Invalid input format",
            phi_exposed=False
        )
        
        assert entry.data["error_type"] == "ValidationError"
        assert entry.data["component"] == "detector"
        assert entry.data["phi_exposed"] is False


class TestChainVerification:
    """Tests for hash chain integrity verification."""
    
    @pytest.fixture
    def mock_db(self):
        db = Mock()
        db.fetchone = Mock(return_value=None)
        db.fetchall = Mock(return_value=[])
        db.conn = Mock()
        db.conn.execute = Mock()
        db.transaction = MagicMock()
        return db
    
    @pytest.fixture
    def audit_log(self, mock_db):
        from chief_resident.storage.audit import AuditLog
        return AuditLog(mock_db, "test_session")
    
    def test_empty_chain_valid(self, audit_log, mock_db):
        """Empty audit log should verify as valid."""
        mock_db.fetchall = Mock(return_value=[])
        
        valid, error = audit_log.verify_chain()
        
        assert valid is True
        assert error is None
    
    def test_valid_chain_passes(self, audit_log, mock_db):
        """Valid hash chain should pass verification."""
        # Create valid chain
        hash1 = audit_log._compute_hash(1, "EVENT", "2025-01-01T00:00:00Z", "{}", "GENESIS")
        hash2 = audit_log._compute_hash(2, "EVENT", "2025-01-01T00:00:01Z", "{}", hash1)
        
        mock_db.fetchall = Mock(return_value=[
            {
                "sequence": 1,
                "event_type": "EVENT",
                "timestamp": "2025-01-01T00:00:00Z",
                "data": "{}",
                "prev_hash": "GENESIS",
                "entry_hash": hash1,
            },
            {
                "sequence": 2,
                "event_type": "EVENT",
                "timestamp": "2025-01-01T00:00:01Z",
                "data": "{}",
                "prev_hash": hash1,
                "entry_hash": hash2,
            },
        ])
        
        valid, error = audit_log.verify_chain()
        
        assert valid is True
        assert error is None
    
    def test_broken_prev_hash_detected(self, audit_log, mock_db):
        """Broken prev_hash link should be detected."""
        hash1 = audit_log._compute_hash(1, "EVENT", "2025-01-01T00:00:00Z", "{}", "GENESIS")
        hash2 = audit_log._compute_hash(2, "EVENT", "2025-01-01T00:00:01Z", "{}", hash1)
        
        mock_db.fetchall = Mock(return_value=[
            {
                "sequence": 1,
                "event_type": "EVENT",
                "timestamp": "2025-01-01T00:00:00Z",
                "data": "{}",
                "prev_hash": "GENESIS",
                "entry_hash": hash1,
            },
            {
                "sequence": 2,
                "event_type": "EVENT",
                "timestamp": "2025-01-01T00:00:01Z",
                "data": "{}",
                "prev_hash": "WRONG_HASH",  # Broken link
                "entry_hash": hash2,
            },
        ])
        
        valid, error = audit_log.verify_chain()
        
        assert valid is False
        assert "prev_hash mismatch" in error
    
    def test_tampered_entry_hash_detected(self, audit_log, mock_db):
        """Tampered entry_hash should be detected."""
        hash1 = audit_log._compute_hash(1, "EVENT", "2025-01-01T00:00:00Z", "{}", "GENESIS")
        
        mock_db.fetchall = Mock(return_value=[
            {
                "sequence": 1,
                "event_type": "EVENT",
                "timestamp": "2025-01-01T00:00:00Z",
                "data": "{}",
                "prev_hash": "GENESIS",
                "entry_hash": "tampered_hash_value_12345678901234567890123456",  # Wrong hash
            },
        ])
        
        valid, error = audit_log.verify_chain()
        
        assert valid is False
        assert "Hash mismatch" in error
    
    def test_sequence_gap_detected(self, audit_log, mock_db):
        """Sequence gaps should be detected."""
        hash1 = audit_log._compute_hash(1, "EVENT", "2025-01-01T00:00:00Z", "{}", "GENESIS")
        hash3 = audit_log._compute_hash(3, "EVENT", "2025-01-01T00:00:01Z", "{}", hash1)  # Skip 2
        
        mock_db.fetchall = Mock(return_value=[
            {
                "sequence": 1,
                "event_type": "EVENT",
                "timestamp": "2025-01-01T00:00:00Z",
                "data": "{}",
                "prev_hash": "GENESIS",
                "entry_hash": hash1,
            },
            {
                "sequence": 3,  # Gap - sequence 2 is missing
                "event_type": "EVENT",
                "timestamp": "2025-01-01T00:00:01Z",
                "data": "{}",
                "prev_hash": hash1,
                "entry_hash": hash3,
            },
        ])
        
        valid, error = audit_log.verify_chain()
        
        assert valid is False
        assert "gap" in error.lower()


class TestEntryRetrieval:
    """Tests for audit entry retrieval."""
    
    @pytest.fixture
    def mock_db(self):
        db = Mock()
        db.fetchone = Mock(return_value=None)
        db.fetchall = Mock(return_value=[])
        db.conn = Mock()
        db.conn.execute = Mock()
        db.transaction = MagicMock()
        return db
    
    @pytest.fixture
    def audit_log(self, mock_db):
        from chief_resident.storage.audit import AuditLog
        return AuditLog(mock_db, "test_session")
    
    def test_get_entries_returns_list(self, audit_log, mock_db):
        """get_entries should return list of AuditEntry."""
        mock_db.fetchall = Mock(return_value=[
            {
                "sequence": 1,
                "event_type": "PHI_DETECTED",
                "timestamp": "2025-01-01T00:00:00Z",
                "session_id": "test_session",
                "data": '{"count": 5}',
                "prev_hash": "GENESIS",
                "entry_hash": "abc123" + "0" * 58,
            },
        ])
        
        entries = audit_log.get_entries(limit=10)
        
        assert len(entries) == 1
        assert entries[0].sequence == 1
    
    def test_get_entries_with_filter(self, audit_log, mock_db):
        """get_entries should support event_type filter."""
        from chief_resident.types import AuditEventType
        
        mock_db.fetchall = Mock(return_value=[])
        
        entries = audit_log.get_entries(event_type=AuditEventType.PHI_DETECTED)
        
        # Verify filter was applied (check the SQL call)
        call_args = mock_db.fetchall.call_args
        assert "event_type" in call_args[0][0]


class TestRetentionAndExport:
    """Tests for audit retention and export functionality."""
    
    @pytest.fixture
    def mock_db(self):
        db = Mock()
        db.fetchone = Mock(return_value=None)
        db.fetchall = Mock(return_value=[])
        db.conn = Mock()
        db.conn.execute = Mock()
        db.transaction = MagicMock()
        return db
    
    @pytest.fixture
    def audit_log(self, mock_db):
        from chief_resident.storage.audit import AuditLog
        return AuditLog(mock_db, "test_session")
    
    def test_count(self, audit_log, mock_db):
        """count should return total entries."""
        mock_db.fetchone = Mock(return_value={"n": 42})
        
        count = audit_log.count()
        
        assert count == 42
    
    def test_export_entries_jsonl(self, audit_log, mock_db):
        """export_entries should produce JSON Lines format."""
        mock_db.fetchall = Mock(return_value=[
            {
                "sequence": 1,
                "event_type": "PHI_DETECTED",
                "timestamp": "2025-01-01T00:00:00Z",
                "session_id": "test_session",
                "data": '{"count": 5}',
                "prev_hash": "GENESIS",
                "entry_hash": "abc123" + "0" * 58,
            },
        ])
        
        before = datetime(2025, 12, 31)
        result = audit_log.export_entries(before=before, format="jsonl")
        
        # Should be valid JSON on each line
        for line in result.strip().split("\n"):
            if line:
                data = json.loads(line)
                assert "sequence" in data
    
    def test_export_invalid_format_raises(self, audit_log, mock_db):
        """export_entries with invalid format should raise."""
        with pytest.raises(ValueError, match="Unknown format"):
            audit_log.export_entries(before=datetime.now(), format="invalid_format")
    
    def test_get_retention_status(self, audit_log, mock_db):
        """get_retention_status should return status dict."""
        mock_db.fetchone = Mock(side_effect=[
            {"timestamp": "2019-01-01T00:00:00Z"},  # oldest entry
            {"n": 5},  # past retention count
        ])
        # Need separate mock for count
        original_count = audit_log.count
        audit_log.count = Mock(return_value=100)
        
        status = audit_log.get_retention_status(retention_days=2190)
        
        assert "total_entries" in status
        assert "oldest_entry" in status
        assert "entries_past_retention" in status
        assert "retention_days" in status
        
        # Restore
        audit_log.count = original_count


class TestSecurityProperties:
    """Tests for security properties of audit log."""
    
    @pytest.fixture
    def mock_db(self):
        db = Mock()
        db.fetchone = Mock(return_value=None)
        db.fetchall = Mock(return_value=[])
        db.conn = Mock()
        db.conn.execute = Mock()
        db.transaction = MagicMock()
        return db
    
    @pytest.fixture
    def audit_log(self, mock_db):
        from chief_resident.storage.audit import AuditLog
        return AuditLog(mock_db, "test_session")
    
    def test_phi_not_stored_in_detection_log(self, audit_log, mock_db):
        """Detection log should only store hash, not actual PHI."""
        from chief_resident.types import Span, Tier
        
        mock_db.fetchone = Mock(side_effect=[
            {"max_seq": 0},
            None,
        ])
        
        spans = [
            Span(start=0, end=11, text="123-45-6789", entity_type="SSN",
                 confidence=0.99, detector="checksum", tier=Tier.CHECKSUM),
        ]
        
        entry = audit_log.log_detection(
            input_text="SSN: 123-45-6789",
            spans=spans,
            processing_time_ms=50.0
        )
        
        # The actual SSN should NOT be in the logged data
        data_str = json.dumps(entry.data)
        assert "123-45-6789" not in data_str
        assert "input_hash" in entry.data  # Should have hash instead
    
    def test_input_hash_is_128_bit(self, audit_log, mock_db):
        """Input hash should be 128-bit (32 hex chars) for collision resistance."""
        from chief_resident.types import Span, Tier
        
        mock_db.fetchone = Mock(side_effect=[
            {"max_seq": 0},
            None,
        ])
        
        spans = []
        entry = audit_log.log_detection("test", spans, 10.0)
        
        # M1 FIX: Should be 32 chars (128-bit) not 16 chars (64-bit)
        assert len(entry.data["input_hash"]) == 32
