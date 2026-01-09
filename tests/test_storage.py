"""
Storage Tests - Tests for the data persistence layer (HARDENED).

Covers:
- Database connection, WAL mode, transactions, retry logic, keys storage
- TokenStore (encryption, retrieval, counter persistence, entries)
- AuditLog (hash chain verification, all log methods, filtering, export)
- ConversationStore (CRUD, messages, pagination)
- Thread safety across all storage components

CRITICAL ADDITIONS from original:
- ConversationStore tests (was COMPLETELY UNTESTED)
- AuditLog verify_chain() test (tamper detection)
- AuditLog log_detection/redaction/restoration/error methods
- AuditLog filtering and export
- Database WAL mode, foreign keys, retry logic
- Database keys storage/retrieval
- TokenStore get_entry() method
- TokenStore counter persistence across restarts
- Thread safety for audit and conversations
"""

import pytest
import tempfile
import os
import threading
import time
import json
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import List

from chief_resident.config import Config
from chief_resident.storage.database import Database
from chief_resident.storage.tokens import TokenStore, TOKEN_PREFIX
from chief_resident.storage.audit import AuditLog
from chief_resident.storage.conversations import ConversationStore, Conversation, Message
from chief_resident.crypto.keys import KeyManager
from chief_resident.types import AuditEventType


# =============================================================================
# DATABASE TESTS
# =============================================================================

class TestDatabase:
    """Test database operations."""
    
    @pytest.fixture
    def temp_db(self):
        """Create a temporary database."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)
        
        db = Database(db_path)
        db.connect()
        yield db
        
        db.close()
        if db_path.exists():
            os.unlink(db_path)
    
    def test_database_creation(self, temp_db):
        """Database should be created successfully."""
        assert temp_db is not None
        assert temp_db.conn is not None
        assert hasattr(temp_db, 'execute')
        assert hasattr(temp_db, 'fetchone')
        assert hasattr(temp_db, 'fetchall')
    
    def test_database_execute(self, temp_db):
        """Should be able to execute SQL."""
        cursor = temp_db.execute(
            "CREATE TABLE test (id INTEGER PRIMARY KEY, value TEXT)"
        )
        assert cursor is not None
        
        temp_db.execute("INSERT INTO test (value) VALUES ('verify')")
        row = temp_db.fetchone("SELECT value FROM test")
        assert row["value"] == "verify"
    
    def test_database_insert_and_fetch(self, temp_db):
        """Should be able to insert and fetch data."""
        temp_db.execute("CREATE TABLE test (id INTEGER PRIMARY KEY, value TEXT)")
        temp_db.execute("INSERT INTO test (value) VALUES (?)", ("test_value",))
        
        row = temp_db.fetchone("SELECT value FROM test WHERE id = 1")
        assert row["value"] == "test_value"
    
    def test_database_fetchall(self, temp_db):
        """fetchall should return all matching rows."""
        temp_db.execute("CREATE TABLE test (id INTEGER PRIMARY KEY, value TEXT)")
        temp_db.execute("INSERT INTO test (value) VALUES ('a')")
        temp_db.execute("INSERT INTO test (value) VALUES ('b')")
        temp_db.execute("INSERT INTO test (value) VALUES ('c')")
        
        rows = temp_db.fetchall("SELECT value FROM test ORDER BY value")
        assert len(rows) == 3
        assert [r["value"] for r in rows] == ["a", "b", "c"]
    
    def test_database_transaction(self, temp_db):
        """Transactions should work."""
        temp_db.execute("CREATE TABLE test (id INTEGER PRIMARY KEY, value TEXT)")
        
        with temp_db.transaction():
            temp_db.conn.execute("INSERT INTO test (value) VALUES ('a')")
            temp_db.conn.execute("INSERT INTO test (value) VALUES ('b')")
        
        rows = temp_db.fetchall("SELECT * FROM test")
        assert len(rows) == 2
    
    def test_database_transaction_rollback(self, temp_db):
        """Transaction should rollback on error."""
        temp_db.execute("CREATE TABLE test (id INTEGER PRIMARY KEY, value TEXT)")
        
        try:
            with temp_db.transaction():
                temp_db.conn.execute("INSERT INTO test (value) VALUES ('a')")
                raise ValueError("Simulated error")
        except ValueError:
            pass
        
        rows = temp_db.fetchall("SELECT * FROM test")
        assert len(rows) == 0, "Transaction should have rolled back"
    
    def test_database_close(self, temp_db):
        """Database should close cleanly."""
        temp_db.close()
        # Should not raise
    
    def test_wal_mode_enabled(self, temp_db):
        """WAL mode should be enabled."""
        row = temp_db.fetchone("PRAGMA journal_mode")
        assert row[0].lower() == "wal", "WAL mode should be enabled"
    
    def test_foreign_keys_enabled(self, temp_db):
        """Foreign keys should be enabled."""
        row = temp_db.fetchone("PRAGMA foreign_keys")
        assert row[0] == 1, "Foreign keys should be enabled"
    
    def test_schema_tables_created(self, temp_db):
        """Schema should create required tables."""
        tables = temp_db.fetchall(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
        table_names = {t["name"] for t in tables}
        
        required = {"conversations", "messages", "tokens", "audit_log", "keys", "auth_state"}
        assert required.issubset(table_names), f"Missing tables: {required - table_names}"


class TestDatabaseKeys:
    """Test database key storage."""
    
    @pytest.fixture
    def temp_db(self):
        """Create a temporary database."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)
        
        db = Database(db_path)
        db.connect()
        yield db
        
        db.close()
        if db_path.exists():
            os.unlink(db_path)
    
    def test_has_keys_false_initially(self, temp_db):
        """has_keys should return False initially."""
        assert temp_db.has_keys() is False
    
    def test_store_and_load_keys(self, temp_db):
        """Should store and load encryption keys."""
        salt = b"test_salt_16byte"
        encrypted_dek = b"encrypted_dek_data_here"
        scrypt_n = 32768
        
        temp_db.store_keys(salt, encrypted_dek, scrypt_n)
        
        assert temp_db.has_keys() is True
        
        loaded = temp_db.load_keys()
        assert loaded is not None
        assert loaded[0] == salt
        assert loaded[1] == encrypted_dek
        assert loaded[2] == scrypt_n
    
    def test_get_stored_scrypt_n(self, temp_db):
        """Should retrieve scrypt_n without loading full keys."""
        temp_db.store_keys(b"salt", b"dek", 65536)
        
        n = temp_db.get_stored_scrypt_n()
        assert n == 65536
    
    def test_get_stored_scrypt_n_no_keys(self, temp_db):
        """Should return None if no keys stored."""
        n = temp_db.get_stored_scrypt_n()
        assert n is None


# =============================================================================
# TOKEN STORE TESTS
# =============================================================================

class TestTokenStore:
    """Test encrypted token storage."""
    
    @pytest.fixture
    def token_store(self):
        """Create a token store with temporary database."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)
        
        db = Database(db_path)
        db.connect()
        
        keys = KeyManager(pin="642864")
        keys.generate_dek()
        
        store = TokenStore(db, keys, session_id="test_session")
        yield store
        
        keys.destroy()
        db.close()
        if db_path.exists():
            os.unlink(db_path)
    
    def test_get_or_create_new_token(self, token_store):
        """Should create a new token for new value."""
        token = token_store.get_or_create(
            value="John Smith",
            entity_type="NAME_PATIENT",
            safe_harbor_value="[PATIENT]"
        )
        
        assert token is not None
        assert isinstance(token, str)
        assert token.startswith("[")
        assert token.endswith("]")
        assert "PATIENT" in token
        
        retrieved = token_store.get(token)
        assert retrieved == "John Smith"
    
    def test_get_or_create_same_value_same_token(self, token_store):
        """Same value should return same token."""
        token1 = token_store.get_or_create(value="John Smith", entity_type="NAME_PATIENT")
        token2 = token_store.get_or_create(value="John Smith", entity_type="NAME_PATIENT")
        
        assert token1 == token2
    
    def test_get_or_create_case_insensitive(self, token_store):
        """Token lookup should be case-insensitive."""
        token1 = token_store.get_or_create(value="John Smith", entity_type="NAME_PATIENT")
        token2 = token_store.get_or_create(value="JOHN SMITH", entity_type="NAME_PATIENT")
        token3 = token_store.get_or_create(value="john smith", entity_type="NAME_PATIENT")
        
        assert token1 == token2 == token3
    
    def test_get_or_create_whitespace_normalized(self, token_store):
        """Whitespace should be normalized in lookup."""
        token1 = token_store.get_or_create(value="John Smith", entity_type="NAME_PATIENT")
        token2 = token_store.get_or_create(value="  John Smith  ", entity_type="NAME_PATIENT")
        
        assert token1 == token2
    
    def test_get_or_create_different_types_different_tokens(self, token_store):
        """Different entity types should get different tokens."""
        token1 = token_store.get_or_create(value="12345", entity_type="MRN")
        token2 = token_store.get_or_create(value="12345", entity_type="ACCOUNT_NUMBER")
        
        assert token1 != token2
    
    def test_get_token_value(self, token_store):
        """Should be able to retrieve original value."""
        token = token_store.get_or_create(
            value="John Smith",
            entity_type="NAME_PATIENT",
            safe_harbor_value="[PATIENT]"
        )
        
        value = token_store.get(token)
        assert value == "John Smith"
    
    def test_get_safe_harbor_value(self, token_store):
        """Should be able to retrieve safe harbor value."""
        token = token_store.get_or_create(
            value="John Smith",
            entity_type="NAME_PATIENT",
            safe_harbor_value="[PATIENT]"
        )
        
        value = token_store.get(token, use_safe_harbor=True)
        assert value == "[PATIENT]"
    
    def test_get_nonexistent_token(self, token_store):
        """Nonexistent token should return None."""
        value = token_store.get("[NONEXISTENT_999]")
        assert value is None
    
    def test_get_entry_full_data(self, token_store):
        """get_entry should return full TokenEntry."""
        token = token_store.get_or_create(
            value="John Smith",
            entity_type="NAME_PATIENT",
            safe_harbor_value="[PATIENT]"
        )
        
        entry = token_store.get_entry(token)
        
        assert entry is not None
        assert entry.token == token
        assert entry.entity_type == "NAME_PATIENT"
        assert entry.original_value == "John Smith"
        assert entry.safe_harbor_value == "[PATIENT]"
        assert entry.session_id == "test_session"
        assert entry.created_at is not None
    
    def test_list_tokens(self, token_store):
        """Should list all tokens in session."""
        token_store.get_or_create(value="John", entity_type="NAME")
        token_store.get_or_create(value="123", entity_type="SSN")
        
        tokens = token_store.list_tokens()
        assert len(tokens) == 2
    
    def test_get_name_token_mappings(self, token_store):
        """Should return NAME-type token mappings."""
        token_store.get_or_create(value="John Smith", entity_type="NAME_PATIENT")
        token_store.get_or_create(value="Dr. Jones", entity_type="NAME_PROVIDER")
        token_store.get_or_create(value="123-45-6789", entity_type="SSN")
        
        mappings = token_store.get_name_token_mappings()
        
        assert len(mappings) == 2  # Only NAME types
        for token, (value, etype) in mappings.items():
            assert "NAME" in etype
    
    def test_delete_token(self, token_store):
        """Should be able to delete a token."""
        token = token_store.get_or_create(value="John", entity_type="NAME")
        
        success = token_store.delete(token)
        assert success is True
        
        value = token_store.get(token)
        assert value is None
    
    def test_delete_nonexistent_token(self, token_store):
        """Deleting nonexistent token should return False."""
        success = token_store.delete("[NONEXISTENT_999]")
        assert success is False
    
    def test_count_tokens(self, token_store):
        """Should count tokens in session."""
        assert token_store.count() == 0
        
        token_store.get_or_create(value="a", entity_type="NAME")
        assert token_store.count() == 1
        
        token_store.get_or_create(value="b", entity_type="NAME")
        assert token_store.count() == 2
    
    def test_len_tokens(self, token_store):
        """len() should work on token store."""
        token_store.get_or_create(value="a", entity_type="NAME")
        token_store.get_or_create(value="b", entity_type="NAME")
        
        assert len(token_store) == 2
    
    def test_token_numbering(self, token_store):
        """Tokens should be numbered sequentially."""
        token1 = token_store.get_or_create(value="John", entity_type="NAME")
        token2 = token_store.get_or_create(value="Jane", entity_type="NAME")
        
        assert "_1]" in token1
        assert "_2]" in token2


class TestTokenStoreCounterPersistence:
    """Test token counter persistence across restarts."""
    
    def test_counter_persists_after_reload(self):
        """Token counter should persist after store reload."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)
        
        try:
            # First session - create tokens
            db1 = Database(db_path)
            db1.connect()
            keys1 = KeyManager(pin="642864")
            keys1.generate_dek()
            store1 = TokenStore(db1, keys1, session_id="test_session")
            
            token1 = store1.get_or_create(value="John", entity_type="NAME")
            token2 = store1.get_or_create(value="Jane", entity_type="NAME")
            
            assert "_1]" in token1
            assert "_2]" in token2
            
            # Save encrypted DEK for reload
            encrypted_dek = keys1.get_encrypted_dek()
            salt = keys1.salt
            
            keys1.destroy()
            db1.close()
            
            # Second session - reload and continue
            db2 = Database(db_path)
            db2.connect()
            keys2 = KeyManager(pin="642864", salt=salt)
            keys2.load_dek(encrypted_dek)
            store2 = TokenStore(db2, keys2, session_id="test_session")
            
            # New token should continue numbering
            token3 = store2.get_or_create(value="Bob", entity_type="NAME")
            
            assert "_3]" in token3, f"Counter should continue from 3, got {token3}"
            
            keys2.destroy()
            db2.close()
        finally:
            if db_path.exists():
                os.unlink(db_path)


class TestTokenPrefix:
    """Test token prefix mapping."""
    
    def test_common_prefixes(self):
        """Common entity types should have prefixes."""
        required = ["NAME_PATIENT", "SSN", "EMAIL", "PHONE", "ADDRESS", "MRN", "DOB"]
        for entity_type in required:
            assert entity_type in TOKEN_PREFIX or entity_type.replace("DOB", "DATE_DOB") in TOKEN_PREFIX
    
    def test_prefix_format(self):
        """Prefixes should be uppercase strings."""
        for entity_type, prefix in TOKEN_PREFIX.items():
            assert isinstance(prefix, str)
            assert prefix == prefix.upper()


class TestTokenEncryption:
    """Test that token values are properly encrypted."""
    
    def test_value_is_encrypted_in_db(self):
        """PHI value should be encrypted in database."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)
        
        try:
            db = Database(db_path)
            db.connect()
            keys = KeyManager(pin="642864")
            keys.generate_dek()
            store = TokenStore(db, keys, session_id="test_session")
            
            phi_value = "John Smith"
            store.get_or_create(value=phi_value, entity_type="NAME")
            
            # Check raw database
            row = db.fetchone("SELECT encrypted_value FROM tokens LIMIT 1")
            raw_value = row["encrypted_value"]
            
            assert phi_value.encode() not in raw_value
            
            keys.destroy()
            db.close()
        finally:
            if db_path.exists():
                os.unlink(db_path)
    
    def test_lookup_hash_not_reversible(self):
        """Lookup hash should not reveal original value."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)
        
        try:
            db = Database(db_path)
            db.connect()
            keys = KeyManager(pin="642864")
            keys.generate_dek()
            store = TokenStore(db, keys, session_id="test_session")
            
            phi_value = "123-45-6789"
            store.get_or_create(value=phi_value, entity_type="SSN")
            
            row = db.fetchone("SELECT lookup_hash FROM tokens LIMIT 1")
            lookup_hash = row["lookup_hash"]
            
            assert phi_value not in lookup_hash
            assert "123" not in lookup_hash
            
            keys.destroy()
            db.close()
        finally:
            if db_path.exists():
                os.unlink(db_path)


# =============================================================================
# AUDIT LOG TESTS
# =============================================================================

class TestAuditLog:
    """Test audit logging."""
    
    @pytest.fixture
    def audit_log(self):
        """Create audit log with temporary database."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)
        
        db = Database(db_path)
        db.connect()
        
        log = AuditLog(db, session_id="test_session")
        yield log
        
        db.close()
        if db_path.exists():
            os.unlink(db_path)
    
    def test_log_operation(self, audit_log):
        """Should log an operation."""
        entry = audit_log.log(
            event_type=AuditEventType.PHI_DETECTED,
            data={"types": ["NAME", "SSN"]}
        )
        
        assert entry is not None
        assert entry.sequence >= 1
        assert entry.event_type == AuditEventType.PHI_DETECTED
        assert entry.entry_hash is not None
    
    def test_log_detection(self, audit_log):
        """log_detection should log PHI detection event."""
        from chief_resident.types import Span, Tier
        
        spans = [
            Span(start=0, end=10, text="John Smith", entity_type="NAME", confidence=0.95, detector="ml", tier=Tier.ML),
        ]
        
        entry = audit_log.log_detection(
            input_text="John Smith was seen",
            spans=spans,
            processing_time_ms=50.5
        )
        
        assert entry.event_type == AuditEventType.PHI_DETECTED
        assert entry.data["detection_count"] == 1
        assert "NAME" in entry.data["entity_types"]
    
    def test_log_redaction(self, audit_log):
        """log_redaction should log PHI redaction event."""
        entry = audit_log.log_redaction(
            input_text="John Smith was seen",
            output_text="[NAME_1] was seen",
            tokens=["[NAME_1]"]
        )
        
        assert entry.event_type == AuditEventType.PHI_REDACTED
        assert entry.data["token_count"] == 1
        assert "[NAME_1]" in entry.data["tokens_assigned"]
    
    def test_log_restoration(self, audit_log):
        """log_restoration should log PHI restoration event."""
        entry = audit_log.log_restoration(
            tokens_restored=["[NAME_1]"],
            unknown_tokens=["[UNKNOWN_1]"]
        )
        
        assert entry.event_type == AuditEventType.PHI_RESTORED
        assert entry.data["restoration_count"] == 1
    
    def test_log_error(self, audit_log):
        """log_error should log error event."""
        entry = audit_log.log_error(
            error_type="DecryptionError",
            component="TokenStore",
            message="Failed to decrypt token",
            phi_exposed=False
        )
        
        assert entry.event_type == AuditEventType.ERROR
        assert entry.data["error_type"] == "DecryptionError"
        assert entry.data["phi_exposed"] is False
    
    def test_get_entries(self, audit_log):
        """Should retrieve log entries."""
        audit_log.log(AuditEventType.PHI_DETECTED, {"count": 1})
        audit_log.log(AuditEventType.PHI_REDACTED, {"count": 2})
        
        entries = audit_log.get_entries()
        assert len(entries) == 2
    
    def test_get_entries_filter_by_type(self, audit_log):
        """Should filter entries by event type."""
        audit_log.log(AuditEventType.PHI_DETECTED, {"count": 1})
        audit_log.log(AuditEventType.PHI_REDACTED, {"count": 2})
        audit_log.log(AuditEventType.PHI_DETECTED, {"count": 3})
        
        entries = audit_log.get_entries(event_type=AuditEventType.PHI_DETECTED)
        assert len(entries) == 2
        assert all(e.event_type == AuditEventType.PHI_DETECTED for e in entries)
    
    def test_get_entries_limit_offset(self, audit_log):
        """Should support limit and offset."""
        for i in range(10):
            audit_log.log(AuditEventType.PHI_DETECTED, {"index": i})
        
        entries = audit_log.get_entries(limit=3, offset=2)
        assert len(entries) == 3
    
    def test_count(self, audit_log):
        """count() should return total entries."""
        assert audit_log.count() == 0
        
        audit_log.log(AuditEventType.PHI_DETECTED, {})
        audit_log.log(AuditEventType.PHI_DETECTED, {})
        
        assert audit_log.count() == 2


class TestAuditLogHashChain:
    """Test audit log hash chain integrity."""
    
    @pytest.fixture
    def audit_log(self):
        """Create audit log with temporary database."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)
        
        db = Database(db_path)
        db.connect()
        
        log = AuditLog(db, session_id="test_session")
        yield log, db
        
        db.close()
        if db_path.exists():
            os.unlink(db_path)
    
    def test_verify_chain_empty(self, audit_log):
        """Empty log should verify successfully."""
        log, db = audit_log
        
        is_valid, error = log.verify_chain()
        assert is_valid is True
        assert error is None
    
    def test_verify_chain_valid(self, audit_log):
        """Valid chain should verify successfully."""
        log, db = audit_log
        
        for i in range(5):
            log.log(AuditEventType.PHI_DETECTED, {"index": i})
        
        is_valid, error = log.verify_chain()
        assert is_valid is True
        assert error is None
    
    def test_verify_chain_detects_tamper(self, audit_log):
        """Modified entry should break chain verification."""
        log, db = audit_log
        
        for i in range(5):
            log.log(AuditEventType.PHI_DETECTED, {"index": i})
        
        # Tamper with an entry
        db.execute("""
            UPDATE audit_log SET data = '{"index":999}' WHERE sequence = 3
        """)
        db.conn.commit()
        
        is_valid, error = log.verify_chain()
        assert is_valid is False
        assert "sequence 3" in error.lower() or "hash" in error.lower()
    
    def test_first_entry_has_genesis_prev_hash(self, audit_log):
        """First entry should have GENESIS as prev_hash."""
        log, db = audit_log
        
        entry = log.log(AuditEventType.PHI_DETECTED, {})
        
        assert entry.prev_hash == "GENESIS"
    
    def test_entries_linked_by_hash(self, audit_log):
        """Each entry's prev_hash should match previous entry_hash."""
        log, db = audit_log
        
        entry1 = log.log(AuditEventType.PHI_DETECTED, {"n": 1})
        entry2 = log.log(AuditEventType.PHI_DETECTED, {"n": 2})
        entry3 = log.log(AuditEventType.PHI_DETECTED, {"n": 3})
        
        assert entry2.prev_hash == entry1.entry_hash
        assert entry3.prev_hash == entry2.entry_hash


class TestAuditLogExport:
    """Test audit log export functionality."""
    
    @pytest.fixture
    def audit_log(self):
        """Create audit log with temporary database."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)
        
        db = Database(db_path)
        db.connect()
        
        log = AuditLog(db, session_id="test_session")
        yield log
        
        db.close()
        if db_path.exists():
            os.unlink(db_path)
    
    def test_export_entries_jsonl(self, audit_log):
        """Should export entries as JSON Lines."""
        for i in range(3):
            audit_log.log(AuditEventType.PHI_DETECTED, {"index": i})
        
        # Export all entries (use future date)
        export = audit_log.export_entries(
            before=datetime.now(timezone.utc) + timedelta(days=1),
            format="jsonl"
        )
        
        lines = export.strip().split("\n")
        assert len(lines) == 3
        
        for line in lines:
            entry = json.loads(line)
            assert "sequence" in entry
            assert "event_type" in entry
            assert "entry_hash" in entry
    
    def test_get_oldest_timestamp(self, audit_log):
        """Should return oldest entry timestamp."""
        audit_log.log(AuditEventType.PHI_DETECTED, {})
        time.sleep(0.01)
        audit_log.log(AuditEventType.PHI_DETECTED, {})
        
        oldest = audit_log.get_oldest_timestamp()
        assert oldest is not None
        assert isinstance(oldest, datetime)
    
    def test_get_retention_status(self, audit_log):
        """Should return retention status."""
        audit_log.log(AuditEventType.PHI_DETECTED, {})
        
        status = audit_log.get_retention_status()
        
        assert "total_entries" in status
        assert status["total_entries"] == 1
        assert "retention_days" in status


# =============================================================================
# CONVERSATION STORE TESTS
# =============================================================================

class TestConversationStore:
    """Test conversation and message persistence."""
    
    @pytest.fixture
    def conv_store(self):
        """Create conversation store with temporary database."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)
        
        db = Database(db_path)
        db.connect()
        
        store = ConversationStore(db)
        yield store
        
        db.close()
        if db_path.exists():
            os.unlink(db_path)
    
    def test_create_conversation(self, conv_store):
        """Should create a new conversation."""
        conv = conv_store.create(title="Test Conversation")
        
        assert conv is not None
        assert conv.id is not None
        assert conv.title == "Test Conversation"
        assert conv.created_at is not None
        assert conv.message_count == 0
    
    def test_create_default_title(self, conv_store):
        """Should use default title if not provided."""
        conv = conv_store.create()
        
        assert conv.title == "New conversation"
    
    def test_get_conversation(self, conv_store):
        """Should retrieve conversation by ID."""
        created = conv_store.create(title="Test")
        
        retrieved = conv_store.get(created.id)
        
        assert retrieved is not None
        assert retrieved.id == created.id
        assert retrieved.title == "Test"
    
    def test_get_nonexistent_conversation(self, conv_store):
        """Should return None for nonexistent ID."""
        result = conv_store.get("nonexistent-id")
        assert result is None
    
    def test_list_conversations(self, conv_store):
        """Should list conversations ordered by update time."""
        conv1 = conv_store.create(title="First")
        time.sleep(0.01)
        conv2 = conv_store.create(title="Second")
        time.sleep(0.01)
        conv3 = conv_store.create(title="Third")
        
        convs = conv_store.list()
        
        assert len(convs) == 3
        # Most recent first
        assert convs[0].title == "Third"
        assert convs[2].title == "First"
    
    def test_list_with_limit_offset(self, conv_store):
        """Should support pagination."""
        for i in range(10):
            conv_store.create(title=f"Conv {i}")
        
        page1 = conv_store.list(limit=3, offset=0)
        page2 = conv_store.list(limit=3, offset=3)
        
        assert len(page1) == 3
        assert len(page2) == 3
        assert page1[0].id != page2[0].id
    
    def test_update_conversation(self, conv_store):
        """Should update conversation title."""
        conv = conv_store.create(title="Original")
        
        success = conv_store.update(conv.id, title="Updated")
        
        assert success is True
        
        retrieved = conv_store.get(conv.id)
        assert retrieved.title == "Updated"
    
    def test_delete_conversation(self, conv_store):
        """Should delete conversation."""
        conv = conv_store.create(title="To Delete")
        
        success = conv_store.delete(conv.id)
        
        assert success is True
        assert conv_store.get(conv.id) is None
    
    def test_delete_nonexistent(self, conv_store):
        """Should return False for nonexistent delete."""
        success = conv_store.delete("nonexistent-id")
        assert success is False
    
    def test_count(self, conv_store):
        """Should count conversations."""
        assert conv_store.count() == 0
        
        conv_store.create()
        conv_store.create()
        
        assert conv_store.count() == 2


class TestConversationMessages:
    """Test message operations within conversations."""
    
    @pytest.fixture
    def conv_store(self):
        """Create conversation store with temporary database."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)
        
        db = Database(db_path)
        db.connect()
        
        store = ConversationStore(db)
        yield store
        
        db.close()
        if db_path.exists():
            os.unlink(db_path)
    
    def test_add_message(self, conv_store):
        """Should add message to conversation."""
        conv = conv_store.create()
        
        msg = conv_store.add_message(
            conv_id=conv.id,
            role="user",
            content="Hello!"
        )
        
        assert msg is not None
        assert msg.id is not None
        assert msg.role == "user"
        assert msg.content == "Hello!"
    
    def test_add_message_with_redaction(self, conv_store):
        """Should store redacted content and spans."""
        conv = conv_store.create()
        
        msg = conv_store.add_message(
            conv_id=conv.id,
            role="user",
            content="John Smith",
            redacted_content="[NAME_1]",
            spans=[{"start": 0, "end": 10, "type": "NAME"}]
        )
        
        assert msg.redacted_content == "[NAME_1]"
        assert msg.spans == [{"start": 0, "end": 10, "type": "NAME"}]
    
    def test_get_messages(self, conv_store):
        """Should retrieve messages for conversation."""
        conv = conv_store.create()
        
        conv_store.add_message(conv.id, "user", "First")
        conv_store.add_message(conv.id, "assistant", "Second")
        conv_store.add_message(conv.id, "user", "Third")
        
        messages = conv_store.get_messages(conv.id)
        
        assert len(messages) == 3
        # Should be in chronological order
        assert messages[0].content == "First"
        assert messages[2].content == "Third"
    
    def test_get_messages_with_limit(self, conv_store):
        """Should limit messages returned."""
        conv = conv_store.create()
        
        for i in range(10):
            conv_store.add_message(conv.id, "user", f"Message {i}")
        
        messages = conv_store.get_messages(conv.id, limit=5)
        
        assert len(messages) == 5
    
    def test_delete_message(self, conv_store):
        """Should delete specific message."""
        conv = conv_store.create()
        msg = conv_store.add_message(conv.id, "user", "To delete")
        
        success = conv_store.delete_message(msg.id)
        
        assert success is True
        
        messages = conv_store.get_messages(conv.id)
        assert len(messages) == 0
    
    def test_message_updates_conversation_timestamp(self, conv_store):
        """Adding message should update conversation timestamp."""
        conv = conv_store.create()
        original_updated = conv.updated_at
        
        time.sleep(0.01)
        conv_store.add_message(conv.id, "user", "New message")
        
        updated_conv = conv_store.get(conv.id)
        assert updated_conv.updated_at > original_updated
    
    def test_conversation_message_count(self, conv_store):
        """message_count should reflect actual messages."""
        conv = conv_store.create()
        
        conv_store.add_message(conv.id, "user", "One")
        conv_store.add_message(conv.id, "assistant", "Two")
        
        retrieved = conv_store.get(conv.id)
        assert retrieved.message_count == 2
    
    def test_cascade_delete_messages(self, conv_store):
        """Deleting conversation should delete messages."""
        conv = conv_store.create()
        conv_store.add_message(conv.id, "user", "Message")
        
        conv_store.delete(conv.id)
        
        # Messages should be deleted (foreign key cascade)
        messages = conv_store.get_messages(conv.id)
        assert len(messages) == 0


# =============================================================================
# THREAD SAFETY TESTS
# =============================================================================

class TestTokenStoreThreadSafety:
    """Test thread safety of token store."""
    
    def test_concurrent_token_creation(self):
        """Concurrent token creation should not cause duplicates."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)
        
        try:
            db = Database(db_path)
            db.connect()
            keys = KeyManager(pin="642864")
            keys.generate_dek()
            store = TokenStore(db, keys, session_id="test_session")
            
            results = []
            errors = []
            
            def create_token():
                try:
                    token = store.get_or_create(
                        value="John Smith",
                        entity_type="NAME"
                    )
                    results.append(token)
                except Exception as e:
                    errors.append(str(e))
            
            threads = [threading.Thread(target=create_token) for _ in range(20)]
            
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            
            assert len(errors) == 0, f"Errors: {errors}"
            assert len(results) == 20
            assert len(set(results)) == 1  # All same token
            
            keys.destroy()
            db.close()
        finally:
            if db_path.exists():
                os.unlink(db_path)


class TestAuditLogThreadSafety:
    """Test thread safety of audit log."""
    
    def test_concurrent_logging(self):
        """Concurrent logging should not cause sequence gaps."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)
        
        try:
            db = Database(db_path)
            db.connect()
            log = AuditLog(db, session_id="test_session")
            
            errors = []
            
            def log_event(idx):
                try:
                    log.log(AuditEventType.PHI_DETECTED, {"index": idx})
                except Exception as e:
                    errors.append(str(e))
            
            threads = [threading.Thread(target=log_event, args=(i,)) for i in range(20)]
            
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            
            assert len(errors) == 0, f"Errors: {errors}"
            
            # Verify chain integrity
            is_valid, error = log.verify_chain()
            assert is_valid, f"Chain broken after concurrent logging: {error}"
            
            db.close()
        finally:
            if db_path.exists():
                os.unlink(db_path)


class TestConversationStoreThreadSafety:
    """Test thread safety of conversation store."""
    
    def test_concurrent_message_creation(self):
        """Concurrent message creation should work."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)
        
        try:
            db = Database(db_path)
            db.connect()
            store = ConversationStore(db)
            
            conv = store.create()
            errors = []
            
            def add_message(idx):
                try:
                    store.add_message(conv.id, "user", f"Message {idx}")
                except Exception as e:
                    errors.append(str(e))
            
            threads = [threading.Thread(target=add_message, args=(i,)) for i in range(20)]
            
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            
            assert len(errors) == 0, f"Errors: {errors}"
            
            messages = store.get_messages(conv.id)
            assert len(messages) == 20
            
            db.close()
        finally:
            if db_path.exists():
                os.unlink(db_path)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
