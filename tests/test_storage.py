"""
Storage Tests - Tests for the data persistence layer.

Covers:
- Database connection and operations
- TokenStore (encryption, retrieval)
- AuditLog
- ConversationStore
"""

import pytest
import tempfile
import os
from pathlib import Path
from datetime import datetime

from chief_resident.config import Config
from chief_resident.storage.database import Database
from chief_resident.storage.tokens import TokenStore, TOKEN_PREFIX
from chief_resident.storage.audit import AuditLog
from chief_resident.crypto import KeyManager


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
        db.connect()  # Must call connect() to initialize
        yield db
        
        db.close()
        if db_path.exists():
            os.unlink(db_path)
    
    def test_database_creation(self, temp_db):
        """Database should be created successfully."""
        assert temp_db is not None
        assert temp_db.conn is not None
    
    def test_database_execute(self, temp_db):
        """Should be able to execute SQL."""
        cursor = temp_db.execute(
            "CREATE TABLE test (id INTEGER PRIMARY KEY, value TEXT)"
        )
        assert cursor is not None
    
    def test_database_insert_and_fetch(self, temp_db):
        """Should be able to insert and fetch data."""
        temp_db.execute(
            "CREATE TABLE test (id INTEGER PRIMARY KEY, value TEXT)"
        )
        temp_db.execute(
            "INSERT INTO test (value) VALUES (?)",
            ("test_value",)
        )
        
        row = temp_db.fetchone("SELECT value FROM test WHERE id = 1")
        assert row is not None
        assert row["value"] == "test_value"
    
    def test_database_fetchall(self, temp_db):
        """fetchall should return all matching rows."""
        temp_db.execute(
            "CREATE TABLE test (id INTEGER PRIMARY KEY, value TEXT)"
        )
        temp_db.execute("INSERT INTO test (value) VALUES ('a')")
        temp_db.execute("INSERT INTO test (value) VALUES ('b')")
        temp_db.execute("INSERT INTO test (value) VALUES ('c')")
        
        rows = temp_db.fetchall("SELECT value FROM test ORDER BY value")
        assert len(rows) == 3
        assert rows[0]["value"] == "a"
        assert rows[1]["value"] == "b"
        assert rows[2]["value"] == "c"
    
    def test_database_transaction(self, temp_db):
        """Transactions should work."""
        temp_db.execute(
            "CREATE TABLE test (id INTEGER PRIMARY KEY, value TEXT)"
        )
        
        with temp_db.transaction():
            temp_db.execute("INSERT INTO test (value) VALUES ('a')")
            temp_db.execute("INSERT INTO test (value) VALUES ('b')")
        
        rows = temp_db.fetchall("SELECT * FROM test")
        assert len(rows) == 2
    
    def test_database_close(self, temp_db):
        """Database should close cleanly."""
        temp_db.close()
        # Should not raise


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
        db.connect()  # This creates the schema including tokens table
        
        # Create key manager with PIN
        keys = KeyManager(pin="642864")
        
        store = TokenStore(db, keys, session_id="test_session")
        yield store
        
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
        assert token.startswith("[")
        assert token.endswith("]")
        assert "PATIENT" in token
    
    def test_get_or_create_same_value_same_token(self, token_store):
        """Same value should return same token."""
        token1 = token_store.get_or_create(
            value="John Smith",
            entity_type="NAME_PATIENT"
        )
        token2 = token_store.get_or_create(
            value="John Smith",
            entity_type="NAME_PATIENT"
        )
        
        assert token1 == token2
    
    def test_get_or_create_case_insensitive(self, token_store):
        """Token lookup should be case-insensitive."""
        token1 = token_store.get_or_create(
            value="John Smith",
            entity_type="NAME_PATIENT"
        )
        token2 = token_store.get_or_create(
            value="JOHN SMITH",
            entity_type="NAME_PATIENT"
        )
        
        assert token1 == token2
    
    def test_get_or_create_different_types_different_tokens(self, token_store):
        """Different entity types should get different tokens."""
        token1 = token_store.get_or_create(
            value="12345",
            entity_type="MRN"
        )
        token2 = token_store.get_or_create(
            value="12345",
            entity_type="ACCOUNT_NUMBER"
        )
        
        # Different types = different tokens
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
    
    def test_list_tokens(self, token_store):
        """Should list all tokens in session."""
        token_store.get_or_create(value="John", entity_type="NAME")
        token_store.get_or_create(value="123", entity_type="SSN")
        
        tokens = token_store.list_tokens()
        assert len(tokens) == 2
    
    def test_get_name_token_mappings(self, token_store):
        """Should return NAME-type token mappings."""
        token_store.get_or_create(value="John Smith", entity_type="NAME_PATIENT")
        token_store.get_or_create(value="123-45-6789", entity_type="SSN")
        
        mappings = token_store.get_name_token_mappings()
        
        # Should only include NAME types
        assert len(mappings) == 1
        for token, (value, etype) in mappings.items():
            assert "NAME" in etype
    
    def test_delete_token(self, token_store):
        """Should be able to delete a token."""
        token = token_store.get_or_create(value="John", entity_type="NAME")
        
        success = token_store.delete(token)
        assert success is True
        
        # Token should no longer exist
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


class TestTokenPrefix:
    """Test token prefix mapping."""
    
    def test_common_prefixes(self):
        """Common entity types should have prefixes."""
        assert "NAME_PATIENT" in TOKEN_PREFIX
        assert "SSN" in TOKEN_PREFIX
        assert "EMAIL" in TOKEN_PREFIX
        assert "PHONE" in TOKEN_PREFIX
        assert "ADDRESS" in TOKEN_PREFIX
    
    def test_prefix_format(self):
        """Prefixes should be uppercase strings."""
        for entity_type, prefix in TOKEN_PREFIX.items():
            assert isinstance(prefix, str)
            assert prefix == prefix.upper()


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
        db.connect()  # This creates the schema including audit_log table
        
        log = AuditLog(db, session_id="test_session")
        yield log
        
        db.close()
        if db_path.exists():
            os.unlink(db_path)
    
    def test_log_operation(self, audit_log):
        """Should log an operation."""
        audit_log.log(
            operation="redact",
            entity_count=3,
            details={"types": ["NAME", "SSN"]}
        )
        
        # Should not raise
    
    def test_log_with_hashes(self, audit_log):
        """Should log with input/output hashes."""
        audit_log.log(
            operation="redact",
            entity_count=1,
            input_hash="abc123",
            output_hash="def456"
        )
        
        # Should not raise
    
    def test_get_log_entries(self, audit_log):
        """Should retrieve log entries."""
        audit_log.log(operation="redact", entity_count=1)
        audit_log.log(operation="restore", entity_count=1)
        
        entries = audit_log.get_entries()
        assert len(entries) == 2


# =============================================================================
# ENCRYPTION TESTS
# =============================================================================

class TestTokenEncryption:
    """Test that token values are properly encrypted."""
    
    @pytest.fixture
    def store_and_db(self):
        """Create token store and return both store and db."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)
        
        db = Database(db_path)
        db.connect()  # This creates the schema
        
        keys = KeyManager(pin="642864")
        
        store = TokenStore(db, keys, session_id="test_session")
        yield store, db
        
        db.close()
        if db_path.exists():
            os.unlink(db_path)
    
    def test_value_is_encrypted_in_db(self, store_and_db):
        """PHI value should be encrypted in database."""
        store, db = store_and_db
        
        phi_value = "John Smith"
        store.get_or_create(value=phi_value, entity_type="NAME")
        
        # Check raw database - value should be encrypted
        row = db.fetchone("SELECT encrypted_value FROM tokens LIMIT 1")
        raw_value = row["encrypted_value"]
        
        # Raw value should NOT contain the plaintext
        assert phi_value.encode() not in raw_value
    
    def test_lookup_hash_not_reversible(self, store_and_db):
        """Lookup hash should not reveal original value."""
        store, db = store_and_db
        
        phi_value = "123-45-6789"
        store.get_or_create(value=phi_value, entity_type="SSN")
        
        # Check raw database
        row = db.fetchone("SELECT lookup_hash FROM tokens LIMIT 1")
        lookup_hash = row["lookup_hash"]
        
        # Hash should NOT contain the plaintext
        assert phi_value not in lookup_hash
        assert "123" not in lookup_hash


# =============================================================================
# THREAD SAFETY TESTS
# =============================================================================

class TestThreadSafety:
    """Test thread safety of storage operations."""
    
    @pytest.fixture
    def token_store(self):
        """Create a token store."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            db_path = Path(f.name)
        
        db = Database(db_path)
        db.connect()  # This creates the schema
        
        keys = KeyManager(pin="642864")
        
        store = TokenStore(db, keys, session_id="test_session")
        yield store
        
        db.close()
        if db_path.exists():
            os.unlink(db_path)
    
    def test_concurrent_token_creation(self, token_store):
        """Concurrent token creation should not cause duplicates."""
        import threading
        
        results = []
        
        def create_token():
            token = token_store.get_or_create(
                value="John Smith",
                entity_type="NAME"
            )
            results.append(token)
        
        threads = [threading.Thread(target=create_token) for _ in range(10)]
        
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        # All threads should get the same token
        assert len(set(results)) == 1
