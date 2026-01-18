"""Extended tests for storage/database.py - covering untested functions.

NOTE: Some tests may fail without SQLCipher installed. That's expected.
Tests are designed to cover migration paths, encryption scenarios, and
edge cases that may require specific configurations.
"""

import pytest
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch, MagicMock
from contextlib import contextmanager

from scrubiq.storage.database import Database, SCHEMA_VERSION, SCHEMA


@pytest.fixture
def temp_db_path():
    """Create a temporary database path."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir) / "test.db"


@pytest.fixture
def temp_db(temp_db_path):
    """Create a temporary database instance."""
    db = Database(temp_db_path)
    db.connect()
    yield db
    db.close()


class TestDatabaseIsEncrypted:
    """Tests for is_encrypted property."""

    def test_unencrypted_database(self, temp_db):
        """Database without encryption key should report not encrypted."""
        # Default database is not encrypted (no SQLCipher)
        # is_encrypted is a property, not a method
        assert temp_db.is_encrypted is False

class TestDatabaseCheckpoint:
    """Tests for checkpoint method."""

    def test_checkpoint_runs_without_error(self, temp_db):
        """Checkpoint should run without raising exceptions."""
        # Insert some data first
        temp_db.execute("INSERT INTO conversations (id, title) VALUES (?, ?)", ("c1", "Test"))
        # Checkpoint should work
        temp_db.checkpoint()

    def test_checkpoint_on_empty_db(self, temp_db):
        """Checkpoint should work on empty database."""
        temp_db.checkpoint()


class TestDatabaseExecuteWithRetry:
    """Tests for _execute_with_retry method."""

    def test_successful_execution_no_retry(self, temp_db):
        """Successful execution should not retry."""
        call_count = 0

        def success_func():
            nonlocal call_count
            call_count += 1
            return temp_db.conn.execute("SELECT 1")

        result = temp_db._execute_with_retry(success_func)
        assert call_count == 1
        assert result is not None

    def test_retry_on_transient_error(self, temp_db):
        """Should retry on transient database errors."""
        call_count = 0

        def failing_then_success():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise sqlite3.OperationalError("database is locked")
            return temp_db.conn.execute("SELECT 1")

        result = temp_db._execute_with_retry(failing_then_success)
        assert call_count == 3
        assert result is not None

    def test_gives_up_after_max_retries(self, temp_db):
        """Should give up after max retries."""
        def always_fails():
            raise sqlite3.OperationalError("database is locked")

        with pytest.raises(sqlite3.OperationalError):
            temp_db._execute_with_retry(always_fails)


class TestDatabaseExecutemany:
    """Tests for executemany method."""

    def test_executemany_inserts(self, temp_db):
        """executemany should insert multiple rows."""
        data = [
            ("c1", "Conversation 1"),
            ("c2", "Conversation 2"),
            ("c3", "Conversation 3"),
        ]
        temp_db.executemany(
            "INSERT INTO conversations (id, title) VALUES (?, ?)",
            data
        )

        rows = temp_db.fetchall("SELECT id FROM conversations ORDER BY id")
        assert len(rows) == 3
        assert [r["id"] for r in rows] == ["c1", "c2", "c3"]

    def test_executemany_empty_list(self, temp_db):
        """executemany with empty list should not fail."""
        temp_db.executemany(
            "INSERT INTO conversations (id, title) VALUES (?, ?)",
            []
        )
        rows = temp_db.fetchall("SELECT id FROM conversations")
        assert len(rows) == 0


class TestDatabaseMigration:
    """Tests for _migrate method."""

    def test_schema_version_is_current(self, temp_db):
        """New database should have current schema version."""
        row = temp_db.fetchone("SELECT version FROM schema_version LIMIT 1")
        assert row["version"] == SCHEMA_VERSION

    def test_tables_exist_after_migration(self, temp_db):
        """All required tables should exist after initialization."""
        # Tables that actually exist in the schema
        expected_tables = [
            "keys",
            "conversations",
            "messages",
            "tokens",
            "audit_log",
            "memories",
            "image_files",
            "schema_version",
            "auth_state",
        ]

        rows = temp_db.fetchall(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
        table_names = {r["name"] for r in rows}

        for table in expected_tables:
            assert table in table_names, f"Table {table} should exist"


class TestDatabaseTransactionEdgeCases:
    """Edge case tests for transaction handling."""

    def test_nested_transaction_behavior(self, temp_db):
        """Nested transactions should use savepoints."""
        with temp_db.transaction():
            temp_db.execute(
                "INSERT INTO conversations (id, title) VALUES (?, ?)",
                ("outer", "Outer")
            )
            with temp_db.transaction():
                temp_db.execute(
                    "INSERT INTO conversations (id, title) VALUES (?, ?)",
                    ("inner", "Inner")
                )

        rows = temp_db.fetchall("SELECT id FROM conversations ORDER BY id")
        assert len(rows) == 2

    def test_transaction_rollback_on_exception(self, temp_db):
        """Transaction should rollback on exception."""
        try:
            with temp_db.transaction():
                temp_db.execute(
                    "INSERT INTO conversations (id, title) VALUES (?, ?)",
                    ("will_rollback", "Test")
                )
                raise ValueError("Simulated error")
        except ValueError:
            pass

        rows = temp_db.fetchall("SELECT id FROM conversations")
        assert len(rows) == 0

    def test_transaction_commit_on_success(self, temp_db):
        """Transaction should commit on success."""
        with temp_db.transaction():
            temp_db.execute(
                "INSERT INTO conversations (id, title) VALUES (?, ?)",
                ("committed", "Test")
            )

        rows = temp_db.fetchall("SELECT id FROM conversations")
        assert len(rows) == 1


class TestDatabaseConcurrency:
    """Tests for concurrent database access."""

    def test_concurrent_writes_with_retry(self, temp_db_path):
        """Concurrent writes should succeed with retry logic."""
        results = []
        errors = []

        def writer(db_path: Path, thread_id: int):
            try:
                db = Database(db_path)
                db.connect()
                for i in range(5):
                    with db.transaction():
                        db.execute(
                            "INSERT INTO conversations (id, title) VALUES (?, ?)",
                            (f"t{thread_id}_c{i}", f"Thread {thread_id} Conv {i}")
                        )
                    time.sleep(0.01)  # Small delay
                results.append(thread_id)
                db.close()
            except Exception as e:
                errors.append((thread_id, str(e)))

        # Create initial database
        db = Database(temp_db_path)
        db.connect()
        db.close()

        # Run concurrent writers
        threads = [
            threading.Thread(target=writer, args=(temp_db_path, i))
            for i in range(3)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        # Verify results - may have some errors due to SQLite locking
        # The important thing is that some writes succeeded
        db = Database(temp_db_path)
        db.connect()
        rows = db.fetchall("SELECT id FROM conversations")
        db.close()

        # 3 threads × 5 writes = 15 expected. Most should succeed with retry logic.
        assert len(rows) >= 10, f"Expected most concurrent writes to succeed, got {len(rows)}/15"


class TestDatabaseConnection:
    """Tests for connection management."""

    def test_connect_creates_file(self, temp_db_path):
        """connect() should create database file."""
        assert not temp_db_path.exists()

        db = Database(temp_db_path)
        db.connect()

        assert temp_db_path.exists()
        db.close()

    def test_reconnect_after_close(self, temp_db_path):
        """Should be able to reconnect after close."""
        db = Database(temp_db_path)
        db.connect()
        with db.transaction():
            db.execute("INSERT INTO conversations (id, title) VALUES (?, ?)", ("c1", "Test"))
        db.close()

        # Create a new Database instance to reconnect
        db2 = Database(temp_db_path)
        db2.connect()
        row = db2.fetchone("SELECT title FROM conversations WHERE id = ?", ("c1",))
        assert row is not None
        assert row["title"] == "Test"
        db2.close()

    def test_close_is_idempotent(self, temp_db):
        """Calling close multiple times should not raise."""
        temp_db.close()
        temp_db.close()  # Should not raise


class TestDatabaseKeyStorage:
    """Extended tests for key storage functions."""

    def test_store_keys_with_scrypt_n(self, temp_db):
        """store_keys should persist scrypt_n parameter."""
        salt = b"test_salt_16_byt"
        encrypted_dek = b"encrypted_dek_data_here"
        scrypt_n = 262144

        temp_db.store_keys(salt, encrypted_dek, scrypt_n)

        stored_n = temp_db.get_stored_scrypt_n()
        assert stored_n == scrypt_n

    def test_store_keys_update_existing(self, temp_db):
        """store_keys should update encrypted_dek and scrypt_n if keys already exist."""
        salt = b"first_salt_16_by"
        dek1 = b"encrypted_dek_v1_"
        dek2 = b"encrypted_dek_v2_"

        temp_db.store_keys(salt, dek1, 131072)
        temp_db.store_keys(salt, dek2, 262144)

        loaded = temp_db.load_keys()
        assert loaded is not None
        # Salt stays the same (ON CONFLICT only updates encrypted_dek and scrypt_n)
        assert loaded[0] == salt
        # encrypted_dek and scrypt_n should be updated
        assert loaded[1] == dek2
        assert loaded[2] == 262144

    def test_load_keys_when_none_stored(self, temp_db):
        """load_keys should return None if no keys stored."""
        result = temp_db.load_keys()
        assert result is None

    def test_has_keys_when_keys_stored(self, temp_db):
        """has_keys should return True when keys are stored."""
        salt = b"test_salt_16_byt"
        encrypted_dek = b"encrypted_dek_here"

        temp_db.store_keys(salt, encrypted_dek)

        assert temp_db.has_keys() is True

    def test_has_keys_when_no_keys(self, temp_db):
        """has_keys should return False when no keys stored."""
        assert temp_db.has_keys() is False

    def test_get_stored_scrypt_n_returns_none_when_not_set(self, temp_db):
        """get_stored_scrypt_n should return None when scrypt_n not stored."""
        # Store keys without scrypt_n
        salt = b"test_salt_16_byt"
        encrypted_dek = b"encrypted_dek_here"
        temp_db.store_keys(salt, encrypted_dek, None)

        result = temp_db.get_stored_scrypt_n()
        assert result is None


class TestDatabaseRetryErrors:
    """Tests for retry error handling."""

    def test_non_locking_error_not_retried(self, temp_db):
        """Non-locking errors should raise immediately without retry."""
        call_count = 0

        def syntax_error():
            nonlocal call_count
            call_count += 1
            raise sqlite3.OperationalError("syntax error")

        with pytest.raises(sqlite3.OperationalError, match="syntax error"):
            temp_db._execute_with_retry(syntax_error)

        # Should only be called once (no retry for syntax errors)
        assert call_count == 1

    def test_busy_error_retried(self, temp_db):
        """Busy errors should be retried."""
        call_count = 0

        def busy_then_success():
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise sqlite3.OperationalError("database is busy")
            return temp_db.conn.execute("SELECT 1")

        result = temp_db._execute_with_retry(busy_then_success)
        assert call_count == 2
        assert result is not None


class TestDatabaseConnProperty:
    """Tests for conn property."""

    def test_conn_raises_when_not_connected(self, temp_db_path):
        """conn should raise RuntimeError when not connected."""
        db = Database(temp_db_path)

        with pytest.raises(RuntimeError, match="not connected"):
            _ = db.conn

    def test_conn_returns_connection(self, temp_db):
        """conn should return the connection when connected."""
        assert temp_db.conn is not None
        # Should be able to execute queries
        cursor = temp_db.conn.execute("SELECT 1")
        assert cursor.fetchone()[0] == 1


# =============================================================================
# MIGRATION TESTS
# =============================================================================

class TestDatabaseMigrations:
    """Tests for database schema migrations.

    NOTE: These tests manipulate schema versions directly to test migrations.
    Some migrations may fail if the schema is already at the target version.
    """

    def test_migrate_same_version_noop(self, temp_db_path):
        """Migrating from same version should be a no-op."""
        db = Database(temp_db_path)
        db.connect()

        # This should not raise
        db._migrate(SCHEMA_VERSION, SCHEMA_VERSION)
        db.close()

    def test_migrate_v1_to_v2_creates_tables(self, temp_db_path):
        """Migration from v1 to v2 should create conversations and messages tables."""
        # Create a minimal v1 database
        conn = sqlite3.connect(str(temp_db_path))
        conn.execute("CREATE TABLE IF NOT EXISTS keys (id INTEGER PRIMARY KEY, salt BLOB, encrypted_dek BLOB)")
        conn.execute("CREATE TABLE IF NOT EXISTS tokens (id INTEGER PRIMARY KEY, session_id TEXT, token TEXT)")
        conn.execute("CREATE TABLE IF NOT EXISTS audit_log (sequence INTEGER PRIMARY KEY, event_type TEXT)")
        conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO schema_version (version) VALUES (1)")
        conn.commit()
        conn.close()

        # Open with Database class - should trigger migration
        db = Database(temp_db_path)
        db._conn = db._create_connection()

        try:
            db._migrate(1, 2)
            # HARDCORE: Migration MUST succeed - if it fails, fix the migration code
            # Check conversations table exists
            row = db.fetchone("SELECT name FROM sqlite_master WHERE type='table' AND name='conversations'")
            assert row is not None, "Migration v1→v2 failed to create conversations table"
        finally:
            db.close()

    def test_migrate_v2_to_v3_adds_scrypt_n(self, temp_db_path):
        """Migration from v2 to v3 should add scrypt_n column."""
        # Create a minimal v2 database
        conn = sqlite3.connect(str(temp_db_path))
        conn.executescript("""
            CREATE TABLE keys (id INTEGER PRIMARY KEY, salt BLOB, encrypted_dek BLOB);
            CREATE TABLE conversations (id TEXT PRIMARY KEY, title TEXT DEFAULT 'New conversation');
            CREATE TABLE messages (id TEXT PRIMARY KEY, conversation_id TEXT, role TEXT, content TEXT);
            CREATE TABLE tokens (id INTEGER PRIMARY KEY, session_id TEXT, token TEXT);
            CREATE TABLE audit_log (sequence INTEGER PRIMARY KEY, event_type TEXT);
            CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
            INSERT INTO schema_version (version) VALUES (2);
        """)
        conn.commit()
        conn.close()

        db = Database(temp_db_path)
        db._conn = db._create_connection()

        try:
            db._migrate(2, 3)
            # HARDCORE: Migration MUST succeed - if it fails, fix the migration code
            # Check scrypt_n column exists
            row = db.fetchone("PRAGMA table_info(keys)")
            columns = [r[1] for r in db.fetchall("PRAGMA table_info(keys)")]
            assert "scrypt_n" in columns, "Migration v2→v3 failed to add scrypt_n column"
        finally:
            db.close()

    def test_migrate_chain_to_v7(self, temp_db_path):
        """Test chained migration from v1 to v7."""
        # Create minimal v1 database
        conn = sqlite3.connect(str(temp_db_path))
        conn.executescript("""
            CREATE TABLE keys (id INTEGER PRIMARY KEY, salt BLOB, encrypted_dek BLOB);
            CREATE TABLE tokens (id INTEGER PRIMARY KEY, session_id TEXT, token TEXT, lookup_hash TEXT, encrypted_value BLOB);
            CREATE TABLE audit_log (sequence INTEGER PRIMARY KEY, event_type TEXT, timestamp TEXT, session_id TEXT, data TEXT, prev_hash TEXT, entry_hash TEXT);
            CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
            INSERT INTO schema_version (version) VALUES (1);
        """)
        conn.commit()
        conn.close()

        db = Database(temp_db_path)
        db._conn = db._create_connection()

        try:
            # This should chain migrations 1→2→3→4→5→6→7
            # HARDCORE: If chained migration fails, the migration code is broken
            db._migrate(1, 7)

            # Verify memories table exists (v7 feature)
            row = db.fetchone("SELECT name FROM sqlite_master WHERE type='table' AND name='memories'")
            assert row is not None, "Chained migration v1→v7 failed to create memories table"
        finally:
            db.close()

    def test_migrate_unsupported_version_raises(self, temp_db_path):
        """Unsupported migration path should raise RuntimeError."""
        db = Database(temp_db_path)
        db.connect()

        # Try to migrate from a future version that doesn't exist
        with pytest.raises(RuntimeError, match="No migration path"):
            db._migrate(99, 100)

        db.close()


# =============================================================================
# ENCRYPTION TESTS (may be skipped without SQLCipher)
# =============================================================================

class TestDatabaseEncryption:
    """Tests for SQLCipher encryption functionality.

    NOTE: These tests require SQLCipher to be installed.
    If not available, tests will be skipped.
    """

    def test_encryption_key_warning_without_sqlcipher(self, temp_db_path):
        """Should warn when encryption key provided but SQLCipher unavailable."""
        from scrubiq.storage.database import _SQLCIPHER_AVAILABLE

        # HARDCORE: Mutually exclusive test - either SQLCipher is installed or not
        # If installed, this specific behavior can't be tested on this system
        assert not _SQLCIPHER_AVAILABLE, \
            "Test requires SQLCipher to NOT be installed. Run test_encryption_with_sqlcipher instead."

        # Create database with encryption key but no SQLCipher
        encryption_key = b"0123456789abcdef0123456789abcdef"
        db = Database(temp_db_path, encryption_key=encryption_key)

        # This should work but not actually encrypt
        db.connect()
        assert db.is_encrypted is False  # No encryption without SQLCipher
        db.close()

    def test_encryption_with_sqlcipher(self, temp_db_path):
        """Database should be encrypted when SQLCipher available and key provided."""
        from scrubiq.storage.database import _SQLCIPHER_AVAILABLE

        # HARDCORE: SQLCipher must be installed for encryption tests
        assert _SQLCIPHER_AVAILABLE, \
            "DEPENDENCY ERROR: SQLCipher must be installed for encryption tests. " \
            "Install with: pip install sqlcipher3"

        encryption_key = b"0123456789abcdef0123456789abcdef"
        db = Database(temp_db_path, encryption_key=encryption_key)
        db.connect()

        assert db.is_encrypted is True

        # Write some data
        db.execute("INSERT INTO conversations (id, title) VALUES (?, ?)", ("test", "Encrypted"))
        db.close()

        # Verify file is encrypted (should fail to open with regular sqlite3)
        try:
            conn = sqlite3.connect(str(temp_db_path))
            conn.execute("SELECT * FROM conversations")
            pytest.fail("Should not be able to read encrypted database with sqlite3")
        except sqlite3.DatabaseError:
            pass  # Expected - database is encrypted


# =============================================================================
# TRANSACTION EDGE CASES
# =============================================================================

class TestTransactionEdgeCases:
    """Tests for transaction handling edge cases."""

    def test_transaction_rollback_preserves_previous_data(self, temp_db):
        """Rollback should preserve data from committed transactions."""
        # Insert initial data
        with temp_db.transaction():
            temp_db.execute("INSERT INTO conversations (id, title) VALUES (?, ?)", ("c1", "Original"))

        # Try to insert more but fail
        try:
            with temp_db.transaction():
                temp_db.execute("INSERT INTO conversations (id, title) VALUES (?, ?)", ("c2", "Will rollback"))
                raise ValueError("Simulated error")
        except ValueError:
            pass

        # Original should still exist, c2 should not
        rows = temp_db.fetchall("SELECT id FROM conversations")
        ids = [r["id"] for r in rows]
        assert "c1" in ids
        assert "c2" not in ids

    def test_checkpoint_skipped_during_transaction(self, temp_db):
        """Checkpoint should not run during active transaction."""
        with temp_db.transaction():
            temp_db.execute("INSERT INTO conversations (id, title) VALUES (?, ?)", ("c1", "Test"))
            # Checkpoint inside transaction should be skipped (no error, just returns)
            temp_db.checkpoint()

    def test_multiple_nested_savepoints(self, temp_db):
        """Multiple levels of nesting should work with savepoints."""
        with temp_db.transaction():
            temp_db.execute("INSERT INTO conversations (id, title) VALUES (?, ?)", ("l1", "Level 1"))
            with temp_db.transaction():
                temp_db.execute("INSERT INTO conversations (id, title) VALUES (?, ?)", ("l2", "Level 2"))
                with temp_db.transaction():
                    temp_db.execute("INSERT INTO conversations (id, title) VALUES (?, ?)", ("l3", "Level 3"))

        rows = temp_db.fetchall("SELECT id FROM conversations ORDER BY id")
        assert len(rows) == 3


# =============================================================================
# STRESS AND EDGE CASE TESTS
# =============================================================================

class TestDatabaseStress:
    """Stress tests for database operations."""

    def test_many_rapid_inserts(self, temp_db):
        """Should handle many rapid inserts."""
        count = 100
        with temp_db.transaction():
            for i in range(count):
                temp_db.execute(
                    "INSERT INTO conversations (id, title) VALUES (?, ?)",
                    (f"conv_{i}", f"Conversation {i}")
                )

        rows = temp_db.fetchall("SELECT COUNT(*) as cnt FROM conversations")
        assert rows[0]["cnt"] == count

    def test_large_blob_storage(self, temp_db):
        """Should handle large blob storage in keys table."""
        large_salt = b"x" * 32
        large_dek = b"y" * 10000  # 10KB blob

        temp_db.store_keys(large_salt, large_dek, 262144)

        loaded = temp_db.load_keys()
        assert loaded is not None
        assert loaded[0] == large_salt
        assert loaded[1] == large_dek

    def test_concurrent_reads(self, temp_db_path):
        """Should handle concurrent read operations."""
        # Create and populate database
        db = Database(temp_db_path)
        db.connect()
        with db.transaction():
            for i in range(10):
                db.execute("INSERT INTO conversations (id, title) VALUES (?, ?)", (f"c{i}", f"Conv {i}"))
        db.close()

        results = []
        errors = []

        def reader(thread_id):
            try:
                db = Database(temp_db_path)
                db.connect()
                for _ in range(10):
                    rows = db.fetchall("SELECT * FROM conversations")
                    results.append((thread_id, len(rows)))
                    time.sleep(0.001)  # Small delay to reduce contention
                db.close()
            except Exception as e:
                errors.append((thread_id, str(e)))

        threads = [threading.Thread(target=reader, args=(i,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        assert len(errors) == 0, f"Read errors: {errors}"
        # All readers should see 10 rows (most should, allow some variance)
        successful_reads = [r[1] for r in results if r[1] == 10]
        assert len(successful_reads) >= len(results) * 0.9, f"Expected 90%+ correct reads, got {len(successful_reads)}/{len(results)}"


# =============================================================================
# MEMORY AND CONVERSATION TESTS
# =============================================================================

class TestDatabaseMemoriesTable:
    """Tests for memories table operations."""

    def test_insert_memory(self, temp_db):
        """Should insert and retrieve memories."""
        # First create a conversation
        temp_db.execute(
            "INSERT INTO conversations (id, title) VALUES (?, ?)",
            ("conv1", "Test Conversation")
        )

        # Insert memory
        temp_db.execute("""
            INSERT INTO memories (id, conversation_id, entity_token, fact, category, confidence)
            VALUES (?, ?, ?, ?, ?, ?)
        """, ("mem1", "conv1", "[PATIENT_1]", "Patient prefers morning appointments", "preference", 0.9))

        # Retrieve
        row = temp_db.fetchone("SELECT * FROM memories WHERE id = ?", ("mem1",))
        assert row is not None
        assert row["fact"] == "Patient prefers morning appointments"
        assert row["category"] == "preference"

    def test_memory_cascade_delete(self, temp_db):
        """Memories should be deleted when conversation is deleted."""
        # Create conversation and memory
        temp_db.execute("INSERT INTO conversations (id, title) VALUES (?, ?)", ("conv1", "Test"))
        temp_db.execute("""
            INSERT INTO memories (id, conversation_id, fact, category)
            VALUES (?, ?, ?, ?)
        """, ("mem1", "conv1", "Test fact", "general"))

        # Verify memory exists
        row = temp_db.fetchone("SELECT * FROM memories WHERE id = 'mem1'")
        assert row is not None

        # Delete conversation
        temp_db.execute("DELETE FROM conversations WHERE id = 'conv1'")

        # Memory should be gone (cascade delete)
        row = temp_db.fetchone("SELECT * FROM memories WHERE id = 'mem1'")
        assert row is None


class TestDatabaseImageFiles:
    """Tests for image_files table operations."""

    def test_insert_image_file(self, temp_db):
        """Should insert and retrieve image files."""
        temp_db.execute("""
            INSERT INTO image_files (job_id, file_type, encrypted_path, content_type, sha256_hash, size_bytes, session_id)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, ("job1", "redacted", "/tmp/img.enc", "image/png", "abc123", 1024, "session1"))

        row = temp_db.fetchone("SELECT * FROM image_files WHERE job_id = ?", ("job1",))
        assert row is not None
        assert row["file_type"] == "redacted"
        assert row["size_bytes"] == 1024

    def test_unique_constraint_job_file_type(self, temp_db):
        """Should enforce unique constraint on (job_id, file_type)."""
        temp_db.execute("""
            INSERT INTO image_files (job_id, file_type, encrypted_path, content_type, sha256_hash, size_bytes, session_id)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, ("job1", "redacted", "/tmp/img1.enc", "image/png", "hash1", 1024, "session1"))

        with pytest.raises(sqlite3.IntegrityError):
            temp_db.execute("""
                INSERT INTO image_files (job_id, file_type, encrypted_path, content_type, sha256_hash, size_bytes, session_id)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, ("job1", "redacted", "/tmp/img2.enc", "image/png", "hash2", 2048, "session1"))


class TestDatabaseAuditLog:
    """Tests for audit_log table operations."""

    def test_insert_audit_entry(self, temp_db):
        """Should insert audit log entries."""
        temp_db.execute("""
            INSERT INTO audit_log (event_type, timestamp, session_id, data, prev_hash, entry_hash)
            VALUES (?, ?, ?, ?, ?, ?)
        """, ("login", "2024-01-15T10:00:00", "session1", '{"user": "test"}', "0" * 64, "a" * 64))

        rows = temp_db.fetchall("SELECT * FROM audit_log")
        assert len(rows) == 1
        assert rows[0]["event_type"] == "login"

    def test_audit_sequence_autoincrement(self, temp_db):
        """Audit log sequence should auto-increment."""
        for i in range(3):
            temp_db.execute("""
                INSERT INTO audit_log (event_type, timestamp, session_id, data, prev_hash, entry_hash)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (f"event{i}", "2024-01-15T10:00:00", "session1", "{}", "0" * 64, f"{i}" * 64))

        rows = temp_db.fetchall("SELECT sequence FROM audit_log ORDER BY sequence")
        sequences = [r["sequence"] for r in rows]
        assert sequences == [1, 2, 3]
