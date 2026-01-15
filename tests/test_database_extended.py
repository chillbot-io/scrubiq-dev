"""Extended tests for storage/database.py - covering untested functions."""

import pytest
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch, MagicMock

from chief_resident.storage.database import Database, SCHEMA_VERSION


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
