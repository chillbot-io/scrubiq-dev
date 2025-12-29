"""
Chief Resident - Database Unit Tests
=====================================

Tests for SQLite database connection, schema management, and transactions.
Security-critical: Database layer protects encrypted PHI storage.
"""

import tempfile
import pytest
from pathlib import Path
from unittest.mock import patch, Mock
import threading
import time


class TestDatabaseCreation:
    """Tests for database initialization."""
    
    def test_create_database(self):
        """Should create database file on connect."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            assert db_path.exists()
            
            db.close()
    
    def test_create_parent_directories(self):
        """Should create parent directories if needed."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "subdir" / "deep" / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            assert db_path.exists()
            assert db_path.parent.exists()
            
            db.close()
    
    def test_schema_created(self):
        """Should create schema tables on connect."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            # Check tables exist
            tables = db.fetchall(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
            table_names = {row["name"] for row in tables}
            
            assert "keys" in table_names
            assert "conversations" in table_names
            assert "messages" in table_names
            assert "tokens" in table_names
            assert "audit_log" in table_names
            assert "auth_state" in table_names
            
            db.close()


class TestDatabaseEncryption:
    """Tests for SQLCipher encryption support."""
    
    def test_encryption_key_stored(self):
        """Encryption key should be stored but database accessible."""
        from chief_resident.storage.database import Database, _SQLCIPHER_AVAILABLE
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            key = b"0" * 32  # 32-byte key
            
            db = Database(db_path, encryption_key=key)
            db.connect()
            
            # Database should work
            db.execute("SELECT 1")
            
            # Check if encrypted (if SQLCipher available)
            if _SQLCIPHER_AVAILABLE:
                assert db.is_encrypted
            
            db.close()
    
    def test_no_encryption_without_key(self):
        """Database should not be encrypted without key."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)  # No encryption_key
            db.connect()
            
            assert not db.is_encrypted
            
            db.close()


class TestTransactions:
    """Tests for transaction management."""
    
    def test_transaction_commits(self):
        """Transaction should commit on success."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            # Create a test table without CHECK constraint
            db.execute("CREATE TABLE test_txn (id INTEGER PRIMARY KEY, value INTEGER)")
            
            with db.transaction():
                db.execute("INSERT INTO test_txn (id, value) VALUES (1, 42)")
            
            # Should be committed
            row = db.fetchone("SELECT value FROM test_txn WHERE id = 1")
            assert row["value"] == 42
            
            db.close()
    
    def test_transaction_rollback_on_error(self):
        """Transaction should rollback on exception."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            # Create a test table without CHECK constraint
            db.execute("CREATE TABLE test_txn (id INTEGER PRIMARY KEY, value INTEGER)")
            
            try:
                with db.transaction():
                    db.execute("INSERT INTO test_txn (id, value) VALUES (99, 5)")
                    raise ValueError("Test error")
            except ValueError:
                pass
            
            # Should be rolled back (id=99 should not exist)
            row = db.fetchone("SELECT value FROM test_txn WHERE id = 99")
            assert row is None
            
            db.close()
    
    def test_nested_transactions(self):
        """Nested transactions should handle properly."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            # Outer transaction
            with db.transaction():
                db.execute("UPDATE auth_state SET failed_attempts = 1 WHERE id = 1")
                
                # Inner transaction (should not start new transaction)
                with db.transaction():
                    db.execute("UPDATE auth_state SET failed_attempts = 2 WHERE id = 1")
            
            row = db.fetchone("SELECT failed_attempts FROM auth_state WHERE id = 1")
            assert row["failed_attempts"] == 2
            
            db.close()


class TestKeyStorage:
    """Tests for encryption key storage."""
    
    def test_store_and_load_keys(self):
        """Should store and retrieve encryption keys."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            salt = b"test_salt_12345"
            encrypted_dek = b"encrypted_dek_bytes"
            scrypt_n = 16384
            
            db.store_keys(salt, encrypted_dek, scrypt_n)
            
            loaded = db.load_keys()
            
            assert loaded is not None
            assert loaded[0] == salt
            assert loaded[1] == encrypted_dek
            assert loaded[2] == scrypt_n
            
            db.close()
    
    def test_has_keys_false_initially(self):
        """has_keys should return False before storing keys."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            assert not db.has_keys()
            
            db.close()
    
    def test_has_keys_true_after_store(self):
        """has_keys should return True after storing keys."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            db.store_keys(b"salt", b"dek", 16384)
            
            assert db.has_keys()
            
            db.close()
    
    def test_update_keys(self):
        """Keys should be updateable."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            db.store_keys(b"salt1", b"dek1", 16384)
            db.store_keys(b"salt1", b"dek2", 32768)  # Update DEK and scrypt_n
            
            loaded = db.load_keys()
            assert loaded[1] == b"dek2"
            assert loaded[2] == 32768
            
            db.close()


class TestAuthState:
    """Tests for authentication state."""
    
    def test_auth_state_initialized(self):
        """Auth state should be initialized with defaults."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            row = db.fetchone("SELECT failed_attempts FROM auth_state WHERE id = 1")
            
            assert row is not None
            assert row["failed_attempts"] == 0
            
            db.close()


class TestWALMode:
    """Tests for Write-Ahead Logging mode."""
    
    def test_wal_mode_enabled(self):
        """WAL mode should be enabled."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            row = db.fetchone("PRAGMA journal_mode")
            
            assert row[0].lower() == "wal"
            
            db.close()
    
    def test_checkpoint(self):
        """Checkpoint should be callable."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            # Should not raise
            db.checkpoint()
            
            db.close()


class TestConcurrency:
    """Tests for thread-safe database access."""
    
    def test_concurrent_reads(self):
        """Multiple threads should be able to read concurrently."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            results = []
            errors = []
            
            def reader():
                try:
                    for _ in range(10):
                        row = db.fetchone("SELECT 1 as val")
                        results.append(row["val"])
                except Exception as e:
                    errors.append(e)
            
            threads = [threading.Thread(target=reader) for _ in range(5)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            
            assert len(errors) == 0
            assert len(results) == 50
            
            db.close()
    
    def test_lock_serializes_writes(self):
        """Writes should be serialized by lock."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            # Add counter column
            db.execute("""
                CREATE TABLE test_counter (
                    id INTEGER PRIMARY KEY,
                    value INTEGER DEFAULT 0
                )
            """)
            db.execute("INSERT INTO test_counter (id, value) VALUES (1, 0)")
            db.conn.commit()
            
            errors = []
            
            def incrementer():
                try:
                    for _ in range(10):
                        with db.transaction():
                            row = db.fetchone("SELECT value FROM test_counter WHERE id = 1")
                            new_val = row["value"] + 1
                            db.execute("UPDATE test_counter SET value = ? WHERE id = 1", (new_val,))
                except Exception as e:
                    errors.append(e)
            
            threads = [threading.Thread(target=incrementer) for _ in range(3)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            
            # Should have no errors
            assert len(errors) == 0, f"Errors: {errors}"
            
            # Final value should be 30 (3 threads * 10 increments)
            row = db.fetchone("SELECT value FROM test_counter WHERE id = 1")
            assert row["value"] == 30
            
            db.close()


class TestRetryLogic:
    """Tests for database locking retry logic."""
    
    def test_retry_on_locked(self):
        """Should retry on database locked errors."""
        from chief_resident.storage.database import Database
        import sqlite3
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            call_count = 0
            
            def failing_then_succeeding():
                nonlocal call_count
                call_count += 1
                if call_count < 3:
                    raise sqlite3.OperationalError("database is locked")
                return "success"
            
            result = db._execute_with_retry(failing_then_succeeding)
            
            assert result == "success"
            assert call_count == 3  # Failed twice, succeeded on third
            
            db.close()
    
    def test_non_lock_errors_not_retried(self):
        """Non-locking errors should raise immediately."""
        from chief_resident.storage.database import Database
        import sqlite3
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            call_count = 0
            
            def always_fails():
                nonlocal call_count
                call_count += 1
                raise sqlite3.OperationalError("syntax error")
            
            with pytest.raises(sqlite3.OperationalError, match="syntax error"):
                db._execute_with_retry(always_fails)
            
            assert call_count == 1  # Only called once
            
            db.close()


class TestConnectionState:
    """Tests for connection state management."""
    
    def test_conn_property_requires_connection(self):
        """conn property should raise if not connected."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            
            with pytest.raises(RuntimeError, match="not connected"):
                _ = db.conn
    
    def test_close_clears_connection(self):
        """close should clear connection."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            assert db._conn is not None
            
            db.close()
            
            assert db._conn is None


class TestSchemaVersion:
    """Tests for schema version tracking."""
    
    def test_schema_version_stored(self):
        """Schema version should be tracked."""
        from chief_resident.storage.database import Database, SCHEMA_VERSION
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            row = db.fetchone("SELECT version FROM schema_version")
            assert row["version"] == SCHEMA_VERSION
            
            db.close()


class TestQueryMethods:
    """Tests for query convenience methods."""
    
    def test_execute(self):
        """execute should run queries."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            cursor = db.execute("SELECT 1 + 1 as result")
            row = cursor.fetchone()
            
            assert row["result"] == 2
            
            db.close()
    
    def test_fetchone(self):
        """fetchone should return single row."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            row = db.fetchone("SELECT 42 as answer")
            
            assert row["answer"] == 42
            
            db.close()
    
    def test_fetchall(self):
        """fetchall should return all rows."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            db.execute("CREATE TABLE test (val INTEGER)")
            db.execute("INSERT INTO test VALUES (1), (2), (3)")
            db.conn.commit()
            
            rows = db.fetchall("SELECT val FROM test ORDER BY val")
            
            assert len(rows) == 3
            assert [r["val"] for r in rows] == [1, 2, 3]
            
            db.close()
    
    def test_executemany(self):
        """executemany should insert multiple rows."""
        from chief_resident.storage.database import Database
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            
            db = Database(db_path)
            db.connect()
            
            db.execute("CREATE TABLE test (val INTEGER)")
            db.executemany("INSERT INTO test VALUES (?)", [(1,), (2,), (3,)])
            db.conn.commit()
            
            rows = db.fetchall("SELECT COUNT(*) as cnt FROM test")
            
            assert rows[0]["cnt"] == 3
            
            db.close()
