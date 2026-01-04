"""SQLite database connection and schema management.

C1 FIX: Supports SQLCipher for encrypted database when available.
Install with: pip install sqlcipher3-binary

FIX: Hold lock for entire transaction to prevent concurrent access errors.

SECURITY FIX: Hard-fail if SQLCipher is not available in production mode.
Set CHIEF_RESIDENT_ENV=production or PROD=1 to enable production mode.
"""

import os
import sqlite3
import time
import threading
from pathlib import Path
from typing import Optional
from contextlib import contextmanager
import logging

logger = logging.getLogger(__name__)


# =============================================================================
# PRODUCTION MODE DETECTION
# =============================================================================
# Production mode requires SQLCipher for database encryption.
# Set any of these environment variables to enable production mode:
#   - CHIEF_RESIDENT_ENV=production
#   - PROD=1 (or true/yes)
#   - NODE_ENV=production
# =============================================================================

def _is_production_mode() -> bool:
    """Check if running in production mode."""
    # Check CHIEF_RESIDENT_ENV
    cr_env = os.environ.get("CHIEF_RESIDENT_ENV", "").lower()
    if cr_env == "production":
        return True
    
    # Check PROD flag
    prod_flag = os.environ.get("PROD", "").lower()
    if prod_flag in ("1", "true", "yes"):
        return True
    
    # Check NODE_ENV (common in containerized deployments)
    node_env = os.environ.get("NODE_ENV", "").lower()
    if node_env == "production":
        return True
    
    return False


_PRODUCTION_MODE = _is_production_mode()


# =============================================================================
# SQLCIPHER AVAILABILITY CHECK
# =============================================================================

_SQLCIPHER_AVAILABLE = False
try:
    import sqlcipher3
    _SQLCIPHER_AVAILABLE = True
    logger.info("SQLCipher available - database encryption enabled")
except ImportError:
    if _PRODUCTION_MODE:
        # SECURITY FIX: Hard-fail in production if SQLCipher not available
        raise RuntimeError(
            "\n" + "=" * 70 + "\n"
            "CRITICAL SECURITY ERROR: SQLCipher not installed!\n"
            "\n"
            "Chief Resident is running in PRODUCTION MODE but SQLCipher is not\n"
            "available. This means the database would be stored in PLAINTEXT,\n"
            "exposing sensitive PHI metadata including:\n"
            "  - Token patterns and mappings\n"
            "  - Session identifiers\n"
            "  - Audit logs\n"
            "\n"
            "This is a HIPAA violation risk and is not permitted in production.\n"
            "\n"
            "To fix this, install SQLCipher:\n"
            "  pip install sqlcipher3-binary\n"
            "\n"
            "If you are running in development/testing, unset the production\n"
            "environment variables:\n"
            "  - CHIEF_RESIDENT_ENV (currently: production)\n"
            "  - PROD (currently: 1)\n"
            "  - NODE_ENV (currently: production)\n"
            + "=" * 70
        )
    else:
        # Development mode - warn but continue
        logger.warning(
            "=" * 60 + "\n"
            "SECURITY WARNING: SQLCipher not installed!\n"
            "Database metadata is NOT encrypted at rest.\n"
            "This includes: session IDs, token patterns, audit logs.\n"
            "Install with: pip install sqlcipher3-binary\n"
            "\n"
            "NOTE: This would be a FATAL ERROR in production mode.\n"
            "Set CHIEF_RESIDENT_ENV=production to enable strict mode.\n" +
            "=" * 60
        )


def is_sqlcipher_available() -> bool:
    """Check if SQLCipher is available for use."""
    return _SQLCIPHER_AVAILABLE


def is_production_mode() -> bool:
    """Check if running in production mode."""
    return _PRODUCTION_MODE


SCHEMA_VERSION = 6

SCHEMA = """
-- Key storage (encrypted DEK, salt, KDF parameters)
CREATE TABLE IF NOT EXISTS keys (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    salt BLOB NOT NULL,
    encrypted_dek BLOB NOT NULL,
    scrypt_n INTEGER,
    created_at TEXT DEFAULT (datetime('now')),
    updated_at TEXT DEFAULT (datetime('now'))
);

-- Conversations
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT 'New conversation',
    created_at TEXT DEFAULT (datetime('now')),
    updated_at TEXT DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_conversations_updated ON conversations(updated_at DESC);

-- Messages (linked to conversation)
CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    redacted_content TEXT,
    normalized_content TEXT,
    spans_json TEXT,
    model TEXT,
    provider TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, created_at);

-- Token mappings (scoped to conversation)
CREATE TABLE IF NOT EXISTS tokens (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    token TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    lookup_hash TEXT NOT NULL,
    encrypted_value BLOB NOT NULL,
    encrypted_safe_harbor BLOB,
    created_at TEXT DEFAULT (datetime('now')),
    UNIQUE(session_id, token)
);

CREATE INDEX IF NOT EXISTS idx_tokens_session ON tokens(session_id);
CREATE INDEX IF NOT EXISTS idx_tokens_lookup ON tokens(session_id, lookup_hash);

-- Audit log with hash chain
CREATE TABLE IF NOT EXISTS audit_log (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    session_id TEXT NOT NULL,
    data TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_session ON audit_log(session_id);
CREATE INDEX IF NOT EXISTS idx_audit_timestamp ON audit_log(timestamp);

-- Encrypted image files (v6)
CREATE TABLE IF NOT EXISTS image_files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    file_type TEXT NOT NULL,  -- face_blurred, redacted, redacted_pdf
    encrypted_path TEXT NOT NULL,  -- relative path to .enc file
    original_filename TEXT,
    content_type TEXT NOT NULL,  -- image/png, application/pdf
    sha256_hash TEXT NOT NULL,  -- hash of plaintext for integrity
    size_bytes INTEGER NOT NULL,
    session_id TEXT NOT NULL,
    created_at TEXT DEFAULT (datetime('now')),
    UNIQUE(job_id, file_type)
);

CREATE INDEX IF NOT EXISTS idx_image_files_job ON image_files(job_id);
CREATE INDEX IF NOT EXISTS idx_image_files_session ON image_files(session_id);

-- Schema version tracking
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY
);

-- Auth state (failed attempts, lockout)
CREATE TABLE IF NOT EXISTS auth_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    failed_attempts INTEGER DEFAULT 0,
    locked_until TEXT,
    last_activity TEXT
);
"""

# Retry configuration for database locking
MAX_RETRIES = 5
RETRY_BASE_DELAY = 0.1  # seconds
RETRY_MAX_DELAY = 2.0   # seconds


class Database:
    """
    SQLite database manager with optional SQLCipher encryption.
    
    C1 FIX: When SQLCipher is available and encryption_key is provided,
    the entire database file is encrypted, protecting metadata like
    token patterns, session IDs, and audit logs.
    
    SECURITY FIX: In production mode (CHIEF_RESIDENT_ENV=production),
    SQLCipher is REQUIRED. The application will fail to start if
    SQLCipher is not installed.
    
    Thread-safe: Uses RLock to serialize all database access.
    WAL mode is enabled for better read concurrency, but writes are serialized.
    """

    def __init__(self, db_path: Path, encryption_key: Optional[bytes] = None):
        """
        Initialize database.
        
        Args:
            db_path: Path to database file
            encryption_key: Optional 32-byte key for SQLCipher encryption.
                           If provided and SQLCipher is available, database
                           will be encrypted at rest.
                           
        Raises:
            RuntimeError: In production mode, if encryption_key is provided
                         but SQLCipher is not available.
        """
        self.db_path = db_path
        self._encryption_key = encryption_key
        self._conn: Optional[sqlite3.Connection] = None
        self._encrypted = False
        self._lock = threading.RLock()  # Reentrant lock for thread safety
        
        # Additional production check: if key provided but no SQLCipher
        if encryption_key and not _SQLCIPHER_AVAILABLE and _PRODUCTION_MODE:
            raise RuntimeError(
                "Production mode requires SQLCipher for database encryption. "
                "Install with: pip install sqlcipher3-binary"
            )

    @property
    def is_encrypted(self) -> bool:
        """Check if database is using SQLCipher encryption."""
        return self._encrypted
    
    def _create_connection(self) -> sqlite3.Connection:
        """Create a new database connection."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Use SQLCipher if available and key provided
        if _SQLCIPHER_AVAILABLE and self._encryption_key:
            import sqlcipher3
            conn = sqlcipher3.connect(
                str(self.db_path),
                check_same_thread=False,
                isolation_level="DEFERRED",
                timeout=30.0  # 30 second timeout for locks
            )
            # Set encryption key (hex-encoded for safety)
            key_hex = self._encryption_key.hex()
            conn.execute(f"PRAGMA key = \"x'{key_hex}'\"")
            conn.execute("PRAGMA cipher_memory_security = ON")
            self._encrypted = True
        else:
            conn = sqlite3.connect(
                str(self.db_path),
                check_same_thread=False,
                isolation_level="DEFERRED",
                timeout=30.0  # 30 second timeout for locks
            )
            if self._encryption_key and not _SQLCIPHER_AVAILABLE:
                logger.warning(
                    "Encryption key provided but SQLCipher not available. "
                    "Database is NOT encrypted!"
                )

        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA busy_timeout = 30000")  # 30 second busy timeout
        conn.execute("PRAGMA synchronous = NORMAL")  # Faster with WAL
        
        return conn

    def connect(self) -> None:
        """Open database connection and ensure schema exists."""
        with self._lock:
            self._conn = self._create_connection()
            self._init_schema()

    def _init_schema(self) -> None:
        """Create tables if they don't exist."""
        self._conn.executescript(SCHEMA)

        # Check/set schema version
        cur = self._conn.execute("SELECT version FROM schema_version LIMIT 1")
        row = cur.fetchone()
        if row is None:
            self._conn.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))
        elif row["version"] != SCHEMA_VERSION:
            self._migrate(row["version"], SCHEMA_VERSION)

        # Ensure auth_state row exists
        self._conn.execute("""
            INSERT OR IGNORE INTO auth_state (id, failed_attempts) VALUES (1, 0)
        """)
        
        # Commit schema changes
        self._conn.commit()

    def _migrate(self, from_version: int, to_version: int) -> None:
        """
        Run schema migrations.
        
        Raises RuntimeError if migration path not implemented.
        """
        if from_version == to_version:
            return
        
        # Migration from v1 to v2: Add conversations and messages tables
        if from_version == 1 and to_version == 2:
            logger.info("Migrating database schema from v1 to v2...")
            self._conn.executescript("""
                -- Conversations
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT 'New conversation',
                    created_at TEXT DEFAULT (datetime('now')),
                    updated_at TEXT DEFAULT (datetime('now'))
                );
                CREATE INDEX IF NOT EXISTS idx_conversations_updated ON conversations(updated_at DESC);
                
                -- Messages
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
                    content TEXT NOT NULL,
                    redacted_content TEXT,
                    model TEXT,
                    provider TEXT,
                    created_at TEXT DEFAULT (datetime('now')),
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id, created_at);
            """)
            self._conn.execute("UPDATE schema_version SET version = ?", (to_version,))
            self._conn.commit()
            logger.info("Migration to v2 complete")
            return
        
        # Migration from v2 to v3: Add scrypt_n column to keys table
        if from_version == 2 and to_version == 3:
            logger.info("Migrating database schema from v2 to v3...")
            self._conn.execute("""
                ALTER TABLE keys ADD COLUMN scrypt_n INTEGER
            """)
            self._conn.execute("UPDATE schema_version SET version = ?", (to_version,))
            self._conn.commit()
            logger.info("Migration to v3 complete")
            return
        
        # Migration from v3 to v4: Add spans_json column to messages table
        if from_version == 3 and to_version == 4:
            logger.info("Migrating database schema from v3 to v4...")
            self._conn.execute("""
                ALTER TABLE messages ADD COLUMN spans_json TEXT
            """)
            self._conn.execute("UPDATE schema_version SET version = ?", (to_version,))
            self._conn.commit()
            logger.info("Migration to v4 complete")
            return
        
        # Migration from v4 to v5: Add normalized_content column to messages table
        if from_version == 4 and to_version == 5:
            logger.info("Migrating database schema from v4 to v5...")
            self._conn.execute("""
                ALTER TABLE messages ADD COLUMN normalized_content TEXT
            """)
            self._conn.execute("UPDATE schema_version SET version = ?", (to_version,))
            self._conn.commit()
            logger.info("Migration to v5 complete")
            return
        
        # Migration from v5 to v6: Add image_files table for encrypted image storage
        if from_version == 5 and to_version == 6:
            logger.info("Migrating database schema from v5 to v6...")
            self._conn.executescript("""
                -- Encrypted image files
                CREATE TABLE IF NOT EXISTS image_files (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    encrypted_path TEXT NOT NULL,
                    original_filename TEXT,
                    content_type TEXT NOT NULL,
                    sha256_hash TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    session_id TEXT NOT NULL,
                    created_at TEXT DEFAULT (datetime('now')),
                    UNIQUE(job_id, file_type)
                );
                CREATE INDEX IF NOT EXISTS idx_image_files_job ON image_files(job_id);
                CREATE INDEX IF NOT EXISTS idx_image_files_session ON image_files(session_id);
            """)
            self._conn.execute("UPDATE schema_version SET version = ?", (to_version,))
            self._conn.commit()
            logger.info("Migration to v6 complete")
            return
        
        # Chain migrations to v6
        if from_version < 6 and to_version == 6:
            if from_version < 5:
                self._migrate(from_version, 5)
            self._migrate(5, 6)
            return
        
        # Chain migrations to v5 (legacy)
        if from_version < 5 and to_version == 5:
            if from_version < 4:
                self._migrate(from_version, 4)
            self._migrate(4, 5)
            return
        
        # Chain migrations to v4 (legacy)
        if from_version < 4 and to_version == 4:
            if from_version < 3:
                self._migrate(from_version, 3)
            self._migrate(3, 4)
            return
        
        # Chain migrations to v3 (legacy)
        if from_version < 3 and to_version == 3:
            if from_version < 2:
                self._migrate(from_version, 2)
            self._migrate(2, 3)
            return
        
        raise RuntimeError(
            f"No migration path from schema v{from_version} to v{to_version}. "
            "Database may need to be rebuilt."
        )

    def checkpoint(self) -> None:
        """
        Force WAL checkpoint.
        
        Transfers data from WAL to main database file.
        Useful before backup or when WAL file grows large.
        
        Note: This should be called when no transactions are active.
        """
        if not self.conn.in_transaction:
            self.conn.execute("PRAGMA wal_checkpoint(PASSIVE)")

    def close(self) -> None:
        """Close database connection."""
        with self._lock:
            if self._conn:
                self._conn.close()
                self._conn = None

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("Database not connected")
        return self._conn

    def _execute_with_retry(self, func, *args, **kwargs):
        """Execute a database operation with retry logic for locking errors."""
        last_error = None
        delay = RETRY_BASE_DELAY
        
        for attempt in range(MAX_RETRIES):
            try:
                return func(*args, **kwargs)
            except sqlite3.OperationalError as e:
                error_msg = str(e).lower()
                if "locked" in error_msg or "busy" in error_msg:
                    last_error = e
                    if attempt < MAX_RETRIES - 1:
                        logger.warning(
                            f"Database locked, retry {attempt + 1}/{MAX_RETRIES} "
                            f"after {delay:.2f}s"
                        )
                        time.sleep(delay)
                        delay = min(delay * 2, RETRY_MAX_DELAY)  # Exponential backoff
                        continue
                raise  # Re-raise non-locking errors immediately
        
        # All retries exhausted
        raise sqlite3.OperationalError(
            f"Database locked after {MAX_RETRIES} retries: {last_error}"
        )

    @contextmanager
    def transaction(self):
        """
        Context manager for atomic transactions.
        
        FIX: Hold lock for ENTIRE transaction duration to prevent
        concurrent access errors. This serializes writes but ensures
        data consistency.
        
        Uses IMMEDIATE mode to acquire write lock immediately,
        preventing deadlocks in concurrent scenarios.
        """
        with self._lock:  # Hold lock for entire transaction
            in_transaction = self.conn.in_transaction
            
            if not in_transaction:
                self._execute_with_retry(lambda: self.conn.execute("BEGIN IMMEDIATE"))
            
            try:
                yield self.conn
                if not in_transaction:
                    self._execute_with_retry(lambda: self.conn.execute("COMMIT"))
            except Exception:
                if not in_transaction:
                    try:
                        self.conn.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass  # Ignore rollback errors (connection may be dead)
                raise

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        """Execute SQL with parameters (with retry logic)."""
        with self._lock:
            return self._execute_with_retry(lambda: self.conn.execute(sql, params))

    def executemany(self, sql: str, params_list: list) -> sqlite3.Cursor:
        """Execute SQL for multiple parameter sets (with retry logic)."""
        with self._lock:
            return self._execute_with_retry(lambda: self.conn.executemany(sql, params_list))

    def fetchone(self, sql: str, params: tuple = ()) -> Optional[sqlite3.Row]:
        """Execute and fetch single row (with retry logic)."""
        with self._lock:
            return self._execute_with_retry(lambda: self.conn.execute(sql, params).fetchone())

    def fetchall(self, sql: str, params: tuple = ()) -> list:
        """Execute and fetch all rows (with retry logic)."""
        with self._lock:
            return self._execute_with_retry(lambda: self.conn.execute(sql, params).fetchall())

    def has_keys(self) -> bool:
        """Check if encryption keys are stored."""
        row = self.fetchone("SELECT 1 FROM keys WHERE id = 1")
        return row is not None

    def get_stored_scrypt_n(self) -> Optional[int]:
        """
        Get stored scrypt_n parameter without loading keys.
        
        Used for pre-auth check to determine if vault needs KDF upgrade.
        Returns None if no vault exists or scrypt_n not stored.
        """
        row = self.fetchone("SELECT scrypt_n FROM keys WHERE id = 1")
        if row:
            return row["scrypt_n"]
        return None

    def store_keys(self, salt: bytes, encrypted_dek: bytes, scrypt_n: Optional[int] = None) -> None:
        """Store or update encryption keys with KDF parameters."""
        self.execute("""
            INSERT INTO keys (id, salt, encrypted_dek, scrypt_n)
            VALUES (1, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                encrypted_dek = excluded.encrypted_dek,
                scrypt_n = excluded.scrypt_n,
                updated_at = datetime('now')
        """, (salt, encrypted_dek, scrypt_n))

    def load_keys(self) -> Optional[tuple]:
        """Load stored encryption keys and KDF parameters."""
        row = self.fetchone("SELECT salt, encrypted_dek, scrypt_n FROM keys WHERE id = 1")
        if row:
            return row["salt"], row["encrypted_dek"], row["scrypt_n"]
        return None
