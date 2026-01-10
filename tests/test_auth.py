"""
Tests for auth module - PIN validation and session timeout.

Tests cover:
- PinManager: PIN format validation, weak PIN rejection, lockout logic, exponential backoff
- SessionTimeout: Session expiry detection, activity tracking
"""

import sqlite3
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest

from chief_resident.auth.pin import PinManager
from chief_resident.auth.timeout import SessionTimeout
from chief_resident.constants import MAX_PIN_LENGTH, MAX_LOCKOUT_MINUTES


# =============================================================================
# FIXTURES
# =============================================================================

class MockDatabase:
    """In-memory SQLite database for testing."""

    def __init__(self):
        self._conn = sqlite3.connect(":memory:")
        self._conn.row_factory = sqlite3.Row
        self._setup_schema()

    def _setup_schema(self):
        """Create auth_state table."""
        self._conn.execute("""
            CREATE TABLE auth_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                failed_attempts INTEGER DEFAULT 0,
                locked_until TEXT,
                last_activity TEXT
            )
        """)
        self._conn.execute("""
            INSERT INTO auth_state (id, failed_attempts) VALUES (1, 0)
        """)
        self._conn.commit()

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        cursor = self._conn.execute(sql, params)
        self._conn.commit()
        return cursor

    def fetchone(self, sql: str, params: tuple = ()) -> sqlite3.Row:
        return self._conn.execute(sql, params).fetchone()


@pytest.fixture
def mock_db():
    """Create a mock database for testing."""
    return MockDatabase()


@pytest.fixture
def pin_manager(mock_db):
    """Create a PinManager with default settings."""
    return PinManager(mock_db, max_attempts=3, lockout_minutes=5, min_length=6)


@pytest.fixture
def session_timeout(mock_db):
    """Create a SessionTimeout with short timeout for testing."""
    return SessionTimeout(mock_db, timeout_minutes=1)


# =============================================================================
# PIN FORMAT VALIDATION TESTS
# =============================================================================

class TestPinFormatValidation:
    """Test PIN format validation rules."""

    def test_valid_pin(self, pin_manager):
        """Valid PIN passes validation."""
        valid, error = pin_manager.validate_format("847291")
        assert valid is True
        assert error is None

    def test_pin_too_short(self, pin_manager):
        """PIN below minimum length is rejected."""
        valid, error = pin_manager.validate_format("12345")
        assert valid is False
        assert "at least 6" in error

    def test_pin_too_long(self, pin_manager):
        """PIN above maximum length is rejected."""
        valid, error = pin_manager.validate_format("1" * (MAX_PIN_LENGTH + 1))
        assert valid is False
        assert "at most" in error

    def test_pin_non_numeric(self, pin_manager):
        """PIN with non-numeric characters is rejected."""
        valid, error = pin_manager.validate_format("12345a")
        assert valid is False
        assert "digits" in error.lower()

    def test_pin_unicode_digits_rejected(self, pin_manager):
        """Unicode digits (non-ASCII) are rejected."""
        # Arabic-Indic digits
        valid, error = pin_manager.validate_format("١٢٣٤٥٦")
        assert valid is False
        assert "digits" in error.lower()

    def test_pin_with_spaces(self, pin_manager):
        """PIN with spaces is rejected."""
        valid, error = pin_manager.validate_format("123 456")
        assert valid is False


# =============================================================================
# WEAK PIN DETECTION TESTS
# =============================================================================

class TestWeakPinDetection:
    """Test detection of weak/common PIN patterns."""

    def test_all_same_digit_rejected(self, pin_manager):
        """PIN with all same digits is rejected."""
        valid, error = pin_manager.validate_format("111111")
        assert valid is False
        assert "same digit" in error.lower()

    def test_ascending_sequence_rejected(self, pin_manager):
        """Sequential ascending PIN is rejected."""
        valid, error = pin_manager.validate_format("123456")
        assert valid is False
        assert "sequential" in error.lower()

    def test_descending_sequence_rejected(self, pin_manager):
        """Sequential descending PIN is rejected."""
        valid, error = pin_manager.validate_format("654321")
        assert valid is False
        assert "sequential" in error.lower()

    def test_repeating_pattern_rejected(self, pin_manager):
        """Repeating pattern PIN is rejected."""
        valid, error = pin_manager.validate_format("121212")
        assert valid is False
        assert "pattern" in error.lower()

    def test_longer_repeating_pattern_rejected(self, pin_manager):
        """Longer repeating pattern is rejected."""
        valid, error = pin_manager.validate_format("123123")
        assert valid is False
        assert "pattern" in error.lower()

    def test_non_repeating_pattern_accepted(self, pin_manager):
        """Non-repeating PIN is accepted."""
        valid, error = pin_manager.validate_format("847291")
        assert valid is True

    def test_partial_sequence_accepted(self, pin_manager):
        """PIN with partial sequence is accepted (not fully sequential)."""
        valid, error = pin_manager.validate_format("123489")
        assert valid is True


# =============================================================================
# LOCKOUT LOGIC TESTS
# =============================================================================

class TestLockoutLogic:
    """Test account lockout after failed attempts."""

    def test_not_locked_initially(self, pin_manager):
        """Account is not locked initially."""
        locked, remaining = pin_manager.is_locked()
        assert locked is False
        assert remaining is None

    def test_lockout_after_max_attempts(self, pin_manager):
        """Account locks after max failed attempts."""
        # Fail max_attempts times
        for _ in range(3):
            pin_manager.record_failure()

        locked, remaining = pin_manager.is_locked()
        assert locked is True
        assert remaining > 0

    def test_attempts_remaining_decreases(self, pin_manager):
        """Attempts remaining decreases with each failure."""
        assert pin_manager.get_attempts_remaining() == 3

        pin_manager.record_failure()
        assert pin_manager.get_attempts_remaining() == 2

        pin_manager.record_failure()
        assert pin_manager.get_attempts_remaining() == 1

    def test_success_resets_attempts(self, pin_manager):
        """Successful PIN entry resets failure count."""
        pin_manager.record_failure()
        pin_manager.record_failure()
        assert pin_manager.get_attempts_remaining() == 1

        pin_manager.record_success()
        assert pin_manager.get_attempts_remaining() == 3

    def test_success_clears_lockout(self, mock_db):
        """Success after lockout clears the lock."""
        pm = PinManager(mock_db, max_attempts=1, lockout_minutes=5)

        # Trigger lockout
        pm.record_failure()
        locked, _ = pm.is_locked()
        assert locked is True

        # Record success (simulating correct PIN after waiting)
        pm.record_success()
        locked, _ = pm.is_locked()
        assert locked is False


# =============================================================================
# EXPONENTIAL BACKOFF TESTS
# =============================================================================

class TestExponentialBackoff:
    """Test exponential backoff on repeated lockouts."""

    def test_first_lockout_duration(self, mock_db):
        """First lockout uses base duration."""
        pm = PinManager(mock_db, max_attempts=2, lockout_minutes=5)

        pm.record_failure()
        is_locked, seconds = pm.record_failure()

        assert is_locked is True
        # First lockout: 5 minutes = 300 seconds
        assert seconds == 300

    def test_exponential_increase(self, mock_db):
        """Subsequent lockouts double in duration."""
        pm = PinManager(mock_db, max_attempts=2, lockout_minutes=5)

        # First lockout
        pm.record_failure()
        pm.record_failure()

        # Simulate lock expiry by clearing it
        pm._update_state(2, None)

        # Third failure (still locked due to accumulated failures)
        _, seconds = pm.record_failure()

        # Should be 5 * 2 = 10 minutes = 600 seconds
        assert seconds == 600

    def test_backoff_capped_at_max(self, mock_db):
        """Backoff is capped at MAX_LOCKOUT_MINUTES."""
        pm = PinManager(mock_db, max_attempts=1, lockout_minutes=720)  # 12 hours

        pm.record_failure()  # First lockout: 720 min
        pm._update_state(1, None)

        _, seconds = pm.record_failure()  # Would be 1440 min, capped at MAX

        # Should be capped at MAX_LOCKOUT_MINUTES (1440 = 24 hours)
        assert seconds <= MAX_LOCKOUT_MINUTES * 60


# =============================================================================
# VALIDATE AND RECORD TESTS
# =============================================================================

class TestValidateAndRecord:
    """Test validate_and_record which penalizes format errors."""

    def test_format_error_counts_as_failure(self, pin_manager):
        """Format validation errors count toward lockout."""
        initial_attempts = pin_manager.get_attempts_remaining()

        # Invalid format
        valid, _ = pin_manager.validate_and_record("123")
        assert valid is False

        # Should have consumed an attempt
        assert pin_manager.get_attempts_remaining() == initial_attempts - 1

    def test_valid_format_no_penalty(self, pin_manager):
        """Valid format doesn't consume attempts."""
        initial_attempts = pin_manager.get_attempts_remaining()

        valid, _ = pin_manager.validate_and_record("847291")
        assert valid is True

        # Attempts unchanged
        assert pin_manager.get_attempts_remaining() == initial_attempts


# =============================================================================
# SESSION TIMEOUT TESTS
# =============================================================================

class TestSessionTimeout:
    """Test session timeout functionality."""

    def test_expired_when_no_activity(self, session_timeout):
        """Session is expired when no activity recorded."""
        assert session_timeout.is_expired() is True

    def test_not_expired_after_touch(self, session_timeout):
        """Session is not expired immediately after touch."""
        session_timeout.touch()
        assert session_timeout.is_expired() is False

    def test_expired_after_timeout(self, mock_db):
        """Session expires after timeout period."""
        st = SessionTimeout(mock_db, timeout_minutes=1)
        st.touch()

        # Manually set last_activity to past
        past = (datetime.now() - timedelta(minutes=2)).isoformat()
        mock_db.execute(
            "UPDATE auth_state SET last_activity = ? WHERE id = 1",
            (past,)
        )

        assert st.is_expired() is True

    def test_remaining_seconds(self, session_timeout):
        """Get remaining seconds until timeout."""
        session_timeout.touch()

        remaining = session_timeout.get_remaining_seconds()
        assert remaining is not None
        assert 0 < remaining <= 60  # 1 minute timeout

    def test_remaining_none_when_expired(self, mock_db):
        """Remaining seconds is None when expired."""
        st = SessionTimeout(mock_db, timeout_minutes=1)
        st.touch()

        # Expire the session
        past = (datetime.now() - timedelta(minutes=2)).isoformat()
        mock_db.execute(
            "UPDATE auth_state SET last_activity = ? WHERE id = 1",
            (past,)
        )

        assert st.get_remaining_seconds() is None

    def test_reset_extends_session(self, session_timeout):
        """Reset extends the session timeout."""
        session_timeout.touch()

        # Wait a tiny bit
        import time
        time.sleep(0.01)

        remaining_before = session_timeout.get_remaining_seconds()
        session_timeout.reset()
        remaining_after = session_timeout.get_remaining_seconds()

        # After reset, should have more or equal time
        assert remaining_after >= remaining_before


# =============================================================================
# EDGE CASES
# =============================================================================

class TestAuthEdgeCases:
    """Test edge cases and error handling."""

    def test_empty_pin(self, pin_manager):
        """Empty PIN is rejected."""
        valid, error = pin_manager.validate_format("")
        assert valid is False

    def test_lockout_expiry_check(self, mock_db):
        """Lockout automatically clears when checked after expiry."""
        pm = PinManager(mock_db, max_attempts=1, lockout_minutes=1)

        pm.record_failure()  # Lock the account
        locked, _ = pm.is_locked()
        assert locked is True

        # Manually set lockout to past
        past = (datetime.now() - timedelta(minutes=2)).isoformat()
        mock_db.execute(
            "UPDATE auth_state SET locked_until = ? WHERE id = 1",
            (past,)
        )

        # Should auto-clear on check
        locked, _ = pm.is_locked()
        assert locked is False
        assert pm.get_attempts_remaining() == 1  # Reset to max

    def test_concurrent_failures(self, mock_db):
        """Multiple rapid failures are all counted."""
        pm = PinManager(mock_db, max_attempts=5)

        for i in range(5):
            pm.record_failure()

        assert pm.get_attempts_remaining() == 0
        locked, _ = pm.is_locked()
        assert locked is True
