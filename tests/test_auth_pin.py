"""
Tests for auth/pin.py - PIN validation with brute-force protection.

Tests cover:
- PIN format validation
- Weak PIN detection
- Lockout mechanism
- Attempt tracking
- Success/failure recording
"""

import pytest
import tempfile
from pathlib import Path
from datetime import datetime, timedelta
from unittest.mock import patch

from chief_resident.auth.pin import PinManager
from chief_resident.storage.database import Database
from chief_resident.constants import MAX_PIN_LENGTH, MAX_LOCKOUT_MINUTES


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def temp_db():
    """Create a temporary database."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        db = Database(db_path)
        db.connect()
        yield db
        db.close()


@pytest.fixture
def pin_manager(temp_db):
    """Create a PinManager with default settings."""
    return PinManager(temp_db)


@pytest.fixture
def strict_pin_manager(temp_db):
    """Create a PinManager with strict settings (3 attempts, 5 min lockout)."""
    return PinManager(temp_db, max_attempts=3, lockout_minutes=5)


# =============================================================================
# INITIALIZATION TESTS
# =============================================================================

class TestPinManagerInit:
    """Tests for PinManager initialization."""

    def test_default_settings(self, temp_db):
        """Should use default settings."""
        pm = PinManager(temp_db)
        assert pm._max_attempts == 5
        assert pm._lockout_minutes == 15
        assert pm._min_length == 6

    def test_custom_settings(self, temp_db):
        """Should accept custom settings."""
        pm = PinManager(
            temp_db,
            max_attempts=3,
            lockout_minutes=30,
            min_length=8
        )
        assert pm._max_attempts == 3
        assert pm._lockout_minutes == 30
        assert pm._min_length == 8


# =============================================================================
# FORMAT VALIDATION TESTS
# =============================================================================

class TestValidateFormat:
    """Tests for validate_format method."""

    def test_valid_pin(self, pin_manager):
        """Valid PIN should pass."""
        valid, error = pin_manager.validate_format("847293")
        assert valid is True
        assert error is None

    def test_too_short(self, pin_manager):
        """PIN shorter than min length should fail."""
        valid, error = pin_manager.validate_format("1234")
        assert valid is False
        assert "at least" in error.lower()

    def test_too_long(self, temp_db):
        """PIN longer than max length should fail."""
        pm = PinManager(temp_db)
        long_pin = "1" * (MAX_PIN_LENGTH + 1)
        valid, error = pm.validate_format(long_pin)
        assert valid is False
        assert "at most" in error.lower()

    def test_non_digit_characters(self, pin_manager):
        """PIN with non-digit characters should fail."""
        valid, error = pin_manager.validate_format("12ab56")
        assert valid is False
        assert "digits" in error.lower()

    def test_non_ascii_digits(self, pin_manager):
        """PIN with non-ASCII digits should fail."""
        # Arabic-Indic digits ١٢٣٤٥٦
        valid, error = pin_manager.validate_format("١٢٣٤٥٦")
        assert valid is False
        assert "digits" in error.lower()

    def test_empty_pin(self, pin_manager):
        """Empty PIN should fail."""
        valid, error = pin_manager.validate_format("")
        assert valid is False

    def test_whitespace_pin(self, pin_manager):
        """Whitespace PIN should fail."""
        valid, error = pin_manager.validate_format("      ")
        assert valid is False


# =============================================================================
# WEAK PIN DETECTION TESTS
# =============================================================================

class TestWeakPinDetection:
    """Tests for _is_weak_pin method."""

    def test_all_same_digits(self, pin_manager):
        """All same digits should be weak."""
        is_weak, reason = pin_manager._is_weak_pin("111111")
        assert is_weak is True
        assert "same digit" in reason.lower()

    def test_ascending_sequence(self, pin_manager):
        """Ascending sequence should be weak."""
        is_weak, reason = pin_manager._is_weak_pin("123456")
        assert is_weak is True
        assert "ascending" in reason.lower()

    def test_descending_sequence(self, pin_manager):
        """Descending sequence should be weak."""
        is_weak, reason = pin_manager._is_weak_pin("654321")
        assert is_weak is True
        assert "descending" in reason.lower()

    def test_repeating_pattern_two_digit(self, pin_manager):
        """Repeating two-digit pattern should be weak."""
        is_weak, reason = pin_manager._is_weak_pin("121212")
        assert is_weak is True
        assert "repeating" in reason.lower()

    def test_repeating_pattern_three_digit(self, pin_manager):
        """Repeating three-digit pattern should be weak."""
        is_weak, reason = pin_manager._is_weak_pin("123123")
        assert is_weak is True
        assert "repeating" in reason.lower()

    def test_strong_pin(self, pin_manager):
        """Strong PIN should not be weak."""
        is_weak, reason = pin_manager._is_weak_pin("847293")
        assert is_weak is False
        assert reason is None

    def test_partial_ascending_not_weak(self, pin_manager):
        """Partial ascending sequence should not be weak."""
        is_weak, reason = pin_manager._is_weak_pin("123487")
        assert is_weak is False

    def test_partial_repeating_not_weak(self, pin_manager):
        """Partial repeating pattern should not be weak."""
        is_weak, reason = pin_manager._is_weak_pin("121234")
        assert is_weak is False


# =============================================================================
# LOCKOUT TESTS
# =============================================================================

class TestLockout:
    """Tests for lockout mechanism."""

    def test_not_locked_initially(self, pin_manager):
        """Should not be locked initially."""
        is_locked, remaining = pin_manager.is_locked()
        assert is_locked is False
        assert remaining is None

    def test_locked_after_max_attempts(self, strict_pin_manager):
        """Should be locked after max failed attempts."""
        # Make 3 failed attempts
        for _ in range(3):
            strict_pin_manager.record_failure()

        is_locked, remaining = strict_pin_manager.is_locked()
        assert is_locked is True
        assert remaining is not None
        assert remaining > 0

    def test_lockout_expires(self, temp_db):
        """Lockout should expire after duration."""
        pm = PinManager(temp_db, max_attempts=1, lockout_minutes=1)

        # Trigger lockout
        pm.record_failure()
        is_locked, _ = pm.is_locked()
        assert is_locked is True

        # Simulate time passing by directly updating database
        past_time = datetime.now() - timedelta(minutes=2)
        temp_db.execute(
            "UPDATE auth_state SET locked_until = ? WHERE id = 1",
            (past_time.isoformat(),)
        )

        # Should no longer be locked
        is_locked, remaining = pm.is_locked()
        assert is_locked is False
        assert remaining is None

    def test_exponential_backoff(self, temp_db):
        """Lockout duration should increase exponentially."""
        pm = PinManager(temp_db, max_attempts=2, lockout_minutes=5)

        # First lockout (2 attempts)
        pm.record_failure()
        is_locked, first_seconds = pm.record_failure()
        assert is_locked is True
        first_duration = first_seconds / 60

        # Reset and do more failures
        temp_db.execute("UPDATE auth_state SET locked_until = NULL WHERE id = 1")

        # Second lockout (3 attempts total)
        pm.record_failure()
        is_locked, second_seconds = pm.record_failure()
        assert is_locked is True
        second_duration = second_seconds / 60

        # Second lockout should be longer
        assert second_duration >= first_duration

    def test_lockout_capped_at_max(self, temp_db):
        """Lockout should be capped at MAX_LOCKOUT_MINUTES."""
        pm = PinManager(temp_db, max_attempts=1, lockout_minutes=30)

        # Make many failures to trigger high exponential backoff
        for _ in range(20):
            pm.record_failure()
            # Reset lockout to allow more failures
            temp_db.execute("UPDATE auth_state SET locked_until = NULL WHERE id = 1")

        # Final lockout
        is_locked, seconds = pm.record_failure()
        minutes = seconds / 60

        assert minutes <= MAX_LOCKOUT_MINUTES


# =============================================================================
# ATTEMPT TRACKING TESTS
# =============================================================================

class TestAttemptTracking:
    """Tests for attempt tracking."""

    def test_attempts_remaining_initially(self, strict_pin_manager):
        """Should have full attempts remaining initially."""
        remaining = strict_pin_manager.get_attempts_remaining()
        assert remaining == 3

    def test_attempts_decrease_on_failure(self, strict_pin_manager):
        """Attempts remaining should decrease on failure."""
        strict_pin_manager.record_failure()
        remaining = strict_pin_manager.get_attempts_remaining()
        assert remaining == 2

        strict_pin_manager.record_failure()
        remaining = strict_pin_manager.get_attempts_remaining()
        assert remaining == 1

    def test_attempts_reset_on_success(self, strict_pin_manager):
        """Attempts should reset on success."""
        strict_pin_manager.record_failure()
        strict_pin_manager.record_failure()
        assert strict_pin_manager.get_attempts_remaining() == 1

        strict_pin_manager.record_success()
        assert strict_pin_manager.get_attempts_remaining() == 3

    def test_attempts_never_negative(self, strict_pin_manager):
        """Attempts remaining should never be negative."""
        # Make more failures than max attempts
        for _ in range(10):
            strict_pin_manager.record_failure()

        remaining = strict_pin_manager.get_attempts_remaining()
        assert remaining >= 0


# =============================================================================
# VALIDATE AND RECORD TESTS
# =============================================================================

class TestValidateAndRecord:
    """Tests for validate_and_record method."""

    def test_valid_pin_not_recorded(self, pin_manager):
        """Valid PIN should not record failure."""
        initial = pin_manager.get_attempts_remaining()
        valid, error = pin_manager.validate_and_record("847293")

        assert valid is True
        assert error is None
        assert pin_manager.get_attempts_remaining() == initial

    def test_invalid_pin_records_failure(self, pin_manager):
        """Invalid PIN should record failure."""
        initial = pin_manager.get_attempts_remaining()
        valid, error = pin_manager.validate_and_record("1234")  # Too short

        assert valid is False
        assert error is not None
        assert pin_manager.get_attempts_remaining() == initial - 1

    def test_weak_pin_records_failure(self, pin_manager):
        """Weak PIN should record failure."""
        initial = pin_manager.get_attempts_remaining()
        valid, error = pin_manager.validate_and_record("111111")  # All same digit

        assert valid is False
        assert "same digit" in error.lower()
        assert pin_manager.get_attempts_remaining() == initial - 1


# =============================================================================
# SUCCESS RECORDING TESTS
# =============================================================================

class TestRecordSuccess:
    """Tests for record_success method."""

    def test_resets_failures(self, strict_pin_manager):
        """record_success should reset failure count."""
        # Make some failures
        strict_pin_manager.record_failure()
        strict_pin_manager.record_failure()
        assert strict_pin_manager.get_attempts_remaining() == 1

        # Record success
        strict_pin_manager.record_success()
        assert strict_pin_manager.get_attempts_remaining() == 3

    def test_clears_lockout(self, temp_db):
        """record_success should clear lockout."""
        pm = PinManager(temp_db, max_attempts=1)

        # Trigger lockout
        pm.record_failure()
        is_locked, _ = pm.is_locked()
        assert is_locked is True

        # Record success
        pm.record_success()
        is_locked, _ = pm.is_locked()
        assert is_locked is False

    def test_updates_activity(self, pin_manager, temp_db):
        """record_success should update last_activity."""
        pin_manager.record_success()

        row = temp_db.fetchone("SELECT last_activity FROM auth_state WHERE id = 1")
        assert row["last_activity"] is not None


# =============================================================================
# STATE MANAGEMENT TESTS
# =============================================================================

class TestStateManagement:
    """Tests for internal state management."""

    def test_get_state_no_row(self, temp_db):
        """_get_state should handle missing auth_state row."""
        # Delete the auth_state row
        temp_db.execute("DELETE FROM auth_state")

        pm = PinManager(temp_db)
        attempts, locked = pm._get_state()

        assert attempts == 0
        assert locked is None

    def test_get_state_with_lockout(self, temp_db):
        """_get_state should parse lockout timestamp."""
        pm = PinManager(temp_db, max_attempts=1)
        pm.record_failure()

        attempts, locked = pm._get_state()
        assert attempts == 1
        assert locked is not None
        assert isinstance(locked, datetime)


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestPinManagerIntegration:
    """Integration tests for PinManager."""

    def test_full_lockout_cycle(self, temp_db):
        """Test complete lockout and unlock cycle."""
        pm = PinManager(temp_db, max_attempts=3, lockout_minutes=5)

        # Initial state
        assert pm.get_attempts_remaining() == 3
        is_locked, _ = pm.is_locked()
        assert is_locked is False

        # Make failures
        pm.record_failure()
        assert pm.get_attempts_remaining() == 2

        pm.record_failure()
        assert pm.get_attempts_remaining() == 1

        pm.record_failure()
        is_locked, remaining = pm.is_locked()
        assert is_locked is True
        assert remaining is not None

        # Simulate lockout expiring
        past_time = datetime.now() - timedelta(minutes=10)
        temp_db.execute(
            "UPDATE auth_state SET locked_until = ? WHERE id = 1",
            (past_time.isoformat(),)
        )

        # Check lockout expired and state reset
        is_locked, _ = pm.is_locked()
        assert is_locked is False

        # Attempts should be reset when lockout expires
        assert pm.get_attempts_remaining() == 3

    def test_format_validation_with_lockout(self, temp_db):
        """Format validation failures should contribute to lockout."""
        pm = PinManager(temp_db, max_attempts=2)

        # Invalid format
        pm.validate_and_record("1234")  # Too short
        assert pm.get_attempts_remaining() == 1

        # Another invalid
        pm.validate_and_record("111111")  # Weak PIN
        is_locked, _ = pm.is_locked()
        assert is_locked is True

    def test_success_during_lockout_approach(self, strict_pin_manager):
        """Success should reset state even during lockout approach."""
        # Almost locked out
        strict_pin_manager.record_failure()
        strict_pin_manager.record_failure()
        assert strict_pin_manager.get_attempts_remaining() == 1

        # Success should reset
        strict_pin_manager.record_success()
        assert strict_pin_manager.get_attempts_remaining() == 3

        # Can fail again
        strict_pin_manager.record_failure()
        assert strict_pin_manager.get_attempts_remaining() == 2
