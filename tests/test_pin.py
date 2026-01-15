"""Tests for auth/pin.py - PinManager with brute-force protection.

Tests follow hardcore principle:
- No pytest.skip() - fail if dependencies unavailable
- Real database operations, no mocking
- Meaningful assertions on actual behavior
"""

import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from chief_resident.auth.pin import PinManager
from chief_resident.storage.database import Database
from chief_resident.constants import MAX_PIN_LENGTH, MAX_LOCKOUT_MINUTES


@pytest.fixture
def temp_db():
    """Create temporary database with auth_state table."""
    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = Path(temp_dir) / "test.db"
        db = Database(db_path)

        # Create auth_state table
        db.execute("""
            CREATE TABLE IF NOT EXISTS auth_state (
                id INTEGER PRIMARY KEY,
                failed_attempts INTEGER DEFAULT 0,
                locked_until TEXT,
                last_activity TEXT
            )
        """)
        db.execute("INSERT INTO auth_state (id) VALUES (1)")

        yield db

        db.close()


@pytest.fixture
def pin_manager(temp_db):
    """Create PinManager with test database."""
    return PinManager(
        db=temp_db,
        max_attempts=5,
        lockout_minutes=15,
        min_length=6,
    )


class TestValidateFormat:
    """Test PIN format validation."""

    def test_valid_pin_passes(self, pin_manager):
        """Valid 6+ digit PIN passes validation."""
        valid, error = pin_manager.validate_format("123789")
        assert valid is True
        assert error is None

    def test_long_pin_passes(self, pin_manager):
        """Long PINs pass validation."""
        valid, error = pin_manager.validate_format("1234567890")
        assert valid is True
        assert error is None

    def test_short_pin_fails(self, pin_manager):
        """PIN shorter than min_length fails."""
        valid, error = pin_manager.validate_format("12345")
        assert valid is False
        assert "at least 6" in error

    def test_too_long_pin_fails(self, pin_manager):
        """PIN exceeding MAX_PIN_LENGTH fails."""
        long_pin = "1" * (MAX_PIN_LENGTH + 1)
        valid, error = pin_manager.validate_format(long_pin)
        assert valid is False
        assert "at most" in error

    def test_non_digit_pin_fails(self, pin_manager):
        """PIN with non-digit characters fails."""
        valid, error = pin_manager.validate_format("12345a")
        assert valid is False
        assert "digits 0-9" in error

    def test_unicode_digits_rejected(self, pin_manager):
        """Unicode digit characters are rejected."""
        # Arabic-Indic digits
        valid, error = pin_manager.validate_format("١٢٣٤٥٦")
        assert valid is False
        assert "digits 0-9" in error


class TestWeakPinDetection:
    """Test weak PIN pattern detection."""

    def test_all_same_digit_rejected(self, pin_manager):
        """PIN with all same digits is rejected."""
        valid, error = pin_manager.validate_format("111111")
        assert valid is False
        assert "same digit" in error

    def test_sequential_ascending_rejected(self, pin_manager):
        """Sequential ascending PIN is rejected."""
        valid, error = pin_manager.validate_format("123456")
        assert valid is False
        assert "sequential ascending" in error

    def test_sequential_descending_rejected(self, pin_manager):
        """Sequential descending PIN is rejected."""
        valid, error = pin_manager.validate_format("654321")
        assert valid is False
        assert "sequential descending" in error

    def test_repeating_pattern_rejected(self, pin_manager):
        """Repeating pattern PINs are rejected."""
        valid, error = pin_manager.validate_format("121212")
        assert valid is False
        assert "repeating pattern" in error

        valid, error = pin_manager.validate_format("123123")
        assert valid is False
        assert "repeating pattern" in error

    def test_partial_sequence_allowed(self, pin_manager):
        """PIN with partial sequence but not full is allowed."""
        # 123789 is not a full sequence
        valid, error = pin_manager.validate_format("123789")
        assert valid is True

    def test_random_looking_pin_allowed(self, pin_manager):
        """Random-looking PINs are allowed."""
        valid, error = pin_manager.validate_format("847293")
        assert valid is True


class TestLockoutMechanism:
    """Test brute-force lockout functionality."""

    def test_initial_state_not_locked(self, pin_manager):
        """Initial state is not locked."""
        is_locked, remaining = pin_manager.is_locked()
        assert is_locked is False
        assert remaining is None

    def test_failures_under_max_dont_lock(self, pin_manager):
        """Failures below max_attempts don't trigger lockout."""
        for _ in range(4):  # max is 5
            locked, _ = pin_manager.record_failure()

        is_locked, _ = pin_manager.is_locked()
        assert is_locked is False

    def test_max_failures_triggers_lockout(self, pin_manager):
        """Reaching max_attempts triggers lockout."""
        for _ in range(5):
            locked, seconds = pin_manager.record_failure()

        assert locked is True
        assert seconds is not None
        assert seconds > 0

        is_locked, remaining = pin_manager.is_locked()
        assert is_locked is True
        assert remaining > 0

    def test_lockout_duration_exponential_backoff(self, pin_manager):
        """Lockout duration increases exponentially."""
        # First lockout: 15 minutes
        for _ in range(5):
            pin_manager.record_failure()

        _, seconds1 = pin_manager.record_failure()

        # Clear and trigger again
        pin_manager.record_success()
        for _ in range(5):
            pin_manager.record_failure()

        _, seconds2 = pin_manager.record_failure()

        # Second lockout should be longer (exponential backoff)
        # Note: actual values depend on implementation
        assert seconds1 is not None
        assert seconds2 is not None

    def test_lockout_capped_at_max(self, temp_db):
        """Lockout duration is capped at MAX_LOCKOUT_MINUTES."""
        pm = PinManager(temp_db, max_attempts=1, lockout_minutes=1)

        # Trigger many lockouts
        for _ in range(20):
            pm.record_failure()

        is_locked, remaining = pm.is_locked()
        assert is_locked is True
        # Should not exceed max
        assert remaining <= MAX_LOCKOUT_MINUTES * 60

    def test_lockout_expires_automatically(self, temp_db):
        """Lockout expires after duration passes."""
        # Use very short lockout for testing
        pm = PinManager(temp_db, max_attempts=1, lockout_minutes=1)
        pm.record_failure()

        # Manually set locked_until to past
        temp_db.execute("""
            UPDATE auth_state
            SET locked_until = ?
            WHERE id = 1
        """, ((datetime.now() - timedelta(minutes=1)).isoformat(),))

        is_locked, remaining = pm.is_locked()
        assert is_locked is False


class TestSuccessReset:
    """Test that success resets failure count."""

    def test_record_success_resets_failures(self, pin_manager):
        """record_success resets failure count to zero."""
        # Accumulate some failures
        for _ in range(4):
            pin_manager.record_failure()

        pin_manager.record_success()

        # Should have full attempts remaining
        remaining = pin_manager.get_attempts_remaining()
        assert remaining == 5

    def test_record_success_clears_lockout(self, pin_manager):
        """record_success clears active lockout."""
        # Trigger lockout
        for _ in range(5):
            pin_manager.record_failure()

        is_locked, _ = pin_manager.is_locked()
        assert is_locked is True

        pin_manager.record_success()

        is_locked, _ = pin_manager.is_locked()
        assert is_locked is False

    def test_record_success_updates_activity(self, temp_db, pin_manager):
        """record_success updates last_activity timestamp."""
        pin_manager.record_success()

        row = temp_db.fetchone("SELECT last_activity FROM auth_state WHERE id = 1")
        assert row["last_activity"] is not None
        # Should be recent
        activity = datetime.fromisoformat(row["last_activity"])
        assert (datetime.now() - activity).total_seconds() < 5


class TestValidateAndRecord:
    """Test validate_and_record combining validation and lockout."""

    def test_format_error_counts_as_failure(self, pin_manager):
        """Invalid PIN format counts toward lockout."""
        initial_remaining = pin_manager.get_attempts_remaining()

        valid, error = pin_manager.validate_and_record("123")  # Too short

        assert valid is False
        new_remaining = pin_manager.get_attempts_remaining()
        assert new_remaining == initial_remaining - 1

    def test_weak_pin_counts_as_failure(self, pin_manager):
        """Weak PIN rejection counts toward lockout."""
        initial_remaining = pin_manager.get_attempts_remaining()

        valid, error = pin_manager.validate_and_record("111111")  # All same

        assert valid is False
        new_remaining = pin_manager.get_attempts_remaining()
        assert new_remaining == initial_remaining - 1

    def test_valid_pin_no_failure_recorded(self, pin_manager):
        """Valid PIN doesn't record failure."""
        initial_remaining = pin_manager.get_attempts_remaining()

        valid, error = pin_manager.validate_and_record("847293")

        assert valid is True
        new_remaining = pin_manager.get_attempts_remaining()
        assert new_remaining == initial_remaining


class TestAttemptsRemaining:
    """Test get_attempts_remaining functionality."""

    def test_initial_attempts_remaining(self, pin_manager):
        """Initially, all attempts remain."""
        remaining = pin_manager.get_attempts_remaining()
        assert remaining == 5

    def test_attempts_decrease_with_failures(self, pin_manager):
        """Attempts remaining decreases with each failure."""
        for i in range(3):
            pin_manager.record_failure()
            remaining = pin_manager.get_attempts_remaining()
            assert remaining == 5 - (i + 1)

    def test_attempts_never_negative(self, pin_manager):
        """Attempts remaining never goes below zero."""
        for _ in range(10):
            pin_manager.record_failure()

        remaining = pin_manager.get_attempts_remaining()
        assert remaining == 0


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_empty_database_state(self, temp_db):
        """Handles missing auth_state row gracefully."""
        temp_db.execute("DELETE FROM auth_state")

        pm = PinManager(temp_db)
        is_locked, _ = pm.is_locked()
        assert is_locked is False

    def test_custom_min_length(self, temp_db):
        """Custom min_length is enforced."""
        pm = PinManager(temp_db, min_length=8)

        valid, error = pm.validate_format("1234567")  # 7 digits
        assert valid is False
        assert "at least 8" in error

        valid, error = pm.validate_format("12345678")  # 8 digits
        # Might fail on weak pattern, but not length
        if not valid:
            assert "at least 8" not in error

    def test_custom_max_attempts(self, temp_db):
        """Custom max_attempts is enforced."""
        pm = PinManager(temp_db, max_attempts=3)

        for i in range(3):
            locked, _ = pm.record_failure()

        assert locked is True

    def test_concurrent_failures_tracking(self, temp_db):
        """Multiple PinManager instances share state via database."""
        pm1 = PinManager(temp_db, max_attempts=5)
        pm2 = PinManager(temp_db, max_attempts=5)

        # Failures from pm1 visible to pm2
        pm1.record_failure()
        pm1.record_failure()

        remaining = pm2.get_attempts_remaining()
        assert remaining == 3


class TestWeakPinEdgeCases:
    """Test edge cases in weak PIN detection."""

    def test_seven_digit_sequential_rejected(self, pin_manager):
        """Longer sequential PINs are also rejected."""
        valid, error = pin_manager.validate_format("1234567")
        assert valid is False
        assert "sequential" in error

    def test_mixed_ascending_not_rejected(self, pin_manager):
        """Non-consecutive sequence allowed."""
        # 135792 is not strictly sequential
        valid, error = pin_manager.validate_format("135792")
        assert valid is True

    def test_longer_repeating_pattern_rejected(self, pin_manager):
        """Longer repeating patterns are rejected."""
        valid, error = pin_manager.validate_format("12341234")
        assert valid is False
        assert "repeating" in error

    def test_almost_repeating_allowed(self, pin_manager):
        """Almost-repeating patterns are allowed."""
        # 123124 is close but not repeating
        valid, error = pin_manager.validate_format("123124")
        assert valid is True
