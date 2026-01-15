"""
Tests for auth/timeout.py - Session timeout management.

Tests cover:
- Timeout initialization
- Activity tracking (touch)
- Expiration checking
- Remaining time calculation
- Reset functionality
"""

import pytest
import tempfile
from pathlib import Path
from datetime import datetime, timedelta
from unittest.mock import patch, MagicMock

from chief_resident.auth.timeout import SessionTimeout
from chief_resident.storage.database import Database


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
def timeout(temp_db):
    """Create a SessionTimeout with 15 minute timeout."""
    return SessionTimeout(temp_db, timeout_minutes=15)


@pytest.fixture
def short_timeout(temp_db):
    """Create a SessionTimeout with very short timeout for testing."""
    return SessionTimeout(temp_db, timeout_minutes=1)


# =============================================================================
# INITIALIZATION TESTS
# =============================================================================

class TestSessionTimeoutInit:
    """Tests for SessionTimeout initialization."""

    def test_default_timeout(self, temp_db):
        """Should use default 15 minute timeout."""
        st = SessionTimeout(temp_db)
        assert st._timeout == timedelta(minutes=15)

    def test_custom_timeout(self, temp_db):
        """Should accept custom timeout."""
        st = SessionTimeout(temp_db, timeout_minutes=30)
        assert st._timeout == timedelta(minutes=30)

    def test_stores_db_reference(self, temp_db):
        """Should store database reference."""
        st = SessionTimeout(temp_db)
        assert st._db is temp_db


# =============================================================================
# TOUCH TESTS
# =============================================================================

class TestTouch:
    """Tests for touch method."""

    def test_touch_updates_last_activity(self, timeout, temp_db):
        """touch should update last_activity timestamp."""
        timeout.touch()

        row = temp_db.fetchone("SELECT last_activity FROM auth_state WHERE id = 1")
        assert row is not None
        assert row["last_activity"] is not None

    def test_touch_updates_to_current_time(self, timeout, temp_db):
        """touch should set last_activity to approximately now."""
        before = datetime.now()
        timeout.touch()
        after = datetime.now()

        row = temp_db.fetchone("SELECT last_activity FROM auth_state WHERE id = 1")
        last_activity = datetime.fromisoformat(row["last_activity"])

        assert before <= last_activity <= after

    def test_multiple_touches(self, timeout, temp_db):
        """Multiple touches should update timestamp."""
        timeout.touch()
        first_row = temp_db.fetchone("SELECT last_activity FROM auth_state WHERE id = 1")
        first_time = first_row["last_activity"]

        # Small delay
        import time
        time.sleep(0.01)

        timeout.touch()
        second_row = temp_db.fetchone("SELECT last_activity FROM auth_state WHERE id = 1")
        second_time = second_row["last_activity"]

        # Second touch should be different (or same if too fast, but not earlier)
        assert second_time >= first_time


# =============================================================================
# IS_EXPIRED TESTS
# =============================================================================

class TestIsExpired:
    """Tests for is_expired method."""

    def test_expired_when_no_activity(self, timeout):
        """Should be expired when no last_activity."""
        # Fresh database - no activity set
        assert timeout.is_expired() is True

    def test_not_expired_after_touch(self, timeout):
        """Should not be expired immediately after touch."""
        timeout.touch()
        assert timeout.is_expired() is False

    def test_expired_after_timeout(self, temp_db):
        """Should be expired after timeout period."""
        # Use a very short timeout (0 minutes would be instant)
        st = SessionTimeout(temp_db, timeout_minutes=0)
        st.touch()

        # With 0 minute timeout, should be expired
        # Actually, let's test with mocking time instead
        assert st.is_expired() is True

    def test_not_expired_within_timeout(self, timeout):
        """Should not be expired within timeout period."""
        timeout.touch()
        assert timeout.is_expired() is False

    @patch('chief_resident.auth.timeout.datetime')
    def test_expired_detection_with_mock(self, mock_datetime, timeout, temp_db):
        """Should correctly detect expiration using mocked time."""
        # Set up the mock
        mock_now = datetime(2024, 1, 1, 12, 0, 0)
        mock_datetime.now.return_value = mock_now
        mock_datetime.fromisoformat = datetime.fromisoformat

        # Set activity to 20 minutes ago (past the 15 min timeout)
        old_activity = datetime(2024, 1, 1, 11, 35, 0)  # 25 mins ago
        temp_db.execute("""
            UPDATE auth_state SET last_activity = ? WHERE id = 1
        """, (old_activity.isoformat(),))

        assert timeout.is_expired() is True


# =============================================================================
# GET_REMAINING_SECONDS TESTS
# =============================================================================

class TestGetRemainingSeconds:
    """Tests for get_remaining_seconds method."""

    def test_returns_none_when_no_activity(self, timeout):
        """Should return None when no last_activity."""
        assert timeout.get_remaining_seconds() is None

    def test_returns_none_when_expired(self, temp_db):
        """Should return None when already expired."""
        # Set activity far in the past
        old_activity = datetime.now() - timedelta(hours=1)
        temp_db.execute("""
            UPDATE auth_state SET last_activity = ? WHERE id = 1
        """, (old_activity.isoformat(),))

        st = SessionTimeout(temp_db, timeout_minutes=15)
        assert st.get_remaining_seconds() is None

    def test_returns_positive_when_not_expired(self, timeout):
        """Should return positive seconds when not expired."""
        timeout.touch()
        remaining = timeout.get_remaining_seconds()

        assert remaining is not None
        assert remaining > 0
        # Should be close to 15 minutes (900 seconds)
        assert 890 <= remaining <= 900

    def test_returns_correct_remaining(self, temp_db):
        """Should return approximately correct remaining time."""
        # Set activity to 10 minutes ago
        activity = datetime.now() - timedelta(minutes=10)
        temp_db.execute("""
            UPDATE auth_state SET last_activity = ? WHERE id = 1
        """, (activity.isoformat(),))

        st = SessionTimeout(temp_db, timeout_minutes=15)
        remaining = st.get_remaining_seconds()

        # Should be about 5 minutes (300 seconds) remaining
        assert remaining is not None
        assert 290 <= remaining <= 310


# =============================================================================
# RESET TESTS
# =============================================================================

class TestReset:
    """Tests for reset method."""

    def test_reset_calls_touch(self, timeout, temp_db):
        """reset should call touch to update activity."""
        # Set activity to old time
        old_activity = datetime.now() - timedelta(minutes=30)
        temp_db.execute("""
            UPDATE auth_state SET last_activity = ? WHERE id = 1
        """, (old_activity.isoformat(),))

        # Verify expired before reset
        assert timeout.is_expired() is True

        # Reset
        timeout.reset()

        # Should no longer be expired
        assert timeout.is_expired() is False

    def test_reset_restores_remaining_time(self, temp_db):
        """reset should restore full timeout period."""
        # Set activity to make it expired
        old_activity = datetime.now() - timedelta(hours=1)
        temp_db.execute("""
            UPDATE auth_state SET last_activity = ? WHERE id = 1
        """, (old_activity.isoformat(),))

        st = SessionTimeout(temp_db, timeout_minutes=15)
        assert st.get_remaining_seconds() is None

        # Reset
        st.reset()

        # Should have full timeout period again
        remaining = st.get_remaining_seconds()
        assert remaining is not None
        assert 890 <= remaining <= 900


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestSessionTimeoutIntegration:
    """Integration tests for SessionTimeout."""

    def test_full_timeout_lifecycle(self, temp_db):
        """Test complete timeout lifecycle."""
        st = SessionTimeout(temp_db, timeout_minutes=15)

        # Initially expired (no activity)
        assert st.is_expired() is True
        assert st.get_remaining_seconds() is None

        # Touch to start session
        st.touch()
        assert st.is_expired() is False
        remaining = st.get_remaining_seconds()
        assert remaining is not None and remaining > 0

        # Simulate passage of time by setting old activity
        old_activity = datetime.now() - timedelta(minutes=20)
        temp_db.execute("""
            UPDATE auth_state SET last_activity = ? WHERE id = 1
        """, (old_activity.isoformat(),))

        # Should be expired
        assert st.is_expired() is True
        assert st.get_remaining_seconds() is None

        # Reset should restore
        st.reset()
        assert st.is_expired() is False
        assert st.get_remaining_seconds() is not None

    def test_different_timeout_periods(self, temp_db):
        """Test different timeout configurations."""
        # Short timeout
        short = SessionTimeout(temp_db, timeout_minutes=5)
        short.touch()
        remaining_short = short.get_remaining_seconds()
        assert 290 <= remaining_short <= 300  # ~5 minutes

        # Long timeout
        long = SessionTimeout(temp_db, timeout_minutes=60)
        long.touch()
        remaining_long = long.get_remaining_seconds()
        assert 3590 <= remaining_long <= 3600  # ~60 minutes
