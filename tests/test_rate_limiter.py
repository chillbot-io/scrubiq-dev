"""Tests for rate_limiter.py - persistent rate limiting.

Requires: fastapi
If tests fail with ImportError, install: pip install fastapi
"""

import pytest
import time
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi import HTTPException
from chief_resident.storage.database import Database
from chief_resident.rate_limiter import (
    RateLimiter,
    get_client_ip,
    check_rate_limit,
    reset_rate_limit,
    init_rate_limiter,
    get_rate_limiter,
    _check_memory_rate_limit,
    _memory_limits,
)


@pytest.fixture
def temp_db():
    """Create a temporary database for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        db = Database(db_path)
        db.connect()
        yield db
        db.close()


@pytest.fixture
def rate_limiter(temp_db):
    """Create a rate limiter with temp database."""
    return RateLimiter(temp_db)


@pytest.fixture
def mock_request():
    """Create a mock FastAPI request."""
    request = MagicMock()
    request.client.host = "192.168.1.100"
    request.headers = {}
    return request


class TestRateLimiterInit:
    """Tests for RateLimiter initialization."""

    def test_creates_rate_limits_table(self, temp_db):
        """RateLimiter should create rate_limits table on init."""
        limiter = RateLimiter(temp_db)

        # Check table exists
        rows = temp_db.fetchall(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='rate_limits'"
        )
        assert len(rows) == 1
        assert rows[0]["name"] == "rate_limits"

    def test_creates_index(self, temp_db):
        """RateLimiter should create index on action and client_ip."""
        limiter = RateLimiter(temp_db)

        rows = temp_db.fetchall(
            "SELECT name FROM sqlite_master WHERE type='index' AND name='idx_rate_limits_action_ip'"
        )
        assert len(rows) == 1


class TestRateLimiterCheck:
    """Tests for RateLimiter.check() method."""

    def test_first_request_allowed(self, rate_limiter):
        """First request should always be allowed."""
        allowed, count, retry_after = rate_limiter.check(
            client_ip="192.168.1.1",
            action="test",
            limit=5,
            window_seconds=60,
        )

        assert allowed is True
        assert count == 1
        assert retry_after is None

    def test_increments_count_within_window(self, rate_limiter):
        """Multiple requests within window should increment count."""
        for i in range(3):
            allowed, count, _ = rate_limiter.check(
                client_ip="192.168.1.1",
                action="test",
                limit=5,
                window_seconds=60,
            )
            assert allowed is True
            assert count == i + 1

    def test_blocks_when_limit_reached(self, rate_limiter):
        """Should block requests when limit is reached."""
        # Use up all attempts
        for _ in range(5):
            rate_limiter.check(
                client_ip="192.168.1.1",
                action="test",
                limit=5,
                window_seconds=60,
            )

        # Next request should be blocked
        allowed, count, retry_after = rate_limiter.check(
            client_ip="192.168.1.1",
            action="test",
            limit=5,
            window_seconds=60,
        )

        assert allowed is False
        assert count == 5
        assert retry_after is not None
        assert retry_after > 0

    def test_different_ips_tracked_separately(self, rate_limiter):
        """Different IPs should have separate rate limits."""
        # Max out IP 1
        for _ in range(5):
            rate_limiter.check("192.168.1.1", "test", 5, 60)

        # IP 2 should still be allowed
        allowed, count, _ = rate_limiter.check("192.168.1.2", "test", 5, 60)
        assert allowed is True
        assert count == 1

    def test_different_actions_tracked_separately(self, rate_limiter):
        """Different actions should have separate rate limits."""
        # Max out action1
        for _ in range(5):
            rate_limiter.check("192.168.1.1", "action1", 5, 60)

        # action2 should still be allowed
        allowed, count, _ = rate_limiter.check("192.168.1.1", "action2", 5, 60)
        assert allowed is True
        assert count == 1

    def test_window_reset_after_expiry(self, rate_limiter):
        """Rate limit should reset after window expires."""
        # Use up all attempts with a very short window
        for _ in range(5):
            rate_limiter.check("192.168.1.1", "test_expiry", 5, 1)  # 1 second window

        # Wait for window to expire with generous buffer for slow CI
        time.sleep(1.5)

        # Should be allowed again - retry if CI is slow
        for attempt in range(3):
            allowed, count, _ = rate_limiter.check("192.168.1.1", "test_expiry", 5, 1)
            if allowed and count == 1:
                break
            time.sleep(0.5)  # Extra buffer on retry

        assert allowed is True
        assert count == 1


class TestRateLimiterReset:
    """Tests for RateLimiter.reset() method."""

    def test_reset_clears_limit(self, rate_limiter):
        """Reset should clear rate limit for client/action."""
        # Use some attempts
        for _ in range(3):
            rate_limiter.check("192.168.1.1", "test", 5, 60)

        # Reset
        rate_limiter.reset("192.168.1.1", "test")

        # Should start fresh
        allowed, count, _ = rate_limiter.check("192.168.1.1", "test", 5, 60)
        assert allowed is True
        assert count == 1

    def test_reset_only_affects_specified_action(self, rate_limiter):
        """Reset should only clear the specified action."""
        # Use some attempts on both actions
        for _ in range(3):
            rate_limiter.check("192.168.1.1", "action1", 5, 60)
            rate_limiter.check("192.168.1.1", "action2", 5, 60)

        # Reset only action1
        rate_limiter.reset("192.168.1.1", "action1")

        # action2 should still have count
        _, count, _ = rate_limiter.check("192.168.1.1", "action2", 5, 60)
        assert count == 4  # 3 + 1 for this check


class TestRateLimiterCleanup:
    """Tests for RateLimiter.cleanup() method."""

    def test_cleanup_removes_old_entries(self, rate_limiter):
        """Cleanup should remove entries older than max_age."""
        # Create an entry
        rate_limiter.check("192.168.1.1", "test", 5, 60)

        # Wait a bit and cleanup with short max_age
        time.sleep(0.1)
        removed = rate_limiter.cleanup(max_age_seconds=0)

        assert removed == 1

    def test_cleanup_preserves_recent_entries(self, rate_limiter):
        """Cleanup should not remove recent entries."""
        # Create an entry
        rate_limiter.check("192.168.1.1", "test", 5, 60)

        # Cleanup with long max_age
        removed = rate_limiter.cleanup(max_age_seconds=3600)

        assert removed == 0


class TestGetClientIP:
    """Tests for get_client_ip() function."""

    def test_returns_direct_ip_by_default(self, mock_request):
        """Should return direct client IP when proxy not trusted."""
        ip = get_client_ip(mock_request)
        assert ip == "192.168.1.100"

    def test_ignores_forwarded_header_without_trust(self, mock_request):
        """Should ignore X-Forwarded-For when TRUST_PROXY not set."""
        mock_request.headers = {"x-forwarded-for": "10.0.0.1, 192.168.1.100"}

        ip = get_client_ip(mock_request)
        assert ip == "192.168.1.100"

    @patch("chief_resident.rate_limiter._TRUST_PROXY", True)
    @patch("chief_resident.rate_limiter._TRUSTED_PROXIES", {"192.168.1.100"})
    def test_uses_forwarded_header_with_trust(self, mock_request):
        """Should use X-Forwarded-For when proxy is trusted."""
        mock_request.headers = {"x-forwarded-for": "10.0.0.1, 192.168.1.100"}

        ip = get_client_ip(mock_request)
        assert ip == "10.0.0.1"

    def test_handles_missing_client(self):
        """Should handle request with no client info."""
        request = MagicMock()
        request.client = None
        request.headers = {}

        ip = get_client_ip(request)
        assert ip == "unknown"


class TestCheckRateLimit:
    """Tests for check_rate_limit() helper function."""

    def test_raises_429_when_exceeded(self, temp_db, mock_request):
        """Should raise HTTPException 429 when limit exceeded."""
        limiter = init_rate_limiter(temp_db)

        # Use up limit
        for _ in range(5):
            check_rate_limit(mock_request, "test", limit=5, window_seconds=60)

        # Next should raise
        with pytest.raises(HTTPException) as exc_info:
            check_rate_limit(mock_request, "test", limit=5, window_seconds=60)

        assert exc_info.value.status_code == 429
        assert "Retry-After" in exc_info.value.headers

    def test_uses_memory_fallback_when_no_db(self, mock_request):
        """Should use in-memory fallback when db limiter not initialized."""
        # Clear global limiter
        import chief_resident.rate_limiter as rl
        old_limiter = rl._rate_limiter
        rl._rate_limiter = None
        _memory_limits.clear()

        try:
            # Should work with memory fallback
            check_rate_limit(mock_request, "test_fallback", limit=5, window_seconds=60)
            assert ("test_fallback", "192.168.1.100") in _memory_limits
        finally:
            rl._rate_limiter = old_limiter
            _memory_limits.clear()


class TestResetRateLimit:
    """Tests for reset_rate_limit() helper function."""

    def test_reset_clears_db_limit(self, temp_db, mock_request):
        """Should clear rate limit in database."""
        init_rate_limiter(temp_db)

        # Use some attempts
        for _ in range(3):
            check_rate_limit(mock_request, "test_reset", limit=5, window_seconds=60)

        # Reset
        reset_rate_limit(mock_request, "test_reset")

        # Should be able to use full limit again
        for _ in range(5):
            check_rate_limit(mock_request, "test_reset", limit=5, window_seconds=60)

    def test_reset_clears_memory_limit(self, mock_request):
        """Should clear rate limit in memory fallback."""
        import chief_resident.rate_limiter as rl
        old_limiter = rl._rate_limiter
        rl._rate_limiter = None
        _memory_limits.clear()

        try:
            # Use some attempts
            for _ in range(3):
                check_rate_limit(mock_request, "test_mem_reset", limit=5, window_seconds=60)

            # Reset
            reset_rate_limit(mock_request, "test_mem_reset")

            # Should be cleared
            assert ("test_mem_reset", "192.168.1.100") not in _memory_limits
        finally:
            rl._rate_limiter = old_limiter
            _memory_limits.clear()


class TestMemoryRateLimit:
    """Tests for in-memory fallback rate limiter."""

    def test_memory_limit_blocks_exceeded(self, mock_request):
        """Memory fallback should block when limit exceeded."""
        _memory_limits.clear()

        # Use up limit
        for _ in range(5):
            _check_memory_rate_limit("192.168.1.1", "test", 5, 60)

        # Next should raise
        with pytest.raises(HTTPException) as exc_info:
            _check_memory_rate_limit("192.168.1.1", "test", 5, 60)

        assert exc_info.value.status_code == 429

        _memory_limits.clear()

    def test_memory_limit_resets_after_window(self):
        """Memory fallback should reset after window expires."""
        _memory_limits.clear()

        # Use up limit with short window
        for _ in range(5):
            _check_memory_rate_limit("192.168.1.1", "test_window", 5, 1)

        # Wait for window with generous buffer for slow CI
        time.sleep(1.5)

        # Should be allowed - retry with additional waits if needed
        success = False
        for attempt in range(3):
            try:
                _check_memory_rate_limit("192.168.1.1", "test_window", 5, 1)
                success = True
                break
            except HTTPException:
                time.sleep(0.5)  # Extra wait on retry

        assert success, "Memory limit did not reset after window expiry"

        _memory_limits.clear()
