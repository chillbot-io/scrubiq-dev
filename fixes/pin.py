"""PIN validation with brute-force protection.

SECURITY FIX: All datetime operations now use UTC to prevent issues
when server timezone changes (e.g., container rescheduled to different AZ).
"""

from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple

from ..storage.database import Database


def _utcnow() -> datetime:
    """Get current UTC time as timezone-aware datetime."""
    return datetime.now(timezone.utc)


def _parse_iso_datetime(iso_str: str) -> datetime:
    """
    Parse ISO format datetime string to timezone-aware UTC datetime.
    
    Handles both naive (legacy) and timezone-aware timestamps.
    """
    dt = datetime.fromisoformat(iso_str)
    
    # If naive (no timezone), assume it was stored as UTC
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    
    return dt


class PinManager:
    """
    PIN validation with lockout after failed attempts.
    
    - Tracks failed attempts in SQLite
    - Locks out after max_attempts failures
    - Exponential backoff on lockout duration (capped at max_lockout)
    - H1 FIX: Rejects weak PINs (sequential, repeated digits)
    - FIX: Format validation failures count toward lockout
    - SECURITY FIX: All timestamps are UTC to prevent timezone-related issues
    """

    MAX_LOCKOUT_MINUTES = 1440  # 24 hours
    MAX_PIN_LENGTH = 128  # Prevent DoS via huge PINs

    def __init__(
        self,
        db: Database,
        max_attempts: int = 5,
        lockout_minutes: int = 15,
        min_length: int = 6  # Default increased from 4
    ):
        self._db = db
        self._max_attempts = max_attempts
        self._lockout_minutes = lockout_minutes
        self._min_length = min_length

    def _get_state(self) -> Tuple[int, Optional[datetime]]:
        """Get current auth state."""
        row = self._db.fetchone("""
            SELECT failed_attempts, locked_until FROM auth_state WHERE id = 1
        """)
        if not row:
            return 0, None

        locked_until = None
        if row["locked_until"]:
            locked_until = _parse_iso_datetime(row["locked_until"])

        return row["failed_attempts"], locked_until

    def _update_state(self, failed_attempts: int, locked_until: Optional[datetime] = None) -> None:
        """Update auth state."""
        locked_str = locked_until.isoformat() if locked_until else None
        self._db.execute("""
            UPDATE auth_state SET failed_attempts = ?, locked_until = ? WHERE id = 1
        """, (failed_attempts, locked_str))

    def _update_activity(self) -> None:
        """Update last activity timestamp (UTC)."""
        self._db.execute("""
            UPDATE auth_state SET last_activity = ? WHERE id = 1
        """, (_utcnow().isoformat(),))

    def is_locked(self) -> Tuple[bool, Optional[int]]:
        """
        Check if account is locked.
        
        Returns:
            (is_locked, seconds_remaining)
        """
        _, locked_until = self._get_state()

        if locked_until is None:
            return False, None

        now = _utcnow()
        if now >= locked_until:
            # Lockout expired, reset
            self._update_state(0, None)
            return False, None

        remaining = int((locked_until - now).total_seconds())
        return True, remaining

    def _is_weak_pin(self, pin: str) -> Tuple[bool, Optional[str]]:
        """
        H1 FIX: Check if PIN is too weak.
        
        Rejects:
        - All same digit (111111)
        - Sequential ascending (123456)
        - Sequential descending (654321)
        - Common patterns (121212, 123123)
        
        Returns:
            (is_weak, reason)
        """
        # All same digit
        if len(set(pin)) == 1:
            return True, "PIN cannot be all the same digit"
        
        # Check for sequential patterns
        digits = [int(d) for d in pin]
        
        # Ascending sequence (123456)
        is_ascending = all(
            digits[i] == digits[i-1] + 1 
            for i in range(1, len(digits))
        )
        if is_ascending:
            return True, "PIN cannot be sequential ascending"
        
        # Descending sequence (654321)
        is_descending = all(
            digits[i] == digits[i-1] - 1 
            for i in range(1, len(digits))
        )
        if is_descending:
            return True, "PIN cannot be sequential descending"
        
        # Repeating pattern (121212, 123123)
        for pattern_len in range(1, len(pin) // 2 + 1):
            pattern = pin[:pattern_len]
            if pattern * (len(pin) // pattern_len) == pin[:len(pattern) * (len(pin) // pattern_len)]:
                if len(pin) % pattern_len == 0 or pin[len(pattern) * (len(pin) // pattern_len):] == pattern[:len(pin) % pattern_len]:
                    if len(pin) // pattern_len >= 2:  # Must repeat at least twice
                        return True, "PIN cannot be a repeating pattern"
        
        return False, None

    def validate_format(self, pin: str) -> Tuple[bool, Optional[str]]:
        """
        Validate PIN format and complexity.
        
        Returns:
            (is_valid, error_message)
        """
        if len(pin) < self._min_length:
            return False, f"PIN must be at least {self._min_length} characters"
        
        if len(pin) > self.MAX_PIN_LENGTH:
            return False, f"PIN must be at most {self.MAX_PIN_LENGTH} characters"

        # ASCII digits only - isdigit() accepts Unicode digits like ١٢٣٤
        if not pin.isascii() or not pin.isdigit():
            return False, "PIN must contain only digits 0-9"
        
        # Check for weak patterns
        is_weak, reason = self._is_weak_pin(pin)
        if is_weak:
            return False, reason

        return True, None

    def validate_and_record(self, pin: str) -> Tuple[bool, Optional[str]]:
        """
        Validate PIN format AND record failure if invalid.
        
        This prevents attackers from testing weak PINs without lockout penalty.
        
        Returns:
            (is_valid, error_message)
        """
        valid, error = self.validate_format(pin)
        if not valid:
            # Record as failure - format errors count toward lockout
            self.record_failure()
            return False, error
        return True, None

    def record_failure(self) -> Tuple[bool, Optional[int]]:
        """
        Record a failed PIN attempt.
        
        Returns:
            (is_now_locked, seconds_until_unlock)
        """
        attempts, _ = self._get_state()
        attempts += 1

        if attempts >= self._max_attempts:
            # Lock with exponential backoff, capped at MAX_LOCKOUT_MINUTES
            multiplier = 2 ** (attempts - self._max_attempts)
            lock_duration = min(
                self._lockout_minutes * multiplier,
                self.MAX_LOCKOUT_MINUTES
            )
            locked_until = _utcnow() + timedelta(minutes=lock_duration)
            self._update_state(attempts, locked_until)
            return True, int(lock_duration * 60)

        self._update_state(attempts)
        return False, None

    def record_success(self) -> None:
        """Record successful PIN entry, reset failures."""
        self._update_state(0, None)
        self._update_activity()

    def get_attempts_remaining(self) -> int:
        """Get number of attempts remaining before lockout."""
        attempts, _ = self._get_state()
        return max(0, self._max_attempts - attempts)
