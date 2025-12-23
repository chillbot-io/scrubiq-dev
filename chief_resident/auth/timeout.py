"""Session timeout management."""

from datetime import datetime, timedelta
from typing import Optional

from ..storage.database import Database


class SessionTimeout:
    """
    Auto-lock after period of inactivity.
    
    Updates last_activity on each interaction.
    Checks timeout on sensitive operations.
    """

    def __init__(self, db: Database, timeout_minutes: int = 15):
        self._db = db
        self._timeout = timedelta(minutes=timeout_minutes)

    def touch(self) -> None:
        """Update last activity timestamp."""
        now = datetime.now()
        self._db.execute("""
            UPDATE auth_state SET last_activity = ? WHERE id = 1
        """, (now.isoformat(),))

    def is_expired(self) -> bool:
        """Check if session has timed out."""
        row = self._db.fetchone("""
            SELECT last_activity FROM auth_state WHERE id = 1
        """)

        if not row or not row["last_activity"]:
            return True

        last_activity = datetime.fromisoformat(row["last_activity"])
        return datetime.now() - last_activity > self._timeout

    def get_remaining_seconds(self) -> Optional[int]:
        """Get seconds until timeout, or None if expired."""
        row = self._db.fetchone("""
            SELECT last_activity FROM auth_state WHERE id = 1
        """)

        if not row or not row["last_activity"]:
            return None

        last_activity = datetime.fromisoformat(row["last_activity"])
        expires_at = last_activity + self._timeout
        remaining = expires_at - datetime.now()

        if remaining.total_seconds() <= 0:
            return None

        return int(remaining.total_seconds())

    def reset(self) -> None:
        """Reset timeout (on unlock)."""
        self.touch()
