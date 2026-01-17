"""FastAPI dependencies for ScrubIQ API."""

from typing import Optional
from fastapi import Depends, HTTPException

from ..core import ScrubIQ

# Global instance (set by app lifespan)
_cr: Optional[ScrubIQ] = None


def set_scrubiq(cr: ScrubIQ) -> None:
    """Set the global ScrubIQ instance (called by app lifespan)."""
    global _cr
    _cr = cr


def get_scrubiq() -> ScrubIQ:
    """Dependency to get ScrubIQ instance."""
    if _cr is None:
        raise RuntimeError("ScrubIQ not initialized")
    return _cr


def require_unlocked(cr: ScrubIQ = Depends(get_scrubiq)) -> ScrubIQ:
    """Dependency that requires an unlocked session."""
    if not cr.is_unlocked:
        raise HTTPException(status_code=401, detail="Session not unlocked")
    return cr
