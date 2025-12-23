"""FastAPI dependencies for Chief Resident API."""

from typing import Optional
from ..core import ChiefResident

# Global instance (set by app lifespan)
_cr: Optional[ChiefResident] = None


def set_chief_resident(cr: ChiefResident) -> None:
    """Set the global ChiefResident instance (called by app lifespan)."""
    global _cr
    _cr = cr


def get_chief_resident() -> ChiefResident:
    """Dependency to get ChiefResident instance."""
    if _cr is None:
        raise RuntimeError("ChiefResident not initialized")
    return _cr
