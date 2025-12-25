"""Chief Resident - PHI/PII Detection & Redaction Pipeline."""

__version__ = "2.7.2"
__author__ = "Chief Resident"
__description__ = "Healthcare AI Privacy Infrastructure"

# Lazy imports - heavy modules only loaded when accessed
# This allows fast startup: import chief_resident takes <100ms
# Models load in background after unlock

__all__ = ["ChiefResident", "Span", "Tier", "PrivacyMode"]


def __getattr__(name):
    """Lazy import heavy modules only when accessed."""
    if name == "ChiefResident":
        from .core import ChiefResident
        return ChiefResident
    if name == "Span":
        from .types import Span
        return Span
    if name == "Tier":
        from .types import Tier
        return Tier
    if name == "PrivacyMode":
        from .types import PrivacyMode
        return PrivacyMode
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
