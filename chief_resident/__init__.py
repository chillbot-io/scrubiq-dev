"""Chief Resident - PHI/PII Detection & Redaction Pipeline."""

__version__ = "2.7.2"
__author__ = "Chief Resident"
__description__ = "Healthcare AI Privacy Infrastructure"

from .core import ChiefResident
from .types import Span, Tier, PrivacyMode

__all__ = ["ChiefResident", "Span", "Tier", "PrivacyMode"]
