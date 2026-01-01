"""
Chief Resident - Privacy Infrastructure That Just Works.

Simple API:
    from chief_resident import redact, restore, scan
    
    result = redact("Patient John Smith, SSN 123-45-6789")
    print(result.text)  # "Patient [NAME_1], SSN [SSN_1]"

Full control:
    from chief_resident import Redactor
    
    r = Redactor(
        confidence_threshold=0.9,
        allowlist=["Mayo Clinic", "Tylenol"],
    )
    result = r.redact(text)
"""

__version__ = "2.8.0"
__author__ = "Chief Resident"
__description__ = "Healthcare AI Privacy Infrastructure"

__all__ = [
    "redact", "restore", "scan", "chat",
    "Redactor", "ChiefResident", "RedactorConfig",
    "RedactionResult", "ScanResult", "ChatResult",
    "Span", "Tier", "PrivacyMode",
]

def __getattr__(name):
    if name == "redact":
        from .sdk import redact
        return redact
    if name == "restore":
        from .sdk import restore
        return restore
    if name == "scan":
        from .sdk import scan
        return scan
    if name == "chat":
        from .sdk import chat
        return chat
    if name == "Redactor":
        from .sdk import Redactor
        return Redactor
    if name == "RedactorConfig":
        from .sdk import RedactorConfig
        return RedactorConfig
    if name == "ChiefResident":
        from .core import ChiefResident
        return ChiefResident
    if name == "RedactionResult":
        from .sdk import RedactionResult
        return RedactionResult
    if name == "ScanResult":
        from .sdk import ScanResult
        return ScanResult
    if name == "ChatResult":
        from .sdk import ChatResult
        return ChatResult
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
