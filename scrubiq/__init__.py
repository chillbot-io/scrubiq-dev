"""
ScrubIQ - Privacy Infrastructure That Just Works.

Simple API:
    from scrubiq import redact, restore, scan
    
    safe_text = redact("Patient John Smith, SSN 123-45-6789")
    # → "Patient [NAME_1], SSN [SSN_1]"

Full control:
    from scrubiq import Redactor
    
    r = Redactor(confidence_threshold=0.9)
    result = r.redact(text)

Server mode:
    from scrubiq import ScrubIQ
    
    cr = ScrubIQ(config)
    cr.unlock(pin)
    result = cr.redact(text)
"""

__version__ = "0.1.0"

# SDK exports (lazy loaded)
__all__ = [
    # Version
    "__version__",
    # Simple API
    "redact",
    "restore", 
    "scan",
    "chat",
    "preload",
    "preload_async",
    # Full API
    "Redactor",
    "RedactorConfig",
    "RedactionResult",
    "ScanResult",
    "ChatResult",
    "FileResult",
    "Entity",
    "ReviewItem",
    # Sub-interfaces
    "ConversationsInterface",
    "ReviewInterface",
    "MemoryInterface",
    "AuditInterface",
    # Server API
    "ScrubIQ",
    # Types
    "Span",
    # Exceptions
    "ScrubIQError",
    "ConfigurationError",
    "DetectionError",
    "StorageError",
    "ProcessingError",
    "AuthenticationError",
]


def __getattr__(name):
    """Lazy import for heavy modules."""
    # SDK classes and functions
    if name in (
        "Redactor", "RedactorConfig", "RedactionResult", "ScanResult", "ChatResult",
        "FileResult", "Entity", "ReviewItem",
        "ConversationsInterface", "ReviewInterface", "MemoryInterface", "AuditInterface",
        "redact", "restore", "scan", "chat", "preload", "preload_async",
    ):
        from .sdk import (
            Redactor, RedactorConfig, RedactionResult, ScanResult, ChatResult,
            FileResult, Entity, ReviewItem,
            ConversationsInterface, ReviewInterface, MemoryInterface, AuditInterface,
            redact, restore, scan, chat, preload, preload_async,
        )
        return {
            "Redactor": Redactor,
            "RedactorConfig": RedactorConfig,
            "RedactionResult": RedactionResult, 
            "ScanResult": ScanResult,
            "ChatResult": ChatResult,
            "FileResult": FileResult,
            "Entity": Entity,
            "ReviewItem": ReviewItem,
            "ConversationsInterface": ConversationsInterface,
            "ReviewInterface": ReviewInterface,
            "MemoryInterface": MemoryInterface,
            "AuditInterface": AuditInterface,
            "redact": redact,
            "restore": restore,
            "scan": scan,
            "chat": chat,
            "preload": preload,
            "preload_async": preload_async,
        }[name]
    
    # Server class
    if name == "ScrubIQ":
        from .core import ScrubIQ
        return ScrubIQ
    
    # Types
    if name == "Span":
        from .types import Span
        return Span
    
    # Exceptions
    if name in ("ScrubIQError", "ConfigurationError", "DetectionError", 
                "StorageError", "ProcessingError", "AuthenticationError"):
        from .exceptions import (
            ScrubIQError, ConfigurationError, DetectionError,
            StorageError, ProcessingError, AuthenticationError,
        )
        return {
            "ScrubIQError": ScrubIQError,
            "ConfigurationError": ConfigurationError,
            "DetectionError": DetectionError,
            "StorageError": StorageError,
            "ProcessingError": ProcessingError,
            "AuthenticationError": AuthenticationError,
        }[name]
    
    # Image protection (backwards compatibility)
    if name in ("MetadataStripper", "MetadataStrippingResult", "FileType"):
        from .image_protection.metadata_stripper import (
            MetadataStripper, MetadataStrippingResult, FileType
        )
        _exports = {
            "MetadataStripper": MetadataStripper,
            "MetadataStrippingResult": MetadataStrippingResult,
            "FileType": FileType,
        }
        return _exports[name]

    if name in ("FaceDetector", "FaceDetection", "FaceDetectionResult",
                "redact_faces", "detect_faces", "get_detector"):
        from .image_protection.face_detection import (
            FaceDetector, FaceDetection, FaceDetectionResult,
            redact_faces, detect_faces, get_detector
        )
        _exports = {
            "FaceDetector": FaceDetector,
            "FaceDetection": FaceDetection,
            "FaceDetectionResult": FaceDetectionResult,
            "redact_faces": redact_faces,
            "detect_faces": detect_faces,
            "get_detector": get_detector,
        }
        return _exports[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
