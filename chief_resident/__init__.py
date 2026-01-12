"""
Chief Resident - Privacy Infrastructure That Just Works.

Simple API:
    from chief_resident import redact, restore, scan
    
    safe_text = redact("Patient John Smith, SSN 123-45-6789")
    # → "Patient [NAME_1], SSN [SSN_1]"

Full control:
    from chief_resident import Redactor
    
    r = Redactor(confidence_threshold=0.9)
    result = r.redact(text)

Server mode:
    from chief_resident import ChiefResident
    
    cr = ChiefResident(config)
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
    "ChiefResident",
    # Types
    "Span",
    # Exceptions
    "ChiefResidentError",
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
    if name == "ChiefResident":
        from .core import ChiefResident
        return ChiefResident
    
    # Types
    if name == "Span":
        from .types import Span
        return Span
    
    # Exceptions
    if name in ("ChiefResidentError", "ConfigurationError", "DetectionError", 
                "StorageError", "ProcessingError", "AuthenticationError"):
        from .exceptions import (
            ChiefResidentError, ConfigurationError, DetectionError,
            StorageError, ProcessingError, AuthenticationError,
        )
        return {
            "ChiefResidentError": ChiefResidentError,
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
