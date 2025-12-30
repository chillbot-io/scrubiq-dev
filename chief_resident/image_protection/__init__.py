"""
Image Protection module for Chief Resident.

Provides HIPAA-compliant image protection through:
1. Metadata Stripping - Removes all EXIF, XMP, IPTC, and document metadata
2. Face Detection & Redaction - Detects and blurs faces in images

Processing Order (Critical for Security):
1. Strip ALL metadata (including thumbnails that may contain unredacted faces)
2. Detect and redact faces
"""

__all__ = [
    "MetadataStripper",
    "MetadataStrippingResult",
    "FileType",
    "FaceDetector",
    "FaceRedactor",
    "FaceProtector",
    "FaceDetection",
    "FaceRedactionResult",
    "RedactionMethod",
]

def __getattr__(name):
    """Lazy import for heavy modules."""
    if name in ("MetadataStripper", "MetadataStrippingResult", "FileType"):
        from .metadata_stripper import MetadataStripper, MetadataStrippingResult, FileType
        return {"MetadataStripper": MetadataStripper, "MetadataStrippingResult": MetadataStrippingResult, "FileType": FileType}[name]
    
    if name in ("FaceDetector", "FaceRedactor", "FaceProtector", "FaceDetection", "FaceRedactionResult", "RedactionMethod"):
        from .face_detection import FaceDetector, FaceRedactor, FaceProtector, FaceDetection, FaceRedactionResult, RedactionMethod
        return {"FaceDetector": FaceDetector, "FaceRedactor": FaceRedactor, "FaceProtector": FaceProtector, "FaceDetection": FaceDetection, "FaceRedactionResult": FaceRedactionResult, "RedactionMethod": RedactionMethod}[name]
    
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
