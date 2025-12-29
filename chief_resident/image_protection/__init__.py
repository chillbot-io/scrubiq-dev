"""
File processing module for Chief Resident.

Handles file upload, text extraction, OCR, metadata stripping, face detection,
and PHI detection for documents and images.

Processing Order (Critical for Security):
1. Validate file type and size
2. Strip ALL metadata (including thumbnails that may contain unredacted faces)
3. Detect and redact faces (for images)
4. Extract text (with OCR if needed)
5. Run PHI detection on text

Uses lazy imports to avoid loading heavy dependencies at module load time.

Components:
- OCREngine: RapidOCR-based text extraction from images
- MetadataStripper: Remove EXIF, XMP, Office properties, etc.
- FaceDetector: Multi-model face detection ensemble
- FaceRedactor: Blur/pixelate/fill face regions
- FileProcessor: Orchestrates the full pipeline
"""

__all__ = [
    # OCR
    "OCREngine",
    # Validation
    "validate_file",
    "ALLOWED_TYPES",
    "FileValidationError",
    # Extraction
    "ExtractionResult",
    "BaseExtractor",
    "PDFExtractor",
    "DOCXExtractor",
    "XLSXExtractor",
    "ImageExtractor",
    "TextExtractor",
    "RTFExtractor",
    # Jobs
    "FileJob",
    "JobStatus",
    "JobManager",
    # Processing
    "FileProcessor",
    # Metadata Stripping
    "MetadataStripper",
    "MetadataStrippingResult",
    # Face Detection
    "FaceDetector",
    "FaceRedactor",
    "FaceProtector",
    "FaceDetection",
    "FaceRedactionResult",
    "RedactionMethod",
]


def __getattr__(name):
    """Lazy import for heavy modules."""
    
    # OCR
    if name == "OCREngine":
        from .ocr import OCREngine
        return OCREngine
    
    # Validation
    if name in ("validate_file", "ALLOWED_TYPES", "FileValidationError"):
        from .validators import validate_file, ALLOWED_TYPES, FileValidationError
        return {
            "validate_file": validate_file,
            "ALLOWED_TYPES": ALLOWED_TYPES,
            "FileValidationError": FileValidationError,
        }[name]
    
    # Extraction
    if name in ("ExtractionResult", "BaseExtractor", "PDFExtractor", "DOCXExtractor", 
                "XLSXExtractor", "ImageExtractor", "TextExtractor", "RTFExtractor"):
        from .extractor import (
            ExtractionResult, BaseExtractor, PDFExtractor, DOCXExtractor,
            XLSXExtractor, ImageExtractor, TextExtractor, RTFExtractor,
        )
        return {
            "ExtractionResult": ExtractionResult,
            "BaseExtractor": BaseExtractor,
            "PDFExtractor": PDFExtractor,
            "DOCXExtractor": DOCXExtractor,
            "XLSXExtractor": XLSXExtractor,
            "ImageExtractor": ImageExtractor,
            "TextExtractor": TextExtractor,
            "RTFExtractor": RTFExtractor,
        }[name]
    
    # Jobs
    if name in ("FileJob", "JobStatus", "JobManager"):
        from .jobs import FileJob, JobStatus, JobManager
        return {
            "FileJob": FileJob,
            "JobStatus": JobStatus,
            "JobManager": JobManager,
        }[name]
    
    # Processing
    if name == "FileProcessor":
        from .processor import FileProcessor
        return FileProcessor
    
    # Metadata Stripping
    if name in ("MetadataStripper", "MetadataStrippingResult"):
        from .metadata_stripper import MetadataStripper, MetadataStrippingResult
        return {
            "MetadataStripper": MetadataStripper,
            "MetadataStrippingResult": MetadataStrippingResult,
        }[name]
    
    # Face Detection
    if name in ("FaceDetector", "FaceRedactor", "FaceProtector", 
                "FaceDetection", "FaceRedactionResult", "RedactionMethod"):
        from .face_detection import (
            FaceDetector, FaceRedactor, FaceProtector,
            FaceDetection, FaceRedactionResult, RedactionMethod,
        )
        return {
            "FaceDetector": FaceDetector,
            "FaceRedactor": FaceRedactor,
            "FaceProtector": FaceProtector,
            "FaceDetection": FaceDetection,
            "FaceRedactionResult": FaceRedactionResult,
            "RedactionMethod": RedactionMethod,
        }[name]
    
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
