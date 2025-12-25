"""
File processing module for Chief Resident.

Handles file upload, text extraction, OCR, and PHI detection for documents.
"""

from .ocr import OCREngine
from .validators import validate_file, ALLOWED_TYPES, FileValidationError
from .extractor import (
    ExtractionResult,
    BaseExtractor,
    PDFExtractor,
    DOCXExtractor,
    XLSXExtractor,
    ImageExtractor,
    TextExtractor,
    RTFExtractor,
)
from .jobs import FileJob, JobStatus, JobManager
from .processor import FileProcessor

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
]
