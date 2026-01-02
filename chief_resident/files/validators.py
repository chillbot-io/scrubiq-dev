"""
File validation for uploads.

Validates file types, sizes, and extensions before processing.
"""

import logging
import os
import re
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class FileValidationError(Exception):
    """Raised when file validation fails."""
    pass


def sanitize_filename(filename: str) -> str:
    """
    Sanitize uploaded filename to prevent injection attacks.
    
    Removes:
    - Path components (prevents directory traversal)
    - Null bytes and control characters
    - Characters dangerous for HTML/logs (<, >, quotes)
    - Shell metacharacters
    
    Args:
        filename: Original filename from upload
        
    Returns:
        Sanitized filename safe for storage and display
    """
    if not filename:
        return "unknown"
    
    # Remove path components (handles both Unix and Windows paths)
    filename = os.path.basename(filename)
    
    # Remove null bytes and control characters (0x00-0x1f)
    # Also remove: < > : " / \ | ? * (dangerous for various systems)
    filename = re.sub(r'[\x00-\x1f<>:"/\\|?*\'`$;!&()]', '_', filename)
    
    # Collapse multiple underscores/dots
    filename = re.sub(r'_+', '_', filename)
    filename = re.sub(r'\.+', '.', filename)
    
    # Remove leading/trailing underscores and dots
    filename = filename.strip('_. ')
    
    # Limit length (255 is common filesystem limit, use 200 for safety)
    if len(filename) > 200:
        # Preserve extension
        name, ext = os.path.splitext(filename)
        max_name_len = 200 - len(ext)
        filename = name[:max_name_len] + ext
    
    return filename or "unknown"


# Allowed file types with constraints
# Format: MIME type -> {extensions, max size in MB, optional page/row limits}
ALLOWED_TYPES = {
    # Documents
    "application/pdf": {
        "ext": [".pdf"],
        "max_mb": 50,
        "max_pages": 500,
    },
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": {
        "ext": [".docx"],
        "max_mb": 25,
    },
    "application/msword": {
        "ext": [".doc"],
        "max_mb": 25,
    },
    "application/rtf": {
        "ext": [".rtf"],
        "max_mb": 10,
    },
    "text/plain": {
        "ext": [".txt"],
        "max_mb": 5,
    },
    
    # Spreadsheets
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": {
        "ext": [".xlsx"],
        "max_mb": 25,
        "max_rows": 50000,
    },
    "application/vnd.ms-excel": {
        "ext": [".xls"],
        "max_mb": 25,
    },
    "text/csv": {
        "ext": [".csv"],
        "max_mb": 10,
    },
    
    # Images
    "image/jpeg": {
        "ext": [".jpg", ".jpeg"],
        "max_mb": 20,
    },
    "image/png": {
        "ext": [".png"],
        "max_mb": 20,
    },
    "image/tiff": {
        "ext": [".tiff", ".tif"],
        "max_mb": 50,
    },
    "image/heic": {
        "ext": [".heic", ".heif"],
        "max_mb": 20,
    },
    "image/gif": {
        "ext": [".gif"],
        "max_mb": 10,
    },
    "image/bmp": {
        "ext": [".bmp"],
        "max_mb": 20,
    },
    "image/webp": {
        "ext": [".webp"],
        "max_mb": 20,
    },
}

# Reverse lookup: extension -> MIME types
EXTENSION_TO_MIME = {}
for mime, config in ALLOWED_TYPES.items():
    for ext in config["ext"]:
        if ext not in EXTENSION_TO_MIME:
            EXTENSION_TO_MIME[ext] = []
        EXTENSION_TO_MIME[ext].append(mime)


def get_extension(filename: str) -> str:
    """Get lowercase extension from filename."""
    return Path(filename).suffix.lower()


def is_allowed_extension(filename: str) -> bool:
    """Check if file extension is allowed."""
    ext = get_extension(filename)
    return ext in EXTENSION_TO_MIME


def is_allowed_mime(content_type: str) -> bool:
    """Check if MIME type is allowed."""
    # Normalize MIME type (strip charset etc)
    mime = content_type.split(";")[0].strip().lower()
    return mime in ALLOWED_TYPES


def get_max_size_bytes(content_type: str) -> int:
    """Get maximum allowed size in bytes for MIME type."""
    mime = content_type.split(";")[0].strip().lower()
    config = ALLOWED_TYPES.get(mime, {})
    max_mb = config.get("max_mb", 50)  # Default 50MB
    return max_mb * 1024 * 1024


def validate_file(
    filename: str,
    content_type: Optional[str],
    size_bytes: int,
) -> None:
    """
    Validate file before processing.
    
    Args:
        filename: Original filename
        content_type: MIME type from upload
        size_bytes: File size in bytes
        
    Raises:
        FileValidationError: If validation fails
    """
    # 1. Check extension
    ext = get_extension(filename)
    if not ext:
        raise FileValidationError(f"File has no extension: {filename}")
    
    if ext not in EXTENSION_TO_MIME:
        allowed = ", ".join(sorted(EXTENSION_TO_MIME.keys()))
        raise FileValidationError(
            f"File type '{ext}' not allowed. Allowed: {allowed}"
        )
    
    # 2. Check MIME type if provided
    if content_type:
        mime = content_type.split(";")[0].strip().lower()
        
        if mime not in ALLOWED_TYPES:
            raise FileValidationError(
                f"MIME type '{mime}' not allowed for file: {filename}"
            )
        
        # Check extension matches MIME type
        config = ALLOWED_TYPES[mime]
        if ext not in config["ext"]:
            raise FileValidationError(
                f"Extension '{ext}' does not match MIME type '{mime}'"
            )
        
        # Use MIME-specific size limit
        max_bytes = config["max_mb"] * 1024 * 1024
    else:
        # Fall back to extension-based limits
        possible_mimes = EXTENSION_TO_MIME.get(ext, [])
        if possible_mimes:
            # Use the largest limit among possible MIME types
            max_bytes = max(
                ALLOWED_TYPES[m]["max_mb"] * 1024 * 1024 
                for m in possible_mimes
            )
        else:
            max_bytes = 50 * 1024 * 1024  # Default 50MB
    
    # 3. Check size
    if size_bytes > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        actual_mb = size_bytes / (1024 * 1024)
        raise FileValidationError(
            f"File too large: {actual_mb:.1f}MB exceeds limit of {max_mb:.0f}MB"
        )
    
    if size_bytes == 0:
        raise FileValidationError("File is empty")
    
    logger.debug(
        f"File validated: {filename} ({size_bytes} bytes, {content_type})"
    )


def infer_content_type(filename: str) -> Optional[str]:
    """
    Infer MIME type from filename extension.
    
    Returns first matching MIME type, or None if unknown.
    """
    ext = get_extension(filename)
    mimes = EXTENSION_TO_MIME.get(ext, [])
    return mimes[0] if mimes else None


def is_image(content_type: str) -> bool:
    """Check if content type is an image."""
    mime = content_type.split(";")[0].strip().lower()
    return mime.startswith("image/")


def is_pdf(content_type: str) -> bool:
    """Check if content type is PDF."""
    mime = content_type.split(";")[0].strip().lower()
    return mime == "application/pdf"


def is_spreadsheet(content_type: str) -> bool:
    """Check if content type is a spreadsheet."""
    mime = content_type.split(";")[0].strip().lower()
    spreadsheet_types = {
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/vnd.ms-excel",
        "text/csv",
    }
    return mime in spreadsheet_types


def is_document(content_type: str) -> bool:
    """Check if content type is a document (Word, RTF, TXT)."""
    mime = content_type.split(";")[0].strip().lower()
    doc_types = {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/msword",
        "application/rtf",
        "text/plain",
    }
    return mime in doc_types
