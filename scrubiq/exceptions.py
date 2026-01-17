"""
ScrubIQ Exceptions.

Provides a clear hierarchy of exceptions for error handling.

Usage:
    from scrubiq.exceptions import (
        ScrubIQError,
        ConfigurationError,
        DetectionError,
        StorageError,
    )

Exception Hierarchy:
    ScrubIQError (base)
    ├── ConfigurationError
    │   └── ModelNotFoundError
    ├── DetectionError
    │   ├── DetectorTimeoutError
    │   └── DetectorLoadError
    ├── StorageError
    │   ├── DatabaseError
    │   ├── EncryptionError
    │   └── TokenStoreError
    ├── ProcessingError
    │   ├── FileValidationError
    │   └── OCRError
    ├── AuthenticationError
    │   ├── PINError
    │   └── SessionExpiredError
    └── GatewayError
        ├── GatewayTimeoutError
        ├── GatewayAuthError
        └── GatewayRateLimitError
"""

__all__ = [
    # Base
    "ScrubIQError",
    # Configuration
    "ConfigurationError",
    "ModelNotFoundError",
    # Detection
    "DetectionError",
    "DetectorTimeoutError",
    "DetectorLoadError",
    # Storage
    "StorageError",
    "DatabaseError",
    "EncryptionError",
    "TokenStoreError",
    # Processing
    "ProcessingError",
    "FileValidationError",
    "OCRError",
    # Authentication
    "AuthenticationError",
    "PINError",
    "SessionExpiredError",
    # Gateway
    "GatewayError",
    "GatewayTimeoutError",
    "GatewayAuthError",
    "GatewayRateLimitError",
]


# --- BASE EXCEPTION ---
class ScrubIQError(Exception):
    """Base exception for all ScrubIQ errors."""
    pass


# --- CONFIGURATION ERRORS ---
class ConfigurationError(ScrubIQError):
    """Configuration or initialization error."""
    pass


class ModelNotFoundError(ConfigurationError):
    """Required model file not found."""
    def __init__(self, model_name: str, path: str = None):
        self.model_name = model_name
        self.path = path
        msg = f"Model '{model_name}' not found"
        if path:
            msg += f" at {path}"
        super().__init__(msg)


# --- DETECTION ERRORS ---
class DetectionError(ScrubIQError):
    """Error during PHI/PII detection."""
    pass


class DetectorTimeoutError(DetectionError):
    """Detection took too long."""
    def __init__(self, timeout_seconds: float):
        self.timeout_seconds = timeout_seconds
        super().__init__(f"Detection timed out after {timeout_seconds}s")


class DetectorLoadError(DetectionError):
    """Failed to load detection models."""
    pass


# --- STORAGE ERRORS ---
class StorageError(ScrubIQError):
    """Error with data storage."""
    pass


class DatabaseError(StorageError):
    """Database operation failed."""
    pass


class EncryptionError(StorageError):
    """Encryption/decryption failed."""
    pass


class TokenStoreError(StorageError):
    """Token store operation failed."""
    pass


# --- PROCESSING ERRORS ---
class ProcessingError(ScrubIQError):
    """Error during file/text processing."""
    pass


class FileValidationError(ProcessingError):
    """File validation failed (type, size, etc.)."""
    def __init__(self, message: str, filename: str = None):
        self.filename = filename
        super().__init__(message)


class OCRError(ProcessingError):
    """OCR processing failed."""
    pass


# --- AUTHENTICATION ERRORS ---
class AuthenticationError(ScrubIQError):
    """Authentication or authorization error."""
    pass


class PINError(AuthenticationError):
    """Invalid PIN or PIN operation failed."""
    pass


class SessionExpiredError(AuthenticationError):
    """Session has expired."""
    def __init__(self, timeout_minutes: int = None):
        self.timeout_minutes = timeout_minutes
        msg = "Session expired"
        if timeout_minutes:
            msg += f" after {timeout_minutes} minutes of inactivity"
        super().__init__(msg)


# --- GATEWAY ERRORS ---
class GatewayError(ScrubIQError):
    """Error communicating with external gateway."""
    pass


class GatewayTimeoutError(GatewayError):
    """Gateway request timed out."""
    pass


class GatewayAuthError(GatewayError):
    """Gateway authentication failed."""
    pass


class GatewayRateLimitError(GatewayError):
    """Gateway rate limit exceeded."""
    def __init__(self, retry_after: int = None):
        self.retry_after = retry_after
        msg = "Rate limit exceeded"
        if retry_after:
            msg += f", retry after {retry_after}s"
        super().__init__(msg)
