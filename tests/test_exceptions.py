"""
Chief Resident Exceptions Tests - Comprehensive Coverage
=========================================================

Tests for chief_resident/exceptions.py - custom exception hierarchy.

Key functionality tested:
- Exception inheritance hierarchy
- Custom attributes and messages
- String representations
- Exception handling patterns

Run with: pytest tests/test_exceptions.py -v
"""

import pytest

from chief_resident.exceptions import (
    # Base
    ChiefResidentError,
    # Configuration
    ConfigurationError,
    ModelNotFoundError,
    # Detection
    DetectionError,
    DetectorTimeoutError,
    DetectorLoadError,
    # Storage
    StorageError,
    DatabaseError,
    EncryptionError,
    TokenStoreError,
    # Processing
    ProcessingError,
    FileValidationError,
    OCRError,
    # Authentication
    AuthenticationError,
    PINError,
    SessionExpiredError,
    # Gateway
    GatewayError,
    GatewayTimeoutError,
    GatewayAuthError,
    GatewayRateLimitError,
)


# =============================================================================
# BASE EXCEPTION TESTS
# =============================================================================

class TestChiefResidentError:
    """Test base ChiefResidentError exception."""

    def test_is_exception(self):
        """Should be an Exception subclass."""
        assert issubclass(ChiefResidentError, Exception)

    def test_can_be_raised(self):
        """Should be raiseable."""
        with pytest.raises(ChiefResidentError):
            raise ChiefResidentError("test error")

    def test_message_preserved(self):
        """Message should be preserved."""
        try:
            raise ChiefResidentError("specific message")
        except ChiefResidentError as e:
            assert str(e) == "specific message"

    def test_can_be_caught_as_exception(self):
        """Should be catchable as generic Exception."""
        with pytest.raises(Exception):
            raise ChiefResidentError("test")


# =============================================================================
# CONFIGURATION ERROR TESTS
# =============================================================================

class TestConfigurationError:
    """Test ConfigurationError exception."""

    def test_inherits_from_chief_resident_error(self):
        """Should inherit from ChiefResidentError."""
        assert issubclass(ConfigurationError, ChiefResidentError)

    def test_can_be_raised(self):
        """Should be raiseable."""
        with pytest.raises(ConfigurationError):
            raise ConfigurationError("config issue")

    def test_caught_by_base_class(self):
        """Should be catchable by base class."""
        with pytest.raises(ChiefResidentError):
            raise ConfigurationError("config issue")


class TestModelNotFoundError:
    """Test ModelNotFoundError exception."""

    def test_inherits_from_configuration_error(self):
        """Should inherit from ConfigurationError."""
        assert issubclass(ModelNotFoundError, ConfigurationError)

    def test_requires_model_name(self):
        """Should require model_name parameter."""
        error = ModelNotFoundError("face_detection")
        assert error.model_name == "face_detection"

    def test_message_includes_model_name(self):
        """Message should include model name."""
        error = ModelNotFoundError("ocr_model")
        assert "ocr_model" in str(error)

    def test_optional_path(self):
        """Path should be optional."""
        error = ModelNotFoundError("model", path="/path/to/model")
        assert error.path == "/path/to/model"
        assert "/path/to/model" in str(error)

    def test_without_path(self):
        """Should work without path."""
        error = ModelNotFoundError("model")
        assert error.path is None

    def test_caught_by_chain(self):
        """Should be catchable by parent classes."""
        with pytest.raises(ConfigurationError):
            raise ModelNotFoundError("model")

        with pytest.raises(ChiefResidentError):
            raise ModelNotFoundError("model")


# =============================================================================
# DETECTION ERROR TESTS
# =============================================================================

class TestDetectionError:
    """Test DetectionError exception."""

    def test_inherits_from_chief_resident_error(self):
        """Should inherit from ChiefResidentError."""
        assert issubclass(DetectionError, ChiefResidentError)

    def test_can_be_raised(self):
        """Should be raiseable."""
        with pytest.raises(DetectionError):
            raise DetectionError("detection failed")


class TestDetectorTimeoutError:
    """Test DetectorTimeoutError exception."""

    def test_inherits_from_detection_error(self):
        """Should inherit from DetectionError."""
        assert issubclass(DetectorTimeoutError, DetectionError)

    def test_stores_timeout_value(self):
        """Should store timeout value."""
        error = DetectorTimeoutError(30.0)
        assert error.timeout_seconds == 30.0

    def test_message_includes_timeout(self):
        """Message should include timeout value."""
        error = DetectorTimeoutError(45.5)
        assert "45.5" in str(error)
        assert "timed out" in str(error).lower()

    def test_caught_by_chain(self):
        """Should be catchable by parent classes."""
        with pytest.raises(DetectionError):
            raise DetectorTimeoutError(10)


class TestDetectorLoadError:
    """Test DetectorLoadError exception."""

    def test_inherits_from_detection_error(self):
        """Should inherit from DetectionError."""
        assert issubclass(DetectorLoadError, DetectionError)

    def test_can_be_raised(self):
        """Should be raiseable with message."""
        with pytest.raises(DetectorLoadError):
            raise DetectorLoadError("failed to load NER model")


# =============================================================================
# STORAGE ERROR TESTS
# =============================================================================

class TestStorageError:
    """Test StorageError exception."""

    def test_inherits_from_chief_resident_error(self):
        """Should inherit from ChiefResidentError."""
        assert issubclass(StorageError, ChiefResidentError)

    def test_can_be_raised(self):
        """Should be raiseable."""
        with pytest.raises(StorageError):
            raise StorageError("storage unavailable")


class TestDatabaseError:
    """Test DatabaseError exception."""

    def test_inherits_from_storage_error(self):
        """Should inherit from StorageError."""
        assert issubclass(DatabaseError, StorageError)

    def test_caught_by_storage_error(self):
        """Should be catchable by StorageError."""
        with pytest.raises(StorageError):
            raise DatabaseError("connection failed")


class TestEncryptionError:
    """Test EncryptionError exception."""

    def test_inherits_from_storage_error(self):
        """Should inherit from StorageError."""
        assert issubclass(EncryptionError, StorageError)

    def test_can_be_raised(self):
        """Should be raiseable."""
        with pytest.raises(EncryptionError):
            raise EncryptionError("decryption failed - invalid key")


class TestTokenStoreError:
    """Test TokenStoreError exception."""

    def test_inherits_from_storage_error(self):
        """Should inherit from StorageError."""
        assert issubclass(TokenStoreError, StorageError)

    def test_can_be_raised(self):
        """Should be raiseable."""
        with pytest.raises(TokenStoreError):
            raise TokenStoreError("token not found")


# =============================================================================
# PROCESSING ERROR TESTS
# =============================================================================

class TestProcessingError:
    """Test ProcessingError exception."""

    def test_inherits_from_chief_resident_error(self):
        """Should inherit from ChiefResidentError."""
        assert issubclass(ProcessingError, ChiefResidentError)

    def test_can_be_raised(self):
        """Should be raiseable."""
        with pytest.raises(ProcessingError):
            raise ProcessingError("processing failed")


class TestFileValidationError:
    """Test FileValidationError exception."""

    def test_inherits_from_processing_error(self):
        """Should inherit from ProcessingError."""
        assert issubclass(FileValidationError, ProcessingError)

    def test_stores_filename(self):
        """Should store filename."""
        error = FileValidationError("invalid type", filename="test.xyz")
        assert error.filename == "test.xyz"

    def test_filename_optional(self):
        """Filename should be optional."""
        error = FileValidationError("file too large")
        assert error.filename is None

    def test_message_preserved(self):
        """Message should be preserved."""
        error = FileValidationError("exceeds 10MB limit", filename="huge.pdf")
        assert "10MB" in str(error)

    def test_caught_by_chain(self):
        """Should be catchable by parent classes."""
        with pytest.raises(ProcessingError):
            raise FileValidationError("invalid")

        with pytest.raises(ChiefResidentError):
            raise FileValidationError("invalid")


class TestOCRError:
    """Test OCRError exception."""

    def test_inherits_from_processing_error(self):
        """Should inherit from ProcessingError."""
        assert issubclass(OCRError, ProcessingError)

    def test_can_be_raised(self):
        """Should be raiseable."""
        with pytest.raises(OCRError):
            raise OCRError("OCR engine not available")


# =============================================================================
# AUTHENTICATION ERROR TESTS
# =============================================================================

class TestAuthenticationError:
    """Test AuthenticationError exception."""

    def test_inherits_from_chief_resident_error(self):
        """Should inherit from ChiefResidentError."""
        assert issubclass(AuthenticationError, ChiefResidentError)

    def test_can_be_raised(self):
        """Should be raiseable."""
        with pytest.raises(AuthenticationError):
            raise AuthenticationError("not authenticated")


class TestPINError:
    """Test PINError exception."""

    def test_inherits_from_authentication_error(self):
        """Should inherit from AuthenticationError."""
        assert issubclass(PINError, AuthenticationError)

    def test_can_be_raised(self):
        """Should be raiseable."""
        with pytest.raises(PINError):
            raise PINError("invalid PIN")

    def test_caught_by_chain(self):
        """Should be catchable by parent classes."""
        with pytest.raises(AuthenticationError):
            raise PINError("wrong PIN")


class TestSessionExpiredError:
    """Test SessionExpiredError exception."""

    def test_inherits_from_authentication_error(self):
        """Should inherit from AuthenticationError."""
        assert issubclass(SessionExpiredError, AuthenticationError)

    def test_stores_timeout_minutes(self):
        """Should store timeout minutes."""
        error = SessionExpiredError(timeout_minutes=30)
        assert error.timeout_minutes == 30

    def test_timeout_minutes_optional(self):
        """Timeout minutes should be optional."""
        error = SessionExpiredError()
        assert error.timeout_minutes is None

    def test_message_includes_timeout(self):
        """Message should include timeout if provided."""
        error = SessionExpiredError(timeout_minutes=15)
        assert "15" in str(error)
        assert "minute" in str(error).lower()

    def test_message_without_timeout(self):
        """Message should work without timeout."""
        error = SessionExpiredError()
        assert "expired" in str(error).lower()


# =============================================================================
# GATEWAY ERROR TESTS
# =============================================================================

class TestGatewayError:
    """Test GatewayError exception."""

    def test_inherits_from_chief_resident_error(self):
        """Should inherit from ChiefResidentError."""
        assert issubclass(GatewayError, ChiefResidentError)

    def test_can_be_raised(self):
        """Should be raiseable."""
        with pytest.raises(GatewayError):
            raise GatewayError("gateway unavailable")


class TestGatewayTimeoutError:
    """Test GatewayTimeoutError exception."""

    def test_inherits_from_gateway_error(self):
        """Should inherit from GatewayError."""
        assert issubclass(GatewayTimeoutError, GatewayError)

    def test_can_be_raised(self):
        """Should be raiseable."""
        with pytest.raises(GatewayTimeoutError):
            raise GatewayTimeoutError("request timed out")


class TestGatewayAuthError:
    """Test GatewayAuthError exception."""

    def test_inherits_from_gateway_error(self):
        """Should inherit from GatewayError."""
        assert issubclass(GatewayAuthError, GatewayError)

    def test_can_be_raised(self):
        """Should be raiseable."""
        with pytest.raises(GatewayAuthError):
            raise GatewayAuthError("invalid API key")


class TestGatewayRateLimitError:
    """Test GatewayRateLimitError exception."""

    def test_inherits_from_gateway_error(self):
        """Should inherit from GatewayError."""
        assert issubclass(GatewayRateLimitError, GatewayError)

    def test_stores_retry_after(self):
        """Should store retry_after value."""
        error = GatewayRateLimitError(retry_after=60)
        assert error.retry_after == 60

    def test_retry_after_optional(self):
        """retry_after should be optional."""
        error = GatewayRateLimitError()
        assert error.retry_after is None

    def test_message_includes_retry_after(self):
        """Message should include retry_after if provided."""
        error = GatewayRateLimitError(retry_after=120)
        assert "120" in str(error)
        assert "retry" in str(error).lower()

    def test_message_without_retry_after(self):
        """Message should work without retry_after."""
        error = GatewayRateLimitError()
        assert "rate limit" in str(error).lower()


# =============================================================================
# EXCEPTION HIERARCHY TESTS
# =============================================================================

class TestExceptionHierarchy:
    """Test the complete exception hierarchy."""

    def test_all_exceptions_inherit_from_base(self):
        """All exceptions should inherit from ChiefResidentError."""
        exceptions = [
            ConfigurationError,
            ModelNotFoundError,
            DetectionError,
            DetectorTimeoutError,
            DetectorLoadError,
            StorageError,
            DatabaseError,
            EncryptionError,
            TokenStoreError,
            ProcessingError,
            FileValidationError,
            OCRError,
            AuthenticationError,
            PINError,
            SessionExpiredError,
            GatewayError,
            GatewayTimeoutError,
            GatewayAuthError,
            GatewayRateLimitError,
        ]

        for exc_class in exceptions:
            assert issubclass(exc_class, ChiefResidentError), \
                f"{exc_class.__name__} should inherit from ChiefResidentError"

    def test_configuration_subtypes(self):
        """Configuration exceptions should have correct hierarchy."""
        assert issubclass(ModelNotFoundError, ConfigurationError)

    def test_detection_subtypes(self):
        """Detection exceptions should have correct hierarchy."""
        assert issubclass(DetectorTimeoutError, DetectionError)
        assert issubclass(DetectorLoadError, DetectionError)

    def test_storage_subtypes(self):
        """Storage exceptions should have correct hierarchy."""
        assert issubclass(DatabaseError, StorageError)
        assert issubclass(EncryptionError, StorageError)
        assert issubclass(TokenStoreError, StorageError)

    def test_processing_subtypes(self):
        """Processing exceptions should have correct hierarchy."""
        assert issubclass(FileValidationError, ProcessingError)
        assert issubclass(OCRError, ProcessingError)

    def test_authentication_subtypes(self):
        """Authentication exceptions should have correct hierarchy."""
        assert issubclass(PINError, AuthenticationError)
        assert issubclass(SessionExpiredError, AuthenticationError)

    def test_gateway_subtypes(self):
        """Gateway exceptions should have correct hierarchy."""
        assert issubclass(GatewayTimeoutError, GatewayError)
        assert issubclass(GatewayAuthError, GatewayError)
        assert issubclass(GatewayRateLimitError, GatewayError)


# =============================================================================
# EXCEPTION HANDLING PATTERNS
# =============================================================================

class TestExceptionHandlingPatterns:
    """Test common exception handling patterns."""

    def test_catch_all_chief_resident_errors(self):
        """Should be able to catch all custom errors."""
        errors = [
            ChiefResidentError("base"),
            ConfigurationError("config"),
            DetectionError("detection"),
            StorageError("storage"),
            ProcessingError("processing"),
            AuthenticationError("auth"),
            GatewayError("gateway"),
        ]

        for error in errors:
            try:
                raise error
            except ChiefResidentError as e:
                # HARDCORE: Verify we caught the exact exception we raised
                assert e is error, f"Caught different exception: {e} vs {error}"
                assert isinstance(e, ChiefResidentError), f"Not a ChiefResidentError: {type(e)}"
            except Exception:
                pytest.fail(f"Failed to catch {type(error).__name__}")

    def test_specific_before_general(self):
        """More specific exceptions should be caught first."""
        def raise_model_not_found():
            raise ModelNotFoundError("test_model")

        caught_specific = False
        try:
            raise_model_not_found()
        except ModelNotFoundError:
            caught_specific = True
        except ConfigurationError:
            pytest.fail("Should have caught ModelNotFoundError first")

        assert caught_specific

    def test_exception_chaining(self):
        """Exceptions should support chaining."""
        try:
            try:
                raise ValueError("original error")
            except ValueError as e:
                raise DatabaseError("wrapped error") from e
        except DatabaseError as e:
            assert e.__cause__ is not None
            assert isinstance(e.__cause__, ValueError)

    def test_exception_in_context_manager(self):
        """Exceptions should work in context managers."""
        class TestContextManager:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                if exc_type is DetectionError:
                    return True  # Suppress
                return False

        # Should suppress DetectionError
        with TestContextManager():
            raise DetectionError("suppressed")

        # Should not suppress other errors
        with pytest.raises(StorageError):
            with TestContextManager():
                raise StorageError("not suppressed")


# =============================================================================
# EDGE CASES
# =============================================================================

class TestEdgeCases:
    """Test edge cases and unusual scenarios."""

    def test_empty_message(self):
        """Should handle empty messages."""
        error = ChiefResidentError("")
        assert str(error) == ""

    def test_none_message(self):
        """Should handle None-like scenarios gracefully."""
        error = ChiefResidentError(None)
        # Should not crash

    def test_unicode_message(self):
        """Should handle unicode messages."""
        error = ChiefResidentError("Error with unicode: ")
        assert "" in str(error)

    def test_multiline_message(self):
        """Should handle multiline messages."""
        message = "Line 1\nLine 2\nLine 3"
        error = ChiefResidentError(message)
        assert str(error) == message

    def test_exception_attributes_accessible(self):
        """Custom attributes should be accessible."""
        error = ModelNotFoundError("my_model", path="/path")

        assert hasattr(error, "model_name")
        assert hasattr(error, "path")
        assert error.model_name == "my_model"
        assert error.path == "/path"

    def test_exception_repr(self):
        """Exceptions should have reasonable repr."""
        error = DetectorTimeoutError(30)
        repr_str = repr(error)

        assert "DetectorTimeoutError" in repr_str

    def test_exception_args(self):
        """Exception args should be accessible."""
        error = ChiefResidentError("test message")
        assert error.args == ("test message",)
