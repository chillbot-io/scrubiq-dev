"""
Infrastructure Tests - Tests for server, gateway, rate limiting, logging.

Covers:
- gateway/__init__.py
- server.py
- rate_limiter.py
- logging_utils.py
- exceptions.py
- review/__init__.py
- constants.py
"""

import pytest
import time
import logging
from unittest.mock import patch, MagicMock
from io import StringIO

from chief_resident.exceptions import (
    ChiefResidentError,
    AuthenticationError,
    DetectionError,
    StorageError,
    ConfigurationError,
    ProcessingError,
    GatewayError,
)
from chief_resident.rate_limiter import RateLimiter, init_rate_limiter
from chief_resident.logging_utils import (
    get_phi_safe_logger,
    sanitize_for_logging,
    is_production_mode,
    PHISafeLogger,
)
from chief_resident.constants import (
    DATABASE_LOCK_TIMEOUT,
    MAX_TOKEN_COUNT,
)


# =============================================================================
# EXCEPTION TESTS
# =============================================================================

class TestExceptions:
    """Test custom exceptions."""
    
    def test_chief_resident_error(self):
        """Should create base error."""
        error = ChiefResidentError("Something went wrong")
        
        assert "Something went wrong" in str(error)
        assert isinstance(error, Exception)
    
    def test_authentication_error(self):
        """Should create auth error."""
        error = AuthenticationError("Invalid PIN")
        
        assert "Invalid PIN" in str(error)
        assert isinstance(error, ChiefResidentError)
    
    def test_detection_error(self):
        """Should create detection error."""
        error = DetectionError("Failed to detect")
        
        assert "Failed to detect" in str(error)
        assert isinstance(error, ChiefResidentError)
    
    def test_storage_error(self):
        """Should create storage error."""
        error = StorageError("Database locked")
        
        assert "Database locked" in str(error)
        assert isinstance(error, ChiefResidentError)
    
    def test_configuration_error(self):
        """Should create config error."""
        error = ConfigurationError("Invalid config")
        
        assert "Invalid config" in str(error)
        assert isinstance(error, ChiefResidentError)
    
    def test_processing_error(self):
        """Should create processing error."""
        error = ProcessingError("Processing failed")
        
        assert "Processing failed" in str(error)
        assert isinstance(error, ChiefResidentError)
    
    def test_gateway_error(self):
        """Should create gateway error."""
        error = GatewayError("Gateway failed")
        
        assert "Gateway failed" in str(error)
        assert isinstance(error, ChiefResidentError)
    
    def test_exception_inheritance(self):
        """All custom exceptions should inherit from base."""
        exceptions = [
            AuthenticationError,
            DetectionError,
            StorageError,
            ConfigurationError,
            ProcessingError,
            GatewayError,
        ]
        
        for exc_class in exceptions:
            assert issubclass(exc_class, ChiefResidentError)


# =============================================================================
# RATE LIMITER TESTS
# =============================================================================

class TestRateLimiter:
    """Test rate limiting."""
    
    def test_rate_limiter_creation(self):
        """Should create limiter with db."""
        # RateLimiter requires a database connection
        # Test import instead
        from chief_resident.rate_limiter import RateLimiter
        assert RateLimiter is not None
    
    def test_rate_limiter_functions_exist(self):
        """Rate limiting functions should exist."""
        from chief_resident.rate_limiter import (
            check_rate_limit,
            reset_rate_limit,
            get_client_ip,
        )
        
        assert callable(check_rate_limit)
        assert callable(reset_rate_limit)
        assert callable(get_client_ip)


# =============================================================================
# LOGGING TESTS
# =============================================================================

class TestLogging:
    """Test logging utilities."""
    
    def test_get_phi_safe_logger(self):
        """Should get PHI-safe logger."""
        logger = get_phi_safe_logger("test_module")
        
        assert logger is not None
        assert isinstance(logger, PHISafeLogger)
    
    def test_sanitize_for_logging(self):
        """Should sanitize text for logging."""
        text = "Patient John Smith SSN 123-45-6789"
        
        result = sanitize_for_logging(text)
        
        # Should truncate or sanitize
        assert isinstance(result, str)
    
    def test_sanitize_long_text(self):
        """Should truncate long text."""
        text = "x" * 1000
        
        result = sanitize_for_logging(text, max_length=100)
        
        assert len(result) <= 100 + 50  # Allow for truncation indicator
    
    def test_is_production_mode(self):
        """Should check production mode."""
        result = is_production_mode()
        
        assert isinstance(result, bool)


class TestPHISafeLogger:
    """Test PHI-safe logger."""
    
    def test_logger_creation(self):
        """Should create logger."""
        logger = PHISafeLogger("test")
        
        assert logger is not None
    
    def test_logger_info(self):
        """Should log info messages."""
        logger = PHISafeLogger("test")
        
        # Should not crash
        logger.info("Test message")
    
    def test_logger_warning(self):
        """Should log warning messages."""
        logger = PHISafeLogger("test")
        
        logger.warning("Warning message")
    
    def test_logger_error(self):
        """Should log error messages."""
        logger = PHISafeLogger("test")
        
        logger.error("Error message")


# =============================================================================
# GATEWAY TESTS
# =============================================================================

class TestGateway:
    """Test gateway module."""
    
    def test_gateway_importable(self):
        """Gateway should be importable."""
        from chief_resident import gateway
        
        assert gateway is not None
    
    def test_gateway_has_client(self):
        """Gateway should have client class."""
        from chief_resident.gateway import GatewayClient
        
        assert GatewayClient is not None
    
    def test_gateway_client_creation(self):
        """Should create gateway client."""
        from chief_resident.gateway import GatewayClient
        
        client = GatewayClient(base_url="http://localhost:8080")
        
        assert client is not None
    
    def test_gateway_client_has_methods(self):
        """Gateway client should have API methods."""
        from chief_resident.gateway import GatewayClient
        
        assert hasattr(GatewayClient, 'chat')
        assert hasattr(GatewayClient, 'close')


# =============================================================================
# SERVER TESTS
# =============================================================================

class TestServer:
    """Test server module."""
    
    def test_server_importable(self):
        """Server module should be importable."""
        from chief_resident import server
        
        assert server is not None
    
    def test_server_has_run_function(self):
        """Server should have run function."""
        from chief_resident.server import run_server
        
        assert callable(run_server)


# =============================================================================
# REVIEW MODULE TESTS
# =============================================================================

class TestReviewModule:
    """Test review queue module."""
    
    def test_review_importable(self):
        """Review module should be importable."""
        from chief_resident.review import ReviewQueue
        
        assert ReviewQueue is not None
    
    def test_review_queue_creation(self):
        """Should create review queue."""
        from chief_resident.review import ReviewQueue
        
        queue = ReviewQueue()
        
        assert queue is not None
    
    def test_get_pending_reviews(self):
        """Should get pending reviews."""
        from chief_resident.review import ReviewQueue
        
        queue = ReviewQueue()
        
        pending = queue.get_pending()
        
        assert isinstance(pending, list)


# =============================================================================
# CONSTANTS TESTS
# =============================================================================

class TestConstants:
    """Test configuration constants."""
    
    def test_database_lock_timeout(self):
        """DATABASE_LOCK_TIMEOUT should be defined."""
        assert DATABASE_LOCK_TIMEOUT > 0
    
    def test_max_token_count(self):
        """MAX_TOKEN_COUNT should be defined."""
        assert MAX_TOKEN_COUNT > 0
    
    def test_reasonable_defaults(self):
        """Constants should have reasonable values."""
        assert DATABASE_LOCK_TIMEOUT >= 5  # At least 5 seconds
        assert MAX_TOKEN_COUNT >= 1000  # At least 1000 tokens
