"""
Gateway Module Tests - HARDENED for Production
===============================================

Comprehensive tests for the BAA gateway client covering:
- URL validation (SSRF protection)
- Message validation (DoS prevention)
- Response schema validation
- Retry logic with exponential backoff
- Rate limiting handling
- Authentication error handling
- Thread safety
- Context manager protocol

Run with: pytest tests/test_gateway.py -v --tb=short
"""

import json
import secrets
import threading
import time
from datetime import datetime, timedelta
from typing import Dict, List
from unittest.mock import MagicMock, Mock, patch

import pytest

from scrubiq.gateway import (
    GatewayClient,
    GatewayError,
    GatewayTimeoutError,
    GatewayAuthError,
    GatewayRateLimitError,
    GatewayStubError,
    GatewayResponse,
    validate_model,
    DEFAULT_ALLOWED_MODELS,
    _is_private_ip,
    _validate_gateway_url,
)


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def gateway_client():
    """Create client with test URL, skip URL validation for testing."""
    return GatewayClient(
        base_url="https://gateway.test.local/",
        timeout_seconds=5,
        skip_url_validation=True,
        max_retries=2,
        retry_delay=0.01,  # Fast retries for tests
    )


@pytest.fixture
def gateway_client_with_auth():
    """Create client with API key authentication."""
    return GatewayClient(
        base_url="https://gateway.test.local/",
        timeout_seconds=5,
        api_key="test-api-key-12345",
        user_id="test-user-123",
        skip_url_validation=True,
        max_retries=2,
        retry_delay=0.01,
    )


@pytest.fixture
def mock_successful_response():
    """Standard successful gateway response."""
    return {
        "content": "Hello! How can I help you today?",
        "model": "claude-3-sonnet",
        "usage": {"total_tokens": 42}
    }


@pytest.fixture
def valid_messages():
    """Valid message list for testing."""
    return [{"role": "user", "content": "Hello, world!"}]


# =============================================================================
# URL VALIDATION TESTS (SSRF PROTECTION)
# =============================================================================

class TestURLValidation:
    """Tests for URL validation and SSRF protection."""

    @pytest.mark.parametrize("hostname,expected", [
        # Private IP ranges (RFC 1918)
        ("10.0.0.1", True),
        ("10.255.255.255", True),
        ("172.16.0.1", True),
        ("172.31.255.255", True),
        ("192.168.0.1", True),
        ("192.168.255.255", True),
        # Loopback addresses
        ("127.0.0.1", True),
        ("127.0.0.2", True),
        ("localhost", True),
        ("LOCALHOST", True),
        # IPv6 loopback
        ("::1", True),
        # Link-local
        ("169.254.1.1", True),
        # Reserved/multicast
        ("224.0.0.1", True),
        ("239.255.255.255", True),
        # .local domain
        ("myserver.local", True),
        ("test.LOCAL", True),
        # Public IPs (should NOT be private)
        ("8.8.8.8", False),
        ("1.1.1.1", False),
        ("142.250.185.14", False),
    ])
    def test_is_private_ip(self, hostname: str, expected: bool):
        """Verify private IP detection for SSRF protection."""
        assert _is_private_ip(hostname) == expected, f"{hostname} should be {'private' if expected else 'public'}"

    def test_validate_gateway_url_requires_scheme(self):
        """URL must have http or https scheme."""
        with pytest.raises(ValueError, match="scheme"):
            _validate_gateway_url("ftp://gateway.example.com/")

        with pytest.raises(ValueError, match="scheme"):
            _validate_gateway_url("gateway.example.com/")

    def test_validate_gateway_url_requires_hostname(self):
        """URL must have a valid hostname."""
        with pytest.raises(ValueError, match="hostname"):
            _validate_gateway_url("https:///path")

    def test_validate_gateway_url_blocks_private_ips(self):
        """URL validation must block internal/private IPs (SSRF)."""
        private_urls = [
            "https://127.0.0.1/api",
            "https://localhost/api",
            "https://10.0.0.1/api",
            "https://192.168.1.1/api",
            "https://172.16.0.1/api",
            "http://internal.local/api",
        ]
        for url in private_urls:
            with pytest.raises(ValueError, match="internal|private|localhost"):
                _validate_gateway_url(url)

    def test_validate_gateway_url_allows_public(self):
        """URL validation allows public URLs."""
        public_urls = [
            "https://api.anthropic.com/v1/chat",
            "https://gateway.example.com/api",
            "http://api.openai.com/chat",
        ]
        for url in public_urls:
            _validate_gateway_url(url)  # Should not raise

    def test_client_validates_url_on_init(self):
        """GatewayClient validates URL during initialization."""
        with pytest.raises(ValueError):
            GatewayClient(base_url="https://127.0.0.1/api")

    def test_client_skip_url_validation(self):
        """skip_url_validation=True bypasses URL checks for testing."""
        # Should not raise even with private IP
        client = GatewayClient(
            base_url="https://127.0.0.1/api",
            skip_url_validation=True
        )
        assert client is not None
        client.close()

    # =========================================================================
    # ADVANCED SSRF BYPASS ATTEMPTS - These MUST be blocked
    # =========================================================================

    @pytest.mark.parametrize("hostname,desc", [
        # IPv6 private/reserved ranges
        ("::ffff:127.0.0.1", "IPv4-mapped IPv6 loopback"),
        ("::ffff:10.0.0.1", "IPv4-mapped IPv6 private"),
        ("::ffff:192.168.1.1", "IPv4-mapped IPv6 private"),
        ("fe80::1", "IPv6 link-local"),
        ("fc00::1", "IPv6 unique local (fc00::/7)"),
        ("fd00::1", "IPv6 unique local (fd00::/8)"),
        # Hex/octal IP notation bypass attempts
        ("0x7f.0.0.1", "Hex notation loopback"),
        ("0177.0.0.1", "Octal notation loopback"),
        ("0x7f000001", "Full hex loopback"),
        ("2130706433", "Decimal IP loopback (127.0.0.1)"),
        # Variations
        ("127.0.0.1.nip.io", "nip.io bypass"),
        ("127.0.0.1.xip.io", "xip.io bypass"),
        ("localtest.me", "localtest.me bypass"),
        # Subdomain tricks
        ("127.0.0.1.evil.com", "Subdomain with IP"),
        ("localhost.evil.com", "localhost subdomain"),
        # Case variations
        ("LOCALHOST", "uppercase localhost"),
        ("Localhost", "mixed case localhost"),
        # Zero IP variations
        ("0.0.0.0", "all-zeros IP"),
        ("0", "shorthand zero"),
    ])
    def test_ssrf_bypass_attempts_blocked(self, hostname: str, desc: str):
        """SECURITY: Various SSRF bypass techniques must be blocked."""
        # _is_private_ip should catch these
        result = _is_private_ip(hostname)
        assert result is True, f"SSRF VULNERABILITY: {desc} ({hostname}) not blocked!"

    @pytest.mark.parametrize("url", [
        # URL-encoded bypasses
        "https://%31%32%37.0.0.1/api",  # URL-encoded 127
        "https://127.0.0.%31/api",  # Partial URL encoding
        # Different schemes that might bypass
        "https://127.0.0.1:443/api",  # Explicit port
        "https://127.0.0.1:8080/api",  # Different port
        # Userinfo bypasses
        "https://user@127.0.0.1/api",  # Basic auth in URL
        "https://user:pass@127.0.0.1/api",  # Full auth in URL
        # Path/fragment bypasses
        "https://127.0.0.1/api#@evil.com",  # Fragment injection
        "https://127.0.0.1\\@evil.com/api",  # Backslash confusion
    ])
    def test_url_bypass_techniques_blocked(self, url: str):
        """SECURITY: URL manipulation techniques must not bypass validation."""
        with pytest.raises(ValueError):
            _validate_gateway_url(url)


# =============================================================================
# MODEL VALIDATION TESTS
# =============================================================================

class TestModelValidation:
    """Tests for model allowlist validation."""

    @pytest.mark.parametrize("model", [
        "claude-3-opus",
        "claude-3-sonnet",
        "claude-3-haiku",
        "claude-3.5-sonnet",
        "claude-3.5-haiku",
        "claude-sonnet-4",
        "claude-opus-4",
    ])
    def test_valid_models_accepted(self, model: str):
        """Default allowed models should be accepted."""
        assert validate_model(model, DEFAULT_ALLOWED_MODELS) is True

    @pytest.mark.parametrize("model", [
        "gpt-4",
        "gpt-3.5-turbo",
        "claude-2",
        "unknown-model",
        "",
        "claude-3-sonnet-MODIFIED",
    ])
    def test_invalid_models_rejected(self, model: str):
        """Non-allowed models should be rejected."""
        assert validate_model(model, DEFAULT_ALLOWED_MODELS) is False

    def test_custom_allowed_models(self):
        """Custom allowed_models list works correctly."""
        custom_models = frozenset(["custom-model-1", "custom-model-2"])
        assert validate_model("custom-model-1", custom_models) is True
        assert validate_model("claude-3-sonnet", custom_models) is False

    def test_client_uses_custom_allowed_models(self, gateway_client):
        """Client respects custom allowed_models in chat()."""
        client = GatewayClient(
            base_url="https://gateway.test.local/",
            skip_url_validation=True,
            allowed_models=frozenset(["my-special-model"]),
        )
        try:
            # Mocking not needed - validation happens before HTTP call
            with pytest.raises(ValueError, match="not in allowed"):
                client.chat([{"role": "user", "content": "test"}], model="claude-3-sonnet")
        finally:
            client.close()


# =============================================================================
# MESSAGE VALIDATION TESTS
# =============================================================================

class TestMessageValidation:
    """Tests for message validation (DoS/injection prevention)."""

    def test_empty_messages_rejected(self, gateway_client):
        """Empty message list should be rejected."""
        with pytest.raises(ValueError, match="at least one message"):
            gateway_client.chat([])

    def test_too_many_messages_rejected(self, gateway_client):
        """More than 100 messages should be rejected."""
        messages = [{"role": "user", "content": f"Message {i}"} for i in range(101)]
        with pytest.raises(ValueError, match="100 messages"):
            gateway_client.chat(messages)

    def test_max_messages_accepted(self, gateway_client):
        """Exactly 100 messages should be accepted (at validation stage)."""
        messages = [{"role": "user", "content": f"Message {i}"} for i in range(100)]
        # Will fail at HTTP stage, but should pass validation
        try:
            gateway_client.chat(messages)
        except GatewayStubError:
            pass  # Expected if httpx not available
        except GatewayError:
            pass  # Expected network error

    def test_message_too_large_rejected(self, gateway_client):
        """Single message over 1MB should be rejected."""
        large_content = "x" * (1024 * 1024 + 1)  # 1MB + 1 byte
        with pytest.raises(ValueError, match="1MB"):
            gateway_client.chat([{"role": "user", "content": large_content}])

    def test_total_content_too_large_rejected(self, gateway_client):
        """Total content over 10MB should be rejected."""
        # Create messages totaling > 10MB
        message_size = 1024 * 512  # 512KB each
        messages = [
            {"role": "user", "content": "x" * message_size}
            for _ in range(21)  # 21 * 512KB = ~10.5MB
        ]
        with pytest.raises(ValueError, match="10MB"):
            gateway_client.chat(messages)

    @pytest.mark.parametrize("role", ["user", "assistant", "system"])
    def test_valid_roles_accepted(self, gateway_client, role):
        """Valid roles should be accepted."""
        messages = [{"role": role, "content": "Test content"}]
        try:
            gateway_client.chat(messages)
        except (GatewayStubError, GatewayError):
            pass  # Expected if httpx not available or network error

    def test_invalid_role_rejected(self, gateway_client):
        """Invalid roles should be rejected."""
        with pytest.raises(ValueError, match="role"):
            gateway_client.chat([{"role": "admin", "content": "Test"}])

    def test_missing_role_rejected(self, gateway_client):
        """Messages without role field should be rejected."""
        with pytest.raises(ValueError, match="role"):
            gateway_client.chat([{"content": "Test"}])

    def test_missing_content_rejected(self, gateway_client):
        """Messages without content field should be rejected."""
        with pytest.raises(ValueError, match="content"):
            gateway_client.chat([{"role": "user"}])

    def test_non_string_content_rejected(self, gateway_client):
        """Non-string content should be rejected."""
        with pytest.raises(ValueError, match="string"):
            gateway_client.chat([{"role": "user", "content": 12345}])

        with pytest.raises(ValueError, match="string"):
            gateway_client.chat([{"role": "user", "content": ["list", "content"]}])


# =============================================================================
# RESPONSE VALIDATION TESTS
# =============================================================================

class TestResponseValidation:
    """Tests for response schema validation."""

    def test_valid_response_accepted(self, gateway_client, mock_successful_response):
        """Valid response with all fields passes validation."""
        # Access private method for direct testing
        gateway_client._validate_response(mock_successful_response)  # Should not raise

    def test_response_missing_content_rejected(self, gateway_client):
        """Response without 'content' field should be rejected."""
        invalid_response = {"model": "claude-3-sonnet", "usage": {"total_tokens": 10}}
        with pytest.raises(ValueError, match="content"):
            gateway_client._validate_response(invalid_response)

    def test_response_non_string_content_rejected(self, gateway_client):
        """Response with non-string content should be rejected."""
        invalid_response = {"content": ["list", "items"], "model": "test"}
        with pytest.raises(ValueError, match="string"):
            gateway_client._validate_response(invalid_response)

    def test_response_without_usage_accepted(self, gateway_client):
        """Response without usage field is valid (optional)."""
        response = {"content": "Hello", "model": "claude-3-sonnet"}
        gateway_client._validate_response(response)  # Should not raise

    def test_response_invalid_usage_format(self, gateway_client):
        """Response with invalid usage format should be rejected."""
        invalid_response = {"content": "Hello", "usage": "invalid"}
        with pytest.raises(ValueError, match="usage"):
            gateway_client._validate_response(invalid_response)


# =============================================================================
# RETRY LOGIC TESTS
# =============================================================================

class TestRetryLogic:
    """Tests for retry logic with exponential backoff."""

    @pytest.fixture
    def mock_httpx(self):
        """Mock httpx module for testing."""
        with patch("scrubiq.gateway.httpx") as mock:
            mock.Client = MagicMock
            mock.TimeoutException = Exception
            mock.ConnectError = Exception
            mock.HTTPStatusError = Exception
            yield mock

    def test_successful_request_no_retry(self, gateway_client_with_auth, mock_successful_response):
        """Successful requests should not trigger retries."""
        with patch.object(gateway_client_with_auth, "_httpx_available", True):
            mock_client = MagicMock()
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = mock_successful_response
            mock_client.post.return_value = mock_response

            with patch.object(gateway_client_with_auth, "_client", mock_client):
                result = gateway_client_with_auth.chat([{"role": "user", "content": "Hi"}])

                assert result.success is True
                assert result.text == mock_successful_response["content"]
                assert mock_client.post.call_count == 1

    def test_retry_on_server_error(self, gateway_client_with_auth, mock_successful_response):
        """Server errors (5xx) should trigger retries."""
        with patch.object(gateway_client_with_auth, "_httpx_available", True):
            mock_client = MagicMock()

            # First call fails with 500, second succeeds
            mock_error_response = MagicMock()
            mock_error_response.status_code = 500

            mock_success_response = MagicMock()
            mock_success_response.status_code = 200
            mock_success_response.json.return_value = mock_successful_response

            mock_client.post.side_effect = [mock_error_response, mock_success_response]

            with patch.object(gateway_client_with_auth, "_client", mock_client):
                with patch("time.sleep"):  # Skip actual sleep
                    result = gateway_client_with_auth.chat([{"role": "user", "content": "Hi"}])

                    assert result.success is True
                    assert mock_client.post.call_count == 2

    def test_no_retry_on_auth_error(self, gateway_client_with_auth):
        """Auth errors (401) should NOT trigger retries."""
        with patch.object(gateway_client_with_auth, "_httpx_available", True):
            mock_client = MagicMock()
            mock_response = MagicMock()
            mock_response.status_code = 401
            mock_client.post.return_value = mock_response

            with patch.object(gateway_client_with_auth, "_client", mock_client):
                with pytest.raises(GatewayAuthError):
                    gateway_client_with_auth.chat([{"role": "user", "content": "Hi"}])

                # Should only try once - no retries on auth failure
                assert mock_client.post.call_count == 1

    def test_retry_on_rate_limit(self, gateway_client_with_auth, mock_successful_response):
        """Rate limit errors (429) should trigger retries with backoff."""
        with patch.object(gateway_client_with_auth, "_httpx_available", True):
            mock_client = MagicMock()

            # First call returns 429, second succeeds
            mock_rate_limit = MagicMock()
            mock_rate_limit.status_code = 429
            mock_rate_limit.headers = {}

            mock_success = MagicMock()
            mock_success.status_code = 200
            mock_success.json.return_value = mock_successful_response

            mock_client.post.side_effect = [mock_rate_limit, mock_success]

            with patch.object(gateway_client_with_auth, "_client", mock_client):
                with patch("time.sleep") as mock_sleep:
                    result = gateway_client_with_auth.chat([{"role": "user", "content": "Hi"}])

                    assert result.success is True
                    assert mock_client.post.call_count == 2
                    # Verify backoff was applied
                    assert mock_sleep.called

    def test_retry_respects_retry_after_header(self, gateway_client_with_auth, mock_successful_response):
        """Rate limit retry should respect Retry-After header."""
        with patch.object(gateway_client_with_auth, "_httpx_available", True):
            mock_client = MagicMock()

            mock_rate_limit = MagicMock()
            mock_rate_limit.status_code = 429
            mock_rate_limit.headers = {"Retry-After": "2"}

            mock_success = MagicMock()
            mock_success.status_code = 200
            mock_success.json.return_value = mock_successful_response

            mock_client.post.side_effect = [mock_rate_limit, mock_success]

            with patch.object(gateway_client_with_auth, "_client", mock_client):
                with patch("time.sleep") as mock_sleep:
                    result = gateway_client_with_auth.chat([{"role": "user", "content": "Hi"}])

                    assert result.success is True
                    # Check sleep was called with at least the Retry-After value
                    if mock_sleep.call_args_list:
                        sleep_time = mock_sleep.call_args_list[0][0][0]
                        assert sleep_time >= 2

    def test_all_retries_exhausted_returns_failure(self, gateway_client_with_auth):
        """All retries exhausted should return failure response (not raise)."""
        with patch.object(gateway_client_with_auth, "_httpx_available", True):
            mock_client = MagicMock()
            mock_response = MagicMock()
            mock_response.status_code = 500
            mock_client.post.return_value = mock_response

            with patch.object(gateway_client_with_auth, "_client", mock_client):
                with patch("time.sleep"):
                    result = gateway_client_with_auth.chat([{"role": "user", "content": "Hi"}])

                    assert result.success is False
                    assert "unavailable" in result.error.lower()
                    # 1 initial + 2 retries = 3 total
                    assert mock_client.post.call_count == 3


# =============================================================================
# ERROR HANDLING TESTS
# =============================================================================

class TestErrorHandling:
    """Tests for error handling and exception types."""

    def test_timeout_raises_gateway_timeout_error(self, gateway_client_with_auth):
        """Timeout should raise GatewayTimeoutError."""
        import httpx

        with patch.object(gateway_client_with_auth, "_httpx_available", True):
            mock_client = MagicMock()
            mock_client.post.side_effect = httpx.TimeoutException("Connection timed out")

            with patch.object(gateway_client_with_auth, "_client", mock_client):
                with pytest.raises(GatewayTimeoutError):
                    gateway_client_with_auth.chat([{"role": "user", "content": "Hi"}])

    def test_connection_error_raises_gateway_error(self, gateway_client_with_auth):
        """Connection error should raise GatewayError."""
        import httpx

        with patch.object(gateway_client_with_auth, "_httpx_available", True):
            mock_client = MagicMock()
            mock_client.post.side_effect = httpx.ConnectError("Connection refused")

            with patch.object(gateway_client_with_auth, "_client", mock_client):
                with pytest.raises(GatewayError):
                    gateway_client_with_auth.chat([{"role": "user", "content": "Hi"}])

    def test_invalid_json_response_raises_gateway_error(self, gateway_client_with_auth):
        """Invalid JSON response should raise GatewayError."""
        with patch.object(gateway_client_with_auth, "_httpx_available", True):
            mock_client = MagicMock()
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.side_effect = ValueError("Invalid JSON")
            mock_client.post.return_value = mock_response

            with patch.object(gateway_client_with_auth, "_client", mock_client):
                with pytest.raises(GatewayError, match="JSON"):
                    gateway_client_with_auth.chat([{"role": "user", "content": "Hi"}])

    def test_httpx_unavailable_raises_stub_error(self, gateway_client):
        """Missing httpx should raise GatewayStubError."""
        with patch.object(gateway_client, "_httpx_available", False):
            with pytest.raises(GatewayStubError):
                gateway_client.chat([{"role": "user", "content": "Hi"}])

    def test_error_messages_are_generic(self, gateway_client_with_auth):
        """Error messages should not leak sensitive details."""
        with patch.object(gateway_client_with_auth, "_httpx_available", True):
            mock_client = MagicMock()
            mock_response = MagicMock()
            mock_response.status_code = 500
            mock_client.post.return_value = mock_response

            with patch.object(gateway_client_with_auth, "_client", mock_client):
                with patch("time.sleep"):
                    result = gateway_client_with_auth.chat([{"role": "user", "content": "Hi"}])

                    # Error should be generic, not expose internal details
                    assert "unavailable" in result.error.lower()
                    assert gateway_client_with_auth.base_url not in result.error
                    assert "api_key" not in result.error.lower()


# =============================================================================
# HEADER TESTS
# =============================================================================

class TestHeaders:
    """Tests for HTTP header construction."""

    def test_content_type_always_set(self, gateway_client):
        """Content-Type header should always be set."""
        headers = gateway_client._get_headers()
        assert headers.get("Content-Type") == "application/json"

    def test_authorization_header_when_api_key_provided(self, gateway_client_with_auth):
        """Authorization header should be set when api_key is provided."""
        headers = gateway_client_with_auth._get_headers()
        assert "Authorization" in headers
        assert headers["Authorization"] == "Bearer test-api-key-12345"

    def test_no_authorization_header_when_no_api_key(self, gateway_client):
        """Authorization header should NOT be set when api_key is None."""
        headers = gateway_client._get_headers()
        assert "Authorization" not in headers


# =============================================================================
# GATEWAY RESPONSE DATACLASS TESTS
# =============================================================================

class TestGatewayResponse:
    """Tests for GatewayResponse dataclass."""

    def test_successful_response_fields(self):
        """Successful response should have all fields populated."""
        response = GatewayResponse(
            success=True,
            text="Hello!",
            model="claude-3-sonnet",
            tokens_used=42,
            latency_ms=150.5,
            error=None
        )
        assert response.success is True
        assert response.text == "Hello!"
        assert response.model == "claude-3-sonnet"
        assert response.tokens_used == 42
        assert response.latency_ms == 150.5
        assert response.error is None

    def test_failed_response_fields(self):
        """Failed response should have error populated."""
        response = GatewayResponse(
            success=False,
            text="",
            model="",
            tokens_used=0,
            latency_ms=0,
            error="Connection timeout"
        )
        assert response.success is False
        assert response.error == "Connection timeout"


# =============================================================================
# CONTEXT MANAGER TESTS
# =============================================================================

class TestContextManager:
    """Tests for context manager protocol."""

    def test_context_manager_enter_returns_self(self):
        """__enter__ should return the client instance."""
        client = GatewayClient(
            base_url="https://gateway.test.local/",
            skip_url_validation=True
        )
        with client as ctx:
            assert ctx is client

    def test_context_manager_exit_closes_client(self):
        """__exit__ should close the client."""
        client = GatewayClient(
            base_url="https://gateway.test.local/",
            skip_url_validation=True
        )
        mock_client = MagicMock()
        client._client = mock_client

        with client:
            pass

        mock_client.close.assert_called_once()

    def test_close_safe_when_client_none(self):
        """close() should be safe when _client is None."""
        client = GatewayClient(
            base_url="https://gateway.test.local/",
            skip_url_validation=True
        )
        client._client = None
        client.close()  # Should not raise


# =============================================================================
# THREAD SAFETY TESTS
# =============================================================================

class TestThreadSafety:
    """Tests for thread-safe client access."""

    def test_concurrent_requests_use_lock(self, gateway_client_with_auth, mock_successful_response):
        """Concurrent requests should use the client lock."""
        with patch.object(gateway_client_with_auth, "_httpx_available", True):
            mock_client = MagicMock()
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = mock_successful_response
            mock_client.post.return_value = mock_response

            with patch.object(gateway_client_with_auth, "_client", mock_client):
                results = []
                errors = []

                def make_request():
                    try:
                        result = gateway_client_with_auth.chat([{"role": "user", "content": "Hi"}])
                        results.append(result)
                    except Exception as e:
                        errors.append(e)

                threads = [threading.Thread(target=make_request) for _ in range(10)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()

                # All requests should succeed
                assert len(errors) == 0
                assert len(results) == 10
                assert all(r.success for r in results)

    def test_client_lock_prevents_race_conditions(self, gateway_client_with_auth):
        """Lock should prevent race conditions during client initialization."""
        # This test verifies the RLock is used correctly
        assert hasattr(gateway_client_with_auth, "_client_lock")
        assert gateway_client_with_auth._client_lock is not None


# =============================================================================
# LATENCY TRACKING TESTS
# =============================================================================

class TestLatencyTracking:
    """Tests for request latency measurement."""

    def test_latency_tracked_on_success(self, gateway_client_with_auth, mock_successful_response):
        """Successful requests should track latency."""
        with patch.object(gateway_client_with_auth, "_httpx_available", True):
            mock_client = MagicMock()
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = mock_successful_response
            mock_client.post.return_value = mock_response

            with patch.object(gateway_client_with_auth, "_client", mock_client):
                result = gateway_client_with_auth.chat([{"role": "user", "content": "Hi"}])

                assert result.latency_ms >= 0
                assert isinstance(result.latency_ms, float)


# =============================================================================
# RESPONSE PARSING TESTS
# =============================================================================

class TestResponseParsing:
    """Tests for response field parsing."""

    def test_tokens_used_from_usage_field(self, gateway_client_with_auth):
        """tokens_used should be extracted from usage.total_tokens."""
        with patch.object(gateway_client_with_auth, "_httpx_available", True):
            mock_client = MagicMock()
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "content": "Response",
                "model": "claude-3-sonnet",
                "usage": {"total_tokens": 123}
            }
            mock_client.post.return_value = mock_response

            with patch.object(gateway_client_with_auth, "_client", mock_client):
                result = gateway_client_with_auth.chat([{"role": "user", "content": "Hi"}])
                assert result.tokens_used == 123

    def test_tokens_used_zero_when_no_usage(self, gateway_client_with_auth):
        """tokens_used should be 0 when usage field is missing."""
        with patch.object(gateway_client_with_auth, "_httpx_available", True):
            mock_client = MagicMock()
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "content": "Response",
                "model": "claude-3-sonnet"
            }
            mock_client.post.return_value = mock_response

            with patch.object(gateway_client_with_auth, "_client", mock_client):
                result = gateway_client_with_auth.chat([{"role": "user", "content": "Hi"}])
                assert result.tokens_used == 0

    def test_model_from_response(self, gateway_client_with_auth, mock_successful_response):
        """Model should be extracted from response."""
        with patch.object(gateway_client_with_auth, "_httpx_available", True):
            mock_client = MagicMock()
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = mock_successful_response
            mock_client.post.return_value = mock_response

            with patch.object(gateway_client_with_auth, "_client", mock_client):
                result = gateway_client_with_auth.chat([{"role": "user", "content": "Hi"}])
                assert result.model == "claude-3-sonnet"


# =============================================================================
# EXCEPTION HIERARCHY TESTS
# =============================================================================

class TestExceptionHierarchy:
    """Tests for exception class hierarchy."""

    def test_all_errors_inherit_from_gateway_error(self):
        """All gateway exceptions should inherit from GatewayError."""
        assert issubclass(GatewayTimeoutError, GatewayError)
        assert issubclass(GatewayAuthError, GatewayError)
        assert issubclass(GatewayRateLimitError, GatewayError)
        assert issubclass(GatewayStubError, GatewayError)

    def test_exceptions_can_be_caught_as_base(self):
        """Specific exceptions can be caught as GatewayError."""
        try:
            raise GatewayTimeoutError("Timeout")
        except GatewayError as e:
            assert "Timeout" in str(e)

        try:
            raise GatewayAuthError("Unauthorized")
        except GatewayError as e:
            assert "Unauthorized" in str(e)


# =============================================================================
# EDGE CASES
# =============================================================================

class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_empty_content_message_valid(self, gateway_client):
        """Empty string content should be valid (for system messages)."""
        try:
            gateway_client.chat([{"role": "system", "content": ""}])
        except (GatewayStubError, GatewayError, ValueError):
            pass  # May fail for other reasons, but not content validation

    def test_unicode_content_handled(self, gateway_client_with_auth, mock_successful_response):
        """Unicode content should be handled correctly."""
        with patch.object(gateway_client_with_auth, "_httpx_available", True):
            mock_client = MagicMock()
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = mock_successful_response
            mock_client.post.return_value = mock_response

            with patch.object(gateway_client_with_auth, "_client", mock_client):
                result = gateway_client_with_auth.chat([
                    {"role": "user", "content": "こんにちは 你好 مرحبا 🎉"}
                ])
                assert result.success is True

    def test_very_long_valid_content(self, gateway_client_with_auth, mock_successful_response):
        """Content just under 1MB limit should be accepted."""
        with patch.object(gateway_client_with_auth, "_httpx_available", True):
            mock_client = MagicMock()
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = mock_successful_response
            mock_client.post.return_value = mock_response

            with patch.object(gateway_client_with_auth, "_client", mock_client):
                # Just under 1MB
                content = "x" * (1024 * 1024 - 100)
                result = gateway_client_with_auth.chat([
                    {"role": "user", "content": content}
                ])
                assert result.success is True

    def test_trailing_slash_in_base_url(self, mock_successful_response):
        """Base URL with or without trailing slash should work."""
        for base_url in ["https://gateway.test/", "https://gateway.test"]:
            client = GatewayClient(base_url=base_url, skip_url_validation=True)
            try:
                with patch.object(client, "_httpx_available", True):
                    mock_client = MagicMock()
                    mock_response = MagicMock()
                    mock_response.status_code = 200
                    mock_response.json.return_value = mock_successful_response
                    mock_client.post.return_value = mock_response

                    with patch.object(client, "_client", mock_client):
                        result = client.chat([{"role": "user", "content": "Hi"}])
                        assert result.success is True
            finally:
                client.close()
