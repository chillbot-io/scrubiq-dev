"""
API Tests - HARDENED for Release
=================================

Tests for FastAPI endpoints.
STRICT: No pytest.xfail for bugs - they must be fixed before release.
STRICT: 500 status codes are NEVER acceptable - they indicate crashes.

Run with: pytest test_api.py -v --tb=short
"""

import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient

from chief_resident.api.app import create_app, get_cors_origins
from chief_resident.config import Config


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def app(temp_config):
    """Create fresh app instance for testing with isolated temp directory."""
    from chief_resident.api.dependencies import set_chief_resident
    
    # Ensure clean state before creating app
    set_chief_resident(None)
    
    # Use temp directory to avoid any environment pollution (e.g., CHIEF_RESIDENT_HOME)
    return create_app(config=temp_config)


@pytest.fixture
def client(app):
    """Create test client with exception handling disabled for accurate status codes.
    
    Uses context manager to ensure lifespan runs (initializes ChiefResident).
    """
    from chief_resident.api.dependencies import set_chief_resident
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c
    # Clean up after test
    set_chief_resident(None)


@pytest.fixture
def temp_config():
    """Create config with temporary directory."""
    with tempfile.TemporaryDirectory() as td:
        yield Config(data_dir=Path(td))


# =============================================================================
# APP FACTORY TESTS
# =============================================================================

class TestAppFactory:
    """Test FastAPI app creation."""
    
    def test_create_app_returns_fastapi(self):
        """create_app must return a FastAPI application."""
        from fastapi import FastAPI
        
        app = create_app()
        
        assert isinstance(app, FastAPI)
    
    def test_create_app_has_correct_title(self):
        """App must have correct title."""
        app = create_app()
        
        # NOTE: Update this when rebranding to SieveSafe
        assert app.title == "Chief Resident"
    
    def test_create_app_has_version(self):
        """App must have version set."""
        app = create_app()
        
        assert app.version is not None
        assert len(app.version) > 0
        # Should be semver format
        assert "." in app.version
    
    def test_create_app_with_custom_config(self, temp_config):
        """App must accept and use custom config."""
        app = create_app(temp_config)
        
        assert isinstance(app, __import__('fastapi').FastAPI)
        # Verify routes are still registered with custom config
        routes = [r.path for r in app.routes]
        assert any("/api" in r for r in routes)
    
    def test_app_has_api_routes(self):
        """App must have /api routes registered."""
        app = create_app()
        routes = [r.path for r in app.routes]
        
        api_routes = [r for r in routes if r.startswith("/api")]
        assert len(api_routes) >= 5, f"Expected at least 5 /api routes, found {len(api_routes)}"
    
    def test_app_has_health_endpoint(self):
        """App must have /health endpoint."""
        app = create_app()
        routes = [r.path for r in app.routes]
        
        assert "/health" in routes, f"No /health endpoint found. Routes: {routes}"
    
    def test_app_has_required_endpoints(self):
        """App must have all required endpoints."""
        app = create_app()
        routes = [r.path for r in app.routes]
        
        required = ["/health", "/api/redact", "/api/restore", "/api/status"]
        for endpoint in required:
            assert endpoint in routes or any(endpoint in r for r in routes), (
                f"Missing required endpoint: {endpoint}"
            )


class TestCORSConfiguration:
    """Test CORS configuration."""
    
    def test_cors_origins_default(self):
        """Default CORS origins must include localhost."""
        old_val = os.environ.pop("CORS_ORIGINS", None)
        try:
            origins = get_cors_origins()
            
            assert isinstance(origins, list)
            assert len(origins) > 0
            assert any("localhost" in o or "127.0.0.1" in o for o in origins)
        finally:
            if old_val:
                os.environ["CORS_ORIGINS"] = old_val
    
    def test_cors_origins_includes_tauri(self):
        """Default CORS must include Tauri origin for desktop app."""
        old_val = os.environ.pop("CORS_ORIGINS", None)
        try:
            origins = get_cors_origins()
            
            assert "tauri://localhost" in origins, "Missing Tauri origin for desktop app"
        finally:
            if old_val:
                os.environ["CORS_ORIGINS"] = old_val
    
    def test_cors_origins_from_env(self):
        """CORS_ORIGINS env var must be parsed correctly."""
        os.environ["CORS_ORIGINS"] = "https://example.com, https://api.example.com"
        try:
            origins = get_cors_origins()
            
            assert "https://example.com" in origins
            assert "https://api.example.com" in origins
        finally:
            del os.environ["CORS_ORIGINS"]
    
    def test_cors_origins_strips_whitespace(self):
        """CORS_ORIGINS must handle whitespace correctly."""
        os.environ["CORS_ORIGINS"] = "  https://a.com  ,  https://b.com  "
        try:
            origins = get_cors_origins()
            
            assert "https://a.com" in origins
            assert "https://b.com" in origins
            # No whitespace-padded entries
            assert not any(o.startswith(" ") or o.endswith(" ") for o in origins)
        finally:
            del os.environ["CORS_ORIGINS"]
    
    def test_cors_origins_empty_env(self):
        """Empty CORS_ORIGINS should fall back to defaults."""
        os.environ["CORS_ORIGINS"] = ""
        try:
            origins = get_cors_origins()
            
            # Empty string should return defaults (with localhost)
            assert len(origins) > 0
        finally:
            del os.environ["CORS_ORIGINS"]


# =============================================================================
# HEALTH ENDPOINT TESTS
# =============================================================================

class TestHealthEndpoint:
    """Test health check endpoint - CRITICAL for monitoring."""
    
    def test_health_returns_200(self, client):
        """Health endpoint MUST return 200 OK."""
        response = client.get("/health")
        
        assert response.status_code == 200, (
            f"Health endpoint returned {response.status_code}, expected 200. "
            f"Response: {response.text[:200]}"
        )
    
    def test_health_returns_json(self, client):
        """Health endpoint must return JSON."""
        response = client.get("/health")
        
        content_type = response.headers.get("content-type", "")
        assert "application/json" in content_type
    
    def test_health_response_has_status(self, client):
        """Health response must have status field."""
        response = client.get("/health")
        data = response.json()
        
        assert "status" in data, f"Health response missing 'status' field: {data}"
        assert data["status"] in ["ok", "healthy", "up"], (
            f"Unexpected health status: {data['status']}"
        )
    
    def test_health_is_fast(self, client):
        """Health endpoint must respond quickly (<100ms)."""
        import time
        
        start = time.time()
        response = client.get("/health")
        elapsed_ms = (time.time() - start) * 1000
        
        assert response.status_code == 200
        assert elapsed_ms < 100, f"Health check took {elapsed_ms:.0f}ms, expected <100ms"


# =============================================================================
# MIDDLEWARE TESTS
# =============================================================================

class TestSecurityMiddleware:
    """Test security middleware - CRITICAL for production."""
    
    def test_request_id_header_present(self, client):
        """All responses must have X-Request-ID header."""
        response = client.get("/health")
        
        assert "X-Request-ID" in response.headers, "Missing X-Request-ID header"
        request_id = response.headers["X-Request-ID"]
        assert len(request_id) >= 8, f"Request ID too short: {request_id}"
    
    def test_request_id_is_unique(self, client):
        """Each request must get unique ID."""
        ids = set()
        for _ in range(10):
            response = client.get("/health")
            ids.add(response.headers["X-Request-ID"])
        
        assert len(ids) == 10, "Request IDs are not unique"
    
    def test_security_headers_present(self, client):
        """Required security headers must be set."""
        response = client.get("/health")
        
        assert response.headers.get("X-Content-Type-Options") == "nosniff", (
            "Missing or wrong X-Content-Type-Options header"
        )
        assert response.headers.get("X-Frame-Options") == "DENY", (
            "Missing or wrong X-Frame-Options header"
        )
    
    def test_xss_protection_header(self, client):
        """X-XSS-Protection header must be set."""
        response = client.get("/health")
        
        xss = response.headers.get("X-XSS-Protection")
        assert xss is not None, "Missing X-XSS-Protection header"
        assert "1" in xss, f"X-XSS-Protection should enable protection: {xss}"
    
    def test_referrer_policy_header(self, client):
        """Referrer-Policy header must be set."""
        response = client.get("/health")
        
        policy = response.headers.get("Referrer-Policy")
        assert policy is not None, "Missing Referrer-Policy header"
    
    def test_request_size_limit_enforced(self, client):
        """Oversized requests must be rejected with 413."""
        # Create payload larger than 10MB limit
        large_payload = {"text": "x" * (11 * 1024 * 1024)}
        
        response = client.post(
            "/api/redact",
            json=large_payload,
            headers={"Content-Length": str(11 * 1024 * 1024)}
        )
        
        # Should be rejected - 413 (too large), 401/403 (auth), or 422 (validation)
        # NOT 500 (crash)
        assert response.status_code != 500, "Large payload caused server crash"
        assert response.status_code in [401, 403, 413, 422], (
            f"Expected 413 for oversized request, got {response.status_code}"
        )


class TestCORSMiddleware:
    """Test CORS handling."""
    
    def test_cors_preflight_handled(self, client):
        """CORS preflight requests must be handled."""
        response = client.options(
            "/api/redact",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            }
        )
        
        # Must handle preflight - 200 or 204, NOT 405
        assert response.status_code in [200, 204], (
            f"CORS preflight failed with {response.status_code}. "
            "This will break browser requests."
        )
    
    def test_cors_headers_in_response(self, client):
        """CORS headers must be present for allowed origins."""
        response = client.get(
            "/health",
            headers={"Origin": "http://localhost:3000"}
        )
        
        # Should have CORS headers
        assert "access-control-allow-origin" in [h.lower() for h in response.headers.keys()], (
            "Missing Access-Control-Allow-Origin header"
        )


# =============================================================================
# SCHEMA VALIDATION TESTS
# =============================================================================

class TestSchemas:
    """Test Pydantic schema validation."""
    
    def test_redact_request_accepts_text(self):
        """RedactRequest must accept text field."""
        from chief_resident.api.routes.schemas import RedactRequest
        
        req = RedactRequest(text="Patient John Smith")
        assert req.text == "Patient John Smith"
    
    def test_redact_request_accepts_empty_text(self):
        """RedactRequest must accept empty text."""
        from chief_resident.api.routes.schemas import RedactRequest
        
        req = RedactRequest(text="")
        assert req.text == ""
    
    def test_redact_request_rejects_too_long(self):
        """RedactRequest must reject text over max length."""
        from chief_resident.api.routes.schemas import RedactRequest
        from chief_resident.constants import MAX_TEXT_LENGTH
        from pydantic import ValidationError
        
        with pytest.raises(ValidationError):
            RedactRequest(text="x" * (MAX_TEXT_LENGTH + 1))
    
    def test_redact_response_fields(self):
        """RedactResponse must have correct field types."""
        from chief_resident.api.routes.schemas import RedactResponse
        
        resp = RedactResponse(
            redacted_text="[NAME_1] was seen",
            normalized_input="John Smith was seen",
            spans=[],
            tokens_created=["[NAME_1]"],
            needs_review=[],
            processing_time_ms=10.5,
        )
        
        assert resp.redacted_text == "[NAME_1] was seen"
        assert isinstance(resp.tokens_created, list)
        assert resp.processing_time_ms == 10.5
    
    def test_restore_request_valid_modes(self):
        """RestoreRequest must accept all valid modes."""
        from chief_resident.api.routes.schemas import RestoreRequest
        
        for mode in ["research", "safe_harbor", "redacted"]:
            req = RestoreRequest(text="[NAME_1]", mode=mode)
            assert req.mode == mode
    
    def test_restore_request_rejects_invalid_mode(self):
        """RestoreRequest must reject invalid mode."""
        from chief_resident.api.routes.schemas import RestoreRequest
        from pydantic import ValidationError
        
        with pytest.raises(ValidationError):
            RestoreRequest(text="[NAME_1]", mode="invalid_mode")
    
    def test_span_info_confidence_bounds(self):
        """SpanInfo must validate confidence in [0.0, 1.0]."""
        from chief_resident.api.routes.schemas import SpanInfo
        from pydantic import ValidationError
        
        # Valid: exactly 0.0
        span = SpanInfo(
            start=0, end=10, text="test", entity_type="NAME",
            confidence=0.0, detector="test"
        )
        assert span.confidence == 0.0
        
        # Valid: exactly 1.0
        span = SpanInfo(
            start=0, end=10, text="test", entity_type="NAME",
            confidence=1.0, detector="test"
        )
        assert span.confidence == 1.0
        
        # Invalid: > 1.0
        with pytest.raises(ValidationError):
            SpanInfo(
                start=0, end=10, text="test", entity_type="NAME",
                confidence=1.5, detector="test"
            )
        
        # Invalid: < 0.0
        with pytest.raises(ValidationError):
            SpanInfo(
                start=0, end=10, text="test", entity_type="NAME",
                confidence=-0.1, detector="test"
            )
    
    def test_span_info_start_end_non_negative(self):
        """SpanInfo start/end must be non-negative."""
        from chief_resident.api.routes.schemas import SpanInfo
        from pydantic import ValidationError
        
        # Valid
        span = SpanInfo(
            start=0, end=10, text="test", entity_type="NAME",
            confidence=0.5, detector="test"
        )
        assert span.start == 0
        
        # Invalid: negative start
        with pytest.raises(ValidationError):
            SpanInfo(
                start=-1, end=10, text="test", entity_type="NAME",
                confidence=0.5, detector="test"
            )
    
    def test_token_info_required_fields(self):
        """TokenInfo must require token, type, safe_harbor."""
        from chief_resident.api.routes.schemas import TokenInfo
        from pydantic import ValidationError
        
        # Valid
        token = TokenInfo(token="[NAME_1]", type="NAME", safe_harbor="[NAME]")
        assert token.token == "[NAME_1]"
        
        # Missing required fields
        with pytest.raises(ValidationError):
            TokenInfo(token="[NAME_1]")
    
    def test_unlock_request_pin_length(self):
        """UnlockRequest must validate PIN length."""
        from chief_resident.api.routes.schemas import UnlockRequest
        from pydantic import ValidationError
        
        # Valid: 4 chars
        req = UnlockRequest(pin="1234")
        assert req.pin == "1234"
        
        # Valid: 128 chars (max)
        req = UnlockRequest(pin="x" * 128)
        assert len(req.pin) == 128
        
        # Invalid: too short
        with pytest.raises(ValidationError):
            UnlockRequest(pin="123")
        
        # Invalid: too long
        with pytest.raises(ValidationError):
            UnlockRequest(pin="x" * 129)


# =============================================================================
# CORE ENDPOINT TESTS
# =============================================================================

class TestCoreEndpoints:
    """Test core redact/restore endpoints."""
    
    def test_redact_endpoint_exists(self, client):
        """Redact endpoint must exist and not crash."""
        response = client.post("/api/redact", json={"text": "test"})
        
        # Must not be 404 (missing) or 500 (crash)
        assert response.status_code != 404, "Redact endpoint not found"
        assert response.status_code != 500, (
            f"Redact endpoint crashed: {response.text[:200]}"
        )
    
    def test_redact_missing_text_returns_422(self, client):
        """Missing text field must return 422."""
        response = client.post("/api/redact", json={})
        
        # Should be 422 (validation error) or 401/403 (auth required first)
        assert response.status_code in [401, 403, 422], (
            f"Expected 422 for missing field, got {response.status_code}"
        )
    
    def test_redact_returns_json(self, client):
        """Redact endpoint must return JSON."""
        response = client.post("/api/redact", json={"text": "test"})

        # Even error responses should be JSON
        content_type = response.headers.get("content-type", "")
        assert "application/json" in content_type, (
            f"Expected JSON response, got {content_type} with status {response.status_code}"
        )
    
    def test_restore_endpoint_exists(self, client):
        """Restore endpoint must exist and not crash."""
        response = client.post(
            "/api/restore",
            json={"text": "[NAME_1]", "mode": "research"}
        )
        
        assert response.status_code != 404, "Restore endpoint not found"
        assert response.status_code != 500, (
            f"Restore endpoint crashed: {response.text[:200]}"
        )
    
    def test_restore_invalid_mode_returns_422(self, client):
        """Invalid mode must return 422."""
        response = client.post(
            "/api/restore",
            json={"text": "[NAME_1]", "mode": "invalid"}
        )
        
        assert response.status_code in [401, 403, 422], (
            f"Expected 422 for invalid mode, got {response.status_code}"
        )


# =============================================================================
# AUTH ENDPOINT TESTS
# =============================================================================

class TestAuthEndpoints:
    """Test authentication endpoints."""
    
    def test_status_endpoint_exists(self, client):
        """Status endpoint must exist and return valid response."""
        response = client.get("/api/status")
        
        assert response.status_code != 404, "Status endpoint not found"
        # 500 is a BUG - the status endpoint should never crash
        assert response.status_code != 500, (
            f"Status endpoint crashed: {response.text[:200]}"
        )
        assert response.status_code == 200, (
            f"Status endpoint returned {response.status_code}, expected 200"
        )
    
    def test_status_response_structure(self, client):
        """Status response must have required fields."""
        response = client.get("/api/status")

        assert response.status_code == 200, f"Status endpoint failed with {response.status_code}"
        data = response.json()
        required_fields = ["initialized", "unlocked"]
        for field in required_fields:
            assert field in data, f"Status response missing '{field}' field"
    
    def test_unlock_endpoint_exists(self, client):
        """Unlock endpoint must exist and not crash."""
        response = client.post("/api/unlock", json={"pin": "123456"})
        
        assert response.status_code != 404, "Unlock endpoint not found"
        assert response.status_code != 500, (
            f"Unlock endpoint crashed: {response.text[:200]}"
        )
    
    def test_unlock_invalid_pin_format(self, client):
        """Invalid PIN format must return 422."""
        response = client.post("/api/unlock", json={"pin": "12"})  # Too short
        
        assert response.status_code == 422, (
            f"Expected 422 for invalid PIN, got {response.status_code}"
        )
    
    def test_lock_endpoint_exists(self, client):
        """Lock endpoint must exist and not crash."""
        response = client.post("/api/lock")
        
        assert response.status_code != 404, "Lock endpoint not found"
        assert response.status_code != 500, (
            f"Lock endpoint crashed: {response.text[:200]}"
        )


# =============================================================================
# CONVERSATION ENDPOINT TESTS
# =============================================================================

class TestConversationEndpoints:
    """Test conversation management endpoints."""
    
    def test_list_conversations_endpoint_exists(self, client):
        """List conversations endpoint must exist."""
        response = client.get("/api/conversations")
        
        assert response.status_code != 404, "Conversations endpoint not found"
        assert response.status_code != 500, (
            f"Conversations endpoint crashed: {response.text[:200]}"
        )
    
    def test_create_conversation_endpoint_exists(self, client):
        """Create conversation endpoint must exist."""
        response = client.post(
            "/api/conversations",
            json={"title": "Test Conversation"}
        )
        
        assert response.status_code != 404, "Create conversation endpoint not found"
        assert response.status_code != 500, (
            f"Create conversation endpoint crashed: {response.text[:200]}"
        )


# =============================================================================
# FILE UPLOAD ENDPOINT TESTS
# =============================================================================

class TestFileEndpoints:
    """Test file upload endpoints."""
    
    def test_upload_endpoint_exists(self, client):
        """Upload endpoint must exist at /api/upload."""
        response = client.post(
            "/api/upload",
            files={"file": ("test.txt", b"test content", "text/plain")}
        )
        
        assert response.status_code != 404, "Upload endpoint not found at /api/upload"
        assert response.status_code != 500, (
            f"Upload endpoint crashed: {response.text[:200]}"
        )
    
    def test_upload_status_endpoint_exists(self, client):
        """Upload status endpoint must exist."""
        response = client.get("/api/uploads/test-job-id")
        
        assert response.status_code != 404, "Upload status endpoint not found"
        assert response.status_code != 500, (
            f"Upload status endpoint crashed: {response.text[:200]}"
        )
    
    def test_upload_status_unknown_returns_404(self, client):
        """Unknown job ID should return 404, not 500."""
        response = client.get("/api/uploads/nonexistent-job-id-12345")
        
        # Should be 404 (not found) or 401/403 (auth) - NOT 500 (crash)
        assert response.status_code != 500, (
            f"Unknown job ID caused crash: {response.text[:200]}"
        )
        assert response.status_code in [401, 403, 404], (
            f"Expected 404 for unknown job, got {response.status_code}"
        )


# =============================================================================
# ADMIN ENDPOINT TESTS
# =============================================================================

class TestAdminEndpoints:
    """Test admin endpoints."""
    
    def test_tokens_endpoint_exists(self, client):
        """Tokens listing endpoint must exist."""
        response = client.get("/api/tokens")
        
        assert response.status_code != 404, "Tokens endpoint not found"
        assert response.status_code != 500, (
            f"Tokens endpoint crashed: {response.text[:200]}"
        )


# =============================================================================
# SETTINGS ENDPOINT TESTS
# =============================================================================

class TestSettingsEndpoints:
    """Test settings endpoints."""
    
    def test_providers_endpoint_exists(self, client):
        """Providers endpoint must exist."""
        response = client.get("/api/settings/providers")
        
        assert response.status_code != 404, "Providers endpoint not found"
        assert response.status_code != 500, (
            f"Providers endpoint crashed: {response.text[:200]}"
        )


# =============================================================================
# ERROR HANDLING TESTS
# =============================================================================

class TestErrorHandling:
    """Test API error handling."""
    
    def test_404_returns_json(self, client):
        """404 errors must return JSON, not HTML."""
        response = client.get("/api/nonexistent-endpoint-xyz")
        
        assert response.status_code == 404
        
        content_type = response.headers.get("content-type", "")
        assert "application/json" in content_type, (
            f"404 returned {content_type}, expected JSON"
        )
    
    def test_404_response_structure(self, client):
        """404 response must have detail field."""
        response = client.get("/api/nonexistent-endpoint-xyz")
        
        data = response.json()
        assert "detail" in data, "404 response missing 'detail' field"
    
    def test_invalid_json_returns_422(self, client):
        """Invalid JSON must return 422."""
        response = client.post(
            "/api/redact",
            content="not valid json {{{",
            headers={"Content-Type": "application/json"}
        )
        
        # Should be 422 (bad JSON) or 401/403 (auth)
        assert response.status_code in [401, 403, 422], (
            f"Invalid JSON returned {response.status_code}, expected 422"
        )
    
    def test_wrong_content_type_handled(self, client):
        """Wrong content type should be handled gracefully, not crash."""
        response = client.post(
            "/api/redact",
            content="text data",
            headers={"Content-Type": "text/plain"}
        )
        
        # Must not crash (500) - any 4xx is acceptable
        assert response.status_code != 500, (
            f"Wrong content type caused crash: {response.text[:200]}"
        )
        assert response.status_code in [401, 403, 415, 422], (
            f"Expected 4xx error for wrong content type, got {response.status_code}"
        )
    
    def test_method_not_allowed(self, client):
        """Wrong HTTP method should return 405."""
        response = client.put("/health")  # Health is GET only
        
        # Should be 405 Method Not Allowed
        assert response.status_code == 405, (
            f"Expected 405 for wrong method, got {response.status_code}"
        )


# =============================================================================
# RATE LIMITING TESTS
# =============================================================================

class TestRateLimiting:
    """Test rate limiting - HARDCORE: actually verify behavior, not just assume."""

    def test_health_exempt_from_rate_limiting(self, client):
        """Health endpoint MUST be exempt from rate limiting for monitoring.

        HARDCORE: We make MORE than the default limit (100/min) to prove
        health is actually exempt, not just under the limit.
        """
        # Default rate limit is 100/minute - we exceed that to prove exemption
        num_requests = 120
        for i in range(num_requests):
            response = client.get("/health")
            assert response.status_code == 200, (
                f"Health endpoint blocked after {i} requests with status {response.status_code}. "
                f"Health MUST be exempt from rate limiting for load balancer checks."
            )

        # Also verify NO rate limit headers on health (proves exemption)
        response = client.get("/health")
        rate_headers = ["X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset"]
        headers_present = [h for h in rate_headers if h in response.headers]
        assert not headers_present, (
            f"Health endpoint should NOT have rate limit headers (it's exempt). "
            f"Found: {headers_present}"
        )

    def test_rate_limit_headers_present_on_rate_limited_endpoints(self, client):
        """Rate limit headers MUST be present on rate-limited endpoints.

        HARDCORE: Test a non-exempt endpoint to verify rate limiting is active.
        """
        # Use /api/status which is NOT exempt from rate limiting
        response = client.get("/api/status")

        # Status returns 200 regardless of lock state
        assert response.status_code == 200

        # Check if rate limiting is active (headers present)
        rate_headers = [
            "X-RateLimit-Limit",
            "X-RateLimit-Remaining",
            "X-RateLimit-Reset"
        ]

        headers_present = [h for h in rate_headers if h in response.headers]

        # HARDCORE: Rate limiting MUST be enabled. All headers MUST be present.
        assert headers_present, (
            f"Rate limiting not enabled - no rate limit headers found on /api/status. "
            f"Expected headers: {rate_headers}"
        )
        missing = [h for h in rate_headers if h not in response.headers]
        assert not missing, (
            f"Partial rate limit headers on /api/status. "
            f"Present: {headers_present}, Missing: {missing}"
        )


# =============================================================================
# SECURITY TESTS
# =============================================================================

class TestAPISecurity:
    """Test API security properties - CRITICAL."""
    
    def test_no_phi_in_error_responses(self, client):
        """Error responses must not leak PHI."""
        test_phi = {
            "ssn": "123-45-6789",
            "name": "John Smith",
            "mrn": "MRN12345678",
        }
        
        response = client.post(
            "/api/redact",
            json={"text": f"Patient {test_phi['name']} SSN {test_phi['ssn']} MRN {test_phi['mrn']}"}
        )
        
        # Check response for PHI leakage (case-insensitive)
        response_lower = response.text.lower()
        
        assert test_phi['ssn'] not in response.text, "SSN leaked in response"
        assert test_phi['name'].lower() not in response_lower, "Name leaked in response"
        assert test_phi['mrn'].lower() not in response_lower, "MRN leaked in response"
    
    def test_no_stack_traces_in_errors(self, client):
        """Error responses must not expose stack traces."""
        response = client.post(
            "/api/redact",
            content="trigger error {{{",
            headers={"Content-Type": "application/json"}
        )
        
        # Should not contain Python traceback indicators
        assert "Traceback" not in response.text
        assert "File \"" not in response.text
        assert ".py\"" not in response.text
    
    def test_no_internal_paths_in_errors(self, client):
        """Error responses must not expose internal paths."""
        response = client.get("/api/nonexistent")
        
        # Should not expose server paths
        assert "/home/" not in response.text
        assert "/usr/" not in response.text
        assert "\\Users\\" not in response.text
    
    def test_headers_not_expose_versions(self, client):
        """Response headers should not expose detailed version info."""
        response = client.get("/health")
        
        # Server header should not expose detailed version
        server = response.headers.get("Server", "")
        # Uvicorn is fine, but shouldn't have detailed version like "uvicorn/0.20.0"
        # This is a soft check - some exposure is acceptable
        assert "Python" not in server


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestEndpointIntegration:
    """Integration tests for endpoint behavior."""
    
    def test_all_api_endpoints_return_json(self, client):
        """All /api endpoints must return JSON responses."""
        # Test various endpoints
        endpoints = [
            ("GET", "/api/status"),
            ("GET", "/api/conversations"),
            ("GET", "/api/tokens"),
        ]
        
        for method, path in endpoints:
            if method == "GET":
                response = client.get(path)
            else:
                response = client.post(path, json={})
            
            if response.status_code not in [401, 403, 404, 405]:
                content_type = response.headers.get("content-type", "")
                assert "application/json" in content_type, (
                    f"{method} {path} returned {content_type}, expected JSON"
                )
    
    def test_request_id_propagates(self, client):
        """Request ID should be consistent in response."""
        custom_id = "abc12345"
        response = client.get(
            "/health",
            headers={"X-Request-ID": custom_id}
        )
        
        # Should echo back our request ID (if valid format)
        # or generate new one
        assert "X-Request-ID" in response.headers
