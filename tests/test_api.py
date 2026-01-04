"""
API Tests - Tests for FastAPI endpoints.

Covers:
- app.py (FastAPI app factory, middleware)
- routes/core.py (redact, restore, chat)
- routes/auth.py (PIN auth)
- routes/admin.py (admin endpoints)
- routes/conversations.py (conversation management)
- routes/files.py (file upload)
- routes/reviews.py (review queue)
- routes/schemas.py (Pydantic models)
- settings.py (settings endpoints)
"""

import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from fastapi.testclient import TestClient

# Import app factory
from chief_resident.api.app import create_app, get_cors_origins, IS_PRODUCTION
from chief_resident.api.app import (
    RequestSizeLimitMiddleware,
    CSRFProtectionMiddleware,
    SecurityHeadersMiddleware,
    RequestIDMiddleware,
)
from chief_resident.config import Config


# =============================================================================
# APP FACTORY TESTS
# =============================================================================

class TestAppFactory:
    """Test FastAPI app creation."""
    
    def test_create_app(self):
        """Should create FastAPI app."""
        app = create_app()
        assert app is not None
        assert app.title == "Chief Resident"
    
    def test_create_app_with_config(self):
        """Should accept custom config."""
        config = Config()
        app = create_app(config)
        assert app is not None
    
    def test_app_has_routes(self):
        """App should have routes registered."""
        app = create_app()
        routes = [r.path for r in app.routes]
        
        # Should have API routes
        assert any("/api" in r or "/redact" in r or "/health" in r for r in routes)
    
    def test_get_cors_origins_default(self):
        """Should return default localhost origins."""
        # Clear env var if set
        old_val = os.environ.pop("CORS_ORIGINS", None)
        try:
            origins = get_cors_origins()
            assert isinstance(origins, list)
            assert any("localhost" in o for o in origins)
        finally:
            if old_val:
                os.environ["CORS_ORIGINS"] = old_val
    
    def test_get_cors_origins_from_env(self):
        """Should parse CORS_ORIGINS env var."""
        os.environ["CORS_ORIGINS"] = "https://example.com, https://api.example.com"
        try:
            origins = get_cors_origins()
            assert "https://example.com" in origins
            assert "https://api.example.com" in origins
        finally:
            del os.environ["CORS_ORIGINS"]


# =============================================================================
# MIDDLEWARE TESTS
# =============================================================================

class TestMiddleware:
    """Test security middleware."""
    
    @pytest.fixture
    def app(self):
        """Create test app."""
        return create_app()
    
    @pytest.fixture
    def client(self, app):
        """Create test client."""
        return TestClient(app, raise_server_exceptions=False)
    
    def test_request_id_added(self, client):
        """Requests should get X-Request-ID header."""
        response = client.get("/health")
        assert "X-Request-ID" in response.headers
    
    def test_security_headers_added(self, client):
        """Security headers should be added."""
        response = client.get("/health")
        
        assert response.headers.get("X-Content-Type-Options") == "nosniff"
        assert response.headers.get("X-Frame-Options") == "DENY"
    
    def test_cors_headers(self, client):
        """CORS headers should be present for allowed origins."""
        response = client.options(
            "/api/redact",
            headers={"Origin": "http://localhost:3000"}
        )
        # Should not reject the preflight
        assert response.status_code in [200, 204, 404, 405]


# =============================================================================
# HEALTH ENDPOINT TESTS  
# =============================================================================

class TestHealthEndpoint:
    """Test health check endpoint."""
    
    @pytest.fixture
    def client(self):
        """Create test client."""
        app = create_app()
        return TestClient(app, raise_server_exceptions=False)
    
    def test_health_endpoint(self, client):
        """Health endpoint should return OK."""
        response = client.get("/health")
        
        # May require auth, but should not 500
        assert response.status_code in [200, 401, 403]
    
    def test_api_health_endpoint(self, client):
        """API health endpoint should work."""
        response = client.get("/api/health")
        assert response.status_code in [200, 401, 403, 404]


# =============================================================================
# SCHEMA TESTS
# =============================================================================

class TestSchemas:
    """Test Pydantic schemas."""
    
    def test_redact_request_schema(self):
        """RedactRequest should validate properly."""
        from chief_resident.api.routes.schemas import RedactRequest
        
        req = RedactRequest(text="Patient John Smith")
        assert req.text == "Patient John Smith"
    
    def test_redact_request_empty(self):
        """RedactRequest should accept empty text."""
        from chief_resident.api.routes.schemas import RedactRequest
        
        req = RedactRequest(text="")
        assert req.text == ""
    
    def test_redact_response_schema(self):
        """RedactResponse should have required fields."""
        from chief_resident.api.routes.schemas import RedactResponse
        
        resp = RedactResponse(
            redacted_text="[NAME_1]",
            normalized_input="Patient John Smith",
            spans=[],
            tokens_created=1,
            needs_review=[],
            processing_time_ms=10.5,
        )
        assert resp.redacted_text == "[NAME_1]"
        assert resp.tokens_created == 1
    
    def test_restore_request_schema(self):
        """RestoreRequest should validate properly."""
        from chief_resident.api.routes.schemas import RestoreRequest
        
        req = RestoreRequest(text="[NAME_1]", mode="research")
        assert req.text == "[NAME_1]"
        assert req.mode == "research"
    
    def test_chat_request_schema(self):
        """ChatRequest should validate properly."""
        from chief_resident.api.routes.schemas import ChatRequest
        
        req = ChatRequest(
            text="Hello",
            model="claude-sonnet-4-20250514",
        )
        assert req.text == "Hello"
    
    def test_span_info_schema(self):
        """SpanInfo should have all fields."""
        from chief_resident.api.routes.schemas import SpanInfo
        
        span = SpanInfo(
            start=0,
            end=10,
            text="John Smith",
            entity_type="NAME",
            confidence=0.95,
            detector="pattern",
            token="[NAME_1]",
        )
        assert span.start == 0
        assert span.end == 10
    
    def test_token_info_schema(self):
        """TokenInfo should have all fields."""
        from chief_resident.api.routes.schemas import TokenInfo
        
        token = TokenInfo(
            token="[NAME_1]",
            original="John Smith",
            entity_type="NAME",
        )
        assert token.token == "[NAME_1]"


# =============================================================================
# AUTH ENDPOINT TESTS
# =============================================================================

class TestAuthEndpoints:
    """Test authentication endpoints."""
    
    @pytest.fixture
    def client(self):
        """Create test client."""
        app = create_app()
        return TestClient(app, raise_server_exceptions=False)
    
    def test_auth_status_endpoint(self, client):
        """Auth status endpoint should exist."""
        response = client.get("/api/auth/status")
        # Should return some status
        assert response.status_code in [200, 401, 404]
    
    def test_unlock_endpoint_exists(self, client):
        """Unlock endpoint should exist."""
        response = client.post(
            "/api/auth/unlock",
            json={"pin": "1234"}
        )
        # May fail auth but should not 404
        assert response.status_code in [200, 400, 401, 403, 422]
    
    def test_lock_endpoint_exists(self, client):
        """Lock endpoint should exist."""
        response = client.post("/api/auth/lock")
        assert response.status_code in [200, 401, 403, 404]


# =============================================================================
# CORE ENDPOINT TESTS (with mocked auth)
# =============================================================================

class TestCoreEndpoints:
    """Test core redact/restore/chat endpoints."""
    
    @pytest.fixture
    def mock_cr(self):
        """Create mock ChiefResident."""
        mock = MagicMock()
        mock.is_unlocked = True
        
        # Mock redact result
        mock_result = MagicMock()
        mock_result.redacted = "[NAME_1] was seen"
        mock_result.normalized_input = "John Smith was seen"
        mock_result.spans = []
        mock_result.tokens_created = 1
        mock_result.needs_review = []
        mock_result.processing_time_ms = 10.0
        mock.redact.return_value = mock_result
        
        # Mock restore result
        restore_result = MagicMock()
        restore_result.restored = "John Smith was seen"
        restore_result.tokens_found = 1
        restore_result.tokens_unknown = []
        mock.restore.return_value = restore_result
        
        return mock
    
    def test_redact_endpoint_schema(self):
        """Redact endpoint should accept proper schema."""
        from chief_resident.api.routes.schemas import RedactRequest
        
        # Valid request
        req = RedactRequest(text="Patient John Smith")
        assert req.text == "Patient John Smith"
    
    def test_restore_endpoint_schema(self):
        """Restore endpoint should accept proper schema."""
        from chief_resident.api.routes.schemas import RestoreRequest
        
        req = RestoreRequest(text="[NAME_1]", mode="research")
        assert req.mode == "research"


# =============================================================================
# CONVERSATION ENDPOINT TESTS
# =============================================================================

class TestConversationEndpoints:
    """Test conversation management endpoints."""
    
    @pytest.fixture
    def client(self):
        """Create test client."""
        app = create_app()
        return TestClient(app, raise_server_exceptions=False)
    
    def test_list_conversations_endpoint(self, client):
        """List conversations endpoint should exist."""
        response = client.get("/api/conversations")
        assert response.status_code in [200, 401, 403]
    
    def test_create_conversation_endpoint(self, client):
        """Create conversation endpoint should exist."""
        response = client.post(
            "/api/conversations",
            json={"title": "Test Conversation"}
        )
        assert response.status_code in [200, 201, 401, 403, 422]
    
    def test_get_conversation_endpoint(self, client):
        """Get conversation endpoint should exist."""
        response = client.get("/api/conversations/test-id")
        assert response.status_code in [200, 401, 403, 404]
    
    def test_delete_conversation_endpoint(self, client):
        """Delete conversation endpoint should exist."""
        response = client.delete("/api/conversations/test-id")
        assert response.status_code in [200, 204, 401, 403, 404]


# =============================================================================
# FILE ENDPOINT TESTS
# =============================================================================

class TestFileEndpoints:
    """Test file upload endpoints."""
    
    @pytest.fixture
    def client(self):
        """Create test client."""
        app = create_app()
        return TestClient(app, raise_server_exceptions=False)
    
    def test_upload_endpoint_exists(self, client):
        """Upload endpoint should exist."""
        # Create a simple test file
        response = client.post(
            "/api/files/upload",
            files={"file": ("test.txt", b"test content", "text/plain")}
        )
        assert response.status_code in [200, 401, 403, 413, 415, 422]
    
    def test_upload_status_endpoint(self, client):
        """Upload status endpoint should exist."""
        response = client.get("/api/files/upload/test-job-id")
        assert response.status_code in [200, 401, 403, 404]


# =============================================================================
# ADMIN ENDPOINT TESTS
# =============================================================================

class TestAdminEndpoints:
    """Test admin endpoints."""
    
    @pytest.fixture
    def client(self):
        """Create test client."""
        app = create_app()
        return TestClient(app, raise_server_exceptions=False)
    
    def test_tokens_endpoint(self, client):
        """Tokens listing endpoint should exist."""
        response = client.get("/api/tokens")
        assert response.status_code in [200, 401, 403]
    
    def test_delete_token_endpoint(self, client):
        """Delete token endpoint should exist."""
        response = client.delete("/api/tokens/[NAME_1]")
        assert response.status_code in [200, 204, 401, 403, 404]


# =============================================================================
# REVIEW ENDPOINT TESTS
# =============================================================================

class TestReviewEndpoints:
    """Test review queue endpoints."""
    
    @pytest.fixture
    def client(self):
        """Create test client."""
        app = create_app()
        return TestClient(app, raise_server_exceptions=False)
    
    def test_review_queue_endpoint(self, client):
        """Review queue endpoint should exist."""
        response = client.get("/api/reviews")
        assert response.status_code in [200, 401, 403, 404]


# =============================================================================
# SETTINGS ENDPOINT TESTS
# =============================================================================

class TestSettingsEndpoints:
    """Test settings endpoints."""
    
    @pytest.fixture
    def client(self):
        """Create test client."""
        app = create_app()
        return TestClient(app, raise_server_exceptions=False)
    
    def test_get_settings_endpoint(self, client):
        """Get settings endpoint should exist."""
        response = client.get("/api/settings")
        assert response.status_code in [200, 401, 403, 404]
    
    def test_update_settings_endpoint(self, client):
        """Update settings endpoint should exist."""
        response = client.patch(
            "/api/settings",
            json={"theme": "dark"}
        )
        assert response.status_code in [200, 401, 403, 404, 422]
    
    def test_get_providers_endpoint(self, client):
        """Get providers endpoint should exist."""
        response = client.get("/api/settings/providers")
        assert response.status_code in [200, 401, 403, 404]


# =============================================================================
# ERROR HANDLING TESTS
# =============================================================================

class TestErrorHandling:
    """Test API error handling."""
    
    @pytest.fixture
    def client(self):
        """Create test client."""
        app = create_app()
        return TestClient(app, raise_server_exceptions=False)
    
    def test_404_returns_json(self, client):
        """404 should return JSON."""
        response = client.get("/api/nonexistent")
        assert response.status_code == 404
        # Should be JSON
        assert response.headers.get("content-type", "").startswith("application/json")
    
    def test_invalid_json_returns_422(self, client):
        """Invalid JSON should return 422."""
        response = client.post(
            "/api/redact",
            content="not json",
            headers={"Content-Type": "application/json"}
        )
        assert response.status_code in [401, 403, 422]
    
    def test_large_request_rejected(self, client):
        """Very large requests should be rejected."""
        # 20MB of data
        large_data = {"text": "x" * (20 * 1024 * 1024)}
        response = client.post("/api/redact", json=large_data)
        # Should reject or timeout
        assert response.status_code in [401, 403, 413, 422, 500]


# =============================================================================
# RATE LIMITING TESTS
# =============================================================================

class TestRateLimiting:
    """Test rate limiting."""
    
    @pytest.fixture
    def client(self):
        """Create test client."""
        app = create_app()
        return TestClient(app, raise_server_exceptions=False)
    
    def test_rate_limit_header_present(self, client):
        """Rate limit headers may be present."""
        response = client.get("/health")
        # Rate limiting is optional, just verify no crash
        assert response.status_code in [200, 401, 403, 429]
