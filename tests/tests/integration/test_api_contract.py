"""
Chief Resident - API Contract Tests
====================================

These tests verify the REST API contract - ensuring all endpoints
behave exactly as documented. This is critical for:
1. Frontend integration
2. Third-party integrations
3. API versioning/stability

Each endpoint is tested for:
- Request schema validation
- Response schema validation  
- Error response formats
- Status codes
- Authentication requirements
"""

import pytest
from fastapi.testclient import TestClient


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def api_client(chief_resident_config):
    """Create FastAPI test client with properly initialized ChiefResident."""
    from chief_resident.api.app import create_app
    from chief_resident.api.dependencies import set_chief_resident
    from chief_resident.core import ChiefResident
    
    # Manually create and inject ChiefResident BEFORE creating app
    # This is required because TestClient doesn't reliably trigger lifespan
    cr = ChiefResident(chief_resident_config)
    set_chief_resident(cr)
    
    app = create_app(chief_resident_config)
    
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client
    
    # Cleanup
    try:
        cr.close()
    except Exception:
        pass
    set_chief_resident(None)


@pytest.fixture
def unlocked_api_client(chief_resident_config):
    """Create unlocked FastAPI test client."""
    from chief_resident.api.app import create_app
    from chief_resident.api.dependencies import set_chief_resident
    from chief_resident.core import ChiefResident
    import time
    
    # Manually create and inject ChiefResident
    cr = ChiefResident(chief_resident_config)
    set_chief_resident(cr)
    
    app = create_app(chief_resident_config)
    
    with TestClient(app, raise_server_exceptions=False) as client:
        # Unlock
        response = client.post("/unlock", json={"pin": "642864"})
        
        if response.status_code != 200:
            cr.close()
            set_chief_resident(None)
            pytest.skip(f"Could not unlock: {response.json()}")
        
        # Wait for models
        for _ in range(60):
            status = client.get("/status").json()
            if status.get("models_ready", False):
                break
            time.sleep(1)
        
        yield client
    
    # Cleanup
    try:
        cr.close()
    except Exception:
        pass
    set_chief_resident(None)


# =============================================================================
# HEALTH ENDPOINTS
# =============================================================================

class TestHealthEndpoints:
    """Tests for health check endpoints."""
    
    def test_health_returns_200(self, api_client):
        """GET /health should return 200."""
        response = api_client.get("/health")
        
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}
    
    def test_health_detailed(self, api_client):
        """GET /health/detailed should return component status."""
        response = api_client.get("/health/detailed")
        
        assert response.status_code == 200
        data = response.json()
        
        assert "status" in data
        assert "components" in data


# =============================================================================
# AUTH ENDPOINTS
# =============================================================================

class TestAuthEndpoints:
    """Tests for authentication endpoints."""
    
    def test_unlock_schema(self, api_client):
        """POST /unlock should accept pin in body."""
        response = api_client.post("/unlock", json={"pin": "642864"})
        
        # Should succeed or fail gracefully
        assert response.status_code in [200, 401, 403, 423]
        
        data = response.json()
        assert "success" in data or "error" in data or "detail" in data
    
    def test_unlock_missing_pin_rejected(self, api_client):
        """POST /unlock without pin should return 422."""
        response = api_client.post("/unlock", json={})
        
        assert response.status_code == 422  # Validation error
    
    def test_unlock_short_pin_rejected(self, api_client):
        """POST /unlock with short pin should be rejected."""
        response = api_client.post("/unlock", json={"pin": "123"})
        
        # Either validation error (422) or auth failure (401/403)
        assert response.status_code in [401, 403, 422]
    
    def test_lock_endpoint(self, unlocked_api_client):
        """POST /lock should lock the session."""
        response = unlocked_api_client.post("/lock")
        
        assert response.status_code == 200
    
    def test_status_endpoint(self, api_client):
        """GET /status should return session status."""
        response = api_client.get("/status")
        
        assert response.status_code == 200
        
        data = response.json()
        required_fields = ["initialized", "unlocked", "models_ready"]
        for field in required_fields:
            assert field in data, f"Missing field: {field}"


# =============================================================================
# REDACT ENDPOINT
# =============================================================================

class TestRedactEndpoint:
    """Tests for POST /redact endpoint."""
    
    def test_redact_requires_auth(self, api_client):
        """POST /redact should require authentication."""
        response = api_client.post("/redact", json={"text": "Test"})
        
        assert response.status_code == 401
    
    def test_redact_request_schema(self, unlocked_api_client):
        """POST /redact should accept text in body."""
        response = unlocked_api_client.post("/redact", json={
            "text": "Patient John Smith"
        })
        
        assert response.status_code == 200
        
        data = response.json()
        required_fields = [
            "redacted_text",
            "normalized_input",
            "spans",
            "tokens_created",
            "needs_review",
            "processing_time_ms",
        ]
        for field in required_fields:
            assert field in data, f"Missing response field: {field}"
    
    def test_redact_span_schema(self, unlocked_api_client):
        """Spans in response should have correct schema."""
        response = unlocked_api_client.post("/redact", json={
            "text": "SSN: 123-45-6789"
        })
        
        assert response.status_code == 200
        
        data = response.json()
        if data["spans"]:
            span = data["spans"][0]
            required_span_fields = [
                "start", "end", "text", "entity_type",
                "confidence", "detector"
            ]
            for field in required_span_fields:
                assert field in span, f"Missing span field: {field}"
    
    def test_redact_empty_text(self, unlocked_api_client):
        """Empty text should return empty redaction."""
        response = unlocked_api_client.post("/redact", json={"text": ""})
        
        assert response.status_code == 200
        
        data = response.json()
        assert data["redacted_text"] == ""
        assert len(data["spans"]) == 0
    
    def test_redact_missing_text_rejected(self, unlocked_api_client):
        """Missing text field should return 422."""
        response = unlocked_api_client.post("/redact", json={})
        
        assert response.status_code == 422


# =============================================================================
# RESTORE ENDPOINT
# =============================================================================

class TestRestoreEndpoint:
    """Tests for POST /restore endpoint."""
    
    def test_restore_requires_auth(self, api_client):
        """POST /restore should require authentication."""
        response = api_client.post("/restore", json={
            "text": "[NAME_1]",
            "mode": "research"
        })
        
        assert response.status_code == 401
    
    def test_restore_request_schema(self, unlocked_api_client):
        """POST /restore should accept text and mode."""
        # First create a token
        redact_response = unlocked_api_client.post("/redact", json={
            "text": "Patient John Smith"
        })
        redacted = redact_response.json()["redacted_text"]
        
        # Then restore
        response = unlocked_api_client.post("/restore", json={
            "text": redacted,
            "mode": "research"
        })
        
        assert response.status_code == 200
        
        data = response.json()
        required_fields = ["restored_text", "tokens_restored", "unknown_tokens"]
        for field in required_fields:
            assert field in data, f"Missing response field: {field}"
    
    @pytest.mark.parametrize("mode", ["redacted", "safe_harbor", "research"])
    def test_restore_modes(self, unlocked_api_client, mode):
        """All privacy modes should be accepted."""
        response = unlocked_api_client.post("/restore", json={
            "text": "[NAME_1]",
            "mode": mode
        })
        
        assert response.status_code == 200
    
    def test_restore_invalid_mode_rejected(self, unlocked_api_client):
        """Invalid mode should return 422."""
        response = unlocked_api_client.post("/restore", json={
            "text": "test",
            "mode": "invalid_mode"
        })
        
        assert response.status_code == 422


# =============================================================================
# CHAT ENDPOINT
# =============================================================================

class TestChatEndpoint:
    """Tests for POST /chat endpoint."""
    
    def test_chat_requires_auth(self, api_client):
        """POST /chat should require authentication."""
        response = api_client.post("/chat", json={"text": "Hello"})
        
        assert response.status_code == 401
    
    def test_chat_request_schema(self, unlocked_api_client):
        """POST /chat should accept required fields."""
        response = unlocked_api_client.post("/chat", json={
            "text": "Hello, how are you?",
            "model": "claude-3.5-sonnet",
        })
        
        # May fail if no API key, but should not be 422
        assert response.status_code != 422, "Request schema should be valid"
    
    def test_chat_with_conversation_id(self, unlocked_api_client):
        """POST /chat should accept conversation_id."""
        # Create conversation first
        conv_response = unlocked_api_client.post("/conversations", json={
            "title": "Test"
        })
        conv_id = conv_response.json()["id"]
        
        response = unlocked_api_client.post("/chat", json={
            "text": "Hello",
            "conversation_id": conv_id,
        })
        
        # May fail for other reasons, but schema should be valid
        assert response.status_code != 422


# =============================================================================
# CONVERSATION ENDPOINTS
# =============================================================================

class TestConversationEndpoints:
    """Tests for conversation management endpoints."""
    
    def test_create_conversation(self, unlocked_api_client):
        """POST /conversations should create conversation."""
        response = unlocked_api_client.post("/conversations", json={
            "title": "Test Conversation"
        })
        
        assert response.status_code in [200, 201]
        
        data = response.json()
        required_fields = ["id", "title", "created_at", "updated_at"]
        for field in required_fields:
            assert field in data, f"Missing field: {field}"
    
    def test_list_conversations(self, unlocked_api_client):
        """GET /conversations should return list."""
        response = unlocked_api_client.get("/conversations")
        
        assert response.status_code == 200
        assert isinstance(response.json(), list)
    
    def test_get_conversation(self, unlocked_api_client):
        """GET /conversations/{id} should return conversation."""
        # Create first
        create_response = unlocked_api_client.post("/conversations", json={
            "title": "Test"
        })
        conv_id = create_response.json()["id"]
        
        # Get
        response = unlocked_api_client.get(f"/conversations/{conv_id}")
        
        assert response.status_code == 200
        assert response.json()["id"] == conv_id
    
    def test_get_nonexistent_conversation(self, unlocked_api_client):
        """GET /conversations/{id} with bad ID should return 404."""
        response = unlocked_api_client.get("/conversations/nonexistent-id")
        
        assert response.status_code == 404
    
    def test_delete_conversation(self, unlocked_api_client):
        """DELETE /conversations/{id} should delete."""
        # Create
        create_response = unlocked_api_client.post("/conversations", json={
            "title": "To Delete"
        })
        conv_id = create_response.json()["id"]
        
        # Delete
        response = unlocked_api_client.delete(f"/conversations/{conv_id}")
        
        assert response.status_code == 200
        
        # Verify deleted
        get_response = unlocked_api_client.get(f"/conversations/{conv_id}")
        assert get_response.status_code == 404


# =============================================================================
# UPLOAD ENDPOINTS
# =============================================================================

class TestUploadEndpoints:
    """Tests for file upload endpoints."""
    
    def test_upload_requires_auth(self, api_client):
        """POST /uploads should require authentication."""
        response = api_client.post(
            "/uploads",
            files={"file": ("test.txt", b"content", "text/plain")}
        )
        
        assert response.status_code == 401
    
    def test_upload_text_file(self, unlocked_api_client):
        """POST /uploads should accept text file."""
        response = unlocked_api_client.post(
            "/uploads",
            files={"file": ("test.txt", b"Patient John Smith", "text/plain")}
        )
        
        # May return 200 (sync) or 202 (async) or 503 (models loading)
        assert response.status_code in [200, 201, 202, 503]
        
        if response.status_code in [200, 201, 202]:
            data = response.json()
            assert "job_id" in data or "redacted_text" in data
    
    def test_upload_invalid_type_rejected(self, unlocked_api_client):
        """POST /uploads should reject invalid file types."""
        response = unlocked_api_client.post(
            "/uploads",
            files={"file": ("script.exe", b"MZ...", "application/x-executable")}
        )
        
        assert response.status_code == 400
    
    def test_get_upload_status(self, unlocked_api_client):
        """GET /uploads/{job_id} should return status."""
        # Start upload
        upload_response = unlocked_api_client.post(
            "/uploads",
            files={"file": ("test.txt", b"Patient data", "text/plain")}
        )
        
        if upload_response.status_code not in [200, 201, 202]:
            pytest.skip("Upload not available")
        
        job_id = upload_response.json().get("job_id")
        if not job_id:
            pytest.skip("No job_id returned")
        
        # Get status
        response = unlocked_api_client.get(f"/uploads/{job_id}")
        
        assert response.status_code == 200
        assert "status" in response.json()


# =============================================================================
# AUDIT ENDPOINTS
# =============================================================================

class TestAuditEndpoints:
    """Tests for audit log endpoints."""
    
    def test_list_audits_requires_auth(self, api_client):
        """GET /audits should require authentication."""
        response = api_client.get("/audits")
        
        assert response.status_code == 401
    
    def test_list_audits(self, unlocked_api_client):
        """GET /audits should return audit entries."""
        response = unlocked_api_client.get("/audits")
        
        assert response.status_code == 200
        assert isinstance(response.json(), list)
    
    def test_verify_audits(self, unlocked_api_client):
        """GET /audits/verify should verify chain integrity."""
        response = unlocked_api_client.get("/audits/verify")
        
        assert response.status_code == 200
        
        data = response.json()
        assert "valid" in data


# =============================================================================
# ERROR RESPONSE FORMAT
# =============================================================================

class TestErrorResponses:
    """Tests for error response format consistency."""
    
    def test_401_format(self, api_client):
        """401 responses should have consistent format."""
        response = api_client.post("/redact", json={"text": "test"})
        
        assert response.status_code == 401
        data = response.json()
        assert "detail" in data or "error" in data
    
    def test_404_format(self, unlocked_api_client):
        """404 responses should have consistent format."""
        response = unlocked_api_client.get("/conversations/nonexistent")
        
        assert response.status_code == 404
        data = response.json()
        assert "detail" in data or "error" in data
    
    def test_422_format(self, unlocked_api_client):
        """422 responses should have validation details."""
        response = unlocked_api_client.post("/redact", json={})
        
        assert response.status_code == 422
        data = response.json()
        assert "detail" in data
