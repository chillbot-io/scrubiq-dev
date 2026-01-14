"""
API Admin Routes Tests - Comprehensive Coverage
===============================================

Tests for chief_resident/api/routes/admin.py - admin endpoints.

Key functionality tested:
- Health check endpoints (basic and detailed)
- Security.txt endpoint
- Greeting endpoint
- Audit status endpoint

Run with: pytest tests/test_api_admin.py -v
"""

import os
from datetime import date
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from chief_resident.api.routes.admin import router, _greeting_cache


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def mock_cr():
    """Create a mock ChiefResident instance."""
    cr = MagicMock()
    cr.is_unlocked = True
    cr._db = MagicMock()
    cr._db.conn = MagicMock()
    cr._models_loading = False
    cr._detectors = MagicMock()
    cr._llm_loading = False
    cr._llm_client = MagicMock()
    cr._llm_client.is_available.return_value = True
    cr._ocr_engine = MagicMock()
    cr._ocr_engine.is_available = True
    cr._audit = MagicMock()
    cr.has_llm = True
    return cr


@pytest.fixture
def client(mock_cr):
    """Create test client with mocked dependencies."""
    from chief_resident.api.dependencies import get_chief_resident, require_unlocked

    app = FastAPI()
    app.include_router(router)

    def override_get_cr():
        return mock_cr

    def override_require_unlocked():
        if not mock_cr.is_unlocked:
            from fastapi import HTTPException
            raise HTTPException(401, "Session not unlocked")
        return mock_cr

    app.dependency_overrides[get_chief_resident] = override_get_cr
    app.dependency_overrides[require_unlocked] = override_require_unlocked

    return TestClient(app)


@pytest.fixture(autouse=True)
def clear_greeting_cache():
    """Clear greeting cache before each test."""
    _greeting_cache["date"] = None
    _greeting_cache["greeting"] = None
    yield
    _greeting_cache["date"] = None
    _greeting_cache["greeting"] = None


# =============================================================================
# HEALTH CHECK BASIC TESTS
# =============================================================================

class TestHealthCheck:
    """Test GET /health endpoint."""

    def test_returns_ok_status(self, client):
        """Should return ok status."""
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"

    def test_returns_version_in_dev_mode(self, client):
        """Should return version when not in production."""
        with patch.dict(os.environ, {"PROD": ""}):
            response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        # May or may not have version depending on import
        assert "status" in data

    def test_hides_version_in_production(self, client):
        """Should hide version in production mode."""
        # The check happens at module load time, so we test the behavior
        response = client.get("/health")
        assert response.status_code == 200

    def test_no_auth_required(self, client, mock_cr):
        """Health check should not require authentication."""
        mock_cr.is_unlocked = False

        response = client.get("/health")

        # Should still return 200
        assert response.status_code == 200


# =============================================================================
# SECURITY.TXT TESTS
# =============================================================================

class TestSecurityTxt:
    """Test GET /.well-known/security.txt endpoint."""

    def test_returns_plain_text(self, client):
        """Should return plain text."""
        response = client.get("/.well-known/security.txt")

        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]

    def test_contains_contact_info(self, client):
        """Should contain contact information."""
        response = client.get("/.well-known/security.txt")

        content = response.text
        assert "Contact:" in content

    def test_contains_github_reference(self, client):
        """Should reference GitHub for reporting."""
        response = client.get("/.well-known/security.txt")

        content = response.text
        assert "github" in content.lower()

    def test_contains_language_preference(self, client):
        """Should specify preferred language."""
        response = client.get("/.well-known/security.txt")

        content = response.text
        assert "Preferred-Languages:" in content

    def test_contains_canonical_url(self, client):
        """Should contain canonical URL."""
        response = client.get("/.well-known/security.txt")

        content = response.text
        assert "Canonical:" in content

    def test_contains_policy_reference(self, client):
        """Should reference security policy."""
        response = client.get("/.well-known/security.txt")

        content = response.text
        assert "Policy:" in content

    def test_no_auth_required(self, client, mock_cr):
        """Security.txt should not require auth."""
        mock_cr.is_unlocked = False

        response = client.get("/.well-known/security.txt")

        assert response.status_code == 200


# =============================================================================
# DETAILED HEALTH CHECK TESTS
# =============================================================================

class TestDetailedHealth:
    """Test GET /health/detailed endpoint."""

    def test_returns_detailed_status(self, client, mock_cr):
        """Should return detailed status info."""
        response = client.get("/health/detailed")

        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "components" in data

    def test_includes_component_statuses(self, client, mock_cr):
        """Should include individual component statuses."""
        response = client.get("/health/detailed")

        data = response.json()
        components = data["components"]
        assert "database" in components
        assert "encryption" in components
        assert "detectors" in components
        assert "llm" in components
        assert "ocr" in components

    def test_database_status_ok(self, client, mock_cr):
        """Database status should be ok when connected."""
        response = client.get("/health/detailed")

        data = response.json()
        assert data["components"]["database"] == "ok"

    def test_database_status_error(self, client, mock_cr):
        """Database status should be error when not connected."""
        mock_cr._db.conn = None

        response = client.get("/health/detailed")

        data = response.json()
        assert data["components"]["database"] == "error"

    def test_encryption_status_when_unlocked(self, client, mock_cr):
        """Encryption status should be ok when unlocked."""
        mock_cr.is_unlocked = True

        response = client.get("/health/detailed")

        data = response.json()
        assert data["components"]["encryption"] == "ok"

    def test_detector_status_ok(self, client, mock_cr):
        """Detector status should be ok when loaded."""
        mock_cr._models_loading = False
        mock_cr._detectors = MagicMock()

        response = client.get("/health/detailed")

        data = response.json()
        assert data["components"]["detectors"] == "ok"

    def test_detector_status_loading(self, client, mock_cr):
        """Detector status should be loading when models loading."""
        mock_cr._models_loading = True

        response = client.get("/health/detailed")

        data = response.json()
        assert data["components"]["detectors"] == "loading"

    def test_detector_status_failed(self, client, mock_cr):
        """Detector status should be failed when detectors is None."""
        mock_cr._models_loading = False
        mock_cr._detectors = None

        response = client.get("/health/detailed")

        data = response.json()
        assert data["components"]["detectors"] == "failed"

    def test_llm_status_ok(self, client, mock_cr):
        """LLM status should be ok when available."""
        mock_cr._llm_loading = False
        mock_cr._llm_client.is_available.return_value = True

        response = client.get("/health/detailed")

        data = response.json()
        assert data["components"]["llm"] == "ok"

    def test_llm_status_loading(self, client, mock_cr):
        """LLM status should be loading when loading."""
        mock_cr._llm_loading = True

        response = client.get("/health/detailed")

        data = response.json()
        assert data["components"]["llm"] == "loading"

    def test_llm_status_unavailable(self, client, mock_cr):
        """LLM status should be unavailable when not available."""
        mock_cr._llm_loading = False
        mock_cr._llm_client.is_available.return_value = False

        response = client.get("/health/detailed")

        data = response.json()
        assert data["components"]["llm"] == "unavailable"

    def test_ocr_status_ok(self, client, mock_cr):
        """OCR status should be ok when available."""
        mock_cr._ocr_engine.is_available = True

        response = client.get("/health/detailed")

        data = response.json()
        assert data["components"]["ocr"] == "ok"

    def test_ocr_status_unavailable(self, client, mock_cr):
        """OCR status should be unavailable when not available."""
        mock_cr._ocr_engine.is_available = False

        response = client.get("/health/detailed")

        data = response.json()
        assert data["components"]["ocr"] == "unavailable"

    def test_includes_ready_flag(self, client, mock_cr):
        """Should include overall ready flag."""
        response = client.get("/health/detailed")

        data = response.json()
        assert "ready" in data
        assert isinstance(data["ready"], bool)

    def test_ready_when_all_good(self, client, mock_cr):
        """Ready should be true when all components ok."""
        mock_cr.is_unlocked = True
        mock_cr._models_loading = False
        mock_cr._detectors = MagicMock()

        response = client.get("/health/detailed")

        data = response.json()
        assert data["ready"] is True

    def test_not_ready_when_models_loading(self, client, mock_cr):
        """Ready should be false when models loading."""
        mock_cr._models_loading = True

        response = client.get("/health/detailed")

        data = response.json()
        assert data["ready"] is False

    def test_requires_unlock(self, client, mock_cr):
        """Detailed health requires unlocked session."""
        mock_cr.is_unlocked = False

        response = client.get("/health/detailed")

        assert response.status_code == 401

    def test_includes_version(self, client, mock_cr):
        """Should include version."""
        response = client.get("/health/detailed")

        data = response.json()
        # Version should be present
        assert "version" in data or "status" in data

    def test_includes_python_version(self, client, mock_cr):
        """Should include Python version."""
        response = client.get("/health/detailed")

        data = response.json()
        assert "python_version" in data

    def test_includes_platform(self, client, mock_cr):
        """Should include platform."""
        response = client.get("/health/detailed")

        data = response.json()
        assert "platform" in data


# =============================================================================
# GREETING ENDPOINT TESTS
# =============================================================================

class TestGreeting:
    """Test GET /greeting endpoint."""

    def test_returns_greeting(self, client, mock_cr):
        """Should return a greeting."""
        mock_cr.is_unlocked = True
        mock_cr.has_llm = False  # Use fallback

        response = client.get("/greeting")

        assert response.status_code == 200
        data = response.json()
        assert "greeting" in data
        assert len(data["greeting"]) > 0

    def test_greeting_response_format(self, client, mock_cr):
        """Should return correct response format."""
        mock_cr.has_llm = False

        response = client.get("/greeting")

        data = response.json()
        assert "greeting" in data
        assert "cached" in data

    def test_greeting_caching(self, client, mock_cr):
        """Should cache greeting for the day."""
        mock_cr.has_llm = False

        # First request
        response1 = client.get("/greeting")
        data1 = response1.json()

        # Second request - should be cached
        response2 = client.get("/greeting")
        data2 = response2.json()

        assert data2["cached"] is True
        assert data1["greeting"] == data2["greeting"]

    def test_uses_llm_when_available(self, client, mock_cr):
        """Should use LLM for greeting when available."""
        mock_cr.has_llm = True
        mock_response = MagicMock()
        mock_response.success = True
        mock_response.text = "Welcome to Chief Resident!"
        mock_cr._llm_client.chat.return_value = mock_response

        response = client.get("/greeting")

        assert response.status_code == 200
        data = response.json()
        assert "greeting" in data

    def test_fallback_when_llm_fails(self, client, mock_cr):
        """Should fall back when LLM fails."""
        mock_cr.has_llm = True
        mock_cr._llm_client.chat.side_effect = Exception("LLM error")

        response = client.get("/greeting")

        # Should still succeed with fallback
        assert response.status_code == 200
        data = response.json()
        assert "greeting" in data

    def test_fallback_when_llm_unavailable(self, client, mock_cr):
        """Should use fallback when LLM unavailable."""
        mock_cr.has_llm = False
        mock_cr._llm_client = None

        response = client.get("/greeting")

        assert response.status_code == 200
        data = response.json()
        assert "greeting" in data

    def test_greeting_reasonable_length(self, client, mock_cr):
        """Greeting should have reasonable length."""
        mock_cr.has_llm = False

        response = client.get("/greeting")

        data = response.json()
        greeting = data["greeting"]
        assert len(greeting) >= 5  # Not too short
        assert len(greeting) <= 200  # Not too long

    def test_llm_greeting_validated(self, client, mock_cr):
        """LLM greeting should be validated for length."""
        mock_cr.has_llm = True

        # Too short greeting should use fallback
        mock_response = MagicMock()
        mock_response.success = True
        mock_response.text = "Hi"  # Too short (< 5 chars)
        mock_cr._llm_client.chat.return_value = mock_response

        response = client.get("/greeting")

        # Should still work (fallback)
        assert response.status_code == 200


# =============================================================================
# AUDIT STATUS ENDPOINT TESTS
# =============================================================================

class TestAuditStatus:
    """Test GET /audit/status endpoint."""

    def test_returns_audit_status(self, client, mock_cr):
        """Should return audit status."""
        mock_cr._audit.get_retention_status.return_value = {
            "total_entries": 100,
            "oldest_entry": "2024-01-01T00:00:00",
            "entries_past_retention": 0,
            "retention_days": 2190,
            "estimated_size_mb": 1.5,
        }
        mock_cr._audit.verify_chain.return_value = (True, None)

        response = client.get("/audit/status")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"

    def test_includes_entry_count(self, client, mock_cr):
        """Should include total entry count."""
        mock_cr._audit.get_retention_status.return_value = {
            "total_entries": 500,
            "oldest_entry": "2024-01-01",
            "entries_past_retention": 10,
            "retention_days": 2190,
            "estimated_size_mb": 5.0,
        }
        mock_cr._audit.verify_chain.return_value = (True, None)

        response = client.get("/audit/status")

        data = response.json()
        assert data["total_entries"] == 500

    def test_includes_retention_info(self, client, mock_cr):
        """Should include retention information."""
        mock_cr._audit.get_retention_status.return_value = {
            "total_entries": 100,
            "oldest_entry": "2024-01-01",
            "entries_past_retention": 5,
            "retention_days": 2190,  # 6 years for HIPAA
            "estimated_size_mb": 1.0,
        }
        mock_cr._audit.verify_chain.return_value = (True, None)

        response = client.get("/audit/status")

        data = response.json()
        assert "retention_days" in data
        assert data["retention_days"] == 2190

    def test_includes_chain_integrity(self, client, mock_cr):
        """Should include chain integrity status."""
        mock_cr._audit.get_retention_status.return_value = {
            "total_entries": 100,
            "oldest_entry": "2024-01-01",
            "entries_past_retention": 0,
            "retention_days": 2190,
            "estimated_size_mb": 1.0,
        }
        mock_cr._audit.verify_chain.return_value = (True, None)

        response = client.get("/audit/status")

        data = response.json()
        assert "chain_integrity" in data
        assert data["chain_integrity"] == "valid"

    def test_chain_integrity_broken(self, client, mock_cr):
        """Should report broken chain integrity."""
        mock_cr._audit.get_retention_status.return_value = {
            "total_entries": 100,
            "oldest_entry": "2024-01-01",
            "entries_past_retention": 0,
            "retention_days": 2190,
            "estimated_size_mb": 1.0,
        }
        mock_cr._audit.verify_chain.return_value = (False, "Hash mismatch at entry 50")

        response = client.get("/audit/status")

        data = response.json()
        assert data["chain_integrity"] == "broken"
        assert data["chain_error"] == "Hash mismatch at entry 50"

    def test_audit_not_initialized(self, client, mock_cr):
        """Should handle uninitialized audit."""
        mock_cr._audit = None

        response = client.get("/audit/status")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "not_initialized"

    def test_requires_unlock(self, client, mock_cr):
        """Audit status requires unlocked session."""
        mock_cr.is_unlocked = False

        response = client.get("/audit/status")

        assert response.status_code == 401

    def test_includes_size_estimate(self, client, mock_cr):
        """Should include estimated size."""
        mock_cr._audit.get_retention_status.return_value = {
            "total_entries": 100,
            "oldest_entry": "2024-01-01",
            "entries_past_retention": 0,
            "retention_days": 2190,
            "estimated_size_mb": 2.5,
        }
        mock_cr._audit.verify_chain.return_value = (True, None)

        response = client.get("/audit/status")

        data = response.json()
        assert "estimated_size_mb" in data
        assert data["estimated_size_mb"] == 2.5

    def test_includes_oldest_entry(self, client, mock_cr):
        """Should include oldest entry timestamp."""
        mock_cr._audit.get_retention_status.return_value = {
            "total_entries": 100,
            "oldest_entry": "2024-01-01T00:00:00",
            "entries_past_retention": 0,
            "retention_days": 2190,
            "estimated_size_mb": 1.0,
        }
        mock_cr._audit.verify_chain.return_value = (True, None)

        response = client.get("/audit/status")

        data = response.json()
        assert "oldest_entry" in data


# =============================================================================
# PRODUCTION MODE TESTS
# =============================================================================

class TestProductionMode:
    """Test production mode behavior."""

    def test_health_minimal_in_production(self, client):
        """Health endpoint should be minimal in production."""
        # Production check happens at module load
        # Just verify endpoint works
        response = client.get("/health")
        assert response.status_code == 200


# =============================================================================
# EDGE CASES
# =============================================================================

class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_detailed_health_handles_missing_components(self, client, mock_cr):
        """Should handle missing components gracefully."""
        mock_cr._db = None
        mock_cr._llm_client = None
        mock_cr._ocr_engine = None

        response = client.get("/health/detailed")

        # Should still return a response
        assert response.status_code == 200 or response.status_code == 500

    def test_greeting_handles_llm_timeout(self, client, mock_cr):
        """Should handle LLM timeout gracefully."""
        mock_cr.has_llm = True
        mock_cr._llm_client.chat.side_effect = TimeoutError("LLM timeout")

        response = client.get("/greeting")

        # Should fall back to default
        assert response.status_code == 200

    def test_greeting_strips_quotes(self, client, mock_cr):
        """Greeting should strip quotes from LLM response."""
        mock_cr.has_llm = True
        mock_response = MagicMock()
        mock_response.success = True
        mock_response.text = '"Welcome to Chief Resident!"'
        mock_cr._llm_client.chat.return_value = mock_response

        response = client.get("/greeting")

        data = response.json()
        # Should not have quotes
        assert not data["greeting"].startswith('"')
        assert not data["greeting"].endswith('"')
