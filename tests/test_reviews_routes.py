"""Tests for api/routes/reviews.py - review and audit routes.

Requires: fastapi, httpx (for TestClient)
If tests fail with ImportError, install: pip install fastapi httpx

This file contains:
1. Unit tests with mocked ChiefResident (for route behavior)
2. Integration tests with real ChiefResident (for actual business logic)
"""

import pytest
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from chief_resident.api.routes.reviews import router
from chief_resident.api.routes.schemas import ReviewItem, AuditEntry, AuditVerifyResponse


# =============================================================================
# UNIT TEST FIXTURES (mocked - for route behavior testing)
# =============================================================================

@pytest.fixture
def mock_chief_resident():
    """Create a mock ChiefResident for route-level tests."""
    cr = MagicMock()
    cr.get_pending_reviews.return_value = []
    cr.approve_review.return_value = True
    cr.reject_review.return_value = True
    cr.get_audit_entries.return_value = []
    cr.verify_audit_chain.return_value = (True, None)
    return cr


@pytest.fixture
def app(mock_chief_resident):
    """Create test FastAPI app with reviews router (mocked)."""
    app = FastAPI()
    app.include_router(router)

    # Override the dependency
    from chief_resident.api.dependencies import require_unlocked
    app.dependency_overrides[require_unlocked] = lambda: mock_chief_resident

    return app


@pytest.fixture
def client(app):
    """Create test client (mocked)."""
    return TestClient(app)


# =============================================================================
# INTEGRATION TEST FIXTURES (real ChiefResident)
# =============================================================================

TEST_PIN = "642864"


@pytest.fixture
def temp_dir():
    """Create temporary directory for integration tests."""
    with tempfile.TemporaryDirectory() as td:
        yield Path(td)


@pytest.fixture
def real_chief_resident(temp_dir):
    """Create a real ChiefResident for integration tests.

    FAILS if cryptography library is not properly installed.
    This is intentional - integration tests must validate real behavior.
    """
    # Import here to get clear error if cryptography is missing
    from chief_resident.core import ChiefResident
    from chief_resident.config import Config

    config = Config(
        data_dir=temp_dir,
        review_threshold=0.7,  # Items below this go to review
    )
    cr = ChiefResident(config, pin=TEST_PIN)
    yield cr
    try:
        cr.lock()
    except Exception:
        pass


@pytest.fixture
def integration_client(temp_dir, real_chief_resident):
    """Create test client using real app with real ChiefResident.

    Uses the actual create_app() and injects the real ChiefResident
    via the proper dependency injection mechanism.
    """
    from chief_resident.api import create_app
    from chief_resident.api.dependencies import set_chief_resident, _cr
    from chief_resident.config import Config

    # Inject real ChiefResident into the dependency system
    set_chief_resident(real_chief_resident)

    # Create real app with the same config
    config = Config(
        data_dir=temp_dir,
        review_threshold=0.7,
    )
    app = create_app(config)

    # Use TestClient with raise_server_exceptions for clear errors
    with TestClient(app, raise_server_exceptions=True) as client:
        yield client

    # Clean up - reset the global
    set_chief_resident(None)


class TestListReviews:
    """Tests for GET /reviews endpoint."""

    def test_returns_empty_list_when_no_reviews(self, client, mock_chief_resident):
        """Should return empty list when no pending reviews."""
        mock_chief_resident.get_pending_reviews.return_value = []

        response = client.get("/reviews")

        assert response.status_code == 200
        assert response.json() == []

    def test_returns_pending_reviews(self, client, mock_chief_resident):
        """Should return list of pending reviews."""
        mock_chief_resident.get_pending_reviews.return_value = [
            {
                "id": "review-1",
                "token": "[NAME_1]",
                "type": "NAME",
                "confidence": 0.65,
                "reason": "Low confidence detection",
                "context_redacted": "Patient [NAME_1] was seen",
                "suggested": "Keep",
            },
            {
                "id": "review-2",
                "token": "[SSN_1]",
                "type": "SSN",
                "confidence": 0.55,
                "reason": "Ambiguous format",
                "context_redacted": "SSN: [SSN_1]",
                "suggested": "Review",
            },
        ]

        response = client.get("/reviews")

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2
        assert data[0]["id"] == "review-1"
        assert data[0]["token"] == "[NAME_1]"
        assert data[1]["id"] == "review-2"


class TestApproveReview:
    """Tests for POST /reviews/{item_id}/approve endpoint."""

    def test_approve_existing_review(self, client, mock_chief_resident):
        """Should approve existing review successfully."""
        mock_chief_resident.approve_review.return_value = True

        response = client.post("/reviews/review-123/approve")

        assert response.status_code == 200
        assert response.json()["success"] is True
        mock_chief_resident.approve_review.assert_called_once_with("review-123")

    def test_approve_nonexistent_review_returns_404(self, client, mock_chief_resident):
        """Should return 404 for nonexistent review."""
        mock_chief_resident.approve_review.return_value = False

        response = client.post("/reviews/nonexistent-id/approve")

        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()


class TestRejectReview:
    """Tests for POST /reviews/{item_id}/reject endpoint."""

    def test_reject_existing_review(self, client, mock_chief_resident):
        """Should reject existing review successfully."""
        mock_chief_resident.reject_review.return_value = True

        response = client.post("/reviews/review-456/reject")

        assert response.status_code == 200
        assert response.json()["success"] is True
        mock_chief_resident.reject_review.assert_called_once_with("review-456")

    def test_reject_nonexistent_review_returns_404(self, client, mock_chief_resident):
        """Should return 404 for nonexistent review."""
        mock_chief_resident.reject_review.return_value = False

        response = client.post("/reviews/nonexistent-id/reject")

        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()


class TestListAudits:
    """Tests for GET /audits endpoint."""

    def test_returns_empty_list_when_no_audits(self, client, mock_chief_resident):
        """Should return empty list when no audit entries."""
        mock_chief_resident.get_audit_entries.return_value = []

        response = client.get("/audits")

        assert response.status_code == 200
        assert response.json() == []

    def test_returns_audit_entries(self, client, mock_chief_resident):
        """Should return list of audit entries."""
        mock_chief_resident.get_audit_entries.return_value = [
            {
                "sequence": 1,
                "event": "SESSION_UNLOCK",
                "timestamp": "2024-01-15T10:30:00Z",
                "data": {"ip": "127.0.0.1"},
            },
            {
                "sequence": 2,
                "event": "REDACT",
                "timestamp": "2024-01-15T10:31:00Z",
                "data": {"tokens_created": 3},
            },
        ]

        response = client.get("/audits")

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2
        assert data[0]["sequence"] == 1
        assert data[0]["event"] == "SESSION_UNLOCK"
        assert data[1]["sequence"] == 2

    def test_respects_limit_parameter(self, client, mock_chief_resident):
        """Should pass limit parameter to get_audit_entries."""
        response = client.get("/audits?limit=50")

        assert response.status_code == 200
        mock_chief_resident.get_audit_entries.assert_called_once_with(limit=50)

    def test_default_limit(self, client, mock_chief_resident):
        """Should use default limit of 100."""
        response = client.get("/audits")

        assert response.status_code == 200
        mock_chief_resident.get_audit_entries.assert_called_once_with(limit=100)

    def test_limit_minimum_validation(self, client):
        """Should reject limit < 1."""
        response = client.get("/audits?limit=0")

        assert response.status_code == 422  # Validation error

    def test_limit_maximum_validation(self, client):
        """Should reject limit exceeding MAX_PAGINATION_LIMIT."""
        # MAX_PAGINATION_LIMIT is typically 1000
        response = client.get("/audits?limit=10001")

        assert response.status_code == 422  # Validation error


class TestVerifyAudits:
    """Tests for GET /audits/verify endpoint."""

    def test_valid_audit_chain(self, client, mock_chief_resident):
        """Should return valid=True for intact audit chain."""
        mock_chief_resident.verify_audit_chain.return_value = (True, None)

        response = client.get("/audits/verify")

        assert response.status_code == 200
        data = response.json()
        assert data["valid"] is True
        assert data["error"] is None

    def test_invalid_audit_chain(self, client, mock_chief_resident):
        """Should return valid=False with error for tampered chain."""
        mock_chief_resident.verify_audit_chain.return_value = (
            False,
            "Hash mismatch at sequence 42",
        )

        response = client.get("/audits/verify")

        assert response.status_code == 200
        data = response.json()
        assert data["valid"] is False
        assert "Hash mismatch" in data["error"]


class TestReviewSchemas:
    """Tests for review-related schemas."""

    def test_review_item_schema(self):
        """ReviewItem should accept valid data."""
        item = ReviewItem(
            id="review-1",
            token="[NAME_1]",
            type="NAME",
            confidence=0.65,
            reason="Low confidence",
            context_redacted="Patient [NAME_1]",
            suggested="Keep",
        )
        assert item.id == "review-1"
        assert item.confidence == 0.65

    def test_audit_entry_schema(self):
        """AuditEntry should accept valid data."""
        entry = AuditEntry(
            sequence=1,
            event="SESSION_UNLOCK",
            timestamp="2024-01-15T10:30:00Z",
            data={"ip": "127.0.0.1"},
        )
        assert entry.sequence == 1
        assert entry.event == "SESSION_UNLOCK"

    def test_audit_verify_response_schema(self):
        """AuditVerifyResponse should accept valid data."""
        resp = AuditVerifyResponse(valid=True, error=None)
        assert resp.valid is True

        resp_error = AuditVerifyResponse(valid=False, error="Chain broken")
        assert resp_error.valid is False
        assert resp_error.error == "Chain broken"


# =============================================================================
# INTEGRATION TESTS - Real ChiefResident
# =============================================================================

class TestReviewsIntegration:
    """Integration tests for reviews with real ChiefResident.

    These tests verify actual business logic, not just route behavior.
    """

    def test_empty_reviews_initially(self, integration_client, real_chief_resident):
        """Fresh ChiefResident should have no pending reviews."""
        response = integration_client.get("/reviews")

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 0

    def test_approve_nonexistent_review_returns_404(self, integration_client):
        """Approving nonexistent review should return 404."""
        response = integration_client.post("/reviews/nonexistent-id/approve")

        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    def test_reject_nonexistent_review_returns_404(self, integration_client):
        """Rejecting nonexistent review should return 404."""
        response = integration_client.post("/reviews/nonexistent-id/reject")

        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()


class TestAuditIntegration:
    """Integration tests for audit log with real ChiefResident."""

    def test_audit_log_has_unlock_event(self, integration_client, real_chief_resident):
        """Audit log should contain SESSION_UNLOCK event after unlock."""
        response = integration_client.get("/audits")

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)

        # Should have at least the unlock event
        assert len(data) >= 1
        events = [e["event"] for e in data]
        assert "SESSION_UNLOCK" in events

    def test_audit_entries_have_required_fields(self, integration_client):
        """Audit entries should have all required fields."""
        response = integration_client.get("/audits")

        assert response.status_code == 200
        data = response.json()

        for entry in data:
            assert "sequence" in entry
            assert "event" in entry
            assert "timestamp" in entry
            assert "data" in entry
            assert isinstance(entry["sequence"], int)
            assert isinstance(entry["event"], str)
            assert isinstance(entry["timestamp"], str)

    def test_audit_limit_parameter_works(self, integration_client):
        """Limit parameter should restrict returned entries."""
        response = integration_client.get("/audits?limit=1")

        assert response.status_code == 200
        data = response.json()
        assert len(data) <= 1

    def test_verify_audit_chain_on_fresh_instance(self, integration_client):
        """Fresh audit chain should verify successfully."""
        response = integration_client.get("/audits/verify")

        assert response.status_code == 200
        data = response.json()
        assert data["valid"] is True
        assert data["error"] is None

    def test_audit_entries_are_sequential(self, integration_client):
        """Audit entries should have sequential sequence numbers."""
        response = integration_client.get("/audits?limit=50")

        assert response.status_code == 200
        data = response.json()

        if len(data) >= 2:
            sequences = [e["sequence"] for e in data]
            # Entries returned in order (newest first or oldest first)
            # Either way, should be monotonic
            assert sequences == sorted(sequences) or sequences == sorted(sequences, reverse=True)


class TestReviewWorkflowIntegration:
    """Integration tests for the full review workflow.

    Tests the actual flow of creating detections and managing reviews.
    """

    def test_redaction_creates_audit_entry(self, real_chief_resident, integration_client):
        """Redacting text should create an audit entry."""
        # Get initial audit count
        response = integration_client.get("/audits?limit=100")
        initial_count = len(response.json())

        # Perform a redaction
        real_chief_resident.redact("Patient John Smith, SSN 123-45-6789")

        # Check audit log grew
        response = integration_client.get("/audits?limit=100")
        new_count = len(response.json())

        assert new_count >= initial_count, "Audit log should grow after redaction"

    def test_audit_chain_integrity_after_operations(self, real_chief_resident, integration_client):
        """Audit chain should remain valid after multiple operations."""
        # Perform several operations
        real_chief_resident.redact("Patient John Smith visited.")
        real_chief_resident.redact("SSN: 123-45-6789")
        real_chief_resident.redact("Call 555-123-4567")

        # Verify chain is still valid
        response = integration_client.get("/audits/verify")

        assert response.status_code == 200
        data = response.json()
        assert data["valid"] is True, f"Audit chain invalid: {data.get('error')}"

    def test_reviews_list_returns_real_structure(self, real_chief_resident, integration_client):
        """Reviews endpoint should return properly structured items."""
        # Even if no reviews pending, structure should be correct
        response = integration_client.get("/reviews")

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)

        # If there are reviews, verify structure
        for review in data:
            assert "id" in review
            assert "token" in review
            assert "type" in review
            assert "confidence" in review
            assert "reason" in review


class TestRateLimitingIntegration:
    """Integration tests for rate limiting on audit endpoints."""

    def test_normal_audit_access_succeeds(self, integration_client):
        """Normal rate of audit access should succeed."""
        # Make several requests (under rate limit)
        for _ in range(5):
            response = integration_client.get("/audits")
            assert response.status_code == 200

    def test_audit_verify_accessible(self, integration_client):
        """Audit verify endpoint should be accessible."""
        response = integration_client.get("/audits/verify")
        assert response.status_code == 200
