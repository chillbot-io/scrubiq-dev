"""Tests for api/routes/reviews.py - review and audit routes.

Requires: fastapi, httpx (for TestClient)
If tests fail with ImportError, install: pip install fastapi httpx
"""

import pytest
from unittest.mock import MagicMock

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from chief_resident.api.routes.reviews import router
from chief_resident.api.routes.schemas import ReviewItem, AuditEntry, AuditVerifyResponse


@pytest.fixture
def mock_chief_resident():
    """Create a mock ChiefResident."""
    cr = MagicMock()
    cr.get_pending_reviews.return_value = []
    cr.approve_review.return_value = True
    cr.reject_review.return_value = True
    cr.get_audit_entries.return_value = []
    cr.verify_audit_chain.return_value = (True, None)
    return cr


@pytest.fixture
def app(mock_chief_resident):
    """Create test FastAPI app with reviews router."""
    app = FastAPI()
    app.include_router(router)

    # Override the dependency
    from chief_resident.api.dependencies import require_unlocked
    app.dependency_overrides[require_unlocked] = lambda: mock_chief_resident

    return app


@pytest.fixture
def client(app):
    """Create test client."""
    return TestClient(app)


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
                "event": "VAULT_UNLOCK",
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
        assert data[0]["event"] == "VAULT_UNLOCK"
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
            event="VAULT_UNLOCK",
            timestamp="2024-01-15T10:30:00Z",
            data={"ip": "127.0.0.1"},
        )
        assert entry.sequence == 1
        assert entry.event == "VAULT_UNLOCK"

    def test_audit_verify_response_schema(self):
        """AuditVerifyResponse should accept valid data."""
        resp = AuditVerifyResponse(valid=True, error=None)
        assert resp.valid is True

        resp_error = AuditVerifyResponse(valid=False, error="Chain broken")
        assert resp_error.valid is False
        assert resp_error.error == "Chain broken"
