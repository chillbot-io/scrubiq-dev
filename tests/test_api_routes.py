"""
API Routes Schema Tests - Comprehensive Coverage
================================================

Tests for chief_resident/api/routes/* - request/response schemas.

Key functionality tested:
- Request schemas (RedactRequest, RestoreRequest, ChatRequest)
- Response schemas (RedactResponse, RestoreResponse, ChatResponse)
- Schema validation

Run with: pytest tests/test_api_routes.py -v
"""

import pytest
from pydantic import ValidationError

from chief_resident.api.routes.schemas import (
    RedactRequest,
    RedactResponse,
    RestoreRequest,
    RestoreResponse,
    ChatRequest,
    ChatResponse,
    SpanInfo,
    ReviewInfo,
    TokenInfo,
    UploadResponse,
    UploadStatusResponse,
    ConversationCreate,
    ConversationResponse,
    MessageCreate,
)


# =============================================================================
# REDACT REQUEST TESTS
# =============================================================================

class TestRedactRequest:
    """Test RedactRequest schema."""

    def test_valid_request(self):
        """Should accept valid text."""
        req = RedactRequest(text="Patient John Smith has SSN 123-45-6789")
        assert req.text == "Patient John Smith has SSN 123-45-6789"

    def test_empty_text_allowed(self):
        """Should allow empty text."""
        req = RedactRequest(text="")
        assert req.text == ""

    def test_missing_text_raises(self):
        """Should raise error if text is missing."""
        with pytest.raises(ValidationError):
            RedactRequest()


# =============================================================================
# REDACT RESPONSE TESTS
# =============================================================================

class TestRedactResponse:
    """Test RedactResponse schema."""

    def test_valid_response(self):
        """Should accept valid response data."""
        resp = RedactResponse(
            redacted_text="Patient [NAME_1] has SSN [SSN_1]",
            normalized_input="Patient John Smith has SSN 123-45-6789",
            spans=[],
            tokens_created=["[NAME_1]", "[SSN_1]"],
            needs_review=[],
            processing_time_ms=50.0,
        )
        assert resp.redacted_text == "Patient [NAME_1] has SSN [SSN_1]"
        assert len(resp.tokens_created) == 2

    def test_with_spans(self):
        """Should accept response with spans."""
        span = SpanInfo(
            start=8,
            end=18,
            text="John Smith",
            entity_type="NAME",
            confidence=0.95,
            detector="transformer",
            token="[NAME_1]",
        )
        resp = RedactResponse(
            redacted_text="Patient [NAME_1]",
            normalized_input="Patient John Smith",
            spans=[span],
            tokens_created=["[NAME_1]"],
            needs_review=[],
            processing_time_ms=30.0,
        )
        assert len(resp.spans) == 1
        assert resp.spans[0].entity_type == "NAME"


# =============================================================================
# RESTORE REQUEST TESTS
# =============================================================================

class TestRestoreRequest:
    """Test RestoreRequest schema."""

    def test_valid_request(self):
        """Should accept valid restore request."""
        req = RestoreRequest(text="Patient [NAME_1]", mode="research")
        assert req.text == "Patient [NAME_1]"
        assert req.mode == "research"

    def test_default_mode(self):
        """Should have default mode of 'research'."""
        req = RestoreRequest(text="Test")
        assert req.mode == "research"

    def test_invalid_mode_raises(self):
        """Should reject invalid mode."""
        with pytest.raises(ValidationError):
            RestoreRequest(text="Test", mode="invalid_mode")

    def test_valid_modes(self):
        """Should accept all valid modes."""
        for mode in ["redacted", "safe_harbor", "research"]:
            req = RestoreRequest(text="Test", mode=mode)
            assert req.mode == mode


# =============================================================================
# RESTORE RESPONSE TESTS
# =============================================================================

class TestRestoreResponse:
    """Test RestoreResponse schema."""

    def test_valid_response(self):
        """Should accept valid restore response."""
        resp = RestoreResponse(
            restored_text="Patient John Smith",
            tokens_restored=["[NAME_1]"],
            unknown_tokens=[],
        )
        assert resp.restored_text == "Patient John Smith"
        assert len(resp.tokens_restored) == 1

    def test_with_unknown_tokens(self):
        """Should track unknown tokens."""
        resp = RestoreResponse(
            restored_text="Patient [NAME_1]",
            tokens_restored=[],
            unknown_tokens=["[NAME_1]"],
        )
        assert len(resp.unknown_tokens) == 1


# =============================================================================
# CHAT REQUEST TESTS
# =============================================================================

class TestChatRequest:
    """Test ChatRequest schema."""

    def test_valid_request(self):
        """Should accept valid chat request."""
        req = ChatRequest(text="Hello, how can you help?")
        assert req.text == "Hello, how can you help?"

    def test_default_model(self):
        """Should have default model."""
        req = ChatRequest(text="Hello")
        assert req.model is not None

    def test_with_custom_model(self):
        """Should accept custom model."""
        req = ChatRequest(text="Hello", model="claude-opus-4-5-20251101")
        assert req.model == "claude-opus-4-5-20251101"

    def test_with_provider(self):
        """Should accept provider."""
        req = ChatRequest(text="Hello", provider="anthropic")
        assert req.provider == "anthropic"

    def test_with_conversation_id(self):
        """Should accept conversation ID."""
        req = ChatRequest(text="Hello", conversation_id="conv-123")
        assert req.conversation_id == "conv-123"

    def test_with_file_ids(self):
        """Should accept file IDs."""
        req = ChatRequest(text="What's in this?", file_ids=["job-1", "job-2"])
        assert len(req.file_ids) == 2


# =============================================================================
# CHAT RESPONSE TESTS
# =============================================================================

class TestChatResponse:
    """Test ChatResponse schema."""

    def test_valid_response(self):
        """Should accept valid chat response."""
        resp = ChatResponse(
            user_redacted="[NAME_1] needs help",
            user_normalized="John needs help",
            assistant_redacted="I can help [NAME_1]",
            assistant_restored="I can help John",
            model="claude-sonnet-4",
            provider="anthropic",
            tokens_used=100,
            latency_ms=500.0,
            spans=[],
            conversation_id="conv-123",
        )
        assert resp.model == "claude-sonnet-4"
        assert resp.tokens_used == 100

    def test_with_error(self):
        """Should accept response with error."""
        resp = ChatResponse(
            user_redacted="Test",
            user_normalized="Test",
            assistant_redacted="",
            assistant_restored="",
            model="claude-sonnet-4",
            provider="anthropic",
            tokens_used=0,
            latency_ms=0.0,
            spans=[],
            error="LLM not available",
        )
        assert resp.error == "LLM not available"


# =============================================================================
# SPAN INFO TESTS
# =============================================================================

class TestSpanInfo:
    """Test SpanInfo schema."""

    def test_valid_span(self):
        """Should accept valid span info."""
        span = SpanInfo(
            start=0,
            end=10,
            text="John Smith",
            entity_type="NAME",
            confidence=0.95,
            detector="transformer",
            token="[NAME_1]",
        )
        assert span.start == 0
        assert span.end == 10
        assert span.entity_type == "NAME"

    def test_span_without_token(self):
        """Should allow span without token."""
        span = SpanInfo(
            start=0,
            end=10,
            text="John Smith",
            entity_type="NAME",
            confidence=0.95,
            detector="transformer",
            token=None,
        )
        assert span.token is None

    def test_confidence_bounds(self):
        """Should validate confidence bounds."""
        # Valid confidence
        span = SpanInfo(
            start=0, end=10, text="test", entity_type="NAME",
            confidence=0.5, detector="test"
        )
        assert span.confidence == 0.5

        # Invalid confidence > 1
        with pytest.raises(ValidationError):
            SpanInfo(
                start=0, end=10, text="test", entity_type="NAME",
                confidence=1.5, detector="test"
            )

        # Invalid confidence < 0
        with pytest.raises(ValidationError):
            SpanInfo(
                start=0, end=10, text="test", entity_type="NAME",
                confidence=-0.1, detector="test"
            )


# =============================================================================
# REVIEW INFO TESTS
# =============================================================================

class TestReviewInfo:
    """Test ReviewInfo schema."""

    def test_valid_review(self):
        """Should accept valid review info."""
        review = ReviewInfo(
            id="review-123",
            token="[NAME_1]",
            type="NAME",
            confidence=0.6,
            reason="Low confidence detection",
            context_redacted="Patient [NAME_1] was seen",
            suggested="Keep",
        )
        assert review.confidence == 0.6
        assert review.reason == "Low confidence detection"

    def test_missing_required_fields(self):
        """Should require all fields."""
        with pytest.raises(ValidationError):
            ReviewInfo(
                token="[NAME_1]",
                confidence=0.6,
            )


# =============================================================================
# TOKEN INFO TESTS
# =============================================================================

class TestTokenInfo:
    """Test TokenInfo schema."""

    def test_valid_token_info(self):
        """Should accept valid token info."""
        token = TokenInfo(
            token="[NAME_1]",
            type="NAME",
            safe_harbor="[REDACTED]",
        )
        assert token.token == "[NAME_1]"
        assert token.type == "NAME"
        assert token.safe_harbor == "[REDACTED]"


# =============================================================================
# UPLOAD SCHEMAS TESTS
# =============================================================================

class TestUploadSchemas:
    """Test upload-related schemas."""

    def test_upload_response(self):
        """Should accept valid upload response."""
        resp = UploadResponse(
            job_id="job-123",
            filename="document.pdf",
            status="queued",
        )
        assert resp.job_id == "job-123"

    def test_upload_status_response(self):
        """Should accept valid upload status."""
        resp = UploadStatusResponse(
            job_id="job-123",
            filename="document.pdf",
            status="processing",
            progress=0.5,
            pages_total=10,
            pages_processed=5,
        )
        assert resp.progress == 0.5
        assert resp.pages_processed == 5


# =============================================================================
# CONVERSATION SCHEMAS TESTS
# =============================================================================

class TestConversationSchemas:
    """Test conversation-related schemas."""

    def test_conversation_create(self):
        """Should accept valid create request."""
        conv = ConversationCreate(title="New Chat")
        assert conv.title == "New Chat"

    def test_conversation_create_no_title(self):
        """Should allow no title."""
        conv = ConversationCreate()
        assert conv.title is None

    def test_conversation_response(self):
        """Should accept valid response."""
        resp = ConversationResponse(
            id="conv-123",
            title="Test Chat",
            created_at="2024-01-01T00:00:00Z",
            updated_at="2024-01-01T00:00:00Z",
            message_count=5,
        )
        assert resp.message_count == 5

    def test_message_create(self):
        """Should accept valid message create."""
        msg = MessageCreate(
            role="user",
            content="Hello!",
        )
        assert msg.role == "user"
        assert msg.content == "Hello!"

    def test_message_invalid_role(self):
        """Should reject invalid role."""
        with pytest.raises(ValidationError):
            MessageCreate(
                role="invalid",
                content="Hello",
            )
