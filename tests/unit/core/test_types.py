"""
Chief Resident - Types Unit Tests
==================================

Tests for core data types and validation.
"""

import pytest
from datetime import datetime


class TestTierEnum:
    """Tests for Tier enum."""
    
    def test_tier_values(self):
        """Tier values should be 1, 2, 3."""
        from chief_resident.types import Tier
        
        assert Tier.ML == 1
        assert Tier.PATTERN == 2
        assert Tier.CHECKSUM == 3
    
    def test_tier_ordering(self):
        """Tiers should be orderable (higher = more authoritative)."""
        from chief_resident.types import Tier
        
        assert Tier.CHECKSUM > Tier.PATTERN > Tier.ML
    
    def test_tier_from_value_valid(self):
        """from_value should convert valid integers."""
        from chief_resident.types import Tier
        
        assert Tier.from_value(1) == Tier.ML
        assert Tier.from_value(2) == Tier.PATTERN
        assert Tier.from_value(3) == Tier.CHECKSUM
    
    def test_tier_from_value_invalid(self):
        """from_value should raise for invalid values."""
        from chief_resident.types import Tier
        
        with pytest.raises(ValueError, match="Invalid Tier value"):
            Tier.from_value(0)
        
        with pytest.raises(ValueError, match="Invalid Tier value"):
            Tier.from_value(4)
        
        with pytest.raises(ValueError, match="Invalid Tier value"):
            Tier.from_value(-1)


class TestPrivacyMode:
    """Tests for PrivacyMode enum."""
    
    def test_privacy_mode_values(self):
        """PrivacyMode should have correct values."""
        from chief_resident.types import PrivacyMode
        
        assert PrivacyMode.REDACTED.value == "redacted"
        assert PrivacyMode.SAFE_HARBOR.value == "safe_harbor"
        assert PrivacyMode.RESEARCH.value == "research"


class TestReviewReason:
    """Tests for ReviewReason enum."""
    
    def test_review_reason_values(self):
        """ReviewReason should have expected values."""
        from chief_resident.types import ReviewReason
        
        assert ReviewReason.LOW_CONFIDENCE.value == "low_confidence"
        assert ReviewReason.AMBIGUOUS_CONTEXT.value == "ambiguous_context"
        assert ReviewReason.ML_ONLY.value == "ml_only"


class TestAuditEventType:
    """Tests for AuditEventType enum."""
    
    def test_audit_event_types(self):
        """AuditEventType should have expected values."""
        from chief_resident.types import AuditEventType
        
        expected = [
            "SESSION_START", "SESSION_END", "SESSION_UNLOCK", "SESSION_LOCK",
            "PHI_DETECTED", "PHI_REDACTED", "PHI_RESTORED",
            "REVIEW_APPROVED", "REVIEW_REJECTED", "ERROR",
        ]
        
        for event in expected:
            assert hasattr(AuditEventType, event)


class TestSpan:
    """Tests for Span dataclass."""
    
    def test_span_creation(self):
        """Span should be creatable with valid parameters."""
        from chief_resident.types import Span, Tier
        
        span = Span(
            start=0,
            end=10,
            text="John Smith",
            entity_type="NAME",
            confidence=0.95,
            detector="pattern",
            tier=Tier.PATTERN,
        )
        
        assert span.start == 0
        assert span.end == 10
        assert span.text == "John Smith"
        assert span.entity_type == "NAME"
        assert span.confidence == 0.95
        assert span.detector == "pattern"
        assert span.tier == Tier.PATTERN
    
    def test_span_validation_negative_start(self):
        """Span should reject negative start."""
        from chief_resident.types import Span, Tier
        
        with pytest.raises(ValueError, match="cannot be negative"):
            Span(
                start=-1,
                end=10,
                text="test text!",
                entity_type="NAME",
                confidence=0.9,
                detector="test",
                tier=Tier.ML,
            )
    
    def test_span_validation_start_ge_end(self):
        """Span should reject start >= end."""
        from chief_resident.types import Span, Tier
        
        with pytest.raises(ValueError, match="start=.* >= end"):
            Span(
                start=10,
                end=10,
                text="",
                entity_type="NAME",
                confidence=0.9,
                detector="test",
                tier=Tier.ML,
            )
        
        with pytest.raises(ValueError, match="start=.* >= end"):
            Span(
                start=15,
                end=10,
                text="tests",
                entity_type="NAME",
                confidence=0.9,
                detector="test",
                tier=Tier.ML,
            )
    
    def test_span_validation_confidence_range(self):
        """Span should reject confidence outside [0, 1]."""
        from chief_resident.types import Span, Tier
        
        with pytest.raises(ValueError, match="Invalid confidence"):
            Span(
                start=0,
                end=4,
                text="test",
                entity_type="NAME",
                confidence=1.5,
                detector="test",
                tier=Tier.ML,
            )
        
        with pytest.raises(ValueError, match="Invalid confidence"):
            Span(
                start=0,
                end=4,
                text="test",
                entity_type="NAME",
                confidence=-0.1,
                detector="test",
                tier=Tier.ML,
            )
    
    def test_span_validation_text_length_mismatch(self):
        """Span should reject text length mismatch with span."""
        from chief_resident.types import Span, Tier
        
        with pytest.raises(ValueError, match="text length .* != span length"):
            Span(
                start=0,
                end=10,
                text="short",  # 5 chars, not 10
                entity_type="NAME",
                confidence=0.9,
                detector="test",
                tier=Tier.ML,
            )
    
    def test_span_tier_conversion_from_int(self):
        """Span should convert int tier to Tier enum."""
        from chief_resident.types import Span, Tier
        
        span = Span(
            start=0,
            end=4,
            text="test",
            entity_type="NAME",
            confidence=0.9,
            detector="test",
            tier=2,  # int, not Tier
        )
        
        assert span.tier == Tier.PATTERN
        assert isinstance(span.tier, Tier)
    
    def test_span_overlaps(self):
        """overlaps method should detect span overlap."""
        from chief_resident.types import Span, Tier
        
        span1 = Span(start=0, end=10, text="0123456789", entity_type="NAME",
                     confidence=0.9, detector="test", tier=Tier.ML)
        span2 = Span(start=5, end=15, text="5678901234", entity_type="NAME",
                     confidence=0.9, detector="test", tier=Tier.ML)
        span3 = Span(start=15, end=20, text="56789", entity_type="NAME",
                     confidence=0.9, detector="test", tier=Tier.ML)
        
        assert span1.overlaps(span2)
        assert span2.overlaps(span1)
        assert not span1.overlaps(span3)
        assert not span3.overlaps(span1)
    
    def test_span_overlaps_adjacent(self):
        """Adjacent spans should not overlap."""
        from chief_resident.types import Span, Tier
        
        span1 = Span(start=0, end=10, text="0123456789", entity_type="NAME",
                     confidence=0.9, detector="test", tier=Tier.ML)
        span2 = Span(start=10, end=20, text="0123456789", entity_type="NAME",
                     confidence=0.9, detector="test", tier=Tier.ML)
        
        assert not span1.overlaps(span2)
    
    def test_span_len(self):
        """Span length should be end - start."""
        from chief_resident.types import Span, Tier
        
        span = Span(start=5, end=15, text="0123456789", entity_type="NAME",
                    confidence=0.9, detector="test", tier=Tier.ML)
        
        assert len(span) == 10
    
    def test_span_optional_fields(self):
        """Span optional fields should have defaults."""
        from chief_resident.types import Span, Tier
        
        span = Span(start=0, end=4, text="test", entity_type="NAME",
                    confidence=0.9, detector="test", tier=Tier.ML)
        
        assert span.safe_harbor_value is None
        assert span.needs_review is False
        assert span.review_reason is None
        assert span.token is None
        assert span.coref_anchor_value is None


class TestTokenEntry:
    """Tests for TokenEntry dataclass."""
    
    def test_token_entry_creation(self):
        """TokenEntry should be creatable with valid parameters."""
        from chief_resident.types import TokenEntry
        
        entry = TokenEntry(
            token="[NAME_1]",
            entity_type="NAME",
            original_value="John Smith",
            safe_harbor_value="[REDACTED]",
            session_id="session_123",
        )
        
        assert entry.token == "[NAME_1]"
        assert entry.entity_type == "NAME"
        assert entry.original_value == "John Smith"
        assert entry.safe_harbor_value == "[REDACTED]"
        assert isinstance(entry.created_at, datetime)


class TestAuditEntry:
    """Tests for AuditEntry dataclass."""
    
    def test_audit_entry_creation(self):
        """AuditEntry should be creatable."""
        from chief_resident.types import AuditEntry, AuditEventType
        
        entry = AuditEntry(
            sequence=1,
            event_type=AuditEventType.PHI_DETECTED,
            timestamp=datetime.now(),
            session_id="session_123",
            data={"count": 5},
            prev_hash="GENESIS",
            entry_hash="abc123",
        )
        
        assert entry.sequence == 1
        assert entry.event_type == AuditEventType.PHI_DETECTED


class TestReviewItem:
    """Tests for ReviewItem dataclass."""
    
    def test_review_item_creation(self):
        """ReviewItem should be creatable without PHI text."""
        from chief_resident.types import ReviewItem, ReviewReason
        
        item = ReviewItem(
            id="review_1",
            token="[NAME_1]",
            entity_type="NAME",
            confidence=0.6,
            reason=ReviewReason.LOW_CONFIDENCE,
            context="Patient [NAME_1] presents with symptoms.",
            suggested_action="confirm",
        )
        
        assert item.token == "[NAME_1]"
        assert item.decision is None
        assert item.decided_at is None


class TestUploadResult:
    """Tests for UploadResult dataclass."""
    
    def test_upload_result_creation(self):
        """UploadResult should be creatable."""
        from chief_resident.types import UploadResult
        
        result = UploadResult(
            job_id="job_123",
            filename="test.pdf",
            original_text="Patient data",
            redacted_text="[REDACTED] data",
            spans=[],
        )
        
        assert result.job_id == "job_123"
        assert result.pages == 1  # default
        assert result.processing_time_ms == 0.0  # default


class TestKnownEntityTypes:
    """Tests for entity type validation."""
    
    def test_known_types_exists(self):
        """KNOWN_ENTITY_TYPES should exist and be non-empty."""
        from chief_resident.types import KNOWN_ENTITY_TYPES
        
        assert len(KNOWN_ENTITY_TYPES) > 50  # Should have many types
    
    def test_common_types_included(self):
        """Common PHI types should be in known types."""
        from chief_resident.types import KNOWN_ENTITY_TYPES
        
        common_types = [
            "NAME", "NAME_PATIENT", "NAME_PROVIDER",
            "SSN", "MRN", "NPI", "DEA",
            "DATE", "DATE_DOB",
            "PHONE", "EMAIL", "FAX",
            "ADDRESS", "ZIP",
            "CREDIT_CARD",
        ]
        
        for t in common_types:
            assert t in KNOWN_ENTITY_TYPES, f"{t} should be a known type"
    
    def test_validate_entity_type_known(self):
        """validate_entity_type should return True for known types."""
        from chief_resident.types import validate_entity_type
        
        assert validate_entity_type("NAME") is True
        assert validate_entity_type("SSN") is True
        assert validate_entity_type("PHONE") is True
    
    def test_validate_entity_type_unknown(self):
        """validate_entity_type should return False for unknown types."""
        from chief_resident.types import validate_entity_type
        
        assert validate_entity_type("UNKNOWN_XYZ") is False
        assert validate_entity_type("FAKE_TYPE") is False
    
    def test_span_with_unknown_type_warns(self):
        """Span with unknown type should log warning but not fail."""
        from chief_resident.types import Span, Tier
        import logging
        
        # Should not raise, but should warn
        span = Span(
            start=0,
            end=4,
            text="test",
            entity_type="TOTALLY_UNKNOWN_TYPE",
            confidence=0.9,
            detector="test",
            tier=Tier.ML,
        )
        
        assert span.entity_type == "TOTALLY_UNKNOWN_TYPE"


class TestEdgeCases:
    """Edge case tests for types."""
    
    def test_span_minimum_length(self):
        """Span should work with length 1."""
        from chief_resident.types import Span, Tier
        
        span = Span(
            start=0,
            end=1,
            text="a",
            entity_type="NAME",
            confidence=0.5,
            detector="test",
            tier=Tier.ML,
        )
        
        assert len(span) == 1
    
    def test_span_confidence_boundaries(self):
        """Span should accept confidence at exact boundaries."""
        from chief_resident.types import Span, Tier
        
        # Exactly 0
        span0 = Span(start=0, end=1, text="a", entity_type="NAME",
                     confidence=0.0, detector="test", tier=Tier.ML)
        assert span0.confidence == 0.0
        
        # Exactly 1
        span1 = Span(start=0, end=1, text="a", entity_type="NAME",
                     confidence=1.0, detector="test", tier=Tier.ML)
        assert span1.confidence == 1.0
    
    def test_span_all_tiers(self):
        """Span should accept all tier values."""
        from chief_resident.types import Span, Tier
        
        for tier in [Tier.ML, Tier.PATTERN, Tier.CHECKSUM]:
            span = Span(start=0, end=1, text="a", entity_type="NAME",
                        confidence=0.5, detector="test", tier=tier)
            assert span.tier == tier
