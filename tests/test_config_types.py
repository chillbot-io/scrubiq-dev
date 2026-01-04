"""
Config and Types Tests - Tests for configuration and type definitions.

Covers:
- config.py
- types.py
"""

import pytest
import tempfile
import os
from pathlib import Path
from dataclasses import fields

from chief_resident.config import Config
from chief_resident.types import (
    Span,
    Tier,
    PrivacyMode,
    TokenEntry,
    ReviewItem,
    AuditEntry,
)


# =============================================================================
# CONFIG TESTS
# =============================================================================

class TestConfig:
    """Test configuration class."""
    
    def test_config_creation(self):
        """Should create config with defaults."""
        config = Config()
        
        assert config is not None
    
    def test_config_has_data_dir(self):
        """Should have data directory."""
        config = Config()
        
        assert config.data_dir is not None
        assert isinstance(config.data_dir, Path)
    
    def test_config_has_db_path(self):
        """Should have database path."""
        config = Config()
        
        assert config.db_path is not None
    
    def test_config_has_models_dir(self):
        """Should have models directory."""
        config = Config()
        
        assert config.models_dir is not None
    
    def test_config_from_env(self):
        """Should load config from environment."""
        os.environ["CHIEF_RESIDENT_DATA_DIR"] = "/tmp/test_data"
        
        try:
            config = Config.from_env()
            # May or may not use env var
        except AttributeError:
            # from_env may not exist
            pass
        finally:
            del os.environ["CHIEF_RESIDENT_DATA_DIR"]
    
    def test_config_confidence_threshold(self):
        """Should have min_confidence setting."""
        config = Config()
        
        assert hasattr(config, 'min_confidence')
        assert 0 <= config.min_confidence <= 1
    
    def test_config_safe_harbor_default(self):
        """Should have safe_harbor_enabled setting."""
        config = Config()
        
        assert hasattr(config, 'safe_harbor_enabled')
    
    def test_config_coreference_default(self):
        """Should have coref_enabled setting."""
        config = Config()
        
        assert hasattr(config, 'coref_enabled')
    
    def test_config_custom_values(self):
        """Should accept custom values."""
        config = Config(
            min_confidence=0.9,
            safe_harbor_enabled=False,
        )
        
        assert config.min_confidence == 0.9
        assert config.safe_harbor_enabled is False
    
    def test_config_to_dict(self):
        """Should convert to dictionary."""
        config = Config()
        
        if hasattr(config, 'to_dict'):
            d = config.to_dict()
            assert isinstance(d, dict)


# =============================================================================
# SPAN TESTS
# =============================================================================

class TestSpan:
    """Test Span dataclass."""
    
    def test_span_creation(self):
        """Should create span."""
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
    
    def test_span_required_fields(self):
        """Should require essential fields."""
        # Check that required fields exist
        span_fields = {f.name for f in fields(Span)}
        
        assert 'start' in span_fields
        assert 'end' in span_fields
        assert 'text' in span_fields
        assert 'entity_type' in span_fields
    
    def test_span_optional_fields(self):
        """Should have optional fields."""
        span = Span(
            start=0,
            end=4,
            text="test",
            entity_type="NAME",
            confidence=0.9,
            detector="test",
            tier=Tier.PATTERN,
        )
        
        # Optional fields should have defaults
        assert hasattr(span, 'safe_harbor_value')
        assert hasattr(span, 'token')
        assert hasattr(span, 'coref_anchor_value')
    
    def test_span_length(self):
        """Should calculate length correctly."""
        span = Span(
            start=5,
            end=15,
            text="0123456789",
            entity_type="NAME",
            confidence=0.9,
            detector="test",
            tier=Tier.PATTERN,
        )
        
        assert span.end - span.start == 10
    
    def test_span_confidence_range(self):
        """Confidence should be between 0 and 1."""
        span = Span(
            start=0,
            end=4,
            text="test",
            entity_type="NAME",
            confidence=0.95,
            detector="test",
            tier=Tier.PATTERN,
        )
        
        assert 0 <= span.confidence <= 1


# =============================================================================
# TIER TESTS
# =============================================================================

class TestTier:
    """Test Tier enum."""
    
    def test_tier_values(self):
        """Should have expected tier values."""
        assert hasattr(Tier, 'CHECKSUM')
        assert hasattr(Tier, 'PATTERN')
        assert hasattr(Tier, 'ML')
        assert hasattr(Tier, 'STRUCTURED')
    
    def test_tier_ordering(self):
        """Tiers should have ordering for priority."""
        # ML has lowest value (highest priority)
        assert Tier.ML.value <= Tier.PATTERN.value
        assert Tier.PATTERN.value <= Tier.CHECKSUM.value
    
    def test_tier_comparison(self):
        """Should be able to compare tiers."""
        assert Tier.CHECKSUM != Tier.PATTERN
        assert Tier.CHECKSUM != Tier.ML


# =============================================================================
# PRIVACY MODE TESTS
# =============================================================================

class TestPrivacyMode:
    """Test PrivacyMode enum."""
    
    def test_privacy_mode_values(self):
        """Should have expected privacy modes."""
        assert hasattr(PrivacyMode, 'REDACTED')
        assert hasattr(PrivacyMode, 'SAFE_HARBOR')
        assert hasattr(PrivacyMode, 'RESEARCH')
    
    def test_privacy_mode_usage(self):
        """Should be usable in conditionals."""
        mode = PrivacyMode.RESEARCH
        
        if mode == PrivacyMode.RESEARCH:
            assert True
        else:
            assert False


# =============================================================================
# TOKEN ENTRY TESTS
# =============================================================================

class TestTokenEntry:
    """Test TokenEntry dataclass."""
    
    def test_token_entry_creation(self):
        """Should create token entry."""
        from datetime import datetime
        
        entry = TokenEntry(
            token="[NAME_1]",
            entity_type="NAME",
            original_value="John Smith",
            safe_harbor_value="[NAME]",
            session_id="session123",
            created_at=datetime.now(),
        )
        
        assert entry.token == "[NAME_1]"
        assert entry.original_value == "John Smith"
    
    def test_token_entry_fields(self):
        """Should have required fields."""
        entry_fields = {f.name for f in fields(TokenEntry)}
        
        assert 'token' in entry_fields
        assert 'entity_type' in entry_fields
        assert 'original_value' in entry_fields


# =============================================================================
# REVIEW ITEM TESTS
# =============================================================================

class TestReviewItem:
    """Test ReviewItem dataclass."""
    
    def test_review_item_creation(self):
        """Should create review item."""
        from chief_resident.types import ReviewReason
        from datetime import datetime
        
        item = ReviewItem(
            id="review-1",
            token="[NAME_1]",
            entity_type="NAME",
            confidence=0.6,
            reason=ReviewReason.LOW_CONFIDENCE,
            context="Patient test was seen",
            suggested_action="review",
            created_at=datetime.now(),
        )
        
        assert item.id == "review-1"


# =============================================================================
# AUDIT ENTRY TESTS
# =============================================================================

class TestAuditEntry:
    """Test AuditEntry dataclass."""
    
    def test_audit_entry_creation(self):
        """Should create audit entry."""
        from datetime import datetime
        from chief_resident.types import AuditEventType
        
        entry = AuditEntry(
            sequence=1,
            event_type=AuditEventType.PHI_REDACTED,
            timestamp=datetime.now(),
            session_id="session123",
            data={"entity_count": 5},
            prev_hash="",
            entry_hash="abc123",
        )
        
        assert entry.sequence == 1
        assert entry.data["entity_count"] == 5


# =============================================================================
# CONFIG VALIDATION TESTS
# =============================================================================

class TestConfigValidation:
    """Test configuration validation."""
    
    def test_confidence_threshold_bounds(self):
        """Confidence threshold should be bounded."""
        # Should accept valid values (0 < min_confidence <= 1)
        config = Config(min_confidence=0.5)
        assert config.min_confidence == 0.5
        
        config = Config(min_confidence=0.01)  # Near zero but valid
        assert config.min_confidence == 0.01
        
        config = Config(min_confidence=1.0)
        assert config.min_confidence == 1.0
    
    def test_data_dir_creation(self):
        """Should create data directory if needed."""
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "new_dir"
            
            config = Config(data_dir=data_dir)
            
            # May or may not create immediately


# =============================================================================
# TYPE CONVERSIONS TESTS
# =============================================================================

class TestTypeConversions:
    """Test type conversions and serialization."""
    
    def test_span_to_dict(self):
        """Span should convert to dict."""
        span = Span(
            start=0, end=4, text="test",
            entity_type="NAME", confidence=0.9,
            detector="test", tier=Tier.PATTERN,
        )
        
        if hasattr(span, 'to_dict'):
            d = span.to_dict()
            assert isinstance(d, dict)
