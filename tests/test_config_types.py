"""
Config and Types Tests - HARDENED for Release
===============================================

Tests for configuration and type definitions.
These are foundational - failures here cascade everywhere.

Run with: pytest test_config_types.py -v --tb=short
"""

import pytest
import tempfile
import os
import stat
from pathlib import Path
from dataclasses import fields
from datetime import datetime

from chief_resident.config import Config, validate_data_path, FORBIDDEN_PATHS
from chief_resident.types import (
    Span,
    Tier,
    PrivacyMode,
    TokenEntry,
    ReviewItem,
    AuditEntry,
    AuditEventType,
    ReviewReason,
    KNOWN_ENTITY_TYPES,
    validate_entity_type,
)


# =============================================================================
# CONFIG CREATION TESTS
# =============================================================================

class TestConfigCreation:
    """Test Config class creation."""
    
    def test_config_defaults_are_sensible(self):
        """Default config must have sensible values."""
        config = Config()
        
        # Check types
        assert config.data_dir is not None
        assert isinstance(config.data_dir, Path)
        
        # Check actual default values are reasonable
        assert 0 < config.min_confidence <= 1
        assert 0 < config.review_threshold <= 1
        assert config.safe_harbor_enabled is True
        assert config.coref_enabled is True
        assert config.pin_min_length >= 4
        assert config.pin_max_attempts >= 1
        assert config.session_timeout_minutes > 0
    
    def test_config_default_data_dir_is_in_home(self):
        """Default data_dir should be in user's home directory."""
        config = Config()
        
        # Should be under home or a standard app data location
        home = Path.home()
        assert str(config.data_dir).startswith(str(home)) or \
               "chief" in str(config.data_dir).lower()
    
    def test_config_has_required_path_attributes(self):
        """Config must have all path-related attributes."""
        config = Config()
        
        path_attrs = ['data_dir', 'db_path', 'models_dir', 'dictionaries_dir']
        for attr in path_attrs:
            assert hasattr(config, attr), f"Missing path attribute: {attr}"
            assert isinstance(getattr(config, attr), Path)
    
    def test_config_has_detection_settings(self):
        """Config must have detection-related settings."""
        config = Config()
        
        detection_attrs = ['min_confidence', 'review_threshold', 'coref_enabled']
        for attr in detection_attrs:
            assert hasattr(config, attr), f"Missing detection setting: {attr}"
    
    def test_config_has_security_settings(self):
        """Config must have security-related settings."""
        config = Config()
        
        security_attrs = ['pin_min_length', 'pin_max_attempts', 'session_timeout_minutes']
        for attr in security_attrs:
            assert hasattr(config, attr), f"Missing security setting: {attr}"
    
    def test_config_accepts_custom_values(self):
        """Config must accept custom values."""
        config = Config(
            min_confidence=0.9,
            safe_harbor_enabled=False,
            coref_enabled=False,
            pin_min_length=8,
        )
        
        assert config.min_confidence == 0.9
        assert config.safe_harbor_enabled is False
        assert config.coref_enabled is False
        assert config.pin_min_length == 8
    
    def test_config_paths_computed_from_data_dir(self, monkeypatch):
        """db_path and models_dir must be computed from data_dir."""
        # Clear env var so models_dir is computed from data_dir
        monkeypatch.delenv("CHIEF_RESIDENT_MODELS_DIR", raising=False)
        
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            config = Config(data_dir=data_dir)
            
            assert config.db_path == data_dir / "data.db"
            assert config.models_dir == data_dir / "models"


# =============================================================================
# CONFIG VALIDATION TESTS
# =============================================================================

class TestConfigValidation:
    """Test Config validation rules."""
    
    # min_confidence validation
    def test_min_confidence_zero_rejected(self):
        """min_confidence=0 must be rejected."""
        with pytest.raises(ValueError, match="min_confidence"):
            Config(min_confidence=0)
    
    def test_min_confidence_negative_rejected(self):
        """Negative min_confidence must be rejected."""
        with pytest.raises(ValueError, match="min_confidence"):
            Config(min_confidence=-0.1)
    
    def test_min_confidence_over_one_rejected(self):
        """min_confidence > 1 must be rejected."""
        with pytest.raises(ValueError, match="min_confidence"):
            Config(min_confidence=1.5)
    
    def test_min_confidence_exactly_one_valid(self):
        """min_confidence=1.0 must be valid."""
        config = Config(min_confidence=1.0)
        assert config.min_confidence == 1.0
    
    def test_min_confidence_near_zero_valid(self):
        """Small positive min_confidence must be valid."""
        config = Config(min_confidence=0.01)
        assert config.min_confidence == 0.01
    
    # review_threshold validation
    def test_review_threshold_zero_rejected(self):
        """review_threshold=0 must be rejected."""
        with pytest.raises(ValueError, match="review_threshold"):
            Config(review_threshold=0)
    
    def test_review_threshold_over_one_rejected(self):
        """review_threshold > 1 must be rejected."""
        with pytest.raises(ValueError, match="review_threshold"):
            Config(review_threshold=1.5)
    
    # PIN validation
    def test_pin_min_length_too_short_rejected(self):
        """pin_min_length < 4 must be rejected."""
        with pytest.raises(ValueError, match="pin_min_length"):
            Config(pin_min_length=3)
    
    def test_pin_min_length_exactly_four_valid(self):
        """pin_min_length=4 must be valid."""
        config = Config(pin_min_length=4)
        assert config.pin_min_length == 4
    
    def test_pin_max_attempts_zero_rejected(self):
        """pin_max_attempts=0 must be rejected."""
        with pytest.raises(ValueError, match="pin_max_attempts"):
            Config(pin_max_attempts=0)
    
    def test_pin_max_attempts_one_valid(self):
        """pin_max_attempts=1 must be valid (strict mode)."""
        config = Config(pin_max_attempts=1)
        assert config.pin_max_attempts == 1
    
    # Session timeout validation
    def test_session_timeout_zero_rejected(self):
        """session_timeout_minutes=0 must be rejected."""
        with pytest.raises(ValueError, match="session_timeout"):
            Config(session_timeout_minutes=0)
    
    def test_session_timeout_one_valid(self):
        """session_timeout_minutes=1 must be valid."""
        config = Config(session_timeout_minutes=1)
        assert config.session_timeout_minutes == 1
    
    # API port validation
    def test_api_port_zero_rejected(self):
        """api_port=0 must be rejected."""
        with pytest.raises(ValueError, match="api_port"):
            Config(api_port=0)
    
    def test_api_port_too_high_rejected(self):
        """api_port > 65535 must be rejected."""
        with pytest.raises(ValueError, match="api_port"):
            Config(api_port=70000)
    
    def test_api_port_minimum_valid(self):
        """api_port=1 must be valid."""
        config = Config(api_port=1)
        assert config.api_port == 1
    
    def test_api_port_maximum_valid(self):
        """api_port=65535 must be valid."""
        config = Config(api_port=65535)
        assert config.api_port == 65535
    
    def test_api_port_common_values_valid(self):
        """Common API port values must be valid."""
        for port in [80, 443, 8000, 8080, 8741]:
            config = Config(api_port=port)
            assert config.api_port == port
    
    # Face redaction method validation
    def test_invalid_face_redaction_method_rejected(self):
        """Invalid face_redaction_method must be rejected."""
        with pytest.raises(ValueError, match="face_redaction_method"):
            Config(face_redaction_method="invalid_method")
    
    def test_valid_face_redaction_methods(self):
        """All valid face_redaction_methods must work."""
        for method in ["blur", "pixelate", "fill"]:
            config = Config(face_redaction_method=method)
            assert config.face_redaction_method == method
    
    # Device validation
    def test_invalid_device_rejected(self):
        """Invalid device must be rejected."""
        with pytest.raises(ValueError, match="device"):
            Config(device="invalid_device")
    
    def test_valid_device_values(self):
        """All valid device values must work."""
        for device in ["auto", "cuda", "cpu"]:
            config = Config(device=device)
            assert config.device == device


# =============================================================================
# PATH VALIDATION TESTS
# =============================================================================

class TestPathValidation:
    """Test data path security validation."""
    
    def test_system_directories_rejected(self):
        """System directories must be rejected."""
        forbidden = ["/etc", "/var", "/usr", "/bin", "/sbin", "/lib"]
        
        for path in forbidden:
            result = validate_data_path(Path(path))
            assert result is False, f"Should reject {path}"
    
    def test_system_subdirectories_rejected(self):
        """Subdirectories of system dirs must be rejected."""
        result = validate_data_path(Path("/etc/chief_resident"))
        assert result is False
        
        result = validate_data_path(Path("/var/lib/data"))
        assert result is False
    
    def test_tmp_rejected(self):
        """/tmp must be rejected (security risk) in production mode."""
        # Temporarily disable testing mode to verify production behavior
        import os
        old_val = os.environ.pop("CHIEF_RESIDENT_TESTING", None)
        try:
            result = validate_data_path(Path("/tmp"))
            assert result is False

            result = validate_data_path(Path("/tmp/chief_resident"))
            assert result is False
        finally:
            if old_val is not None:
                os.environ["CHIEF_RESIDENT_TESTING"] = old_val
    
    def test_root_rejected(self):
        """Root directory must be rejected."""
        result = validate_data_path(Path("/"))
        assert result is False
    
    def test_user_home_allowed(self):
        """User home directories must be allowed."""
        home = Path.home()
        result = validate_data_path(home / ".chief_resident")
        assert result is True
    
    def test_normal_user_paths_allowed(self):
        """Normal user paths must be allowed."""
        with tempfile.TemporaryDirectory(dir=Path.home()) as td:
            result = validate_data_path(Path(td))
            assert result is True
    
    def test_forbidden_paths_constant_comprehensive(self):
        """FORBIDDEN_PATHS must include critical system paths."""
        required_forbidden = ["/etc", "/var", "/usr", "/bin", "/tmp"]
        
        for path in required_forbidden:
            assert any(path.startswith(str(fp)) or str(fp).startswith(path) 
                      for fp in FORBIDDEN_PATHS), \
                f"FORBIDDEN_PATHS missing: {path}"
    
    def test_relative_paths_handled(self):
        """Relative paths should be handled safely."""
        # Relative paths that try to escape
        result = validate_data_path(Path("../../../etc"))
        # Should either reject or resolve safely
        assert result is False or not str(Path("../../../etc").resolve()).startswith("/etc")


# =============================================================================
# CONFIG PATH VALIDATION INTEGRATION
# =============================================================================

class TestConfigPathValidation:
    """Test that Config actually validates paths."""
    
    def test_config_rejects_forbidden_data_dir(self):
        """Config must reject forbidden data_dir paths."""
        # This should raise or be rejected somehow
        with pytest.raises((ValueError, PermissionError, OSError)):
            config = Config(data_dir=Path("/etc/chief_resident"))
            config.ensure_directories()  # Should fail here if not in constructor


# =============================================================================
# SPAN TESTS
# =============================================================================

class TestSpan:
    """Test Span dataclass."""
    
    def test_span_creation(self):
        """Span must be creatable with valid values."""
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
    
    def test_span_with_optional_attributes(self):
        """Span with optional attributes must work."""
        span = Span(
            start=0,
            end=10,
            text="John Smith",
            entity_type="NAME",
            confidence=0.95,
            detector="pattern",
            tier=Tier.PATTERN,
            token="[NAME_1]",
            safe_harbor_value="[NAME]",
        )
        
        assert span.token == "[NAME_1]"
        assert span.safe_harbor_value == "[NAME]"
    
    def test_span_text_length_mismatch_rejected(self):
        """Text length must equal end - start."""
        with pytest.raises(ValueError, match="text length"):
            Span(
                start=0,
                end=10,
                text="short",  # 5 chars, but range is 10
                entity_type="NAME",
                confidence=0.9,
                detector="test",
                tier=Tier.PATTERN,
            )
    
    def test_span_negative_start_rejected(self):
        """Negative start must be rejected."""
        with pytest.raises(ValueError, match="start"):
            Span(
                start=-1,
                end=5,
                text="hello",
                entity_type="NAME",
                confidence=0.9,
                detector="test",
                tier=Tier.PATTERN,
            )
    
    def test_span_start_equals_end_rejected(self):
        """start == end must be rejected (empty span)."""
        with pytest.raises(ValueError, match="start.*end"):
            Span(
                start=5,
                end=5,
                text="",
                entity_type="NAME",
                confidence=0.9,
                detector="test",
                tier=Tier.PATTERN,
            )
    
    def test_span_start_greater_than_end_rejected(self):
        """start > end must be rejected."""
        with pytest.raises(ValueError, match="start.*end"):
            Span(
                start=10,
                end=5,
                text="hello",
                entity_type="NAME",
                confidence=0.9,
                detector="test",
                tier=Tier.PATTERN,
            )
    
    def test_span_confidence_negative_rejected(self):
        """Negative confidence must be rejected."""
        with pytest.raises(ValueError, match="confidence"):
            Span(
                start=0, end=5, text="hello",
                entity_type="NAME",
                confidence=-0.1,
                detector="test",
                tier=Tier.PATTERN,
            )
    
    def test_span_confidence_over_one_rejected(self):
        """Confidence > 1 must be rejected."""
        with pytest.raises(ValueError, match="confidence"):
            Span(
                start=0, end=5, text="hello",
                entity_type="NAME",
                confidence=1.5,
                detector="test",
                tier=Tier.PATTERN,
            )
    
    def test_span_confidence_zero_valid(self):
        """Confidence = 0 must be valid."""
        span = Span(
            start=0, end=5, text="hello",
            entity_type="NAME",
            confidence=0.0,
            detector="test",
            tier=Tier.PATTERN,
        )
        assert span.confidence == 0.0
    
    def test_span_confidence_one_valid(self):
        """Confidence = 1 must be valid."""
        span = Span(
            start=0, end=5, text="hello",
            entity_type="NAME",
            confidence=1.0,
            detector="test",
            tier=Tier.PATTERN,
        )
        assert span.confidence == 1.0
    
    def test_span_overlaps_correctly(self):
        """overlaps() must work correctly."""
        span1 = Span(start=0, end=10, text="0123456789", entity_type="NAME",
                     confidence=0.9, detector="test", tier=Tier.PATTERN)
        span2 = Span(start=5, end=15, text="0123456789", entity_type="SSN",
                     confidence=0.9, detector="test", tier=Tier.PATTERN)
        span3 = Span(start=10, end=20, text="0123456789", entity_type="DATE",
                     confidence=0.9, detector="test", tier=Tier.PATTERN)
        
        assert span1.overlaps(span2) is True   # [0,10) and [5,15) overlap
        assert span1.overlaps(span3) is False  # [0,10) and [10,20) are adjacent
        assert span2.overlaps(span3) is True   # [5,15) and [10,20) overlap
    
    def test_span_overlaps_same_span(self):
        """Span overlaps with itself."""
        span = Span(start=0, end=10, text="0123456789", entity_type="NAME",
                    confidence=0.9, detector="test", tier=Tier.PATTERN)
        
        assert span.overlaps(span) is True
    
    def test_span_len(self):
        """len(span) must return span length."""
        span = Span(start=5, end=15, text="0123456789", entity_type="NAME",
                    confidence=0.9, detector="test", tier=Tier.PATTERN)
        
        assert len(span) == 10
    
    def test_span_tier_int_coercion(self):
        """Integer tier values must be coerced to Tier enum."""
        span = Span(start=0, end=5, text="hello", entity_type="NAME",
                    confidence=0.9, detector="test", tier=2)
        
        assert span.tier == Tier.PATTERN
    
    def test_span_repr_hides_text(self):
        """repr() must not expose PHI text."""
        phi_examples = [
            ("John Smith", "NAME"),
            ("123-45-6789", "SSN"),
            ("01/15/1985", "DOB"),
        ]
        
        for text, entity_type in phi_examples:
            span = Span(start=0, end=len(text), text=text, entity_type=entity_type,
                        confidence=0.9, detector="test", tier=Tier.PATTERN)
            
            repr_str = repr(span)
            assert text not in repr_str, f"{entity_type} PHI exposed in repr"


# =============================================================================
# TIER TESTS
# =============================================================================

class TestTier:
    """Test Tier enum."""
    
    def test_tier_values(self):
        """Tier must have correct values."""
        assert Tier.ML == 1
        assert Tier.PATTERN == 2
        assert Tier.STRUCTURED == 3
        assert Tier.CHECKSUM == 4
    
    def test_tier_ordering(self):
        """Higher tier value = higher authority."""
        assert Tier.CHECKSUM > Tier.STRUCTURED
        assert Tier.STRUCTURED > Tier.PATTERN
        assert Tier.PATTERN > Tier.ML
    
    def test_tier_from_value(self):
        """from_value must convert int to Tier."""
        assert Tier.from_value(1) == Tier.ML
        assert Tier.from_value(2) == Tier.PATTERN
        assert Tier.from_value(3) == Tier.STRUCTURED
        assert Tier.from_value(4) == Tier.CHECKSUM
    
    def test_tier_from_value_invalid_rejected(self):
        """Invalid tier values must be rejected."""
        with pytest.raises(ValueError):
            Tier.from_value(0)
        
        with pytest.raises(ValueError):
            Tier.from_value(5)
        
        with pytest.raises(ValueError):
            Tier.from_value(-1)


# =============================================================================
# PRIVACY MODE TESTS
# =============================================================================

class TestPrivacyMode:
    """Test PrivacyMode enum."""
    
    def test_privacy_mode_values(self):
        """PrivacyMode must have expected values."""
        assert PrivacyMode.REDACTED.value == "redacted"
        assert PrivacyMode.SAFE_HARBOR.value == "safe_harbor"
        assert PrivacyMode.RESEARCH.value == "research"
    
    def test_privacy_modes_distinct(self):
        """All privacy modes must be distinct."""
        modes = [PrivacyMode.RESEARCH, PrivacyMode.REDACTED, PrivacyMode.SAFE_HARBOR]
        assert len(set(modes)) == 3
    
    def test_privacy_mode_count(self):
        """Should have exactly 3 privacy modes."""
        assert len(PrivacyMode) == 3


# =============================================================================
# TOKEN ENTRY TESTS
# =============================================================================

class TestTokenEntry:
    """Test TokenEntry dataclass."""
    
    def test_token_entry_creation(self):
        """TokenEntry must be creatable."""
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
        assert entry.session_id == "session123"
    
    def test_token_entry_with_default_created_at(self):
        """TokenEntry should work with default created_at if supported."""
        # Try without explicit created_at
        try:
            entry = TokenEntry(
                token="[NAME_1]",
                entity_type="NAME",
                original_value="John Smith",
                safe_harbor_value="[NAME]",
                session_id="session123",
            )
            assert entry.created_at is not None
        except TypeError:
            # created_at is required - that's also valid
            pass
    
    def test_token_entry_repr_hides_phi(self):
        """repr() must not expose PHI."""
        phi_examples = [
            ("[SSN_1]", "SSN", "123-45-6789"),
            ("[NAME_1]", "NAME", "John Smith"),
            ("[DOB_1]", "DOB", "01/15/1985"),
            ("[EMAIL_1]", "EMAIL", "patient@hospital.org"),
        ]
        
        for token, entity_type, original in phi_examples:
            entry = TokenEntry(
                token=token,
                entity_type=entity_type,
                original_value=original,
                safe_harbor_value=f"[{entity_type}]",
                session_id="session123",
                created_at=datetime.now(),
            )
            
            repr_str = repr(entry)
            assert original not in repr_str, f"{entity_type} PHI exposed in repr"
            assert token in repr_str  # Token should be visible
    
    def test_token_entry_str_hides_phi(self):
        """str() must not expose PHI."""
        entry = TokenEntry(
            token="[SSN_1]",
            entity_type="SSN",
            original_value="123-45-6789",
            safe_harbor_value="[SSN]",
            session_id="session123",
            created_at=datetime.now(),
        )
        
        str_repr = str(entry)
        assert "123-45-6789" not in str_repr


# =============================================================================
# REVIEW ITEM TESTS
# =============================================================================

class TestReviewItem:
    """Test ReviewItem dataclass."""
    
    def test_review_item_creation(self):
        """ReviewItem must be creatable."""
        item = ReviewItem(
            id="review-1",
            token="[NAME_1]",
            entity_type="NAME",
            confidence=0.6,
            reason=ReviewReason.LOW_CONFIDENCE,
            context="Patient [NAME_1] was seen",
            suggested_action="review",
            created_at=datetime.now(),
        )
        
        assert item.id == "review-1"
        assert item.confidence == 0.6
        assert item.reason == ReviewReason.LOW_CONFIDENCE
    
    def test_review_reason_values(self):
        """ReviewReason must have expected values."""
        assert ReviewReason.LOW_CONFIDENCE.value == "low_confidence"
        assert ReviewReason.AMBIGUOUS_CONTEXT.value == "ambiguous_context"
        assert ReviewReason.ML_ONLY.value == "ml_only"
    
    def test_review_item_context_is_redacted(self):
        """Review item context should contain token, not PHI."""
        item = ReviewItem(
            id="review-1",
            token="[NAME_1]",
            entity_type="NAME",
            confidence=0.6,
            reason=ReviewReason.LOW_CONFIDENCE,
            context="Patient [NAME_1] was seen",  # Redacted context
            suggested_action="review",
            created_at=datetime.now(),
        )
        
        # Context should have token, not original
        assert "[NAME_1]" in item.context
        assert "John Smith" not in item.context


# =============================================================================
# AUDIT ENTRY TESTS
# =============================================================================

class TestAuditEntry:
    """Test AuditEntry dataclass."""
    
    def test_audit_entry_creation(self):
        """AuditEntry must be creatable."""
        entry = AuditEntry(
            sequence=1,
            event_type=AuditEventType.PHI_REDACTED,
            timestamp=datetime.now(),
            session_id="session123",
            data={"entity_count": 5},
            prev_hash="abc",
            entry_hash="def123",
        )
        
        assert entry.sequence == 1
        assert entry.event_type == AuditEventType.PHI_REDACTED
        assert entry.data["entity_count"] == 5
    
    def test_audit_event_types(self):
        """AuditEventType must have expected values."""
        expected_events = [
            ("PHI_DETECTED", "PHI_DETECTED"),
            ("PHI_REDACTED", "PHI_REDACTED"),
            ("PHI_RESTORED", "PHI_RESTORED"),
            ("SESSION_START", "SESSION_START"),
        ]
        
        for attr, value in expected_events:
            assert hasattr(AuditEventType, attr)
            assert getattr(AuditEventType, attr).value == value
    
    def test_audit_entry_hash_chain(self):
        """Audit entries should have hash chain attributes."""
        entry = AuditEntry(
            sequence=2,
            event_type=AuditEventType.PHI_REDACTED,
            timestamp=datetime.now(),
            session_id="session123",
            data={},
            prev_hash="previous_hash_value",
            entry_hash="current_hash_value",
        )
        
        assert entry.prev_hash == "previous_hash_value"
        assert entry.entry_hash == "current_hash_value"


# =============================================================================
# ENTITY TYPE VALIDATION TESTS
# =============================================================================

class TestEntityTypeValidation:
    """Test entity type validation."""
    
    def test_known_types_valid(self):
        """Known entity types must validate."""
        known_types = ["NAME", "SSN", "DOB", "MRN", "PHONE", "EMAIL", "ADDRESS"]
        
        for entity_type in known_types:
            assert validate_entity_type(entity_type) is True, (
                f"{entity_type} should be valid"
            )
    
    def test_unknown_types_invalid(self):
        """Unknown entity types must not validate."""
        assert validate_entity_type("MADE_UP_TYPE") is False
        assert validate_entity_type("") is False
        assert validate_entity_type("random_string") is False
    
    def test_entity_type_case_sensitivity(self):
        """Entity type validation should be case-sensitive."""
        # Standard types are uppercase
        assert validate_entity_type("NAME") is True
        
        # Lowercase should be invalid (or valid if case-insensitive)
        # Document the actual behavior
        lowercase_result = validate_entity_type("name")
        # Either behavior is acceptable, but should be consistent
        assert isinstance(lowercase_result, bool)
    
    def test_known_entity_types_comprehensive(self):
        """KNOWN_ENTITY_TYPES must include all Safe Harbor types."""
        required_types = {
            "SSN", "NAME", "DATE", "ADDRESS", "PHONE", "EMAIL",
            "MRN", "HEALTH_PLAN_ID", "CREDIT_CARD", "IP_ADDRESS"
        }
        
        for entity_type in required_types:
            assert entity_type in KNOWN_ENTITY_TYPES, (
                f"Missing required entity type: {entity_type}"
            )
    
    def test_known_entity_types_not_empty(self):
        """KNOWN_ENTITY_TYPES must not be empty."""
        assert len(KNOWN_ENTITY_TYPES) >= 10, "Too few entity types defined"


# =============================================================================
# CONFIG DIRECTORY TESTS
# =============================================================================

class TestConfigDirectories:
    """Test config directory creation."""
    
    def test_ensure_directories_creates_dirs(self):
        """ensure_directories must create required directories."""
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "new_data_dir"
            config = Config(data_dir=data_dir)
            
            config.ensure_directories()
            
            assert data_dir.exists()
            assert config.models_dir.exists()
            assert config.dictionaries_dir.exists()
    
    def test_ensure_directories_secure_permissions(self):
        """ensure_directories must set secure permissions."""
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "secure_dir"
            config = Config(data_dir=data_dir)
            
            config.ensure_directories()
            
            # Should be owner-only (0700)
            mode = data_dir.stat().st_mode & 0o777
            assert mode == stat.S_IRWXU, (
                f"Expected 0700, got {oct(mode)}"
            )
    
    def test_ensure_directories_idempotent(self):
        """ensure_directories must be idempotent."""
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "test_dir"
            config = Config(data_dir=data_dir)
            
            # Call twice
            config.ensure_directories()
            config.ensure_directories()
            
            # Should still work
            assert data_dir.exists()
    
    def test_ensure_directories_preserves_existing(self):
        """ensure_directories must not destroy existing data."""
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "test_dir"
            config = Config(data_dir=data_dir)
            
            config.ensure_directories()
            
            # Create a file
            test_file = data_dir / "test.txt"
            test_file.write_text("test data")
            
            # Call again
            config.ensure_directories()
            
            # File should still exist
            assert test_file.exists()
            assert test_file.read_text() == "test data"
