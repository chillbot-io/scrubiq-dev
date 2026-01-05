"""
Pipeline Tests - Additional tests for pipeline components (HARDENED).

Covers:
- pipeline/runner.py (PipelineConfig, run_detection, run_post_processing, filter_spans)
- pipeline/coref.py (resolve_coreferences with various scenarios)
- pipeline/geo_signals.py (load_geo_signals, facility_has_geo_signal, should_redact_facility)

CRITICAL FIXES from original:
- Corrected function signatures (run_detection, run_post_processing, run_full_pipeline)
- Added missing detectors argument
- Fixed merge_spans missing arguments
- Fixed normalize vs normalize_text import
- Added tests for filter_spans, facility_near_address_span
"""

import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path
import tempfile
import os

from chief_resident.types import Span, Tier
from chief_resident.pipeline.coref import resolve_coreferences
from chief_resident.pipeline.geo_signals import (
    load_geo_signals,
    facility_has_geo_signal,
    should_redact_facility,
    facility_near_address_span,
    get_geo_bigrams,
)
from chief_resident.pipeline.runner import (
    PipelineConfig,
    run_detection,
    run_post_processing,
    run_full_pipeline,
    filter_spans,
)
from chief_resident.config import Config


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def span_factory():
    """Factory for creating spans with all required fields."""
    def factory(
        start: int,
        end: int,
        text: str,
        entity_type: str,
        confidence: float = 0.9,
        detector: str = "test",
        tier: Tier = Tier.PATTERN,
        safe_harbor_value: str = None,
    ):
        return Span(
            start=start,
            end=end,
            text=text,
            entity_type=entity_type,
            confidence=confidence,
            detector=detector,
            tier=tier,
            safe_harbor_value=safe_harbor_value,
        )
    return factory


@pytest.fixture
def mock_detector():
    """Create a mock detector orchestrator."""
    mock = MagicMock()
    mock.detect.return_value = []
    return mock


@pytest.fixture
def mock_detector_with_results(span_factory):
    """Create a mock detector that returns predefined spans."""
    mock = MagicMock()
    mock.detect.return_value = [
        span_factory(0, 10, "John Smith", "NAME_PATIENT", confidence=0.95),
    ]
    return mock


@pytest.fixture
def temp_geo_dir():
    """Create a temporary directory with geo signal files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        geo_dir = Path(tmpdir) / "geo"
        geo_dir.mkdir()
        
        # Create us_cities.txt
        cities_file = geo_dir / "us_cities.txt"
        cities_file.write_text(
            "# US Cities\n"
            "boston\n"
            "seattle\n"
            "phoenix\n"
            "boise\n"
            "cleveland\n"
        )
        
        # Create us_states.txt
        states_file = geo_dir / "us_states.txt"
        states_file.write_text(
            "# US States\n"
            "california\n"
            "texas\n"
            "florida\n"
            "idaho\n"
        )
        
        # Create regional_patterns.txt with bigrams
        regional_file = geo_dir / "regional_patterns.txt"
        regional_file.write_text(
            "# Regional patterns\n"
            "new york\n"
            "los angeles\n"
            "salt lake\n"
            "san francisco\n"
        )
        
        yield Path(tmpdir)


# =============================================================================
# PIPELINE CONFIG TESTS
# =============================================================================

class TestPipelineConfig:
    """Test PipelineConfig dataclass."""
    
    def test_default_min_confidence(self):
        """Default min_confidence should be 0.5."""
        config = PipelineConfig()
        assert config.min_confidence == 0.5
    
    def test_default_confidence_thresholds_none(self):
        """Default confidence_thresholds should be None."""
        config = PipelineConfig()
        assert config.confidence_thresholds is None
    
    def test_default_entity_types_none(self):
        """Default entity_types should be None (all types)."""
        config = PipelineConfig()
        assert config.entity_types is None
    
    def test_default_exclude_types_none(self):
        """Default exclude_types should be None."""
        config = PipelineConfig()
        assert config.exclude_types is None
    
    def test_default_allowlist_empty(self):
        """Default allowlist should be empty set."""
        config = PipelineConfig()
        assert config.allowlist == set()
    
    def test_default_feature_flags_enabled(self):
        """Default feature flags should be True."""
        config = PipelineConfig()
        assert config.normalize_names is True
        assert config.expand_repeats is True
        assert config.geo_filter_facilities is True
        assert config.coreference is True
        assert config.safe_harbor is True
        assert config.apply_allowlist is True
    
    def test_default_coref_settings(self):
        """Default coreference settings should match spec."""
        config = PipelineConfig()
        assert config.coref_window_sentences == 3
        assert config.coref_max_expansions == 10
        assert config.coref_min_anchor_confidence == 0.85
        assert config.coref_confidence_decay == 0.1
    
    def test_custom_min_confidence(self):
        """Should accept custom min_confidence."""
        config = PipelineConfig(min_confidence=0.8)
        assert config.min_confidence == 0.8
    
    def test_custom_entity_types(self):
        """Should accept custom entity_types filter."""
        config = PipelineConfig(entity_types=["NAME", "SSN"])
        assert config.entity_types == ["NAME", "SSN"]
    
    def test_custom_allowlist(self):
        """Should accept custom allowlist."""
        config = PipelineConfig(allowlist={"Dr.", "Hospital"})
        assert "Dr." in config.allowlist
        assert "Hospital" in config.allowlist
    
    def test_disable_feature_flags(self):
        """Should allow disabling feature flags."""
        config = PipelineConfig(
            normalize_names=False,
            coreference=False,
            safe_harbor=False,
        )
        assert config.normalize_names is False
        assert config.coreference is False
        assert config.safe_harbor is False


# =============================================================================
# FILTER SPANS TESTS
# =============================================================================

class TestFilterSpans:
    """Test filter_spans function."""
    
    def test_filter_by_confidence(self, span_factory):
        """Should filter spans below min_confidence."""
        spans = [
            span_factory(0, 10, "John Smith", "NAME", confidence=0.9),
            span_factory(15, 26, "123-45-6789", "SSN", confidence=0.3),  # Below threshold
        ]
        config = PipelineConfig(min_confidence=0.5)
        
        result = filter_spans(spans, config)
        
        assert len(result) == 1
        assert result[0].text == "John Smith"
    
    def test_filter_by_per_type_threshold(self, span_factory):
        """Should filter by per-type confidence thresholds."""
        spans = [
            span_factory(0, 10, "John Smith", "NAME", confidence=0.7),
            span_factory(15, 26, "123-45-6789", "SSN", confidence=0.7),
        ]
        config = PipelineConfig(
            min_confidence=0.5,
            confidence_thresholds={"SSN": 0.9}  # SSN needs 0.9, NAME uses default
        )
        
        result = filter_spans(spans, config)
        
        assert len(result) == 1
        assert result[0].entity_type == "NAME"  # SSN filtered out
    
    def test_filter_by_entity_types_include(self, span_factory):
        """Should include only specified entity types."""
        spans = [
            span_factory(0, 10, "John Smith", "NAME", confidence=0.9),
            span_factory(15, 26, "123-45-6789", "SSN", confidence=0.9),
            span_factory(30, 44, "(555) 123-4567", "PHONE", confidence=0.9),
        ]
        config = PipelineConfig(entity_types=["NAME", "SSN"])
        
        result = filter_spans(spans, config)
        
        assert len(result) == 2
        types = {s.entity_type for s in result}
        assert types == {"NAME", "SSN"}
        assert "PHONE" not in types
    
    def test_filter_by_entity_types_exclude(self, span_factory):
        """Should exclude specified entity types."""
        spans = [
            span_factory(0, 10, "John Smith", "NAME", confidence=0.9),
            span_factory(15, 26, "123-45-6789", "SSN", confidence=0.9),
            span_factory(30, 44, "(555) 123-4567", "PHONE", confidence=0.9),
        ]
        config = PipelineConfig(exclude_types=["PHONE"])
        
        result = filter_spans(spans, config)
        
        assert len(result) == 2
        types = {s.entity_type for s in result}
        assert "PHONE" not in types
    
    def test_filter_by_allowlist(self, span_factory):
        """Should filter allowlisted values."""
        spans = [
            span_factory(0, 10, "John Smith", "NAME", confidence=0.9),
            span_factory(15, 18, "Dr.", "NAME", confidence=0.9),  # Allowlisted
        ]
        config = PipelineConfig(allowlist={"Dr."})
        
        result = filter_spans(spans, config)
        
        assert len(result) == 1
        assert result[0].text == "John Smith"
    
    def test_allowlist_case_insensitive(self, span_factory):
        """Allowlist should be case-insensitive."""
        spans = [
            span_factory(0, 10, "DR. SMITH", "NAME", confidence=0.9),
        ]
        config = PipelineConfig(allowlist={"dr. smith"})  # lowercase
        
        result = filter_spans(spans, config)
        
        assert len(result) == 0  # Should be filtered
    
    def test_empty_spans(self):
        """Should handle empty spans list."""
        config = PipelineConfig()
        result = filter_spans([], config)
        assert result == []
    
    def test_all_filters_combined(self, span_factory):
        """Should apply all filters in combination."""
        spans = [
            span_factory(0, 10, "John Smith", "NAME", confidence=0.9),   # Keep
            span_factory(15, 26, "123-45-6789", "SSN", confidence=0.3),  # Low confidence
            span_factory(30, 44, "(555) 123-4567", "PHONE", confidence=0.9),  # Excluded type
            span_factory(50, 53, "Dr.", "NAME", confidence=0.9),  # Allowlisted
        ]
        config = PipelineConfig(
            min_confidence=0.5,
            exclude_types=["PHONE"],
            allowlist={"Dr."}
        )
        
        result = filter_spans(spans, config)
        
        assert len(result) == 1
        assert result[0].text == "John Smith"


# =============================================================================
# RUN DETECTION TESTS
# =============================================================================

class TestRunDetection:
    """Test run_detection function."""
    
    def test_returns_normalized_text_and_spans(self, mock_detector):
        """Should return tuple of (normalized_text, spans)."""
        result = run_detection("Test text", mock_detector)
        
        assert isinstance(result, tuple)
        assert len(result) == 2
        normalized, spans = result
        assert isinstance(normalized, str)
        assert isinstance(spans, list)
    
    def test_normalizes_text(self, mock_detector):
        """Should normalize input text."""
        # Text with zero-width space
        text = "John\u200bSmith"
        
        normalized, spans = run_detection(text, mock_detector)
        
        # Zero-width should be stripped
        assert "\u200b" not in normalized
    
    def test_calls_detector(self, mock_detector):
        """Should call detector.detect with normalized text."""
        run_detection("John Smith", mock_detector)
        
        mock_detector.detect.assert_called_once()
        # First arg should be the text (possibly normalized)
        call_args = mock_detector.detect.call_args[0]
        assert "John Smith" in call_args[0] or call_args[0] == "John Smith"
    
    def test_empty_text(self, mock_detector):
        """Should handle empty text."""
        normalized, spans = run_detection("", mock_detector)
        
        assert normalized == ""
        assert spans == []
    
    def test_with_config(self, mock_detector):
        """Should accept optional config."""
        config = PipelineConfig(min_confidence=0.8)
        
        normalized, spans = run_detection("John Smith", mock_detector, config)
        
        assert isinstance(normalized, str)
        assert isinstance(spans, list)


# =============================================================================
# RUN POST PROCESSING TESTS
# =============================================================================

class TestRunPostProcessing:
    """Test run_post_processing function."""
    
    def test_returns_list(self, span_factory):
        """Should return list of spans."""
        spans = [
            span_factory(0, 10, "John Smith", "NAME_PATIENT"),
        ]
        
        result = run_post_processing("John Smith was seen", spans)
        
        assert isinstance(result, list)
    
    def test_preserves_spans_with_defaults(self, span_factory):
        """With default config, should preserve valid spans."""
        spans = [
            span_factory(0, 10, "John Smith", "NAME_PATIENT", confidence=0.9),
        ]
        
        result = run_post_processing("John Smith was seen", spans)
        
        # Should have at least the original span (may have more from expansion)
        assert len(result) >= 1
    
    def test_filters_zero_confidence(self, span_factory):
        """Should filter zero-confidence spans."""
        spans = [
            span_factory(0, 10, "John Smith", "NAME_PATIENT", confidence=0.0),
        ]
        
        result = run_post_processing("John Smith was seen", spans)
        
        # Zero confidence should be filtered
        assert len(result) == 0
    
    def test_with_coreference_disabled(self, span_factory):
        """Should work with coreference disabled."""
        spans = [
            span_factory(0, 10, "John Smith", "NAME_PATIENT", confidence=0.9),
        ]
        config = PipelineConfig(coreference=False)
        
        result = run_post_processing("John Smith was seen. He was fine.", spans, config)
        
        assert isinstance(result, list)
    
    def test_with_safe_harbor_disabled(self, span_factory):
        """Should work with safe_harbor disabled."""
        spans = [
            span_factory(0, 10, "01/15/1985", "DATE", confidence=0.9),
        ]
        config = PipelineConfig(safe_harbor=False)
        
        result = run_post_processing("DOB: 01/15/1985", spans, config)
        
        # Should still have the span
        assert len(result) >= 1
    
    def test_with_session_id(self, span_factory):
        """Should accept session_id for safe harbor."""
        spans = [
            span_factory(0, 10, "01/15/1985", "DATE", confidence=0.9),
        ]
        
        result = run_post_processing(
            "DOB: 01/15/1985",
            spans,
            session_id="test-session-123"
        )
        
        assert isinstance(result, list)


# =============================================================================
# RUN FULL PIPELINE TESTS
# =============================================================================

class TestRunFullPipeline:
    """Test run_full_pipeline function."""
    
    def test_returns_normalized_text_and_spans(self, mock_detector):
        """Should return tuple of (normalized_text, spans)."""
        result = run_full_pipeline("Test text", mock_detector)
        
        assert isinstance(result, tuple)
        assert len(result) == 2
        normalized, spans = result
        assert isinstance(normalized, str)
        assert isinstance(spans, list)
    
    def test_with_all_options(self, mock_detector, temp_geo_dir):
        """Should accept all optional arguments."""
        config = PipelineConfig(min_confidence=0.7)
        
        normalized, spans = run_full_pipeline(
            "Patient at Boston Hospital",
            mock_detector,
            config=config,
            session_id="test-123",
            dictionaries_dir=str(temp_geo_dir),
        )
        
        assert isinstance(normalized, str)
        assert isinstance(spans, list)
    
    def test_combines_detection_and_post_processing(self, mock_detector_with_results):
        """Should run both detection and post-processing."""
        normalized, spans = run_full_pipeline(
            "John Smith was seen",
            mock_detector_with_results
        )
        
        # Detector was called
        mock_detector_with_results.detect.assert_called_once()
        
        # Result is processed
        assert isinstance(spans, list)


# =============================================================================
# COREFERENCE RESOLVER TESTS
# =============================================================================

class TestCoreferenceResolution:
    """Test coreference resolution."""
    
    def test_empty_text_returns_empty(self):
        """Empty text should return empty list."""
        result = resolve_coreferences("", [])
        assert result == []
    
    def test_no_spans_returns_empty(self):
        """No spans should return empty list."""
        result = resolve_coreferences("Some text without PHI", [])
        assert result == []
    
    def test_preserves_original_spans(self, span_factory):
        """Should always preserve original spans."""
        text = "John Smith came in. He was sick."
        spans = [
            span_factory(0, 10, "John Smith", "NAME_PATIENT", confidence=0.95),
        ]
        
        result = resolve_coreferences(text, spans)
        
        # Original span must be preserved
        original_texts = [s.text for s in result]
        assert "John Smith" in original_texts
    
    def test_with_all_parameters(self, span_factory):
        """Should accept all optional parameters."""
        text = "John Smith came in. He was sick."
        spans = [
            span_factory(0, 10, "John Smith", "NAME_PATIENT", confidence=0.95),
        ]
        
        result = resolve_coreferences(
            text,
            spans,
            window_sentences=2,
            max_expansions_per_anchor=3,
            min_anchor_confidence=0.80,
            confidence_decay=0.90,
        )
        
        assert isinstance(result, list)
        assert len(result) >= 1  # At least original
    
    def test_low_confidence_anchor_not_expanded(self, span_factory):
        """Low confidence anchors should not trigger expansion."""
        text = "John Smith came in. He was sick."
        spans = [
            span_factory(0, 10, "John Smith", "NAME_PATIENT", confidence=0.50),
        ]
        
        result = resolve_coreferences(
            text,
            spans,
            min_anchor_confidence=0.80,  # Threshold above span confidence
        )
        
        # Should only have original span (no expansion)
        assert len(result) == 1
    
    def test_multiple_names(self, span_factory):
        """Should handle multiple different names."""
        text = "John Smith arrived. Mary Jones was there. She greeted him."
        spans = [
            span_factory(0, 10, "John Smith", "NAME_PATIENT", confidence=0.95),
            span_factory(20, 30, "Mary Jones", "NAME_RELATIVE", confidence=0.95),
        ]
        
        result = resolve_coreferences(text, spans)
        
        # Both original names should be preserved
        texts = [s.text for s in result]
        assert "John Smith" in texts
        assert "Mary Jones" in texts


# =============================================================================
# GEO SIGNAL TESTS
# =============================================================================

class TestLoadGeoSignals:
    """Test loading geo signals from files."""
    
    def test_returns_frozenset(self, temp_geo_dir):
        """Should return a frozenset."""
        # Clear cached signals
        import chief_resident.pipeline.geo_signals as geo_module
        geo_module._GEO_SIGNALS = None
        geo_module._GEO_BIGRAMS = None
        
        result = load_geo_signals(temp_geo_dir)
        
        assert isinstance(result, frozenset)
    
    def test_loads_cities(self, temp_geo_dir):
        """Should load city names."""
        import chief_resident.pipeline.geo_signals as geo_module
        geo_module._GEO_SIGNALS = None
        geo_module._GEO_BIGRAMS = None
        
        result = load_geo_signals(temp_geo_dir)
        
        assert "boston" in result
        assert "seattle" in result
        assert "boise" in result
    
    def test_loads_states(self, temp_geo_dir):
        """Should load state names."""
        import chief_resident.pipeline.geo_signals as geo_module
        geo_module._GEO_SIGNALS = None
        geo_module._GEO_BIGRAMS = None
        
        result = load_geo_signals(temp_geo_dir)
        
        assert "california" in result
        assert "texas" in result
    
    def test_skips_comments(self, temp_geo_dir):
        """Should skip comment lines."""
        import chief_resident.pipeline.geo_signals as geo_module
        geo_module._GEO_SIGNALS = None
        geo_module._GEO_BIGRAMS = None
        
        result = load_geo_signals(temp_geo_dir)
        
        # Comments start with #, should not be in results
        assert "# us cities" not in result
        assert "#" not in result
    
    def test_missing_directory_returns_empty(self):
        """Missing geo directory should return empty frozenset."""
        import chief_resident.pipeline.geo_signals as geo_module
        geo_module._GEO_SIGNALS = None
        geo_module._GEO_BIGRAMS = None
        
        result = load_geo_signals(Path("/nonexistent/path"))
        
        assert result == frozenset()
    
    def test_caches_results(self, temp_geo_dir):
        """Should cache results after first load."""
        import chief_resident.pipeline.geo_signals as geo_module
        geo_module._GEO_SIGNALS = None
        geo_module._GEO_BIGRAMS = None
        
        result1 = load_geo_signals(temp_geo_dir)
        result2 = load_geo_signals(temp_geo_dir)
        
        # Should be same object (cached)
        assert result1 is result2


class TestGetGeoBigrams:
    """Test get_geo_bigrams function."""
    
    def test_returns_frozenset(self, temp_geo_dir):
        """Should return frozenset of bigrams."""
        import chief_resident.pipeline.geo_signals as geo_module
        geo_module._GEO_SIGNALS = None
        geo_module._GEO_BIGRAMS = None
        
        load_geo_signals(temp_geo_dir)
        result = get_geo_bigrams()
        
        assert isinstance(result, frozenset)
    
    def test_contains_bigrams(self, temp_geo_dir):
        """Should contain multi-word geo terms."""
        import chief_resident.pipeline.geo_signals as geo_module
        geo_module._GEO_SIGNALS = None
        geo_module._GEO_BIGRAMS = None
        
        load_geo_signals(temp_geo_dir)
        result = get_geo_bigrams()
        
        assert "new york" in result
        assert "los angeles" in result
    
    def test_empty_without_load(self):
        """Should return empty if not loaded."""
        import chief_resident.pipeline.geo_signals as geo_module
        geo_module._GEO_SIGNALS = None
        geo_module._GEO_BIGRAMS = None
        
        result = get_geo_bigrams()
        
        assert result == frozenset()


class TestFacilityHasGeoSignal:
    """Test facility_has_geo_signal function."""
    
    def test_detects_city_name(self, temp_geo_dir):
        """Should detect city names in facility."""
        import chief_resident.pipeline.geo_signals as geo_module
        geo_module._GEO_SIGNALS = None
        geo_module._GEO_BIGRAMS = None
        
        signals = load_geo_signals(temp_geo_dir)
        
        result = facility_has_geo_signal("Boston General Hospital", signals)
        
        assert result is True
    
    def test_detects_state_name(self, temp_geo_dir):
        """Should detect state names in facility."""
        import chief_resident.pipeline.geo_signals as geo_module
        geo_module._GEO_SIGNALS = None
        geo_module._GEO_BIGRAMS = None
        
        signals = load_geo_signals(temp_geo_dir)
        
        result = facility_has_geo_signal("Texas Medical Center", signals)
        
        assert result is True
    
    def test_detects_bigram(self, temp_geo_dir):
        """Should detect multi-word geo terms."""
        import chief_resident.pipeline.geo_signals as geo_module
        geo_module._GEO_SIGNALS = None
        geo_module._GEO_BIGRAMS = None
        
        load_geo_signals(temp_geo_dir)
        
        result = facility_has_geo_signal("New York Presbyterian", None)
        
        assert result is True
    
    def test_no_signal_returns_false(self, temp_geo_dir):
        """Facility without geo signal should return False."""
        import chief_resident.pipeline.geo_signals as geo_module
        geo_module._GEO_SIGNALS = None
        geo_module._GEO_BIGRAMS = None
        
        signals = load_geo_signals(temp_geo_dir)
        
        result = facility_has_geo_signal("Mayo Clinic", signals)
        
        assert result is False
    
    def test_case_insensitive(self, temp_geo_dir):
        """Should be case-insensitive."""
        import chief_resident.pipeline.geo_signals as geo_module
        geo_module._GEO_SIGNALS = None
        geo_module._GEO_BIGRAMS = None
        
        signals = load_geo_signals(temp_geo_dir)
        
        result_upper = facility_has_geo_signal("BOSTON HOSPITAL", signals)
        result_lower = facility_has_geo_signal("boston hospital", signals)
        result_mixed = facility_has_geo_signal("Boston Hospital", signals)
        
        assert result_upper is True
        assert result_lower is True
        assert result_mixed is True
    
    def test_empty_signals_returns_false(self):
        """Empty signals should return False."""
        result = facility_has_geo_signal("Boston Hospital", frozenset())
        
        assert result is False


class TestFacilityNearAddressSpan:
    """Test facility_near_address_span function."""
    
    def test_near_address_returns_true(self):
        """Facility near address should return True."""
        # Facility at 0-20, address at 25-50
        result = facility_near_address_span(
            facility_start=0,
            facility_end=20,
            address_spans=[(25, 50)],
            proximity_chars=150,
        )
        
        assert result is True
    
    def test_far_from_address_returns_false(self):
        """Facility far from address should return False."""
        # Facility at 0-20, address at 500-550 (far away)
        result = facility_near_address_span(
            facility_start=0,
            facility_end=20,
            address_spans=[(500, 550)],
            proximity_chars=150,
        )
        
        assert result is False
    
    def test_no_address_spans_returns_false(self):
        """No address spans should return False."""
        result = facility_near_address_span(
            facility_start=0,
            facility_end=20,
            address_spans=[],
            proximity_chars=150,
        )
        
        assert result is False
    
    def test_multiple_addresses_any_near(self):
        """Should return True if any address is near."""
        result = facility_near_address_span(
            facility_start=100,
            facility_end=120,
            address_spans=[(0, 20), (200, 220)],  # First is far, second is near
            proximity_chars=150,
        )
        
        assert result is True
    
    def test_custom_proximity(self):
        """Should respect custom proximity_chars."""
        # With default 150, this would be near
        # With 10, it should be far
        result = facility_near_address_span(
            facility_start=0,
            facility_end=20,
            address_spans=[(50, 70)],
            proximity_chars=10,  # Very small proximity
        )
        
        assert result is False


class TestShouldRedactFacility:
    """Test should_redact_facility function."""
    
    def test_geo_signal_triggers_redaction(self, temp_geo_dir):
        """Facility with geo signal should be redacted."""
        import chief_resident.pipeline.geo_signals as geo_module
        geo_module._GEO_SIGNALS = None
        geo_module._GEO_BIGRAMS = None
        
        signals = load_geo_signals(temp_geo_dir)
        
        result = should_redact_facility(
            facility_text="Boston Medical Center",
            facility_start=0,
            facility_end=21,
            address_spans=[],
            geo_signals=signals,
        )
        
        assert result is True
    
    def test_near_address_triggers_redaction(self, temp_geo_dir):
        """Facility near address should be redacted even without geo signal."""
        import chief_resident.pipeline.geo_signals as geo_module
        geo_module._GEO_SIGNALS = None
        geo_module._GEO_BIGRAMS = None
        
        signals = load_geo_signals(temp_geo_dir)
        
        result = should_redact_facility(
            facility_text="General Hospital",  # No geo signal
            facility_start=0,
            facility_end=16,
            address_spans=[(20, 50)],  # Nearby address
            geo_signals=signals,
            proximity_chars=150,
        )
        
        assert result is True
    
    def test_no_signal_no_address_not_redacted(self, temp_geo_dir):
        """Facility without geo signal and far from address should not be redacted."""
        import chief_resident.pipeline.geo_signals as geo_module
        geo_module._GEO_SIGNALS = None
        geo_module._GEO_BIGRAMS = None
        
        signals = load_geo_signals(temp_geo_dir)
        
        result = should_redact_facility(
            facility_text="General Hospital",  # No geo signal
            facility_start=0,
            facility_end=16,
            address_spans=[(500, 550)],  # Far away address
            geo_signals=signals,
            proximity_chars=150,
        )
        
        assert result is False


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestPipelineIntegration:
    """Integration tests for pipeline stages."""
    
    def test_normalizer_to_detector_flow(self, mock_detector):
        """Normalizer output should feed into detector correctly."""
        from chief_resident.pipeline.normalizer import normalize_text
        
        text = "Patient: John Smith"
        normalized = normalize_text(text)
        
        assert isinstance(normalized, str)
        assert "John Smith" in normalized
        
        # Should work with detector
        result = run_detection(normalized, mock_detector)
        assert isinstance(result, tuple)
    
    def test_detector_to_merger_flow(self, span_factory):
        """Detector output should feed into merger correctly."""
        from chief_resident.pipeline.merger import merge_spans
        
        spans = [
            span_factory(0, 10, "John Smith", "NAME"),
            span_factory(15, 26, "123-45-6789", "SSN"),
        ]
        
        merged = merge_spans(spans, min_confidence=0.5, text="John Smith SSN 123-45-6789")
        
        assert isinstance(merged, list)
        assert len(merged) <= len(spans) + 1
    
    def test_full_pipeline_flow(self, mock_detector_with_results):
        """Full pipeline should process text correctly."""
        from chief_resident.pipeline.normalizer import normalize_text
        from chief_resident.pipeline.merger import merge_spans
        
        text = "John Smith was admitted."
        
        # Full pipeline
        normalized, spans = run_full_pipeline(text, mock_detector_with_results)
        
        assert isinstance(normalized, str)
        assert isinstance(spans, list)


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

class TestPipelineEdgeCases:
    """Test pipeline edge cases."""
    
    def test_unicode_text(self, mock_detector):
        """Should handle unicode text."""
        # Chinese characters
        text = "Patient 张三 was seen"
        
        normalized, spans = run_full_pipeline(text, mock_detector)
        
        assert isinstance(normalized, str)
        assert "张三" in normalized  # Chinese preserved
    
    def test_very_long_text(self, mock_detector):
        """Should handle long text."""
        text = "John Smith was seen. " * 100
        
        normalized, spans = run_full_pipeline(text, mock_detector)
        
        assert isinstance(normalized, str)
        assert len(normalized) > 1000
    
    def test_special_characters(self, mock_detector):
        """Should handle special characters."""
        text = "Patient: John O'Brien-Smith <john@email.com>"
        
        normalized, spans = run_full_pipeline(text, mock_detector)
        
        assert isinstance(normalized, str)
        # Apostrophe and hyphen should be preserved
        assert "O'Brien" in normalized or "OBrien" in normalized
    
    def test_empty_text(self, mock_detector):
        """Should handle empty text."""
        normalized, spans = run_full_pipeline("", mock_detector)
        
        assert normalized == ""
        assert spans == []
    
    def test_whitespace_only(self, mock_detector):
        """Should handle whitespace-only text."""
        normalized, spans = run_full_pipeline("   \n\t  ", mock_detector)
        
        assert isinstance(normalized, str)
        assert spans == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
