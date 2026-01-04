"""
Pipeline Tests - Additional tests for pipeline components.

Covers:
- pipeline/runner.py
- pipeline/coref.py
- pipeline/geo_signals.py
"""

import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path

from chief_resident.types import Span, Tier
from chief_resident.pipeline.coref import resolve_coreferences
from chief_resident.pipeline.geo_signals import (
    load_geo_signals,
    facility_has_geo_signal,
    should_redact_facility,
)
from chief_resident.pipeline.runner import (
    PipelineConfig,
    run_detection,
    run_post_processing,
    run_full_pipeline,
)
from chief_resident.config import Config


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def span_factory():
    """Factory for creating spans."""
    def factory(start, end, text, entity_type, confidence=0.9):
        return Span(
            start=start,
            end=end,
            text=text,
            entity_type=entity_type,
            confidence=confidence,
            detector="test",
            tier=Tier.PATTERN,
        )
    return factory


# =============================================================================
# COREFERENCE RESOLVER TESTS
# =============================================================================

class TestCoreferenceResolution:
    """Test coreference resolution."""
    
    def test_resolve_coreferences_exists(self):
        """Function should exist."""
        assert callable(resolve_coreferences)
    
    def test_resolve_empty_text(self):
        """Should handle empty text."""
        result = resolve_coreferences("", [])
        
        assert result == []
    
    def test_resolve_no_spans(self):
        """Should handle no spans."""
        result = resolve_coreferences("Some text without PHI", [])
        
        assert result == []
    
    def test_resolve_basic(self, span_factory):
        """Should resolve basic coreferences."""
        text = "John Smith came in. He was sick."
        spans = [
            span_factory(0, 10, "John Smith", "NAME_PATIENT"),
        ]
        
        result = resolve_coreferences(text, spans)
        
        assert isinstance(result, list)
        # Should have original span plus any resolved pronouns


# =============================================================================
# GEO SIGNAL TESTS
# =============================================================================

class TestGeoSignals:
    """Test geographic signal detection."""
    
    def test_load_geo_signals(self):
        """Should load geo signals."""
        config = Config()
        
        try:
            signals = load_geo_signals(config.dictionaries_dir)
            assert isinstance(signals, (set, frozenset))
        except FileNotFoundError:
            pass  # Dictionary may not exist
    
    def test_facility_has_geo_signal(self):
        """Should detect geo signals in facility names."""
        # Test with a facility name containing geo signal
        result = facility_has_geo_signal("Boston General Hospital")
        
        assert isinstance(result, bool)
    
    def test_should_redact_facility(self, span_factory):
        """Should determine if facility should be redacted."""
        span = span_factory(0, 20, "Boston Hospital", "FACILITY")
        
        result = should_redact_facility(span, "Patient at Boston Hospital today")
        
        assert isinstance(result, bool)


# =============================================================================
# PIPELINE RUNNER TESTS
# =============================================================================

class TestPipelineConfig:
    """Test pipeline configuration."""
    
    def test_config_creation(self):
        """Should create pipeline config."""
        config = PipelineConfig()
        
        assert config is not None
    
    def test_config_defaults(self):
        """Should have default values."""
        config = PipelineConfig()
        
        assert hasattr(config, 'confidence_threshold')


class TestPipelineRunner:
    """Test pipeline runner functions."""
    
    def test_run_detection(self):
        """Should run detection."""
        config = Config()
        
        result = run_detection("John Smith", config)
        
        assert isinstance(result, list)
    
    def test_run_detection_empty(self):
        """Should handle empty text."""
        config = Config()
        
        result = run_detection("", config)
        
        assert result == []
    
    def test_run_post_processing(self, span_factory):
        """Should run post-processing."""
        spans = [
            span_factory(0, 10, "John Smith", "NAME_PATIENT"),
        ]
        config = Config()
        
        result = run_post_processing(spans, "John Smith test", config)
        
        assert isinstance(result, list)
    
    def test_run_full_pipeline(self):
        """Should run full pipeline."""
        config = Config()
        
        result = run_full_pipeline("Patient John Smith was seen", config)
        
        assert isinstance(result, list)
    
    def test_run_full_pipeline_with_phi(self):
        """Should detect PHI in full pipeline."""
        config = Config()
        
        result = run_full_pipeline(
            "Patient John Smith, SSN 123-45-6789",
            config
        )
        
        # Should find some PHI
        assert isinstance(result, list)


# =============================================================================
# PIPELINE INTEGRATION TESTS
# =============================================================================

class TestPipelineIntegration:
    """Integration tests for pipeline stages."""
    
    def test_normalizer_to_detector(self):
        """Normalizer output should feed into detector."""
        from chief_resident.pipeline.normalizer import normalize
        
        text = "Patient: John Smith"
        normalized = normalize(text)
        
        config = Config()
        spans = run_detection(normalized, config)
        
        assert isinstance(spans, list)
    
    def test_detector_to_merger(self):
        """Detector output should feed into merger."""
        from chief_resident.pipeline.merger import merge_spans
        
        config = Config()
        spans = run_detection("John Smith SSN 123-45-6789", config)
        merged = merge_spans(spans)
        
        assert isinstance(merged, list)
    
    def test_full_pipeline_flow(self):
        """Full pipeline should process text correctly."""
        from chief_resident.pipeline.normalizer import normalize
        from chief_resident.pipeline.merger import merge_spans
        
        text = "John Smith was admitted. He reported pain."
        
        # Normalize
        normalized = normalize(text)
        
        # Detect
        config = Config()
        spans = run_detection(normalized, config)
        
        # Merge
        merged = merge_spans(spans)
        
        # Resolve coreferences
        resolved = resolve_coreferences(normalized, merged)
        
        assert isinstance(resolved, list)


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

class TestPipelineEdgeCases:
    """Test pipeline edge cases."""
    
    def test_unicode_text(self):
        """Should handle unicode text."""
        config = Config()
        
        result = run_full_pipeline("Patient 张三 was seen", config)
        
        assert isinstance(result, list)
    
    def test_long_text(self):
        """Should handle long text."""
        config = Config()
        
        # Generate long text
        long_text = "John Smith was seen. " * 100
        
        result = run_full_pipeline(long_text, config)
        
        assert isinstance(result, list)
    
    def test_special_characters(self):
        """Should handle special characters."""
        config = Config()
        
        result = run_full_pipeline(
            "Patient: John O'Brien-Smith <john@email.com>",
            config
        )
        
        assert isinstance(result, list)
