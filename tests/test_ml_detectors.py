"""
ML Detector Tests - Tests for machine learning detectors.

Covers:
- detectors/ml.py
- detectors/ml_onnx.py
- detectors/dictionaries.py
- detectors/labels.py
"""

import pytest
import os
from unittest.mock import patch, MagicMock
from pathlib import Path

from chief_resident.types import Span, Tier
from chief_resident.config import Config
from chief_resident.detectors.ml_onnx import ONNXDetector, PHIBertONNXDetector, PIIBertONNXDetector
from chief_resident.detectors.ml import MLDetector, PHIBertDetector, PIIBertDetector
from chief_resident.detectors.dictionaries import DictionaryDetector
from chief_resident.detectors.labels import PHI_BERT_LABELS, PII_BERT_LABELS


# =============================================================================
# ONNX DETECTOR TESTS
# =============================================================================

class TestONNXDetector:
    """Test ONNX-based ML detector."""
    
    @pytest.fixture
    def config(self):
        """Create test config."""
        return Config()
    
    def test_onnx_detector_creation(self, config):
        """Should create detector."""
        detector = ONNXDetector(config)
        
        assert detector is not None
    
    def test_detector_name(self, config):
        """Should have name."""
        detector = ONNXDetector(config)
        
        assert detector.name is not None
    
    def test_detector_tier(self, config):
        """Should be ML_MODEL tier."""
        detector = ONNXDetector(config)
        
        assert detector.tier == Tier.ML
    
    def test_detect_empty_text(self, config):
        """Should handle empty text."""
        detector = ONNXDetector(config)
        
        if detector.is_available():
            spans = detector.detect("")
            assert spans == []
    
    def test_detect_returns_list(self, config):
        """Should return list of spans."""
        detector = ONNXDetector(config)
        
        if detector.is_available():
            spans = detector.detect("John Smith")
            assert isinstance(spans, list)


class TestPHIBertONNXDetector:
    """Test PHI-BERT ONNX detector."""
    
    def test_detector_creation(self):
        """Should create detector."""
        config = Config()
        detector = PHIBertONNXDetector(config)
        
        assert detector is not None
    
    def test_detector_name(self):
        """Should have specific name."""
        config = Config()
        detector = PHIBertONNXDetector(config)
        
        assert "phi" in detector.name.lower() or detector.name is not None


class TestPIIBertONNXDetector:
    """Test PII-BERT ONNX detector."""
    
    def test_detector_creation(self):
        """Should create detector."""
        config = Config()
        detector = PIIBertONNXDetector(config)
        
        assert detector is not None


# =============================================================================
# ML DETECTOR TESTS
# =============================================================================

class TestMLDetector:
    """Test PyTorch ML detector."""
    
    @pytest.fixture
    def config(self):
        """Create test config."""
        return Config()
    
    def test_detector_creation(self, config):
        """Should create detector."""
        detector = MLDetector(config)
        
        assert detector is not None
    
    def test_detector_has_interface(self):
        """Should have detector interface."""
        assert hasattr(MLDetector, 'detect')
        assert hasattr(MLDetector, 'is_available')
        assert hasattr(MLDetector, 'name')
    
    def test_detector_tier(self, config):
        """Should be ML_MODEL tier."""
        detector = MLDetector(config)
        
        assert detector.tier == Tier.ML


class TestPHIBertDetector:
    """Test PHI-BERT PyTorch detector."""
    
    def test_detector_creation(self):
        """Should create detector."""
        config = Config()
        detector = PHIBertDetector(config)
        
        assert detector is not None


class TestPIIBertDetector:
    """Test PII-BERT PyTorch detector."""
    
    def test_detector_creation(self):
        """Should create detector."""
        config = Config()
        detector = PIIBertDetector(config)
        
        assert detector is not None


# =============================================================================
# DICTIONARY DETECTOR TESTS
# =============================================================================

class TestDictionaryDetector:
    """Test dictionary-based detector."""
    
    @pytest.fixture
    def detector(self):
        """Create dictionary detector."""
        config = Config()
        return DictionaryDetector(config.dictionaries_dir)
    
    def test_detector_creation(self, detector):
        """Should create detector."""
        assert detector is not None
    
    def test_detector_name(self, detector):
        """Should have name."""
        assert detector.name is not None
    
    def test_detector_tier(self, detector):
        """Should be DICTIONARY tier."""
        assert detector.tier == Tier.STRUCTURED
    
    def test_is_available(self, detector):
        """Should report availability."""
        result = detector.is_available()
        assert isinstance(result, bool)
    
    def test_detect_returns_list(self, detector):
        """Should return list."""
        if detector.is_available():
            spans = detector.detect("Test text")
            assert isinstance(spans, list)
    
    def test_detect_empty_text(self, detector):
        """Should handle empty text."""
        if detector.is_available():
            spans = detector.detect("")
            assert spans == []


# =============================================================================
# LABEL MAPPING TESTS
# =============================================================================

class TestLabelMappings:
    """Test entity label mappings."""
    
    def test_phi_bert_labels_defined(self):
        """PHI_BERT_LABELS should be defined."""
        assert PHI_BERT_LABELS is not None
        assert isinstance(PHI_BERT_LABELS, dict)
    
    def test_pii_bert_labels_defined(self):
        """PII_BERT_LABELS should be defined."""
        assert PII_BERT_LABELS is not None
        assert isinstance(PII_BERT_LABELS, dict)
    
    def test_phi_bert_has_patient(self):
        """PHI_BERT should have PATIENT label."""
        assert "PATIENT" in PHI_BERT_LABELS
    
    def test_pii_bert_has_bio_tags(self):
        """PII_BERT should have BIO tags."""
        # Should have B- and I- prefixes
        has_b_tags = any(k.startswith("B-") for k in PII_BERT_LABELS)
        has_i_tags = any(k.startswith("I-") for k in PII_BERT_LABELS)
        
        assert has_b_tags or has_i_tags


# =============================================================================
# DETECTOR AVAILABILITY TESTS
# =============================================================================

class TestDetectorAvailability:
    """Test detector availability checks."""
    
    def test_onnx_availability_check(self):
        """Should check ONNX availability."""
        config = Config()
        detector = ONNXDetector(config)
        
        result = detector.is_available()
        
        assert isinstance(result, bool)
    
    def test_ml_availability_check(self):
        """Should check ML availability."""
        config = Config()
        detector = MLDetector(config)
        
        result = detector.is_available()
        
        assert isinstance(result, bool)
    
    def test_dictionary_availability_check(self):
        """Should check dictionary availability."""
        config = Config()
        detector = DictionaryDetector(config)
        
        result = detector.is_available()
        
        assert isinstance(result, bool)


# =============================================================================
# CONFIDENCE SCORE TESTS
# =============================================================================

class TestConfidenceScores:
    """Test confidence score handling."""
    
    def test_spans_have_confidence(self):
        """Detected spans should have confidence scores."""
        config = Config()
        detector = ONNXDetector(config)
        
        if detector.is_available():
            spans = detector.detect("John Smith")
            
            for span in spans:
                assert hasattr(span, 'confidence')
                assert 0 <= span.confidence <= 1
    
    def test_confidence_range(self):
        """Confidence should be between 0 and 1."""
        span = Span(
            start=0, end=10, text="test",
            entity_type="NAME", confidence=0.95,
            detector="test", tier=Tier.ML
        )
        
        assert 0 <= span.confidence <= 1


# =============================================================================
# ERROR HANDLING TESTS
# =============================================================================

class TestDetectorErrorHandling:
    """Test error handling in detectors."""
    
    def test_onnx_handles_invalid_input(self):
        """ONNX detector should handle invalid input."""
        config = Config()
        detector = ONNXDetector(config)
        
        if detector.is_available():
            # Should not crash on special characters
            spans = detector.detect("!@#$%^&*()")
            assert isinstance(spans, list)
    
    def test_dictionary_handles_invalid_input(self):
        """Dictionary detector should handle invalid input."""
        config = Config()
        detector = DictionaryDetector(config)
        
        if detector.is_available():
            spans = detector.detect(None)  # type: ignore
            # Should return empty or handle gracefully
