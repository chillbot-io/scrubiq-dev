"""
ML Detector Tests - Comprehensive Coverage
==========================================

Tests for chief_resident/detectors/ml.py - ML-based detection infrastructure.

Key functionality tested:
- Device detection (CPU/CUDA)
- MLDetector base class
- Model loading and inference
- Label mapping

Run with: pytest tests/test_detectors_ml.py -v
"""

import pytest
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

from chief_resident.detectors.ml import (
    get_device,
    get_device_info,
    MLDetector,
)
from chief_resident.types import Tier


# =============================================================================
# DEVICE DETECTION TESTS
# =============================================================================

class TestGetDevice:
    """Test device detection function."""

    def test_cpu_forced(self):
        """Should return -1 (CPU) when forced."""
        device = get_device(device_config="cpu")
        assert device == -1

    @patch.dict(os.environ, {"CHIEF_RESIDENT_DEVICE": "cpu"})
    def test_env_override_cpu(self):
        """Environment variable should override config."""
        device = get_device(device_config="cuda")
        assert device == -1

    def test_auto_returns_valid_device(self):
        """Auto config should return valid device (-1 for CPU or >= 0 for GPU)."""
        device = get_device(device_config="auto")
        assert device >= -1  # -1 = CPU, 0+ = CUDA device

    def test_cuda_requested_returns_valid_device(self):
        """CUDA config should return device or fallback to CPU."""
        device = get_device(device_config="cuda")
        # Either returns a CUDA device (>= 0) or falls back to CPU (-1)
        assert device >= -1


# =============================================================================
# DEVICE INFO TESTS
# =============================================================================

class TestGetDeviceInfo:
    """Test device info retrieval."""

    def test_returns_dict(self):
        """Should return dict with expected keys."""
        info = get_device_info()

        assert isinstance(info, dict)
        assert "device" in info
        assert "cuda_available" in info

    def test_has_torch_version_if_installed(self):
        """Should include torch version if available."""
        info = get_device_info()

        # If torch is installed, should have version
        if info.get("torch_version"):
            assert isinstance(info["torch_version"], str)


# =============================================================================
# ML DETECTOR BASE CLASS TESTS
# =============================================================================

class TestMLDetectorBase:
    """Test MLDetector base class."""

    def test_init_default_values(self):
        """Should initialize with default values."""
        detector = MLDetector()

        assert detector.model_path is None
        assert detector.device_config == "auto"
        assert detector._loaded is False
        assert detector._model is None

    def test_init_with_path(self, tmp_path):
        """Should accept model path."""
        model_path = tmp_path / "model"
        detector = MLDetector(model_path=model_path)

        assert detector.model_path == model_path

    def test_init_with_device(self):
        """Should accept device config."""
        detector = MLDetector(device="cpu")

        assert detector.device_config == "cpu"

    def test_is_available_false_when_not_loaded(self):
        """Should return False when not loaded."""
        detector = MLDetector()

        assert detector.is_available() is False

    def test_is_available_true_when_loaded(self):
        """Should return True when loaded."""
        detector = MLDetector()
        detector._loaded = True

        assert detector.is_available() is True

    def test_get_device_used_not_loaded(self):
        """Should return 'not loaded' before loading."""
        detector = MLDetector()

        assert detector.get_device_used() == "not loaded"

    def test_get_device_used_cpu(self):
        """Should return 'cpu' when using CPU."""
        detector = MLDetector()
        detector._device_id = -1

        assert detector.get_device_used() == "cpu"

    def test_get_device_used_cuda(self):
        """Should return 'cuda:N' when using GPU."""
        detector = MLDetector()
        detector._device_id = 0

        assert detector.get_device_used() == "cuda:0"

    def test_tier_is_ml(self):
        """Should have ML tier."""
        assert MLDetector.tier == Tier.ML

    def test_name(self):
        """Should have 'ml' name."""
        assert MLDetector.name == "ml"


# =============================================================================
# MODEL LOADING TESTS
# =============================================================================

class TestModelLoading:
    """Test model loading behavior."""

    def test_load_without_path_returns_false(self):
        """Should return False when loading without path."""
        detector = MLDetector()

        result = detector.load()

        assert result is False

    def test_load_missing_model_returns_false(self, tmp_path):
        """Should return False when model file missing."""
        detector = MLDetector(model_path=tmp_path / "nonexistent")

        result = detector.load()

        assert result is False

    def test_load_checks_for_model_files(self, tmp_path):
        """Should check for required model files."""
        model_dir = tmp_path / "model"
        model_dir.mkdir()

        # Only create config.json, no weights
        (model_dir / "config.json").write_text("{}")

        detector = MLDetector(model_path=model_dir)
        result = detector.load()

        assert result is False


# =============================================================================
# DETECTION INTERFACE TESTS
# =============================================================================

class TestDetectionInterface:
    """Test detection interface."""

    def test_detect_without_loading_returns_empty(self):
        """Should return empty list when not loaded."""
        detector = MLDetector()

        result = detector.detect("Some text")

        assert result == []

    def test_detect_returns_list(self):
        """Detect should return list of spans."""
        detector = MLDetector()
        detector._loaded = True
        detector._pipeline = MagicMock(return_value=[])

        result = detector.detect("Test text")

        assert isinstance(result, list)

    def test_detect_handles_pipeline_error(self):
        """Should handle pipeline errors gracefully."""
        detector = MLDetector()
        detector._loaded = True
        detector._pipeline = MagicMock(side_effect=Exception("Pipeline error"))

        result = detector.detect("Test text")

        assert result == []


# =============================================================================
# LABEL MAPPING TESTS
# =============================================================================

class TestLabelMapping:
    """Test label mapping functionality."""

    def test_default_label_map_empty(self):
        """Default label map should be empty."""
        assert MLDetector.label_map == {}

    def test_label_map_inheritance(self):
        """Subclasses can override label map."""
        class CustomMLDetector(MLDetector):
            label_map = {"B-PER": "NAME", "I-PER": "NAME"}

        detector = CustomMLDetector()
        assert detector.label_map == {"B-PER": "NAME", "I-PER": "NAME"}


# =============================================================================
# DEVICE SELECTION TESTS
# =============================================================================

class TestDeviceSelection:
    """Test device selection behavior."""

    def test_cuda_device_id_attribute(self):
        """Should store custom CUDA device ID."""
        detector = MLDetector(cuda_device_id=2)

        assert detector.cuda_device_id == 2

    def test_default_cuda_device_id(self):
        """Should default to device 0."""
        detector = MLDetector()

        assert detector.cuda_device_id == 0


# =============================================================================
# SPAN DETECTION TESTS
# =============================================================================

class TestSpanDetection:
    """Test span detection from pipeline results."""

    def test_detect_creates_spans_from_results(self):
        """Should create Span objects from pipeline results."""
        detector = MLDetector()
        detector._loaded = True
        detector.label_map = {"B-PER": "NAME", "PER": "NAME"}

        # Mock pipeline result
        detector._pipeline = MagicMock(return_value=[
            {
                "entity_group": "PER",
                "start": 8,
                "end": 12,
                "score": 0.95,
            }
        ])

        result = detector.detect("Patient John visited")

        assert len(result) == 1
        assert result[0].entity_type == "NAME"
        assert result[0].confidence == 0.95

    def test_detect_expands_to_word_boundaries(self):
        """Should expand spans to word boundaries."""
        detector = MLDetector()
        detector._loaded = True
        detector.label_map = {"PER": "NAME"}

        # Mock partial word detection
        detector._pipeline = MagicMock(return_value=[
            {
                "entity_group": "PER",
                "start": 9,  # Mid-word
                "end": 13,   # Mid-word
                "score": 0.9,
            }
        ])

        result = detector.detect("Patient Johnson arrived")

        # Should expand to full word "Johnson"
        assert len(result) == 1
        assert "Johnson" in result[0].text
