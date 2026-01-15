"""
Document Layout Detection Tests - Comprehensive Coverage
========================================================

Tests for chief_resident/image_protection/document_layout.py - document layout analysis.

Key functionality tested:
- LayoutClass enum and constants
- LayoutRegion dataclass
- LayoutAnalysisResult dataclass
- DocumentLayoutDetector initialization and configuration
- Post-processing (NMS, filtering, IOU)

NOTE: Tests that require cv2 or actual model files are excluded.
These tests focus on the core data structures and pure-Python logic.

Run with: pytest tests/test_document_layout.py -v
"""

import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from chief_resident.image_protection.document_layout import (
    LayoutClass,
    LAYOUT_CLASS_NAMES,
    LayoutRegion,
    LayoutAnalysisResult,
    DocumentLayoutDetector,
)



# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def temp_models_dir():
    """Create a temporary models directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def detector_for_postprocess(temp_models_dir):
    """Create detector for postprocessing tests (no model loading)."""
    detector = DocumentLayoutDetector(models_dir=temp_models_dir)
    # Set initialized to allow postprocessing method calls
    detector._initialized = True
    return detector


# =============================================================================
# LAYOUT CLASS TESTS
# =============================================================================

class TestLayoutClass:
    """Test LayoutClass enum."""

    def test_has_expected_classes(self):
        """Should have expected layout classes."""
        expected = [
            "TITLE", "TEXT", "ABANDON", "FIGURE", "FIGURE_CAPTION",
            "TABLE", "TABLE_CAPTION", "HEADER", "FOOTER", "REFERENCE", "EQUATION"
        ]

        for name in expected:
            assert hasattr(LayoutClass, name)

    def test_class_values_sequential(self):
        """Class values should be sequential from 0."""
        assert LayoutClass.TITLE.value == 0
        assert LayoutClass.TEXT.value == 1
        assert LayoutClass.ABANDON.value == 2

    def test_num_classes_is_eleven(self):
        """Should have exactly 11 classes."""
        assert len(LayoutClass) == 11

    def test_all_classes_have_names(self):
        """All classes should have human-readable names."""
        for cls in LayoutClass:
            assert cls in LAYOUT_CLASS_NAMES
            assert len(LAYOUT_CLASS_NAMES[cls]) > 0


class TestLayoutClassNames:
    """Test LAYOUT_CLASS_NAMES mapping."""

    def test_names_are_lowercase(self):
        """All names should be lowercase."""
        for name in LAYOUT_CLASS_NAMES.values():
            assert name == name.lower()

    def test_names_are_unique(self):
        """All names should be unique."""
        names = list(LAYOUT_CLASS_NAMES.values())
        assert len(names) == len(set(names))


# =============================================================================
# LAYOUT REGION TESTS
# =============================================================================

class TestLayoutRegion:
    """Test LayoutRegion dataclass."""

    def test_create_region(self):
        """Should create region with all fields."""
        region = LayoutRegion(
            x=10, y=20, width=100, height=50,
            confidence=0.9,
            layout_class=LayoutClass.TITLE,
        )

        assert region.x == 10
        assert region.y == 20
        assert region.width == 100
        assert region.height == 50
        assert region.confidence == 0.9
        assert region.layout_class == LayoutClass.TITLE

    def test_x2_property(self):
        """x2 should be x + width."""
        region = LayoutRegion(
            x=10, y=20, width=100, height=50,
            confidence=0.9, layout_class=LayoutClass.TEXT,
        )

        assert region.x2 == 110

    def test_y2_property(self):
        """y2 should be y + height."""
        region = LayoutRegion(
            x=10, y=20, width=100, height=50,
            confidence=0.9, layout_class=LayoutClass.TEXT,
        )

        assert region.y2 == 70

    def test_area_property(self):
        """area should be width * height."""
        region = LayoutRegion(
            x=0, y=0, width=100, height=50,
            confidence=0.9, layout_class=LayoutClass.TEXT,
        )

        assert region.area == 5000

    def test_bbox_property(self):
        """bbox should return (x1, y1, x2, y2) tuple."""
        region = LayoutRegion(
            x=10, y=20, width=100, height=50,
            confidence=0.9, layout_class=LayoutClass.TEXT,
        )

        assert region.bbox == (10, 20, 110, 70)

    def test_class_name_property(self):
        """class_name should return human-readable name."""
        region = LayoutRegion(
            x=0, y=0, width=100, height=50,
            confidence=0.9, layout_class=LayoutClass.TABLE,
        )

        assert region.class_name == "table"

    def test_center_property(self):
        """center should return center coordinates."""
        region = LayoutRegion(
            x=0, y=0, width=100, height=50,
            confidence=0.9, layout_class=LayoutClass.TEXT,
        )

        assert region.center == (50, 25)

    def test_to_dict(self):
        """to_dict should return serializable dict."""
        region = LayoutRegion(
            x=10, y=20, width=100, height=50,
            confidence=0.9123,
            layout_class=LayoutClass.HEADER,
        )

        d = region.to_dict()

        assert d["x"] == 10
        assert d["y"] == 20
        assert d["width"] == 100
        assert d["height"] == 50
        assert d["confidence"] == 0.912  # Rounded
        assert d["class"] == "header"


# =============================================================================
# LAYOUT ANALYSIS RESULT TESTS
# =============================================================================

class TestLayoutAnalysisResult:
    """Test LayoutAnalysisResult dataclass."""

    def test_create_result(self):
        """Should create result with fields."""
        regions = [
            LayoutRegion(x=0, y=0, width=100, height=50,
                         confidence=0.9, layout_class=LayoutClass.TITLE),
        ]

        result = LayoutAnalysisResult(
            regions=regions,
            processing_time_ms=50.5,
            image_width=1024,
            image_height=768,
        )

        assert len(result.regions) == 1
        assert result.processing_time_ms == 50.5
        assert result.image_width == 1024
        assert result.image_height == 768

    def test_get_regions_by_class(self):
        """Should filter regions by class."""
        regions = [
            LayoutRegion(x=0, y=0, width=100, height=50,
                         confidence=0.9, layout_class=LayoutClass.TITLE),
            LayoutRegion(x=0, y=100, width=100, height=200,
                         confidence=0.8, layout_class=LayoutClass.TEXT),
            LayoutRegion(x=0, y=400, width=100, height=50,
                         confidence=0.85, layout_class=LayoutClass.TEXT),
        ]

        result = LayoutAnalysisResult(
            regions=regions, processing_time_ms=10,
            image_width=100, image_height=500,
        )

        text_regions = result.get_regions_by_class(LayoutClass.TEXT)
        assert len(text_regions) == 2

        title_regions = result.get_regions_by_class(LayoutClass.TITLE)
        assert len(title_regions) == 1

    def test_has_tables_true(self):
        """has_tables should be True when tables present."""
        regions = [
            LayoutRegion(x=0, y=0, width=100, height=100,
                         confidence=0.9, layout_class=LayoutClass.TABLE),
        ]

        result = LayoutAnalysisResult(
            regions=regions, processing_time_ms=10,
            image_width=100, image_height=100,
        )

        assert result.has_tables is True

    def test_has_tables_false(self):
        """has_tables should be False when no tables."""
        regions = [
            LayoutRegion(x=0, y=0, width=100, height=100,
                         confidence=0.9, layout_class=LayoutClass.TEXT),
        ]

        result = LayoutAnalysisResult(
            regions=regions, processing_time_ms=10,
            image_width=100, image_height=100,
        )

        assert result.has_tables is False

    def test_has_figures_true(self):
        """has_figures should be True when figures present."""
        regions = [
            LayoutRegion(x=0, y=0, width=100, height=100,
                         confidence=0.9, layout_class=LayoutClass.FIGURE),
        ]

        result = LayoutAnalysisResult(
            regions=regions, processing_time_ms=10,
            image_width=100, image_height=100,
        )

        assert result.has_figures is True

    def test_to_dict(self):
        """to_dict should return summary dict."""
        regions = [
            LayoutRegion(x=0, y=0, width=100, height=50,
                         confidence=0.9, layout_class=LayoutClass.TITLE),
            LayoutRegion(x=0, y=100, width=100, height=200,
                         confidence=0.8, layout_class=LayoutClass.TEXT),
        ]

        result = LayoutAnalysisResult(
            regions=regions, processing_time_ms=45.678,
            image_width=1024, image_height=768,
        )

        d = result.to_dict()

        assert d["num_regions"] == 2
        assert d["processing_time_ms"] == 45.7  # Rounded
        assert d["image_size"] == [1024, 768]
        assert "title" in d["classes_found"]
        assert "text" in d["classes_found"]


# =============================================================================
# DOCUMENT LAYOUT DETECTOR INITIALIZATION TESTS
# =============================================================================

class TestDocumentLayoutDetectorInit:
    """Test DocumentLayoutDetector initialization."""

    def test_create_detector(self, temp_models_dir):
        """Should create detector."""
        detector = DocumentLayoutDetector(models_dir=temp_models_dir)

        assert detector is not None
        assert detector.models_dir == temp_models_dir

    def test_default_confidence_threshold(self, temp_models_dir):
        """Should have default confidence threshold."""
        detector = DocumentLayoutDetector(models_dir=temp_models_dir)

        assert detector.confidence_threshold == 0.35

    def test_custom_confidence_threshold(self, temp_models_dir):
        """Should accept custom confidence threshold."""
        detector = DocumentLayoutDetector(
            models_dir=temp_models_dir,
            confidence_threshold=0.5,
        )

        assert detector.confidence_threshold == 0.5

    def test_model_path_set(self, temp_models_dir):
        """Should set model path correctly."""
        detector = DocumentLayoutDetector(models_dir=temp_models_dir)

        assert detector.model_path == temp_models_dir / "yolo_doclayout.onnx"

    def test_not_initialized_by_default(self, temp_models_dir):
        """Should not be initialized by default."""
        detector = DocumentLayoutDetector(models_dir=temp_models_dir)

        assert detector.is_initialized is False

    def test_session_none_initially(self, temp_models_dir):
        """Session should be None initially."""
        detector = DocumentLayoutDetector(models_dir=temp_models_dir)

        assert detector._session is None


# =============================================================================
# DETECTOR AVAILABILITY TESTS
# =============================================================================

class TestDetectorAvailability:
    """Test detector availability checks."""

    def test_is_available_false_without_model(self, temp_models_dir):
        """is_available should be False when model not present."""
        detector = DocumentLayoutDetector(models_dir=temp_models_dir)

        assert detector.is_available is False

    def test_is_available_true_with_model(self, temp_models_dir):
        """is_available should be True when model present."""
        # Create fake model file
        model_path = temp_models_dir / "yolo_doclayout.onnx"
        model_path.write_bytes(b"fake model content")

        detector = DocumentLayoutDetector(models_dir=temp_models_dir)

        assert detector.is_available is True

    def test_is_initialized_false_before_load(self, temp_models_dir):
        """is_initialized should be False before loading."""
        detector = DocumentLayoutDetector(models_dir=temp_models_dir)

        assert detector.is_initialized is False

    def test_is_loading_false_initially(self, temp_models_dir):
        """is_loading should be False initially."""
        detector = DocumentLayoutDetector(models_dir=temp_models_dir)

        assert detector.is_loading is False


# =============================================================================
# DETECTOR LOADING TESTS
# =============================================================================

class TestDetectorLoading:
    """Test detector model loading."""

    def test_load_model_raises_without_file(self, temp_models_dir):
        """_load_model should raise FileNotFoundError without model."""
        detector = DocumentLayoutDetector(models_dir=temp_models_dir)

        with pytest.raises(FileNotFoundError):
            detector._load_model()

    def test_start_loading_sets_flag(self, temp_models_dir):
        """start_loading should set loading flag."""
        detector = DocumentLayoutDetector(models_dir=temp_models_dir)
        # Will fail to load but should set flag
        detector.start_loading()

        # Give thread time to start
        time.sleep(0.1)

        # Either started loading or already done
        assert detector._loading is True or detector._ready_event.is_set()


# =============================================================================
# DEPENDENCY AVAILABILITY TESTS
# =============================================================================

class TestRequiredDependencies:
    """Test that required dependencies are available."""

    def test_cv2_available(self):
        """cv2 (OpenCV) must be available for image processing."""
        try:
            import cv2
            assert cv2 is not None
        except ImportError:
            pytest.fail("cv2 (OpenCV) is required but not installed. Install with: pip install opencv-python")

    def test_numpy_available(self):
        """numpy must be available."""
        import numpy as np
        assert np is not None

    def test_onnxruntime_importable(self):
        """onnxruntime should be importable for model inference."""
        try:
            import onnxruntime as ort
            assert ort is not None
        except ImportError:
            pytest.fail("onnxruntime is required but not installed. Install with: pip install onnxruntime")


# =============================================================================
# POSTPROCESSING TESTS
# =============================================================================

class TestPostprocessing:
    """Test detection postprocessing."""

    def test_postprocess_filters_low_confidence(self, detector_for_postprocess):
        """_postprocess should filter low confidence detections."""
        # Create output with low confidence detection
        output = np.zeros((1, 15, 5), dtype=np.float32)
        output[0, 0, 0] = 512  # x_center
        output[0, 1, 0] = 512  # y_center
        output[0, 2, 0] = 100  # width
        output[0, 3, 0] = 100  # height
        output[0, 4 + LayoutClass.TEXT.value, 0] = 0.1  # Low confidence

        regions = detector_for_postprocess._postprocess(
            output, 1024, 1024, 1.0, 0, 0, 0.35
        )

        # Should filter out low confidence
        assert len(regions) == 0

    def test_postprocess_skips_abandon_class(self, detector_for_postprocess):
        """_postprocess should skip ABANDON class."""
        output = np.zeros((1, 15, 5), dtype=np.float32)
        output[0, 0, 0] = 512
        output[0, 1, 0] = 512
        output[0, 2, 0] = 100
        output[0, 3, 0] = 100
        output[0, 4 + LayoutClass.ABANDON.value, 0] = 0.9  # High confidence ABANDON

        regions = detector_for_postprocess._postprocess(
            output, 1024, 1024, 1.0, 0, 0, 0.35
        )

        # Should filter out ABANDON class
        assert all(r.layout_class != LayoutClass.ABANDON for r in regions)

    def test_postprocess_sorts_by_position(self, detector_for_postprocess):
        """_postprocess should sort regions by position."""
        output = np.zeros((1, 15, 3), dtype=np.float32)

        # Box at bottom
        output[0, 0, 0] = 512
        output[0, 1, 0] = 800
        output[0, 2, 0] = 100
        output[0, 3, 0] = 100
        output[0, 4 + LayoutClass.TEXT.value, 0] = 0.9

        # Box at top
        output[0, 0, 1] = 512
        output[0, 1, 1] = 100
        output[0, 2, 1] = 100
        output[0, 3, 1] = 100
        output[0, 4 + LayoutClass.TITLE.value, 1] = 0.9

        regions = detector_for_postprocess._postprocess(
            output, 1024, 1024, 1.0, 0, 0, 0.35
        )

        # Should return both detections sorted top to bottom
        assert len(regions) == 2, f"Expected 2 regions, got {len(regions)}"
        assert regions[0].y <= regions[1].y


# =============================================================================
# NMS TESTS
# =============================================================================

class TestNMS:
    """Test Non-Maximum Suppression."""

    def test_nms_removes_duplicates(self, detector_for_postprocess):
        """_nms should remove overlapping detections."""
        regions = [
            LayoutRegion(x=0, y=0, width=100, height=100,
                         confidence=0.9, layout_class=LayoutClass.TEXT),
            LayoutRegion(x=10, y=10, width=100, height=100,
                         confidence=0.8, layout_class=LayoutClass.TEXT),
        ]

        result = detector_for_postprocess._nms(regions)

        # Should keep only highest confidence
        assert len(result) == 1
        assert result[0].confidence == 0.9

    def test_nms_keeps_non_overlapping(self, detector_for_postprocess):
        """_nms should keep non-overlapping detections."""
        regions = [
            LayoutRegion(x=0, y=0, width=100, height=100,
                         confidence=0.9, layout_class=LayoutClass.TEXT),
            LayoutRegion(x=500, y=500, width=100, height=100,
                         confidence=0.8, layout_class=LayoutClass.TEXT),
        ]

        result = detector_for_postprocess._nms(regions)

        assert len(result) == 2

    def test_nms_per_class(self, detector_for_postprocess):
        """_nms_per_class should apply NMS separately per class."""
        regions = [
            # Overlapping TEXT regions
            LayoutRegion(x=0, y=0, width=100, height=100,
                         confidence=0.9, layout_class=LayoutClass.TEXT),
            LayoutRegion(x=10, y=10, width=100, height=100,
                         confidence=0.8, layout_class=LayoutClass.TEXT),
            # Overlapping TITLE regions (same position, different class)
            LayoutRegion(x=0, y=0, width=100, height=100,
                         confidence=0.85, layout_class=LayoutClass.TITLE),
        ]

        result = detector_for_postprocess._nms_per_class(regions)

        # Should keep one TEXT and one TITLE
        assert len(result) == 2

    def test_nms_empty_list(self, detector_for_postprocess):
        """_nms should handle empty list."""
        result = detector_for_postprocess._nms([])

        assert result == []


# =============================================================================
# IOU CALCULATION TESTS
# =============================================================================

class TestIOU:
    """Test IoU calculation."""

    def test_iou_identical_boxes(self):
        """IoU of identical boxes should be 1.0."""
        box = (0, 0, 100, 100)
        iou = DocumentLayoutDetector._iou(box, box)

        assert iou == 1.0

    def test_iou_no_overlap(self):
        """IoU of non-overlapping boxes should be 0.0."""
        box1 = (0, 0, 100, 100)
        box2 = (200, 200, 300, 300)
        iou = DocumentLayoutDetector._iou(box1, box2)

        assert iou == 0.0

    def test_iou_partial_overlap(self):
        """IoU of partially overlapping boxes should be between 0 and 1."""
        box1 = (0, 0, 100, 100)
        box2 = (50, 50, 150, 150)
        iou = DocumentLayoutDetector._iou(box1, box2)

        assert 0 < iou < 1

    def test_iou_contained_box(self):
        """IoU when one box contained in another."""
        outer = (0, 0, 200, 200)
        inner = (50, 50, 100, 100)
        iou = DocumentLayoutDetector._iou(outer, inner)

        # Inner area / outer area
        assert iou > 0


# =============================================================================
# WARM UP TESTS
# =============================================================================

class TestWarmUp:
    """Test model warm up."""

    def test_warm_up_not_initialized(self, temp_models_dir):
        """warm_up should do nothing if not initialized."""
        detector = DocumentLayoutDetector(models_dir=temp_models_dir)

        # Should not crash
        detector.warm_up()


# =============================================================================
# THREAD SAFETY TESTS
# =============================================================================

class TestThreadSafety:
    """Test thread safety."""

    def test_concurrent_start_loading(self, temp_models_dir):
        """Multiple start_loading calls should be safe."""
        detector = DocumentLayoutDetector(models_dir=temp_models_dir)

        threads = []
        for _ in range(5):
            t = threading.Thread(target=detector.start_loading)
            threads.append(t)
            t.start()

        for t in threads:
            t.join(timeout=1)

        # Should not crash

    def test_ensure_initialized_thread_safe(self, detector_for_postprocess):
        """_ensure_initialized should be thread safe."""
        results = []

        def run_check():
            try:
                detector_for_postprocess._ensure_initialized()
                results.append(True)
            except Exception:
                results.append(False)

        threads = [threading.Thread(target=run_check) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=1)

        assert all(results)


# =============================================================================
# CONSTANTS TESTS
# =============================================================================

class TestDetectorConstants:
    """Test detector constants."""

    def test_input_size_square(self):
        """INPUT_SIZE should be square."""
        assert DocumentLayoutDetector.INPUT_SIZE[0] == DocumentLayoutDetector.INPUT_SIZE[1]

    def test_input_size_1024(self):
        """INPUT_SIZE should be 1024."""
        assert DocumentLayoutDetector.INPUT_SIZE == (1024, 1024)

    def test_num_classes_matches_enum(self):
        """NUM_CLASSES should match LayoutClass enum."""
        assert DocumentLayoutDetector.NUM_CLASSES == len(LayoutClass)

    def test_model_filename_set(self):
        """MODEL_FILENAME should be set."""
        assert len(DocumentLayoutDetector.MODEL_FILENAME) > 0
        assert DocumentLayoutDetector.MODEL_FILENAME.endswith(".onnx")
