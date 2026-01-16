"""
Tests for HandwritingDetector - YOLO-based handwritten text detection.

Tests cover:
- HandwritingDetection dataclass
- HandwritingDetectionResult dataclass
- HandwritingDetector initialization
- Model loading (mocked)
- Image preprocessing
- Detection postprocessing
- NMS (Non-Maximum Suppression)
- Box expansion
- IOU calculation
- Threading for async loading
"""

import pytest
import numpy as np
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

from chief_resident.image_protection.handwriting_detection import (
    HandwritingDetection,
    HandwritingDetectionResult,
    HandwritingDetector,
)


# =============================================================================
# HANDWRITING DETECTION DATACLASS
# =============================================================================

class TestHandwritingDetection:
    """Tests for HandwritingDetection dataclass."""

    def test_creation(self):
        """Create HandwritingDetection with basic attributes."""
        detection = HandwritingDetection(
            x=10,
            y=20,
            width=100,
            height=50,
            confidence=0.85,
        )

        assert detection.x == 10
        assert detection.y == 20
        assert detection.width == 100
        assert detection.height == 50
        assert detection.confidence == 0.85
        assert detection.class_name == "handwriting"

    def test_x2_property(self):
        """x2 property returns x + width."""
        detection = HandwritingDetection(x=10, y=20, width=100, height=50, confidence=0.9)
        assert detection.x2 == 110

    def test_y2_property(self):
        """y2 property returns y + height."""
        detection = HandwritingDetection(x=10, y=20, width=100, height=50, confidence=0.9)
        assert detection.y2 == 70

    def test_area_property(self):
        """area property returns width * height."""
        detection = HandwritingDetection(x=10, y=20, width=100, height=50, confidence=0.9)
        assert detection.area == 5000

    def test_bbox_property(self):
        """bbox property returns (x1, y1, x2, y2) tuple."""
        detection = HandwritingDetection(x=10, y=20, width=100, height=50, confidence=0.9)
        assert detection.bbox == (10, 20, 110, 70)

    def test_to_dict(self):
        """to_dict returns serializable dictionary."""
        detection = HandwritingDetection(
            x=10,
            y=20,
            width=100,
            height=50,
            confidence=0.8567,
            class_name="handwriting",
        )

        d = detection.to_dict()

        assert d["x"] == 10
        assert d["y"] == 20
        assert d["width"] == 100
        assert d["height"] == 50
        assert d["confidence"] == 0.857  # Rounded to 3 decimals
        assert d["class"] == "handwriting"


# =============================================================================
# HANDWRITING DETECTION RESULT DATACLASS
# =============================================================================

class TestHandwritingDetectionResult:
    """Tests for HandwritingDetectionResult dataclass."""

    def test_creation(self):
        """Create HandwritingDetectionResult."""
        detections = [
            HandwritingDetection(x=10, y=10, width=50, height=30, confidence=0.9),
            HandwritingDetection(x=100, y=100, width=60, height=40, confidence=0.85),
        ]

        result = HandwritingDetectionResult(
            original_hash="abc123def456",
            regions_detected=2,
            detections=detections,
            processing_time_ms=150.5,
        )

        assert result.original_hash == "abc123def456"
        assert result.regions_detected == 2
        assert len(result.detections) == 2
        assert result.processing_time_ms == 150.5

    def test_to_audit_dict(self):
        """to_audit_dict returns audit-safe dictionary."""
        result = HandwritingDetectionResult(
            original_hash="abc123",
            regions_detected=3,
            detections=[],
            processing_time_ms=123.456789,
        )

        audit = result.to_audit_dict()

        assert audit["original_hash"] == "abc123"
        assert audit["regions_detected"] == 3
        assert audit["processing_time_ms"] == 123.5  # Rounded
        # Detections should NOT be in audit dict (may contain location info)
        assert "detections" not in audit


# =============================================================================
# HANDWRITING DETECTOR INITIALIZATION
# =============================================================================

class TestHandwritingDetectorInit:
    """Tests for HandwritingDetector initialization."""

    @pytest.fixture
    def temp_models_dir(self):
        """Create temporary models directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def test_init_sets_attributes(self, temp_models_dir):
        """Initialization sets expected attributes."""
        detector = HandwritingDetector(
            models_dir=temp_models_dir,
            confidence_threshold=0.5,
        )

        assert detector.models_dir == temp_models_dir
        assert detector.confidence_threshold == 0.5
        assert detector._session is None
        assert detector._initialized is False

    def test_default_confidence_threshold(self, temp_models_dir):
        """Default confidence threshold is 0.4."""
        detector = HandwritingDetector(models_dir=temp_models_dir)
        assert detector.confidence_threshold == 0.4

    def test_model_path_construction(self, temp_models_dir):
        """Model path is constructed correctly."""
        detector = HandwritingDetector(models_dir=temp_models_dir)
        expected = temp_models_dir / "yolov8n_handwriting_detection.onnx"
        assert detector.model_path == expected


# =============================================================================
# MODEL AVAILABILITY CHECKS
# =============================================================================

class TestModelAvailability:
    """Tests for model availability checking."""

    @pytest.fixture
    def temp_models_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def test_is_available_false_when_no_model(self, temp_models_dir):
        """is_available returns False when model file doesn't exist."""
        detector = HandwritingDetector(models_dir=temp_models_dir)
        assert detector.is_available is False

    def test_is_available_true_when_model_exists(self, temp_models_dir):
        """is_available returns True when model file exists."""
        model_path = temp_models_dir / "yolov8n_handwriting_detection.onnx"
        model_path.touch()

        detector = HandwritingDetector(models_dir=temp_models_dir)
        assert detector.is_available is True

    def test_is_initialized_false_initially(self, temp_models_dir):
        """is_initialized returns False before loading."""
        detector = HandwritingDetector(models_dir=temp_models_dir)
        assert detector.is_initialized is False

    def test_is_loading_false_initially(self, temp_models_dir):
        """is_loading returns False when not loading."""
        detector = HandwritingDetector(models_dir=temp_models_dir)
        assert detector.is_loading is False


# =============================================================================
# IOU CALCULATION
# =============================================================================

class TestIOUCalculation:
    """Tests for Intersection over Union calculation."""

    def test_iou_no_overlap(self):
        """IOU of non-overlapping boxes is 0."""
        box1 = (0, 0, 10, 10)
        box2 = (20, 20, 30, 30)

        iou = HandwritingDetector._iou(box1, box2)
        assert iou == 0.0

    def test_iou_complete_overlap(self):
        """IOU of identical boxes is 1."""
        box1 = (0, 0, 10, 10)
        box2 = (0, 0, 10, 10)

        iou = HandwritingDetector._iou(box1, box2)
        assert iou == 1.0

    def test_iou_partial_overlap(self):
        """IOU of partially overlapping boxes."""
        box1 = (0, 0, 10, 10)  # Area = 100
        box2 = (5, 5, 15, 15)  # Area = 100, overlap = 5*5 = 25

        iou = HandwritingDetector._iou(box1, box2)
        # Intersection = 25, Union = 100 + 100 - 25 = 175
        expected = 25 / 175
        assert abs(iou - expected) < 0.01

    def test_iou_one_contains_other(self):
        """IOU when one box contains another."""
        box1 = (0, 0, 20, 20)  # Area = 400
        box2 = (5, 5, 15, 15)  # Area = 100, contained in box1

        iou = HandwritingDetector._iou(box1, box2)
        # Intersection = 100, Union = 400
        expected = 100 / 400
        assert abs(iou - expected) < 0.01

    def test_iou_edge_touching(self):
        """IOU when boxes touch at edge is 0."""
        box1 = (0, 0, 10, 10)
        box2 = (10, 0, 20, 10)  # Right edge of box1 = left edge of box2

        iou = HandwritingDetector._iou(box1, box2)
        assert iou == 0.0


# =============================================================================
# NMS (NON-MAXIMUM SUPPRESSION)
# =============================================================================

class TestNMS:
    """Tests for Non-Maximum Suppression."""

    @pytest.fixture
    def detector(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            return HandwritingDetector(models_dir=Path(tmpdir))

    def test_nms_empty_list(self, detector):
        """NMS of empty list returns empty list."""
        result = detector._nms([])
        assert result == []

    def test_nms_single_detection(self, detector):
        """NMS of single detection returns same detection."""
        detection = HandwritingDetection(x=10, y=10, width=50, height=30, confidence=0.9)
        result = detector._nms([detection])
        assert len(result) == 1
        assert result[0] == detection

    def test_nms_removes_overlapping(self, detector):
        """NMS removes overlapping lower-confidence detections."""
        high_conf = HandwritingDetection(x=10, y=10, width=50, height=30, confidence=0.9)
        low_conf = HandwritingDetection(x=15, y=15, width=50, height=30, confidence=0.7)  # Overlaps

        result = detector._nms([low_conf, high_conf])

        # High confidence should win
        assert len(result) == 1
        assert result[0].confidence == 0.9

    def test_nms_keeps_non_overlapping(self, detector):
        """NMS keeps non-overlapping detections."""
        det1 = HandwritingDetection(x=10, y=10, width=50, height=30, confidence=0.9)
        det2 = HandwritingDetection(x=200, y=200, width=50, height=30, confidence=0.85)  # No overlap

        result = detector._nms([det1, det2])

        assert len(result) == 2


# =============================================================================
# BOX EXPANSION
# =============================================================================

class TestBoxExpansion:
    """Tests for detection box expansion."""

    @pytest.fixture
    def detector(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            return HandwritingDetector(models_dir=Path(tmpdir))

    def test_expand_box_normal(self, detector):
        """Box expansion adds margin around detection."""
        original = HandwritingDetection(x=100, y=100, width=200, height=100, confidence=0.9)

        expanded = detector._expand_box(original, img_w=640, img_h=480)

        # Box should be larger
        assert expanded.x <= original.x
        assert expanded.y <= original.y
        assert expanded.width >= original.width
        assert expanded.height >= original.height

    def test_expand_box_clamps_to_image(self, detector):
        """Box expansion doesn't exceed image bounds."""
        # Box at edge of image
        original = HandwritingDetection(x=0, y=0, width=100, height=100, confidence=0.9)

        expanded = detector._expand_box(original, img_w=640, img_h=480)

        # Should not have negative coordinates
        assert expanded.x >= 0
        assert expanded.y >= 0
        assert expanded.x + expanded.width <= 640
        assert expanded.y + expanded.height <= 480

    def test_expand_box_preserves_confidence(self, detector):
        """Expansion preserves confidence and class."""
        original = HandwritingDetection(x=100, y=100, width=50, height=30, confidence=0.85)

        expanded = detector._expand_box(original, img_w=640, img_h=480)

        assert expanded.confidence == original.confidence
        assert expanded.class_name == original.class_name


# =============================================================================
# PREPROCESSING
# =============================================================================

class TestPreprocessing:
    """Tests for image preprocessing."""

    @pytest.fixture
    def detector(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            return HandwritingDetector(models_dir=Path(tmpdir))

    def test_preprocess_rgb_image(self, detector):
        """Preprocess RGB image."""
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        blob, scale, pad_w, pad_h = detector._preprocess(image)

        # Output should be NCHW format
        assert blob.shape[0] == 1  # Batch
        assert blob.shape[1] == 3  # Channels
        assert blob.shape[2] == 640  # Height (INPUT_SIZE)
        assert blob.shape[3] == 640  # Width (INPUT_SIZE)

        # Should be float32 normalized to [0, 1]
        assert blob.dtype == np.float32
        assert blob.min() >= 0
        assert blob.max() <= 1

    def test_preprocess_returns_scale_and_padding(self, detector):
        """Preprocess returns scale and padding info."""
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        blob, scale, pad_w, pad_h = detector._preprocess(image)

        # Scale should be positive
        assert scale > 0

        # Padding should be non-negative
        assert pad_w >= 0
        assert pad_h >= 0


# =============================================================================
# POSTPROCESSING
# =============================================================================

class TestPostprocessing:
    """Tests for detection postprocessing."""

    @pytest.fixture
    def detector(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            return HandwritingDetector(models_dir=Path(tmpdir))

    def test_postprocess_filters_low_confidence(self, detector):
        """Postprocessing filters out low confidence detections."""
        # YOLO output format: [batch, channels, num_detections]
        # Shape (1, 5, 1) = 1 batch, 5 channels (x,y,w,h,conf), 1 detection
        # After transpose: (1, 5) = 1 detection with 5 values
        output = np.array([[[320], [240], [100], [50], [0.2]]])  # Low confidence

        detections = detector._postprocess(
            output,
            orig_w=640,
            orig_h=480,
            scale=1.0,
            pad_w=0,
            pad_h=0,
            conf_threshold=0.4,
        )

        assert len(detections) == 0  # Should be filtered

    def test_postprocess_keeps_high_confidence(self, detector):
        """Postprocessing keeps high confidence detections.

        Detection with 0.9 confidence should be kept when threshold is 0.4.
        """
        # YOLO output format: [batch, channels, num_detections]
        # Shape (1, 5, 1) = 1 batch, 5 channels (x,y,w,h,conf), 1 detection
        output = np.array([[[320], [240], [100], [50], [0.9]]])

        detections = detector._postprocess(
            output,
            orig_w=640,
            orig_h=480,
            scale=1.0,
            pad_w=0,
            pad_h=0,
            conf_threshold=0.4,
        )

        # High confidence detection should be kept (0.9 > 0.4)
        assert len(detections) >= 1, "High confidence detection (0.9) should be kept"
        assert detections[0].confidence >= 0.4, "Kept detection should meet threshold"


# =============================================================================
# DETECTION WITH MOCKED MODEL
# =============================================================================

class TestDetectionWithMockedModel:
    """Tests for full detection pipeline with mocked ONNX model."""

    @pytest.fixture
    def detector_with_mock_session(self):
        """Create detector with mocked ONNX session."""
        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = Path(tmpdir)
            model_path = models_dir / "yolov8n_handwriting_detection.onnx"
            model_path.touch()

            detector = HandwritingDetector(models_dir=models_dir)

            # Mock the session
            mock_session = MagicMock()
            mock_session.get_inputs.return_value = [MagicMock(name="images")]

            # Mock output: one detection at center with high confidence
            # YOLOv8 output shape is (batch, channels, num_detections) = (1, 5, 1)
            # where channels are [x_center, y_center, width, height, confidence]
            mock_output = np.array([[[320], [320], [100], [50], [0.9]]], dtype=np.float32)
            mock_session.run.return_value = [mock_output]

            detector._session = mock_session
            detector._initialized = True

            return detector

    def test_detect_rgb_image(self, detector_with_mock_session):
        """Detect on RGB image."""
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        detections = detector_with_mock_session.detect(image)

        # Mock returns one detection - verify it's processed
        assert len(detections) >= 1, "Mocked detector should return detection"

    def test_detect_grayscale_image(self, detector_with_mock_session):
        """Detect on grayscale image (auto-converted to RGB)."""
        image = np.random.randint(0, 255, (480, 640), dtype=np.uint8)

        detections = detector_with_mock_session.detect(image)

        # Mock returns one detection - verify grayscale conversion works
        assert len(detections) >= 1, "Grayscale should be auto-converted and processed"

    def test_detect_rgba_image(self, detector_with_mock_session):
        """Detect on RGBA image (alpha channel dropped)."""
        image = np.random.randint(0, 255, (480, 640, 4), dtype=np.uint8)

        detections = detector_with_mock_session.detect(image)

        # Mock returns one detection - verify RGBA alpha drop works
        assert len(detections) >= 1, "RGBA alpha channel should be dropped and processed"


# =============================================================================
# PROCESS METHOD
# =============================================================================

class TestProcessMethod:
    """Tests for the process() convenience method."""

    @pytest.fixture
    def detector_with_mock(self):
        """Create detector with mocked detection."""
        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = Path(tmpdir)
            model_path = models_dir / "yolov8n_handwriting_detection.onnx"
            model_path.touch()

            detector = HandwritingDetector(models_dir=models_dir)

            # Mock detect method
            detector.detect = MagicMock(return_value=[
                HandwritingDetection(x=100, y=100, width=50, height=30, confidence=0.9),
            ])

            detector._initialized = True

            return detector

    def test_process_returns_result(self, detector_with_mock):
        """process() returns HandwritingDetectionResult."""
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        result = detector_with_mock.process(image)

        assert isinstance(result, HandwritingDetectionResult)
        assert result.regions_detected == 1
        assert len(result.detections) == 1
        assert result.processing_time_ms > 0
        assert len(result.original_hash) == 16  # SHA256 truncated

    def test_process_calculates_hash(self, detector_with_mock):
        """process() calculates image hash correctly."""
        image1 = np.zeros((100, 100, 3), dtype=np.uint8)
        image2 = np.ones((100, 100, 3), dtype=np.uint8)

        result1 = detector_with_mock.process(image1)
        result2 = detector_with_mock.process(image2)

        # Different images should have different hashes
        assert result1.original_hash != result2.original_hash


# =============================================================================
# ASYNC LOADING
# =============================================================================

class TestAsyncLoading:
    """Tests for asynchronous model loading."""

    @pytest.fixture
    def temp_models_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def test_start_loading_sets_flag(self, temp_models_dir):
        """start_loading() sets loading flag."""
        model_path = temp_models_dir / "yolov8n_handwriting_detection.onnx"
        model_path.touch()

        detector = HandwritingDetector(models_dir=temp_models_dir)

        # Mock to prevent actual loading
        with patch.object(detector, '_background_load'):
            detector.start_loading()

            assert detector._loading is True

    def test_start_loading_only_once(self, temp_models_dir):
        """start_loading() only starts once."""
        model_path = temp_models_dir / "yolov8n_handwriting_detection.onnx"
        model_path.touch()

        detector = HandwritingDetector(models_dir=temp_models_dir)
        detector._loading = True  # Simulate already loading

        # Should not start again
        with patch.object(detector, '_background_load') as mock_load:
            detector.start_loading()
            mock_load.assert_not_called()


# =============================================================================
# ERROR HANDLING
# =============================================================================

class TestErrorHandling:
    """Tests for error handling scenarios."""

    @pytest.fixture
    def temp_models_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    def test_model_not_found_error(self, temp_models_dir):
        """FileNotFoundError when model doesn't exist."""
        detector = HandwritingDetector(models_dir=temp_models_dir)

        with pytest.raises(FileNotFoundError) as excinfo:
            detector._load_model()

        assert "not found" in str(excinfo.value).lower()

    def test_ensure_initialized_loads_model(self, temp_models_dir):
        """_ensure_initialized loads model if not loaded."""
        model_path = temp_models_dir / "yolov8n_handwriting_detection.onnx"
        model_path.touch()

        detector = HandwritingDetector(models_dir=temp_models_dir)

        with patch.object(detector, '_load_model') as mock_load:
            detector._ensure_initialized()
            mock_load.assert_called_once()

    def test_ensure_initialized_skips_if_loaded(self, temp_models_dir):
        """_ensure_initialized skips if already initialized."""
        detector = HandwritingDetector(models_dir=temp_models_dir)
        detector._initialized = True

        with patch.object(detector, '_load_model') as mock_load:
            detector._ensure_initialized()
            mock_load.assert_not_called()


# =============================================================================
# CONSTANTS AND CLASS ATTRIBUTES
# =============================================================================

class TestClassAttributes:
    """Tests for class constants and attributes."""

    def test_model_filename(self):
        """Model filename constant."""
        assert HandwritingDetector.MODEL_FILENAME == "yolov8n_handwriting_detection.onnx"

    def test_input_size(self):
        """Input size constant."""
        assert HandwritingDetector.INPUT_SIZE == (640, 640)

    def test_default_confidence_threshold(self):
        """Default confidence threshold."""
        assert HandwritingDetector.DEFAULT_CONFIDENCE_THRESHOLD == 0.4

    def test_nms_iou_threshold(self):
        """NMS IOU threshold."""
        assert HandwritingDetector.NMS_IOU_THRESHOLD == 0.45

    def test_box_expansion(self):
        """Box expansion percentage."""
        assert HandwritingDetector.BOX_EXPANSION == 0.05

    def test_class_names(self):
        """Class names for detection."""
        assert HandwritingDetector.CLASS_NAMES == ['handwriting']
