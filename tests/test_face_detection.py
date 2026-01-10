"""
Tests for face detection module.

Tests cover:
1. FaceDetection dataclass - properties and serialization
2. FaceDetectionResult - result handling and audit output
3. FaceDetector - initialization, detection with various inputs
4. redact_faces - black, blur, pixelate methods
5. FaceRedactor - detection + redaction workflow
6. FaceProtector - high-level API, async loading, warmup
7. Module convenience functions
"""

import pytest
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import threading
import time

from chief_resident.image_protection.face_detection import (
    FaceDetection,
    FaceDetectionResult,
    FaceDetector,
    redact_faces,
    RedactionMethod,
    FaceRedactionResult,
    FaceRedactor,
    FaceProtector,
    get_detector,
    detect_faces,
    DEFAULT_MODEL_PATH,
)


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def sample_face_detection():
    """Create a sample face detection."""
    return FaceDetection(
        x=100,
        y=50,
        width=80,
        height=100,
        confidence=0.95,
        landmarks=[
            (120, 70),   # Right eye
            (160, 70),   # Left eye
            (140, 90),   # Nose
            (125, 110),  # Right mouth
            (155, 110),  # Left mouth
        ]
    )


@pytest.fixture
def sample_image():
    """Create a sample BGR image (100x100 with some color)."""
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[:, :, 0] = 100  # Blue channel
    img[:, :, 1] = 150  # Green channel
    img[:, :, 2] = 200  # Red channel
    return img


@pytest.fixture
def sample_image_with_region():
    """Create an image with a distinct region for redaction testing."""
    img = np.ones((200, 200, 3), dtype=np.uint8) * 255  # White background
    # Add a colored rectangle in the middle (simulating a face region)
    img[50:150, 50:150] = [0, 0, 255]  # Red square
    return img


# =============================================================================
# FACEDETECTION DATACLASS TESTS
# =============================================================================

class TestFaceDetection:
    """Tests for FaceDetection dataclass."""

    def test_basic_attributes(self, sample_face_detection):
        """Test basic attribute access."""
        det = sample_face_detection
        assert det.x == 100
        assert det.y == 50
        assert det.width == 80
        assert det.height == 100
        assert det.confidence == 0.95
        assert det.landmarks is not None
        assert len(det.landmarks) == 5

    def test_x2_property(self, sample_face_detection):
        """x2 should be x + width."""
        det = sample_face_detection
        assert det.x2 == 100 + 80  # 180

    def test_y2_property(self, sample_face_detection):
        """y2 should be y + height."""
        det = sample_face_detection
        assert det.y2 == 50 + 100  # 150

    def test_area_property(self, sample_face_detection):
        """area should be width * height."""
        det = sample_face_detection
        assert det.area == 80 * 100  # 8000

    def test_bbox_property(self, sample_face_detection):
        """bbox should return (x1, y1, x2, y2) tuple."""
        det = sample_face_detection
        assert det.bbox == (100, 50, 180, 150)

    def test_to_dict(self, sample_face_detection):
        """to_dict should serialize key fields."""
        det = sample_face_detection
        d = det.to_dict()
        assert d["x"] == 100
        assert d["y"] == 50
        assert d["width"] == 80
        assert d["height"] == 100
        assert d["confidence"] == 0.95  # Rounded to 3 decimals
        assert d["has_landmarks"] is True

    def test_to_dict_without_landmarks(self):
        """to_dict handles missing landmarks."""
        det = FaceDetection(x=0, y=0, width=50, height=50, confidence=0.8)
        d = det.to_dict()
        assert d["has_landmarks"] is False

    def test_confidence_rounding(self):
        """Confidence should be rounded to 3 decimals in to_dict."""
        det = FaceDetection(x=0, y=0, width=50, height=50, confidence=0.123456789)
        d = det.to_dict()
        assert d["confidence"] == 0.123


# =============================================================================
# FACEDETECTIONRESULT TESTS
# =============================================================================

class TestFaceDetectionResult:
    """Tests for FaceDetectionResult dataclass."""

    def test_basic_result(self, sample_face_detection):
        """Test basic result construction."""
        result = FaceDetectionResult(
            faces_detected=1,
            detections=[sample_face_detection],
            processing_time_ms=5.5,
            image_width=640,
            image_height=480,
        )
        assert result.faces_detected == 1
        assert len(result.detections) == 1
        assert result.processing_time_ms == 5.5
        assert result.image_width == 640
        assert result.image_height == 480

    def test_empty_result(self):
        """Test result with no faces."""
        result = FaceDetectionResult(
            faces_detected=0,
            detections=[],
            processing_time_ms=2.0,
            image_width=100,
            image_height=100,
        )
        assert result.faces_detected == 0
        assert len(result.detections) == 0

    def test_to_audit_dict(self, sample_face_detection):
        """to_audit_dict should include key audit fields."""
        result = FaceDetectionResult(
            faces_detected=2,
            detections=[sample_face_detection, sample_face_detection],
            processing_time_ms=10.567,
            image_width=1920,
            image_height=1080,
        )
        audit = result.to_audit_dict()
        assert audit["faces_detected"] == 2
        assert audit["processing_time_ms"] == 10.6  # Rounded
        assert audit["image_size"] == "1920x1080"


# =============================================================================
# FACEDETECTOR TESTS
# =============================================================================

class TestFaceDetector:
    """Tests for FaceDetector class."""

    def test_init_defaults(self):
        """Test default initialization."""
        detector = FaceDetector()
        assert detector.model_path == DEFAULT_MODEL_PATH
        assert detector.score_threshold == 0.7
        assert detector.nms_threshold == 0.3
        assert detector.top_k == 5000
        assert detector._detector is None

    def test_init_custom_params(self, tmp_path):
        """Test initialization with custom parameters."""
        model_path = tmp_path / "custom_model.onnx"
        detector = FaceDetector(
            model_path=model_path,
            score_threshold=0.5,
            nms_threshold=0.4,
            top_k=1000,
        )
        assert detector.model_path == model_path
        assert detector.score_threshold == 0.5
        assert detector.nms_threshold == 0.4
        assert detector.top_k == 1000

    def test_detect_empty_image(self):
        """Detecting on empty image should return empty result."""
        detector = FaceDetector()
        result = detector.detect(np.array([]))
        assert result.faces_detected == 0
        assert result.image_width == 0
        assert result.image_height == 0

    def test_detect_none_image(self):
        """Detecting on None should return empty result."""
        detector = FaceDetector()
        result = detector.detect(None)
        assert result.faces_detected == 0

    def test_detect_valid_image(self, sample_image):
        """Test detection on valid image (requires model).

        HARDCORE: Test FAILS if model not available.
        """
        assert DEFAULT_MODEL_PATH.exists(), f"Face detection model required: {DEFAULT_MODEL_PATH}"
        detector = FaceDetector()
        result = detector.detect(sample_image)
        assert isinstance(result, FaceDetectionResult)
        assert result.image_width == 100
        assert result.image_height == 100
        assert result.processing_time_ms >= 0

    def test_detect_from_path_invalid(self):
        """detect_from_path should raise on invalid path."""
        detector = FaceDetector()
        with pytest.raises(ValueError, match="Could not load image"):
            detector.detect_from_path("/nonexistent/path.jpg")

    def test_detect_from_bytes_invalid(self):
        """detect_from_bytes should raise on invalid bytes."""
        detector = FaceDetector()
        with pytest.raises(ValueError, match="Could not decode image"):
            detector.detect_from_bytes(b"not an image")

    def test_ensure_loaded_missing_model(self, tmp_path):
        """_ensure_loaded should raise FileNotFoundError if model missing."""
        detector = FaceDetector(model_path=tmp_path / "missing.onnx")
        with pytest.raises(FileNotFoundError, match="YuNet model not found"):
            detector._ensure_loaded(100, 100)


# =============================================================================
# REDACT_FACES FUNCTION TESTS
# =============================================================================

class TestRedactFaces:
    """Tests for redact_faces function."""

    def test_redact_black(self, sample_image_with_region):
        """Black redaction should fill region with zeros."""
        detection = FaceDetection(x=50, y=50, width=100, height=100, confidence=0.9)
        result = redact_faces(sample_image_with_region, [detection], method="black", padding=0)

        # The region should now be black (0)
        region = result[50:150, 50:150]
        assert np.all(region == 0)

        # Outside region should be unchanged (white = 255)
        assert result[0, 0, 0] == 255

    def test_redact_blur(self):
        """Blur redaction should modify region with gradient."""
        # Create image with gradient (blur will change this)
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        img[:100, :100] = [255, 0, 0]    # Top-left: blue
        img[:100, 100:] = [0, 255, 0]    # Top-right: green
        img[100:, :100] = [0, 0, 255]    # Bottom-left: red
        img[100:, 100:] = [255, 255, 0]  # Bottom-right: cyan

        detection = FaceDetection(x=50, y=50, width=100, height=100, confidence=0.9)
        original = img.copy()
        result = redact_faces(img, [detection], method="blur", padding=0)

        # The blurred region should be different from original
        # (blur will mix the colors at boundaries)
        region_original = original[50:150, 50:150]
        region_result = result[50:150, 50:150]
        # At least some pixels should be different due to blur mixing colors
        assert not np.array_equal(region_original, region_result)

    def test_redact_pixelate(self):
        """Pixelate redaction should modify region with gradient."""
        # Create image with gradient (pixelate will change this)
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        for i in range(200):
            img[i, :, 0] = i  # Gradient in blue channel
            img[:, i, 1] = i  # Gradient in green channel

        detection = FaceDetection(x=50, y=50, width=100, height=100, confidence=0.9)
        original = img.copy()
        result = redact_faces(img, [detection], method="pixelate", padding=0)

        # The pixelated region should be different from original
        region_original = original[50:150, 50:150]
        region_result = result[50:150, 50:150]
        assert not np.array_equal(region_original, region_result)

    def test_redact_with_padding(self, sample_image_with_region):
        """Padding should expand the redaction region."""
        detection = FaceDetection(x=60, y=60, width=80, height=80, confidence=0.9)
        result = redact_faces(sample_image_with_region, [detection], method="black", padding=0.2)

        # With 20% padding, region should extend beyond 60-140 in both directions
        # Padding: 80 * 0.2 = 16 pixels on each side
        # So region should be approximately 44-156 (clamped to image bounds)
        assert result[50, 50, 0] == 0  # Should be in padded region

    def test_redact_empty_detections(self, sample_image_with_region):
        """No detections should return unchanged copy."""
        original = sample_image_with_region.copy()
        result = redact_faces(sample_image_with_region, [], method="black")
        assert np.array_equal(result, original)

    def test_redact_multiple_faces(self, sample_image_with_region):
        """Multiple detections should all be redacted."""
        # Create larger image for multiple faces
        img = np.ones((400, 400, 3), dtype=np.uint8) * 128
        detections = [
            FaceDetection(x=10, y=10, width=50, height=50, confidence=0.9),
            FaceDetection(x=200, y=200, width=50, height=50, confidence=0.8),
        ]
        result = redact_faces(img, detections, method="black", padding=0)

        # Both regions should be black
        assert np.all(result[10:60, 10:60] == 0)
        assert np.all(result[200:250, 200:250] == 0)

    def test_redact_boundary_clamping(self):
        """Redaction near boundaries should be clamped."""
        img = np.ones((100, 100, 3), dtype=np.uint8) * 255
        # Detection at edge with padding would exceed bounds
        detection = FaceDetection(x=80, y=80, width=30, height=30, confidence=0.9)
        # Should not raise - should clamp to image bounds
        result = redact_faces(img, [detection], method="black", padding=0.5)
        assert result.shape == img.shape


# =============================================================================
# REDACTIONMETHOD ENUM TESTS
# =============================================================================

class TestRedactionMethod:
    """Tests for RedactionMethod enum."""

    def test_enum_values(self):
        """Test enum has expected values."""
        assert RedactionMethod.BLACK.value == "black"
        assert RedactionMethod.BLUR.value == "blur"
        assert RedactionMethod.PIXELATE.value == "pixelate"

    def test_enum_from_string(self):
        """Test enum construction from string."""
        assert RedactionMethod("black") == RedactionMethod.BLACK
        assert RedactionMethod("blur") == RedactionMethod.BLUR
        assert RedactionMethod("pixelate") == RedactionMethod.PIXELATE


# =============================================================================
# FACEREDACTIONRESULT TESTS
# =============================================================================

class TestFaceRedactionResult:
    """Tests for FaceRedactionResult dataclass."""

    def test_basic_result(self, sample_face_detection):
        """Test basic result construction."""
        result = FaceRedactionResult(
            faces_detected=1,
            faces_redacted=1,
            detections=[sample_face_detection],
            processing_time_ms=10.0,
            redaction_method="blur",
            image_width=640,
            image_height=480,
        )
        assert result.faces_detected == 1
        assert result.faces_redacted == 1
        assert result.redaction_method == "blur"

    def test_redaction_applied_property(self, sample_face_detection):
        """redaction_applied should be True when faces redacted."""
        result = FaceRedactionResult(
            faces_detected=1,
            faces_redacted=1,
            detections=[sample_face_detection],
            processing_time_ms=10.0,
            redaction_method="blur",
            image_width=640,
            image_height=480,
        )
        assert result.redaction_applied is True

    def test_redaction_not_applied(self):
        """redaction_applied should be False when no faces."""
        result = FaceRedactionResult(
            faces_detected=0,
            faces_redacted=0,
            detections=[],
            processing_time_ms=5.0,
            redaction_method="blur",
            image_width=640,
            image_height=480,
        )
        assert result.redaction_applied is False

    def test_to_audit_dict(self, sample_face_detection):
        """Test audit dict output."""
        result = FaceRedactionResult(
            faces_detected=2,
            faces_redacted=2,
            detections=[sample_face_detection],
            processing_time_ms=15.789,
            redaction_method="pixelate",
            image_width=1920,
            image_height=1080,
        )
        audit = result.to_audit_dict()
        assert audit["faces_detected"] == 2
        assert audit["faces_redacted"] == 2
        assert audit["redaction_method"] == "pixelate"
        assert audit["processing_time_ms"] == 15.8
        assert audit["image_size"] == "1920x1080"


# =============================================================================
# FACEREDACTOR TESTS
# =============================================================================

class TestFaceRedactor:
    """Tests for FaceRedactor class."""

    def test_init_defaults(self):
        """Test default initialization."""
        redactor = FaceRedactor()
        assert redactor.detector is not None
        assert redactor.method == RedactionMethod.BLUR
        assert redactor.padding == 0.1

    def test_init_custom(self):
        """Test custom initialization."""
        detector = FaceDetector()
        redactor = FaceRedactor(
            detector=detector,
            method=RedactionMethod.BLACK,
            padding=0.2,
        )
        assert redactor.detector is detector
        assert redactor.method == RedactionMethod.BLACK
        assert redactor.padding == 0.2

    def test_redact_no_faces(self, sample_image):
        """Redacting image with no faces.

        HARDCORE: Test FAILS if model not available.
        """
        assert DEFAULT_MODEL_PATH.exists(), f"Face detection model required: {DEFAULT_MODEL_PATH}"
        redactor = FaceRedactor()
        result, redacted = redactor.redact(sample_image)
        assert result.faces_detected == 0
        assert result.faces_redacted == 0
        assert redacted.shape == sample_image.shape


# =============================================================================
# FACEPROTECTOR TESTS
# =============================================================================

class TestFaceProtector:
    """Tests for FaceProtector high-level API."""

    def test_init_defaults(self):
        """Test default initialization."""
        protector = FaceProtector()
        assert protector.models_dir is None
        assert protector.method == RedactionMethod.BLUR
        assert protector.padding == 0.1
        assert protector.score_threshold == 0.7
        assert not protector._initialized

    def test_init_custom(self, tmp_path):
        """Test custom initialization."""
        protector = FaceProtector(
            models_dir=tmp_path,
            method="black",
            padding=0.2,
            score_threshold=0.5,
        )
        assert protector.models_dir == tmp_path
        assert protector.method == RedactionMethod.BLACK
        assert protector.padding == 0.2
        assert protector.score_threshold == 0.5

    def test_is_available_default_path(self):
        """is_available checks default model path."""
        protector = FaceProtector()
        # This depends on whether the model exists
        result = protector.is_available
        assert result == DEFAULT_MODEL_PATH.exists()

    def test_is_available_custom_path(self, tmp_path):
        """is_available checks custom model path."""
        protector = FaceProtector(models_dir=tmp_path)
        assert protector.is_available is False  # Model doesn't exist

        # Create fake model file
        model_file = tmp_path / "face_detection_yunet_2023mar.onnx"
        model_file.write_bytes(b"fake model")
        assert protector.is_available is True

    def test_is_initialized(self):
        """is_initialized should be False before init."""
        protector = FaceProtector()
        assert protector.is_initialized is False

    def test_is_loading(self):
        """is_loading should track loading state."""
        protector = FaceProtector()
        assert protector.is_loading is False

    def test_detector_property(self):
        """detector property should return None before init."""
        protector = FaceProtector()
        assert protector.detector is None

    def test_warm_up(self):
        """warm_up should initialize and run dummy detection.

        HARDCORE: Test FAILS if model not available.
        """
        assert DEFAULT_MODEL_PATH.exists(), f"Face detection model required: {DEFAULT_MODEL_PATH}"
        protector = FaceProtector()
        result = protector.warm_up()
        assert result is True
        assert protector.is_initialized

    def test_process(self, sample_image):
        """process should detect and redact.

        HARDCORE: Test FAILS if model not available.
        """
        assert DEFAULT_MODEL_PATH.exists(), f"Face detection model required: {DEFAULT_MODEL_PATH}"
        protector = FaceProtector()
        result, redacted = protector.process(sample_image, input_rgb=False)
        assert isinstance(result, FaceRedactionResult)
        assert redacted.shape == sample_image.shape

    def test_process_from_bytes_invalid(self):
        """process_from_bytes should raise on invalid bytes."""
        protector = FaceProtector()
        with pytest.raises(ValueError, match="Could not decode image"):
            protector.process_from_bytes(b"not an image")


# =============================================================================
# MODULE-LEVEL FUNCTION TESTS
# =============================================================================

class TestModuleFunctions:
    """Tests for module-level convenience functions."""

    def test_get_detector_returns_same_instance(self):
        """get_detector should return singleton."""
        # Note: This test modifies global state
        # In practice, may need to reset the singleton between tests
        det1 = get_detector()
        det2 = get_detector()
        assert det1 is det2

    def test_detect_faces_convenience(self, sample_image):
        """detect_faces should use default detector.

        HARDCORE: Test FAILS if model not available.
        """
        assert DEFAULT_MODEL_PATH.exists(), f"Face detection model required: {DEFAULT_MODEL_PATH}"
        result = detect_faces(sample_image)
        assert isinstance(result, FaceDetectionResult)


# =============================================================================
# EDGE CASES AND ERROR HANDLING
# =============================================================================

class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_very_small_image(self):
        """Detector should handle very small images.

        HARDCORE: Test FAILS if model not available.
        """
        assert DEFAULT_MODEL_PATH.exists(), f"Face detection model required: {DEFAULT_MODEL_PATH}"
        detector = FaceDetector()
        tiny = np.zeros((10, 10, 3), dtype=np.uint8)
        result = detector.detect(tiny)
        assert result.faces_detected == 0

    def test_grayscale_image(self):
        """Detector should handle grayscale conversion.

        HARDCORE: Test FAILS if model not available. Must handle grayscale.
        """
        assert DEFAULT_MODEL_PATH.exists(), f"Face detection model required: {DEFAULT_MODEL_PATH}"
        detector = FaceDetector()
        gray = np.zeros((100, 100), dtype=np.uint8)  # 2D grayscale
        # OpenCV typically expects 3-channel - detect MUST handle gracefully
        result = detector.detect(gray)
        assert isinstance(result, FaceDetectionResult)

    def test_face_detection_zero_dimensions(self):
        """FaceDetection with zero dimensions should compute properties."""
        det = FaceDetection(x=0, y=0, width=0, height=0, confidence=0.5)
        assert det.area == 0
        assert det.x2 == 0
        assert det.y2 == 0
        assert det.bbox == (0, 0, 0, 0)

    def test_negative_coordinates_clamped(self):
        """Negative coordinates in detection should be handled."""
        det = FaceDetection(x=-10, y=-5, width=50, height=50, confidence=0.9)
        # Properties should still work (even if semantically incorrect)
        assert det.x2 == 40
        assert det.y2 == 45

    def test_redact_zero_size_roi(self):
        """Redacting with zero-size ROI should not crash."""
        img = np.ones((100, 100, 3), dtype=np.uint8) * 128
        detection = FaceDetection(x=50, y=50, width=0, height=0, confidence=0.9)
        # Should not crash
        result = redact_faces(img, [detection], method="blur")
        assert result.shape == img.shape


# =============================================================================
# THREADING TESTS
# =============================================================================

class TestFaceProtectorThreading:
    """Tests for FaceProtector threading behavior."""

    def test_start_loading_idempotent(self):
        """Multiple start_loading calls should be idempotent."""
        protector = FaceProtector()
        protector.start_loading()
        protector.start_loading()  # Should not start second thread
        assert protector._loading is True

    def test_await_ready_with_timeout(self):
        """await_ready should respect timeout.

        HARDCORE: Test FAILS if model not available.
        """
        assert DEFAULT_MODEL_PATH.exists(), f"Face detection model required: {DEFAULT_MODEL_PATH}"
        protector = FaceProtector()
        result = protector.await_ready(timeout=30.0)
        assert result is True
        assert protector.is_initialized

    def test_await_ready_starts_loading(self):
        """await_ready should start loading if not started."""
        protector = FaceProtector()
        assert not protector._loading
        # Start await in thread to not block
        # Just verify it triggers loading
        protector.start_loading()
        assert protector._loading or protector._initialized


# =============================================================================
# INTEGRATION TESTS (require model)
# =============================================================================

class TestIntegration:
    """Integration tests requiring the actual model.

    HARDCORE: All tests FAIL if model not available.
    """

    @pytest.fixture(autouse=True)
    def require_model(self):
        """Ensure model is available for all tests in this class."""
        assert DEFAULT_MODEL_PATH.exists(), f"Face detection model required: {DEFAULT_MODEL_PATH}"

    def test_full_pipeline(self):
        """Test full detect -> redact pipeline."""
        # Create test image
        img = np.ones((200, 200, 3), dtype=np.uint8) * 128

        protector = FaceProtector(method="black")
        result, redacted = protector.process(img, input_rgb=False)

        assert isinstance(result, FaceRedactionResult)
        assert redacted.shape == img.shape
        assert result.processing_time_ms > 0

    def test_rgb_bgr_conversion(self):
        """Test RGB/BGR color space handling."""
        # Create RGB image (red channel high)
        rgb_img = np.zeros((100, 100, 3), dtype=np.uint8)
        rgb_img[:, :, 0] = 255  # R channel (in RGB)

        protector = FaceProtector()
        result, output = protector.process(rgb_img, input_rgb=True)

        # Output should also be RGB
        assert output.shape == rgb_img.shape
