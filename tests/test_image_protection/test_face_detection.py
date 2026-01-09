"""
Tests for face_detection.py - Phase 3 of image protection testing.

Faces in medical documents are PHI and must be redacted:
- Patient photos on intake forms
- ID card photos (driver's license, insurance cards)
- Medical record photos

Test strategy:
- Skip tests if YuNet model not available
- Test detection accuracy on face images (requires real face samples)
- Verify clean images produce no false positives
- Test all redaction methods (black, blur, pixelate)
- Test edge cases and error handling

NOTE: Real face images must be added to tests/fixtures/images/faces/
The placeholder images will not produce detections.
"""

import io
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
from PIL import Image

# Check for OpenCV availability
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

# Skip if cv2 not available
if not CV2_AVAILABLE:
    pytest.skip("OpenCV (cv2) not installed", allow_module_level=True)

from chief_resident.image_protection.face_detection import (
    FaceDetector,
    FaceDetection,
    FaceDetectionResult,
    FaceRedactor,
    FaceRedactionResult,
    FaceProtector,
    RedactionMethod,
    redact_faces,
    get_detector,
    detect_faces,
    DEFAULT_MODEL_PATH,
)


# =============================================================================
# FIXTURES
# =============================================================================

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
FACES_DIR = FIXTURES_DIR / "images" / "faces"
CLEAN_DIR = FIXTURES_DIR / "images" / "clean"

# Check if YuNet model is available (.chief_resident/models/ at project root)
YUNET_MODEL_PATH = Path(__file__).parent.parent.parent / ".chief_resident" / "models" / "face_detection_yunet_2023mar.onnx"
if not YUNET_MODEL_PATH.exists():
    # Fallback to DEFAULT_MODEL_PATH from production code
    YUNET_MODEL_PATH = DEFAULT_MODEL_PATH

YUNET_AVAILABLE = YUNET_MODEL_PATH.exists()

# Skip decorator
requires_yunet = pytest.mark.skipif(
    not YUNET_AVAILABLE,
    reason="YuNet model not found (download face_detection_yunet_2023mar.onnx)"
)


@pytest.fixture
def detector():
    """Create a FaceDetector instance."""
    if not YUNET_AVAILABLE:
        pytest.skip("YuNet model not available")
    return FaceDetector(model_path=YUNET_MODEL_PATH)


@pytest.fixture
def redactor():
    """Create a FaceRedactor instance."""
    if not YUNET_AVAILABLE:
        pytest.skip("YuNet model not available")
    detector = FaceDetector(model_path=YUNET_MODEL_PATH)
    return FaceRedactor(detector=detector)


@pytest.fixture
def protector():
    """Create a FaceProtector instance."""
    if not YUNET_AVAILABLE:
        pytest.skip("YuNet model not available")
    models_dir = YUNET_MODEL_PATH.parent
    return FaceProtector(models_dir=models_dir)


def load_image_cv2(path: Path) -> np.ndarray:
    """Load an image as OpenCV BGR array."""
    if not path.exists():
        pytest.skip(f"Fixture not found: {path}")
    return cv2.imread(str(path))


def load_image_rgb(path: Path) -> np.ndarray:
    """Load an image as RGB array."""
    if not path.exists():
        pytest.skip(f"Fixture not found: {path}")
    img = Image.open(path).convert('RGB')
    return np.array(img)


def has_real_face_images() -> bool:
    """Check if real face images are available (not just placeholders)."""
    # Check if any non-placeholder face images exist
    for f in FACES_DIR.glob("*.png"):
        if "PLACEHOLDER" not in f.name:
            return True
    for f in FACES_DIR.glob("*.jpg"):
        if "PLACEHOLDER" not in f.name:
            return True
    return False


# =============================================================================
# FACE DETECTION DATACLASS TESTS
# =============================================================================

class TestFaceDetection:
    """Test FaceDetection dataclass."""

    def test_properties(self):
        """Test computed properties."""
        det = FaceDetection(
            x=100, y=200, width=50, height=60,
            confidence=0.95
        )

        assert det.x2 == 150  # x + width
        assert det.y2 == 260  # y + height
        assert det.area == 3000  # width * height
        assert det.bbox == (100, 200, 150, 260)

    def test_to_dict(self):
        """Test serialization to dict."""
        det = FaceDetection(
            x=100, y=200, width=50, height=60,
            confidence=0.9567,
            landmarks=[(110, 210), (140, 210), (125, 230), (115, 250), (135, 250)]
        )

        d = det.to_dict()

        assert d["x"] == 100
        assert d["y"] == 200
        assert d["width"] == 50
        assert d["height"] == 60
        assert d["confidence"] == 0.957  # Rounded to 3 decimal places
        assert d["has_landmarks"] is True

    def test_without_landmarks(self):
        """Test detection without landmarks."""
        det = FaceDetection(
            x=100, y=200, width=50, height=60,
            confidence=0.95,
            landmarks=None
        )

        d = det.to_dict()
        assert d["has_landmarks"] is False


# =============================================================================
# FACE DETECTION RESULT TESTS
# =============================================================================

class TestFaceDetectionResult:
    """Test FaceDetectionResult dataclass."""

    def test_to_audit_dict(self):
        """Test audit dict generation."""
        result = FaceDetectionResult(
            faces_detected=2,
            detections=[],
            processing_time_ms=15.5,
            image_width=800,
            image_height=600,
        )

        audit = result.to_audit_dict()

        assert audit["faces_detected"] == 2
        assert audit["processing_time_ms"] == 15.5
        assert audit["image_size"] == "800x600"


# =============================================================================
# REDACTION METHOD TESTS
# =============================================================================

class TestRedactionMethod:
    """Test RedactionMethod enum."""

    def test_methods(self):
        """All methods should be defined."""
        assert RedactionMethod.BLACK.value == "black"
        assert RedactionMethod.BLUR.value == "blur"
        assert RedactionMethod.PIXELATE.value == "pixelate"


# =============================================================================
# FACE DETECTOR TESTS
# =============================================================================

@requires_yunet
class TestFaceDetector:
    """Test FaceDetector class."""

    def test_detector_creation(self, detector):
        """Detector should be created successfully."""
        assert detector is not None
        assert detector.score_threshold == 0.7
        assert detector.nms_threshold == 0.3

    def test_detect_empty_image(self, detector):
        """Empty image should return empty result."""
        result = detector.detect(np.array([]))

        assert result.faces_detected == 0
        assert result.image_width == 0
        assert result.image_height == 0

    def test_detect_none_image(self, detector):
        """None image should return empty result."""
        result = detector.detect(None)

        assert result.faces_detected == 0

    def test_detect_clean_image(self, detector):
        """Clean images should have no faces."""
        image = load_image_cv2(CLEAN_DIR / "solid_gray.png")
        result = detector.detect(image)

        assert result.faces_detected == 0

    def test_detect_gradient_image(self, detector):
        """Gradient image should have no faces."""
        image = load_image_cv2(CLEAN_DIR / "gradient.png")
        result = detector.detect(image)

        assert result.faces_detected == 0

    def test_detect_blank_document(self, detector):
        """Blank document should have no faces."""
        image = load_image_cv2(CLEAN_DIR / "blank_document.png")
        result = detector.detect(image)

        assert result.faces_detected == 0

    def test_detect_records_dimensions(self, detector):
        """Detection should record image dimensions."""
        image = load_image_cv2(CLEAN_DIR / "solid_gray.png")
        result = detector.detect(image)

        assert result.image_width > 0
        assert result.image_height > 0
        assert result.image_width == image.shape[1]
        assert result.image_height == image.shape[0]

    def test_detect_records_processing_time(self, detector):
        """Detection should record processing time."""
        image = load_image_cv2(CLEAN_DIR / "solid_gray.png")
        result = detector.detect(image)

        assert result.processing_time_ms > 0
        assert result.processing_time_ms < 10000  # Should be under 10s

    def test_custom_score_threshold(self):
        """Custom score threshold should be applied."""
        if not YUNET_AVAILABLE:
            pytest.skip("YuNet model not available")

        detector = FaceDetector(
            model_path=YUNET_MODEL_PATH,
            score_threshold=0.9
        )
        assert detector.score_threshold == 0.9


# =============================================================================
# FACE DETECTION WITH REAL FACES (requires actual face images)
# =============================================================================

@requires_yunet
class TestFaceDetectionWithRealFaces:
    """Tests that require real face images."""

    @pytest.fixture(autouse=True)
    def check_faces_available(self):
        """Skip if no real face images available."""
        if not has_real_face_images():
            pytest.skip("No real face images available (add to tests/fixtures/images/faces/)")

    def test_detect_single_face(self, detector):
        """Detect a single face."""
        # Look for any non-placeholder face image
        face_images = [f for f in FACES_DIR.glob("*.*")
                       if "PLACEHOLDER" not in f.name and f.suffix.lower() in ('.png', '.jpg', '.jpeg')]
        if not face_images:
            pytest.skip("No face images found")

        image = load_image_cv2(face_images[0])
        result = detector.detect(image)

        assert result.faces_detected >= 1

    def test_detection_has_landmarks(self, detector):
        """Detection should include facial landmarks."""
        face_images = [f for f in FACES_DIR.glob("*.*")
                       if "PLACEHOLDER" not in f.name and f.suffix.lower() in ('.png', '.jpg', '.jpeg')]
        if not face_images:
            pytest.skip("No face images found")

        image = load_image_cv2(face_images[0])
        result = detector.detect(image)

        if result.detections:
            det = result.detections[0]
            assert det.landmarks is not None
            assert len(det.landmarks) == 5  # 5 facial landmarks

    def test_detection_confidence(self, detector):
        """Detection confidence should be in valid range."""
        face_images = [f for f in FACES_DIR.glob("*.*")
                       if "PLACEHOLDER" not in f.name and f.suffix.lower() in ('.png', '.jpg', '.jpeg')]
        if not face_images:
            pytest.skip("No face images found")

        image = load_image_cv2(face_images[0])
        result = detector.detect(image)

        for det in result.detections:
            assert 0 <= det.confidence <= 1


# =============================================================================
# REDACTION FUNCTION TESTS
# =============================================================================

@requires_yunet
class TestRedactFaces:
    """Test redact_faces function."""

    def test_redact_black(self):
        """Black redaction should fill region with zeros."""
        # Create test image with known values
        image = np.ones((200, 200, 3), dtype=np.uint8) * 128

        # Create fake detection
        det = FaceDetection(x=50, y=50, width=100, height=100, confidence=0.9)

        redacted = redact_faces(image, [det], method="black", padding=0.0)

        # Check that region is black
        roi = redacted[50:150, 50:150]
        assert np.mean(roi) == 0

        # Check that outside region is unchanged
        assert np.mean(redacted[0:50, 0:50]) == 128

    def test_redact_blur(self):
        """Blur redaction should blur the region."""
        # Create test image with pattern
        image = np.zeros((200, 200, 3), dtype=np.uint8)
        image[::2, ::2] = 255  # Checkerboard pattern

        det = FaceDetection(x=50, y=50, width=100, height=100, confidence=0.9)

        redacted = redact_faces(image, [det], method="blur", padding=0.0)

        # Blurred region should have intermediate values (not pure black/white)
        roi = redacted[50:150, 50:150]
        mean_val = np.mean(roi)
        assert 10 < mean_val < 245  # Should be between black and white

    def test_redact_pixelate(self):
        """Pixelate redaction should create blocky appearance."""
        # Create test image
        image = np.zeros((200, 200, 3), dtype=np.uint8)
        image[50:150, 50:150] = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)

        det = FaceDetection(x=50, y=50, width=100, height=100, confidence=0.9)

        redacted = redact_faces(image, [det], method="pixelate", padding=0.0)

        # Pixelated region should have blocky appearance
        # This means many adjacent pixels will be identical
        roi = redacted[50:150, 50:150]
        # Check that there are fewer unique colors (due to downsampling)
        unique_colors = len(np.unique(roi.reshape(-1, 3), axis=0))
        assert unique_colors < 1000  # Much less than 100*100 pixels

    def test_redact_with_padding(self):
        """Padding should expand the redaction area."""
        image = np.ones((200, 200, 3), dtype=np.uint8) * 128

        det = FaceDetection(x=60, y=60, width=80, height=80, confidence=0.9)

        # 10% padding = 8 pixels each side
        redacted = redact_faces(image, [det], method="black", padding=0.1)

        # Check expanded region is black (52-148)
        assert np.mean(redacted[60:140, 52:148]) == 0

    def test_redact_no_detections(self):
        """Redaction with no detections should return unchanged image."""
        image = np.ones((200, 200, 3), dtype=np.uint8) * 128

        redacted = redact_faces(image, [], method="black")

        assert np.array_equal(redacted, image)

    def test_redact_multiple_faces(self):
        """Multiple detections should all be redacted."""
        image = np.ones((200, 200, 3), dtype=np.uint8) * 128

        det1 = FaceDetection(x=10, y=10, width=40, height=40, confidence=0.9)
        det2 = FaceDetection(x=100, y=100, width=40, height=40, confidence=0.8)

        redacted = redact_faces(image, [det1, det2], method="black", padding=0.0)

        # Both regions should be black
        assert np.mean(redacted[10:50, 10:50]) == 0
        assert np.mean(redacted[100:140, 100:140]) == 0


# =============================================================================
# FACE REDACTOR TESTS
# =============================================================================

@requires_yunet
class TestFaceRedactor:
    """Test FaceRedactor class."""

    def test_redactor_creation(self, redactor):
        """Redactor should be created successfully."""
        assert redactor is not None
        assert redactor.method == RedactionMethod.BLUR  # Default

    def test_redact_clean_image(self, redactor):
        """Clean image should return unchanged."""
        image = load_image_cv2(CLEAN_DIR / "solid_gray.png")

        result, redacted = redactor.redact(image)

        assert result.faces_detected == 0
        assert result.faces_redacted == 0
        assert not result.redaction_applied

    def test_redaction_result_fields(self, redactor):
        """Redaction result should have all fields."""
        image = load_image_cv2(CLEAN_DIR / "solid_gray.png")

        result, _ = redactor.redact(image)

        assert hasattr(result, 'faces_detected')
        assert hasattr(result, 'faces_redacted')
        assert hasattr(result, 'detections')
        assert hasattr(result, 'processing_time_ms')
        assert hasattr(result, 'redaction_method')
        assert hasattr(result, 'image_width')
        assert hasattr(result, 'image_height')


# =============================================================================
# FACE PROTECTOR TESTS
# =============================================================================

@requires_yunet
class TestFaceProtector:
    """Test FaceProtector high-level API."""

    def test_protector_is_available(self, protector):
        """Protector should report availability."""
        assert protector.is_available

    def test_protector_not_initialized_until_used(self, protector):
        """Protector should not initialize until used."""
        # Just created, not used yet
        assert not protector.is_initialized

    def test_protector_process_initializes(self, protector):
        """Processing should initialize the protector."""
        image = load_image_rgb(CLEAN_DIR / "solid_gray.png")

        protector.process(image, input_rgb=True)

        assert protector.is_initialized

    def test_protector_process_rgb(self, protector):
        """Process RGB image."""
        image = load_image_rgb(CLEAN_DIR / "solid_gray.png")

        result, redacted = protector.process(image, input_rgb=True)

        assert result.faces_detected == 0
        assert redacted.shape == image.shape

    def test_protector_process_bgr(self, protector):
        """Process BGR image."""
        image = load_image_cv2(CLEAN_DIR / "solid_gray.png")

        result, redacted = protector.process(image, input_rgb=False)

        assert result.faces_detected == 0
        assert redacted.shape == image.shape

    def test_protector_warm_up(self, protector):
        """Warm-up should pre-load detector."""
        success = protector.warm_up()

        assert success
        assert protector.is_initialized

    def test_protector_await_ready(self, protector):
        """Await ready should work with background loading."""
        protector.start_loading()
        ready = protector.await_ready(timeout=30.0)

        assert ready
        assert protector.is_initialized

    def test_protector_redaction_result_audit(self, protector):
        """Redaction result should have audit dict."""
        image = load_image_rgb(CLEAN_DIR / "solid_gray.png")

        result, _ = protector.process(image, input_rgb=True)

        audit = result.to_audit_dict()

        assert "faces_detected" in audit
        assert "faces_redacted" in audit
        assert "redaction_method" in audit
        assert "processing_time_ms" in audit


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

@requires_yunet
class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_tiny_image(self, detector):
        """Very small image should not crash."""
        tiny = np.zeros((10, 10, 3), dtype=np.uint8)
        result = detector.detect(tiny)

        assert result.faces_detected == 0

    def test_large_image(self, detector):
        """Large image should work."""
        large = np.zeros((2000, 2000, 3), dtype=np.uint8)
        result = detector.detect(large)

        assert result.faces_detected == 0

    def test_grayscale_image(self, detector):
        """Grayscale image should be handled."""
        # OpenCV's YuNet expects 3-channel image, so convert
        gray = np.zeros((100, 100), dtype=np.uint8)
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        result = detector.detect(bgr)

        assert result.faces_detected == 0

    def test_detect_from_path(self, detector):
        """Detect from file path."""
        path = CLEAN_DIR / "solid_gray.png"
        if not path.exists():
            pytest.skip(f"Fixture not found: {path}")

        result = detector.detect_from_path(str(path))

        assert result.faces_detected == 0

    def test_detect_from_bytes(self, detector):
        """Detect from image bytes."""
        path = CLEAN_DIR / "solid_gray.png"
        if not path.exists():
            pytest.skip(f"Fixture not found: {path}")

        data = path.read_bytes()
        result = detector.detect_from_bytes(data)

        assert result.faces_detected == 0

    def test_invalid_path(self, detector):
        """Invalid path should raise ValueError."""
        with pytest.raises(ValueError, match="Could not load image"):
            detector.detect_from_path("/nonexistent/path.png")

    def test_invalid_bytes(self, detector):
        """Invalid bytes should raise ValueError."""
        with pytest.raises(ValueError, match="Could not decode"):
            detector.detect_from_bytes(b"not an image")


# =============================================================================
# SINGLETON TESTS
# =============================================================================

@requires_yunet
class TestSingleton:
    """Test module-level singleton."""

    def test_get_detector_singleton(self):
        """get_detector should return same instance."""
        det1 = get_detector()
        det2 = get_detector()
        assert det1 is det2

    def test_detect_faces_function(self):
        """detect_faces convenience function should work."""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        result = detect_faces(image)

        assert result.faces_detected == 0


# =============================================================================
# MODEL AVAILABILITY TESTS
# =============================================================================

class TestModelAvailability:
    """Test model availability checking."""

    def test_model_not_found_error(self):
        """Missing model should raise FileNotFoundError."""
        detector = FaceDetector(model_path=Path("/nonexistent/model.onnx"))

        with pytest.raises(FileNotFoundError, match="YuNet model not found"):
            detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))

    @requires_yunet
    def test_model_found(self):
        """With model present, detection should work."""
        detector = FaceDetector(model_path=YUNET_MODEL_PATH)
        result = detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))

        assert result.faces_detected == 0  # No crash = success


# =============================================================================
# ADDITIONAL FACE DETECTION TESTS
# =============================================================================

@requires_yunet
class TestFaceProtectorExtended:
    """Extended tests for FaceProtector."""

    def test_process_from_bytes(self):
        """process_from_bytes should work."""
        models_dir = YUNET_MODEL_PATH.parent
        protector = FaceProtector(models_dir=models_dir)

        # Load a test image and convert to bytes
        path = CLEAN_DIR / "solid_gray.png"
        if not path.exists():
            pytest.skip(f"Fixture not found: {path}")

        image_bytes = path.read_bytes()
        result, redacted = protector.process_from_bytes(image_bytes)

        assert result.faces_detected == 0
        assert redacted is not None
        assert redacted.shape[2] == 3  # Should be BGR

    def test_protector_with_custom_method(self):
        """Protector should use custom redaction method."""
        models_dir = YUNET_MODEL_PATH.parent

        for method in ["blur", "black", "pixelate"]:
            protector = FaceProtector(
                models_dir=models_dir,
                method=method,
            )
            assert protector.method.value == method


@requires_yunet
class TestMultipleFaces:
    """Tests for multiple face detection scenarios."""

    def test_redact_multiple_synthetic_faces(self):
        """Multiple synthetic face regions should all be redacted."""
        detector = FaceDetector(model_path=YUNET_MODEL_PATH)

        # Create fake detections for testing redaction
        image = np.ones((400, 400, 3), dtype=np.uint8) * 128

        fake_dets = [
            FaceDetection(x=10, y=10, width=80, height=80, confidence=0.9),
            FaceDetection(x=200, y=200, width=80, height=80, confidence=0.85),
            FaceDetection(x=300, y=50, width=60, height=60, confidence=0.8),
        ]

        redacted = redact_faces(image, fake_dets, method="black", padding=0.0)

        # All regions should be black
        for det in fake_dets:
            roi = redacted[det.y:det.y2, det.x:det.x2]
            assert np.mean(roi) == 0, f"Face at ({det.x},{det.y}) not redacted"

        # Other regions should be unchanged
        assert np.mean(redacted[100:150, 100:150]) == 128


@requires_yunet
class TestFaceDetectorInputFormats:
    """Test various input formats for face detection."""

    def test_rgba_image(self, detector):
        """RGBA image should be handled (converted to BGR)."""
        # Create RGBA image
        rgba = np.zeros((100, 100, 4), dtype=np.uint8)
        rgba[:, :, 3] = 255  # Full alpha

        # Convert to BGR for detector
        bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        result = detector.detect(bgr)

        assert result is not None
        assert result.faces_detected == 0

    def test_float_image_conversion(self, detector):
        """Float images should be converted properly."""
        # Create float image and convert to uint8
        float_img = np.random.rand(100, 100, 3).astype(np.float32)
        uint8_img = (float_img * 255).astype(np.uint8)

        result = detector.detect(uint8_img)

        assert result is not None

    def test_different_image_sizes(self, detector):
        """Various image sizes should work."""
        sizes = [(50, 50), (100, 200), (200, 100), (1000, 1000)]

        for h, w in sizes:
            image = np.zeros((h, w, 3), dtype=np.uint8)
            result = detector.detect(image)

            assert result.image_width == w
            assert result.image_height == h


@requires_yunet
class TestFaceRedactionMethods:
    """Test all redaction methods produce different results."""

    def test_all_methods_change_image(self):
        """All redaction methods should modify the image."""
        image = np.random.randint(0, 256, (200, 200, 3), dtype=np.uint8)
        det = FaceDetection(x=50, y=50, width=100, height=100, confidence=0.9)

        for method in ["black", "blur", "pixelate"]:
            original = image.copy()
            redacted = redact_faces(image, [det], method=method, padding=0.0)

            roi_original = original[50:150, 50:150]
            roi_redacted = redacted[50:150, 50:150]

            assert not np.array_equal(roi_original, roi_redacted), \
                f"Method '{method}' didn't change the image"

    def test_black_is_truly_black(self):
        """Black redaction should produce zero values."""
        image = np.ones((200, 200, 3), dtype=np.uint8) * 200
        det = FaceDetection(x=50, y=50, width=100, height=100, confidence=0.9)

        redacted = redact_faces(image, [det], method="black", padding=0.0)

        roi = redacted[50:150, 50:150]
        assert np.all(roi == 0), "Black redaction should be all zeros"
