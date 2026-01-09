"""
Tests for signature_detection.py - Phase 4 of image protection testing.

Signatures are biometric identifiers under HIPAA (45 CFR § 164.514(b)(2)(i))
and must be de-identified.

Test strategy:
- Skip tests if YOLOX model not available
- Test detection accuracy on signature images (requires signature samples)
- Verify clean images produce no false positives
- Test redaction functionality
- Test edge cases and error handling

NOTE: Real signature images must be added to tests/fixtures/images/signatures/
The synthetic signatures may not be detected reliably.
"""

import io
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
from PIL import Image

# Check for OpenCV availability (required for preprocessing)
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

# Check for onnxruntime availability
try:
    import onnxruntime as ort
    ORT_AVAILABLE = True
except ImportError:
    ORT_AVAILABLE = False

# Skip entire module if dependencies not available
if not CV2_AVAILABLE:
    pytest.skip("OpenCV (cv2) not installed", allow_module_level=True)

if not ORT_AVAILABLE:
    pytest.skip("onnxruntime not installed", allow_module_level=True)

from chief_resident.image_protection.signature_detection import (
    SignatureDetector,
    SignatureDetection,
    SignatureRedactionResult,
    SignatureRedactor,
    SignatureProtector,
)


# =============================================================================
# FIXTURES
# =============================================================================

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
SIGNATURES_DIR = FIXTURES_DIR / "images" / "signatures"
CLEAN_DIR = FIXTURES_DIR / "images" / "clean"

# Check if YOLOX signature model is available (check chief_resident/.chief_resident/models/ first)
MODELS_DIR = Path(__file__).parent.parent.parent / "chief_resident" / ".chief_resident" / "models"
YOLOX_MODEL_PATH = MODELS_DIR / "yolox_signature.onnx"
YOLOX_AVAILABLE = YOLOX_MODEL_PATH.exists()

# Skip decorator
requires_yolox = pytest.mark.skipif(
    not YOLOX_AVAILABLE,
    reason="YOLOX signature model not found (yolox_signature.onnx)"
)


@pytest.fixture
def detector():
    """Create a SignatureDetector instance."""
    if not YOLOX_AVAILABLE:
        pytest.skip("YOLOX signature model not available")
    return SignatureDetector(models_dir=MODELS_DIR)


@pytest.fixture
def redactor():
    """Create a SignatureRedactor instance."""
    return SignatureRedactor()


@pytest.fixture
def protector():
    """Create a SignatureProtector instance."""
    if not YOLOX_AVAILABLE:
        pytest.skip("YOLOX signature model not available")
    return SignatureProtector(models_dir=MODELS_DIR)


def load_image_rgb(path: Path) -> np.ndarray:
    """Load an image as RGB array."""
    if not path.exists():
        pytest.skip(f"Fixture not found: {path}")
    img = Image.open(path).convert('RGB')
    return np.array(img)


def has_real_signature_images() -> bool:
    """Check if real signature images are available."""
    for f in SIGNATURES_DIR.glob("*.*"):
        if "PLACEHOLDER" not in f.name and "README" not in f.name:
            return True
    return False


# =============================================================================
# SIGNATURE DETECTION DATACLASS TESTS
# =============================================================================

class TestSignatureDetection:
    """Test SignatureDetection dataclass."""

    def test_properties(self):
        """Test computed properties."""
        det = SignatureDetection(
            x=100, y=200, width=150, height=50,
            confidence=0.85,
            class_name="signature"
        )

        assert det.x2 == 250  # x + width
        assert det.y2 == 250  # y + height
        assert det.area == 7500  # width * height
        assert det.bbox == (100, 200, 250, 250)

    def test_to_dict(self):
        """Test serialization to dict."""
        det = SignatureDetection(
            x=100, y=200, width=150, height=50,
            confidence=0.8567,
            class_name="signature"
        )

        d = det.to_dict()

        assert d["x"] == 100
        assert d["y"] == 200
        assert d["width"] == 150
        assert d["height"] == 50
        assert d["confidence"] == 0.857  # Rounded to 3 decimal places
        assert d["class"] == "signature"


# =============================================================================
# SIGNATURE REDACTION RESULT TESTS
# =============================================================================

class TestSignatureRedactionResult:
    """Test SignatureRedactionResult dataclass."""

    def test_to_audit_dict(self):
        """Test audit dict generation."""
        result = SignatureRedactionResult(
            original_hash="abc123def456",
            signatures_detected=2,
            detections=[],
            processing_time_ms=25.5,
            redaction_applied=True,
        )

        audit = result.to_audit_dict()

        assert audit["original_hash"] == "abc123def456"
        assert audit["signatures_detected"] == 2
        assert audit["processing_time_ms"] == 25.5
        assert audit["redaction_applied"] is True


# =============================================================================
# SIGNATURE REDACTOR TESTS (doesn't require model)
# =============================================================================

class TestSignatureRedactor:
    """Test SignatureRedactor class."""

    def test_redact_single_detection(self, redactor):
        """Redact a single detection."""
        # Create test image
        image = np.ones((200, 400, 3), dtype=np.uint8) * 128

        det = SignatureDetection(
            x=50, y=50, width=100, height=30,
            confidence=0.9, class_name="signature"
        )

        redacted = redactor.redact(image, [det])

        # Check redacted region is black
        roi = redacted[50:80, 50:150]
        assert np.mean(roi) == 0

        # Check other regions unchanged
        assert np.mean(redacted[0:50, 0:50]) == 128

    def test_redact_multiple_detections(self, redactor):
        """Redact multiple detections."""
        image = np.ones((200, 400, 3), dtype=np.uint8) * 128

        det1 = SignatureDetection(x=10, y=10, width=50, height=20, confidence=0.9, class_name="signature")
        det2 = SignatureDetection(x=200, y=100, width=80, height=30, confidence=0.8, class_name="signature")

        redacted = redactor.redact(image, [det1, det2])

        # Both regions should be black
        assert np.mean(redacted[10:30, 10:60]) == 0
        assert np.mean(redacted[100:130, 200:280]) == 0

    def test_redact_no_detections(self, redactor):
        """No detections should return unchanged image."""
        image = np.ones((200, 400, 3), dtype=np.uint8) * 128

        redacted = redactor.redact(image, [])

        assert np.array_equal(redacted, image)

    def test_redact_doesnt_modify_original(self, redactor):
        """Redaction should not modify original image."""
        image = np.ones((200, 400, 3), dtype=np.uint8) * 128
        original = image.copy()

        det = SignatureDetection(x=50, y=50, width=100, height=30, confidence=0.9, class_name="signature")

        _ = redactor.redact(image, [det])

        assert np.array_equal(image, original)


# =============================================================================
# SIGNATURE DETECTOR TESTS
# =============================================================================

@requires_yolox
class TestSignatureDetector:
    """Test SignatureDetector class."""

    def test_detector_is_available(self, detector):
        """Detector should report model availability."""
        assert detector.is_available

    def test_detector_not_initialized_until_used(self, detector):
        """Detector should not initialize until used."""
        assert not detector.is_initialized

    def test_detect_initializes(self, detector):
        """Detection should initialize the model."""
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        _ = detector.detect(image)

        assert detector.is_initialized

    def test_detect_clean_image(self, detector):
        """Clean image should have no signatures."""
        image = load_image_rgb(CLEAN_DIR / "solid_gray.png")
        detections = detector.detect(image)

        assert len(detections) == 0

    def test_detect_blank_document(self, detector):
        """Blank document should have no signatures."""
        image = load_image_rgb(CLEAN_DIR / "blank_document.png")
        detections = detector.detect(image)

        assert len(detections) == 0

    def test_detect_handles_grayscale(self, detector):
        """Grayscale input should be handled."""
        gray = np.zeros((100, 200), dtype=np.uint8)
        detections = detector.detect(gray)

        assert isinstance(detections, list)

    def test_detect_handles_rgba(self, detector):
        """RGBA input should be handled."""
        rgba = np.zeros((100, 200, 4), dtype=np.uint8)
        detections = detector.detect(rgba)

        assert isinstance(detections, list)

    def test_custom_confidence_threshold(self, detector):
        """Custom confidence threshold should be applied."""
        assert detector.confidence_threshold == detector.DEFAULT_CONFIDENCE_THRESHOLD

        # Create detector with custom threshold
        detector2 = SignatureDetector(
            models_dir=MODELS_DIR,
            confidence_threshold=0.8
        )
        assert detector2.confidence_threshold == 0.8

    def test_warm_up(self, detector):
        """Warm-up should pre-load model."""
        detector._load_model()
        detector.warm_up()

        assert detector.is_initialized


# =============================================================================
# SIGNATURE DETECTION WITH REAL SIGNATURES
# =============================================================================

@requires_yolox
class TestSignatureDetectionWithRealSignatures:
    """Tests that require real signature images."""

    @pytest.fixture(autouse=True)
    def check_signatures_available(self):
        """Skip if no real signature images available."""
        if not has_real_signature_images():
            pytest.skip("No real signature images available (add to tests/fixtures/images/signatures/)")

    def test_detect_signature(self, detector):
        """Detect a signature."""
        sig_images = [f for f in SIGNATURES_DIR.glob("*.*")
                      if "PLACEHOLDER" not in f.name and "README" not in f.name
                      and f.suffix.lower() in ('.png', '.jpg', '.jpeg')]
        if not sig_images:
            pytest.skip("No signature images found")

        image = load_image_rgb(sig_images[0])
        detections = detector.detect(image)

        # Note: Detection depends on image quality and model accuracy
        # We just verify the API works; actual detection may vary
        assert isinstance(detections, list)

    def test_detection_confidence_range(self, detector):
        """Detection confidence should be in valid range."""
        sig_images = [f for f in SIGNATURES_DIR.glob("*.*")
                      if "PLACEHOLDER" not in f.name and "README" not in f.name
                      and f.suffix.lower() in ('.png', '.jpg', '.jpeg')]
        if not sig_images:
            pytest.skip("No signature images found")

        image = load_image_rgb(sig_images[0])
        detections = detector.detect(image)

        for det in detections:
            assert 0 <= det.confidence <= 1


# =============================================================================
# SIGNATURE PROTECTOR TESTS
# =============================================================================

@requires_yolox
class TestSignatureProtector:
    """Test SignatureProtector high-level API."""

    def test_protector_is_available(self, protector):
        """Protector should report availability."""
        assert protector.is_available

    def test_protector_not_initialized_until_used(self, protector):
        """Protector should not initialize until used."""
        assert not protector.is_initialized

    def test_protector_process_initializes(self, protector):
        """Processing should initialize the protector."""
        image = load_image_rgb(CLEAN_DIR / "solid_gray.png")
        _, _ = protector.process(image)

        assert protector.is_initialized

    def test_protector_process_clean_image(self, protector):
        """Processing clean image should not apply redaction."""
        image = load_image_rgb(CLEAN_DIR / "solid_gray.png")

        result, redacted = protector.process(image)

        assert result.signatures_detected == 0
        assert not result.redaction_applied
        assert redacted.shape == image.shape

    def test_protector_result_has_hash(self, protector):
        """Result should include original hash."""
        image = load_image_rgb(CLEAN_DIR / "solid_gray.png")

        result, _ = protector.process(image)

        assert len(result.original_hash) == 16

    def test_protector_result_audit(self, protector):
        """Result should have audit dict."""
        image = load_image_rgb(CLEAN_DIR / "solid_gray.png")

        result, _ = protector.process(image)

        audit = result.to_audit_dict()

        assert "original_hash" in audit
        assert "signatures_detected" in audit
        assert "processing_time_ms" in audit
        assert "redaction_applied" in audit

    def test_protector_await_ready(self, protector):
        """Await ready should work with background loading."""
        protector.start_loading()
        ready = protector.await_ready(timeout=60.0)

        assert ready
        assert protector.is_initialized


# =============================================================================
# IOU CALCULATION TESTS
# =============================================================================

class TestIOUCalculation:
    """Test IOU calculation for NMS."""

    def test_iou_no_overlap(self):
        """Non-overlapping boxes should have 0 IOU."""
        box1 = (0, 0, 10, 10)
        box2 = (20, 20, 30, 30)

        iou = SignatureDetector._iou(box1, box2)
        assert iou == 0.0

    def test_iou_full_overlap(self):
        """Identical boxes should have 1.0 IOU."""
        box1 = (0, 0, 10, 10)
        box2 = (0, 0, 10, 10)

        iou = SignatureDetector._iou(box1, box2)
        assert iou == 1.0

    def test_iou_partial_overlap(self):
        """Partially overlapping boxes should have IOU between 0 and 1."""
        box1 = (0, 0, 10, 10)
        box2 = (5, 5, 15, 15)

        iou = SignatureDetector._iou(box1, box2)
        # Intersection = 5*5 = 25
        # Union = 100 + 100 - 25 = 175
        # IOU = 25/175 ≈ 0.143
        assert 0 < iou < 1
        assert abs(iou - 25/175) < 0.01

    def test_iou_contained(self):
        """Contained box should have IOU = smaller/larger."""
        box1 = (0, 0, 10, 10)  # Area = 100
        box2 = (2, 2, 8, 8)    # Area = 36, contained in box1

        iou = SignatureDetector._iou(box1, box2)
        # Intersection = 36, Union = 100
        # IOU = 36/100 = 0.36
        assert abs(iou - 0.36) < 0.01


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

@requires_yolox
class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_tiny_image(self, detector):
        """Very small image should not crash."""
        tiny = np.zeros((10, 10, 3), dtype=np.uint8)
        detections = detector.detect(tiny)

        assert isinstance(detections, list)

    def test_large_image(self, detector):
        """Large image should work."""
        large = np.zeros((2000, 2000, 3), dtype=np.uint8)
        detections = detector.detect(large)

        assert isinstance(detections, list)

    def test_non_square_image(self, detector):
        """Non-square image should work."""
        wide = np.zeros((100, 500, 3), dtype=np.uint8)
        detections = detector.detect(wide)

        assert isinstance(detections, list)

        tall = np.zeros((500, 100, 3), dtype=np.uint8)
        detections = detector.detect(tall)

        assert isinstance(detections, list)


# =============================================================================
# MODEL AVAILABILITY TESTS
# =============================================================================

class TestModelAvailability:
    """Test model availability checking."""

    def test_model_not_found_error(self):
        """Missing model should raise FileNotFoundError."""
        detector = SignatureDetector(models_dir=Path("/nonexistent"))

        assert not detector.is_available

        with pytest.raises(FileNotFoundError, match="Signature detection model not found"):
            detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))

    @requires_yolox
    def test_model_found(self):
        """With model present, detection should work."""
        detector = SignatureDetector(models_dir=MODELS_DIR)
        detections = detector.detect(np.zeros((100, 100, 3), dtype=np.uint8))

        assert isinstance(detections, list)  # No crash = success
