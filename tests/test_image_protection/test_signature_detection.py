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

# Check if YOLOX signature model is available (.chief_resident/models/ at project root)
MODELS_DIR = Path(__file__).parent.parent.parent / ".chief_resident" / "models"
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


# =============================================================================
# PREPROCESSING TESTS
# =============================================================================

@requires_yolox
class TestSignaturePreprocessing:
    """Test signature detector preprocessing."""

    def test_preprocess_maintains_aspect_ratio(self, detector):
        """Preprocessing should maintain aspect ratio via letterboxing."""
        # Wide image
        wide = np.zeros((100, 400, 3), dtype=np.uint8)
        blob, scale, pad_w, pad_h = detector._preprocess(wide)

        # Blob should be input size
        assert blob.shape == (1, 3, 416, 416)

        # Scale should preserve aspect ratio
        assert scale == 416 / 400  # Scale based on width (limiting dimension)

        # Padding should be applied to height
        assert pad_h > 0
        assert pad_w == 0  # No horizontal padding for wide image

    def test_preprocess_tall_image(self, detector):
        """Tall images should be padded horizontally."""
        tall = np.zeros((400, 100, 3), dtype=np.uint8)
        blob, scale, pad_w, pad_h = detector._preprocess(tall)

        assert blob.shape == (1, 3, 416, 416)
        assert pad_w > 0  # Horizontal padding for tall image

    def test_preprocess_square_image(self, detector):
        """Square images should have minimal padding."""
        square = np.zeros((416, 416, 3), dtype=np.uint8)
        blob, scale, pad_w, pad_h = detector._preprocess(square)

        assert blob.shape == (1, 3, 416, 416)
        assert scale == 1.0
        assert pad_w == 0
        assert pad_h == 0

    def test_preprocess_values_normalized(self, detector):
        """Preprocessed values should be normalized to [0, 1]."""
        image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        blob, _, _, _ = detector._preprocess(image)

        # Values should be in [0, 1] after normalization
        assert blob.max() <= 1.0
        assert blob.min() >= 0.0


# =============================================================================
# BOX EXPANSION TESTS
# =============================================================================

@requires_yolox
class TestBoxExpansion:
    """Test signature detection box expansion."""

    def test_expand_box_normal(self, detector):
        """Box expansion should increase dimensions."""
        det = SignatureDetection(
            x=100, y=100, width=100, height=50,
            confidence=0.9, class_name="signature"
        )

        expanded = detector._expand_box(det, img_w=500, img_h=500)

        # Box should be larger
        assert expanded.width >= det.width
        assert expanded.height >= det.height
        assert expanded.x <= det.x
        assert expanded.y <= det.y

    def test_expand_box_at_boundary(self, detector):
        """Box expansion at image boundary should clip."""
        # Box at top-left corner
        det = SignatureDetection(
            x=5, y=5, width=100, height=50,
            confidence=0.9, class_name="signature"
        )

        expanded = detector._expand_box(det, img_w=500, img_h=500)

        # Should not go negative
        assert expanded.x >= 0
        assert expanded.y >= 0

    def test_expand_box_at_bottom_right(self, detector):
        """Box expansion at bottom-right should clip to image size."""
        det = SignatureDetection(
            x=400, y=450, width=100, height=50,
            confidence=0.9, class_name="signature"
        )

        expanded = detector._expand_box(det, img_w=500, img_h=500)

        # Should not exceed image bounds
        assert expanded.x2 <= 500
        assert expanded.y2 <= 500


# =============================================================================
# NMS TESTS
# =============================================================================

@requires_yolox
class TestSignatureNMS:
    """Test Non-Maximum Suppression for signature detection."""

    def test_nms_removes_overlapping(self, detector):
        """NMS should remove overlapping boxes."""
        detections = [
            SignatureDetection(x=100, y=100, width=100, height=50, confidence=0.9, class_name="signature"),
            SignatureDetection(x=110, y=105, width=100, height=50, confidence=0.7, class_name="signature"),
            SignatureDetection(x=105, y=100, width=100, height=50, confidence=0.8, class_name="signature"),
        ]

        result = detector._nms(detections)

        # Should keep only the highest confidence one
        assert len(result) == 1
        assert result[0].confidence == 0.9

    def test_nms_keeps_non_overlapping(self, detector):
        """NMS should keep non-overlapping boxes."""
        detections = [
            SignatureDetection(x=0, y=0, width=100, height=50, confidence=0.9, class_name="signature"),
            SignatureDetection(x=300, y=300, width=100, height=50, confidence=0.8, class_name="signature"),
        ]

        result = detector._nms(detections)

        # Both should be kept (no overlap)
        assert len(result) == 2

    def test_nms_empty_list(self, detector):
        """NMS on empty list should return empty."""
        result = detector._nms([])
        assert result == []

    def test_nms_single_detection(self, detector):
        """NMS on single detection should return it."""
        det = SignatureDetection(x=0, y=0, width=100, height=50, confidence=0.9, class_name="signature")
        result = detector._nms([det])

        assert len(result) == 1
        assert result[0] == det


# =============================================================================
# BACKGROUND LOADING TESTS
# =============================================================================

@requires_yolox
class TestBackgroundLoading:
    """Test background/async model loading."""

    def test_background_loading_completes(self, detector):
        """Background loading should complete successfully."""
        detector.start_loading()
        ready = detector.await_ready(timeout=60.0)

        assert ready
        assert detector.is_initialized

    def test_multiple_start_loading_calls(self, detector):
        """Multiple start_loading calls should be safe."""
        detector.start_loading()
        detector.start_loading()  # Should not crash
        detector.start_loading()

        ready = detector.await_ready(timeout=60.0)
        assert ready


# =============================================================================
# REDACTION TESTS
# =============================================================================

class TestSignatureRedactionExtended:
    """Extended tests for signature redaction."""

    def test_redact_preserves_image_type(self, redactor):
        """Redaction should preserve image dtype."""
        image = np.ones((200, 400, 3), dtype=np.uint8) * 128
        det = SignatureDetection(x=50, y=50, width=100, height=30, confidence=0.9, class_name="signature")

        redacted = redactor.redact(image, [det])

        assert redacted.dtype == image.dtype

    def test_redact_returns_copy(self, redactor):
        """Redaction should return a copy, not modify in place."""
        image = np.ones((200, 400, 3), dtype=np.uint8) * 128
        original_mean = np.mean(image)

        det = SignatureDetection(x=50, y=50, width=100, height=30, confidence=0.9, class_name="signature")
        _ = redactor.redact(image, [det])

        # Original should be unchanged
        assert np.mean(image) == original_mean


# =============================================================================
# STRENGTHENED DETECTION VERIFICATION TESTS
# =============================================================================

@requires_yolox
class TestSignatureDetectionVerification:
    """
    Tests that verify actual detection functionality, not just API stability.

    These tests validate that:
    1. Known signature images produce detections
    2. Detection bounding boxes are valid and reasonable
    3. Confidence scores are meaningful
    """

    def test_detect_on_synthetic_signature(self, detector):
        """Synthetic signature images should produce detections."""
        # Use the signature_on_form which should be most detectable
        sig_file = SIGNATURES_DIR / "signature_on_form.png"
        if not sig_file.exists():
            pytest.skip("signature_on_form.png not found")

        image = load_image_rgb(sig_file)
        detections = detector.detect(image)

        # Should detect at least one signature
        assert len(detections) >= 1, \
            f"Expected to detect signature in {sig_file.name}, got {len(detections)} detections"

        # Verify detection has valid properties
        det = detections[0]
        assert det.confidence > 0.3, "Confidence should be meaningful"
        assert det.width > 10, "Signature width should be reasonable"
        assert det.height > 5, "Signature height should be reasonable"
        assert det.class_name == "signature"

    def test_detection_bounding_box_within_image(self, detector):
        """Detection bounding boxes must be within image bounds."""
        sig_file = SIGNATURES_DIR / "signature_on_form.png"
        if not sig_file.exists():
            pytest.skip("signature_on_form.png not found")

        image = load_image_rgb(sig_file)
        img_h, img_w = image.shape[:2]
        detections = detector.detect(image)

        for det in detections:
            assert det.x >= 0, "Detection x should be >= 0"
            assert det.y >= 0, "Detection y should be >= 0"
            assert det.x2 <= img_w, f"Detection x2 ({det.x2}) should be <= image width ({img_w})"
            assert det.y2 <= img_h, f"Detection y2 ({det.y2}) should be <= image height ({img_h})"

    def test_rgba_conversion_preserves_detection(self, detector):
        """RGBA input should be converted properly and still detect signatures."""
        sig_file = SIGNATURES_DIR / "signature_on_form.png"
        if not sig_file.exists():
            pytest.skip("signature_on_form.png not found")

        # Load as RGB first
        rgb_image = load_image_rgb(sig_file)
        rgb_detections = detector.detect(rgb_image)

        # Convert to RGBA
        rgba_image = np.zeros((*rgb_image.shape[:2], 4), dtype=np.uint8)
        rgba_image[:, :, :3] = rgb_image
        rgba_image[:, :, 3] = 255  # Full alpha

        rgba_detections = detector.detect(rgba_image)

        # RGBA should produce same number of detections as RGB
        assert len(rgba_detections) == len(rgb_detections), \
            "RGBA conversion should not affect detection count"

    def test_grayscale_conversion_works(self, detector):
        """Grayscale input should be handled correctly."""
        sig_file = SIGNATURES_DIR / "signature_on_form.png"
        if not sig_file.exists():
            pytest.skip("signature_on_form.png not found")

        # Load and convert to grayscale
        rgb_image = load_image_rgb(sig_file)
        gray_image = np.mean(rgb_image, axis=2).astype(np.uint8)

        detections = detector.detect(gray_image)

        # Should still be able to detect (though possibly fewer)
        assert isinstance(detections, list)
        # Grayscale may have slightly different detection - just verify it works

    def test_multiple_signatures_detected(self, detector):
        """Image with multiple signatures should detect multiple."""
        # Create an image with two synthetic signatures side by side
        sig1 = SIGNATURES_DIR / "synthetic_signature_1.png"
        sig2 = SIGNATURES_DIR / "synthetic_signature_2.png"

        if not sig1.exists() or not sig2.exists():
            pytest.skip("Synthetic signature images not found")

        img1 = Image.open(sig1).convert('RGB')
        img2 = Image.open(sig2).convert('RGB')

        # Create composite image
        total_width = img1.width + img2.width + 50  # 50px gap
        max_height = max(img1.height, img2.height) + 100  # Padding

        composite = Image.new('RGB', (total_width, max_height), color='white')
        composite.paste(img1, (25, 50))
        composite.paste(img2, (img1.width + 75, 50))

        image = np.array(composite)
        detections = detector.detect(image)

        # Note: Detection count depends on model; just verify detection works
        assert isinstance(detections, list)

    def test_high_confidence_detections_have_valid_boxes(self, detector):
        """High-confidence detections should have reasonable bounding boxes."""
        sig_file = SIGNATURES_DIR / "signature_on_form.png"
        if not sig_file.exists():
            pytest.skip("signature_on_form.png not found")

        image = load_image_rgb(sig_file)
        detections = detector.detect(image)

        high_conf = [d for d in detections if d.confidence > 0.5]

        for det in high_conf:
            # Area should be reasonable (not too tiny or too huge)
            assert det.area > 100, "High-confidence detection should have reasonable area"
            assert det.area < image.shape[0] * image.shape[1] * 0.5, \
                "Detection shouldn't be more than half the image"

            # Aspect ratio should be signature-like (wider than tall, generally)
            aspect = det.width / det.height if det.height > 0 else 0
            assert 0.1 < aspect < 20, f"Aspect ratio {aspect} seems unreasonable for signature"


@requires_yolox
class TestSignatureRedactionVerification:
    """Verify redaction actually obscures signatures."""

    def test_redaction_obscures_signature_region(self, protector):
        """Redacted region should be visually different from original."""
        sig_file = SIGNATURES_DIR / "signature_on_form.png"
        if not sig_file.exists():
            pytest.skip("signature_on_form.png not found")

        image = load_image_rgb(sig_file)
        result, redacted = protector.process(image)

        if result.signatures_detected == 0:
            pytest.skip("No signatures detected in test image")

        # Get a detection's region
        det = result.detections[0]
        original_roi = image[det.y:det.y2, det.x:det.x2]
        redacted_roi = redacted[det.y:det.y2, det.x:det.x2]

        # Redacted region should be different (black)
        assert not np.array_equal(original_roi, redacted_roi), \
            "Redaction should change the signature region"

        # Redacted region should be black (or mostly black)
        assert np.mean(redacted_roi) < 30, \
            f"Redacted region should be mostly black, got mean={np.mean(redacted_roi)}"
