"""
Tests for barcode_detection.py - Phase 2 of image protection testing.

HARDCORE TESTING PHILOSOPHY:
- No pytest.skip(). No soft assertions. No wiggle room.
- EVERY test either passes or exposes a real bug.
- If a dependency is missing, the test FAILS (not skips).

Barcodes in medical documents often encode PHI:
- PDF417 on driver's licenses (name, DOB, address)
- Patient wristband barcodes (MRN)
- Insurance card barcodes (member ID)
- Lab specimen labels (patient ID)

Test strategy:
- Use generated barcode samples (QR, CODE128, EAN13, Code39)
- Verify detection accuracy and data hashing
- Test redaction functionality
- Verify clean images produce no false positives
"""

import io
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
from PIL import Image

from chief_resident.image_protection.barcode_detection import (
    BarcodeDetector,
    BarcodeDetection,
    BarcodeDetectionResult,
    BarcodeType,
    redact_barcodes,
    get_detector,
    detect_barcodes,
    is_high_risk_barcode,
    PHI_HIGH_RISK_TYPES,
)

# Required import - if not available, tests FAIL (not skip)
from pyzbar import pyzbar  # pyzbar is required for barcode detection


# =============================================================================
# FIXTURES
# =============================================================================

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
BARCODES_DIR = FIXTURES_DIR / "images" / "barcodes"
CLEAN_DIR = FIXTURES_DIR / "images" / "clean"


@pytest.fixture
def detector():
    """Create a BarcodeDetector instance."""
    return BarcodeDetector()


@pytest.fixture
def qr_only_detector():
    """Create a detector that only looks for QR codes."""
    return BarcodeDetector(symbols=["QRCODE"])


def load_image(path: Path) -> np.ndarray:
    """Load an image as numpy array. FAILS if not found."""
    assert path.exists(), f"Required fixture not found: {path}"
    img = Image.open(path)
    return np.array(img)


def load_image_bytes(path: Path) -> bytes:
    """Load an image as bytes. FAILS if not found."""
    assert path.exists(), f"Required fixture not found: {path}"
    return path.read_bytes()


# =============================================================================
# BARCODE TYPE TESTS
# =============================================================================

class TestBarcodeType:
    """Test BarcodeType enum."""

    def test_from_string_qrcode(self):
        """QR code type recognized."""
        assert BarcodeType.from_string("QRCODE") == BarcodeType.QRCODE
        assert BarcodeType.from_string("qrcode") == BarcodeType.QRCODE

    def test_from_string_pdf417(self):
        """PDF417 type recognized."""
        assert BarcodeType.from_string("PDF417") == BarcodeType.PDF417

    def test_from_string_code128(self):
        """CODE128 type recognized."""
        assert BarcodeType.from_string("CODE128") == BarcodeType.CODE128

    def test_from_string_unknown(self):
        """Unknown types return UNKNOWN."""
        assert BarcodeType.from_string("INVALID") == BarcodeType.UNKNOWN
        assert BarcodeType.from_string("") == BarcodeType.UNKNOWN


# =============================================================================
# BARCODE DETECTION DATACLASS TESTS
# =============================================================================

class TestBarcodeDetection:
    """Test BarcodeDetection dataclass."""

    def test_properties(self):
        """Test computed properties."""
        det = BarcodeDetection(
            x=10, y=20, width=100, height=50,
            barcode_type=BarcodeType.QRCODE
        )

        assert det.x2 == 110  # x + width
        assert det.y2 == 70   # y + height
        assert det.area == 5000  # width * height
        assert det.bbox == (10, 20, 110, 70)

    def test_to_dict(self):
        """Test serialization to dict."""
        det = BarcodeDetection(
            x=10, y=20, width=100, height=50,
            barcode_type=BarcodeType.QRCODE,
            confidence=1.0,
            data_hash="abc123",
            data_length=42
        )

        d = det.to_dict()

        assert d["x"] == 10
        assert d["y"] == 20
        assert d["width"] == 100
        assert d["height"] == 50
        assert d["barcode_type"] == "QRCODE"
        assert d["confidence"] == 1.0
        assert d["data_length"] == 42
        # data_hash should NOT be in default output (PHI protection)
        assert "data_hash" not in d


# =============================================================================
# QR CODE DETECTION TESTS
# =============================================================================

class TestQRCodeDetection:
    """Test QR code detection."""

    def test_detect_qr_url(self, detector):
        """Detect QR code with URL data."""
        image = load_image(BARCODES_DIR / "qr_url.png")
        result = detector.detect(image)

        assert result.barcodes_detected >= 1
        assert BarcodeType.QRCODE in [d.barcode_type for d in result.detections]

    def test_detect_qr_patient_data(self, detector):
        """Detect QR code with patient-like data."""
        image = load_image(BARCODES_DIR / "qr_patient_data.png")
        result = detector.detect(image)

        assert result.barcodes_detected >= 1

        # Verify data was decoded (has length and hash)
        qr_det = [d for d in result.detections if d.barcode_type == BarcodeType.QRCODE][0]
        assert qr_det.data_length > 0
        assert len(qr_det.data_hash) == 16  # SHA256 truncated to 16 chars

    def test_qr_is_high_risk(self, detector):
        """QR codes should be flagged as high-risk for PHI."""
        image = load_image(BARCODES_DIR / "qr_url.png")
        result = detector.detect(image)

        qr_det = [d for d in result.detections if d.barcode_type == BarcodeType.QRCODE][0]
        assert is_high_risk_barcode(qr_det)

    def test_qr_large_image(self, detector):
        """Detect QR code in larger image."""
        image = load_image(BARCODES_DIR / "qr_large.png")
        result = detector.detect(image)

        assert result.barcodes_detected >= 1

    def test_qr_only_filter(self, qr_only_detector):
        """Detector with QR-only filter should only find QR codes."""
        image = load_image(BARCODES_DIR / "qr_url.png")
        result = qr_only_detector.detect(image)

        # All detections should be QR codes
        for det in result.detections:
            assert det.barcode_type == BarcodeType.QRCODE


# =============================================================================
# LINEAR BARCODE DETECTION TESTS
# =============================================================================

class TestLinearBarcodeDetection:
    """Test 1D barcode detection (CODE128, EAN13, Code39)."""

    def test_detect_code128(self, detector):
        """Detect CODE128 barcode."""
        image = load_image(BARCODES_DIR / "code128.png")
        result = detector.detect(image)

        assert result.barcodes_detected >= 1
        assert BarcodeType.CODE128 in [d.barcode_type for d in result.detections]

    def test_detect_ean13(self, detector):
        """Detect EAN13 barcode."""
        image = load_image(BARCODES_DIR / "ean13.png")
        result = detector.detect(image)

        assert result.barcodes_detected >= 1
        # EAN13 might be detected as EAN13 or UPCA depending on the data
        barcode_types = [d.barcode_type for d in result.detections]
        assert BarcodeType.EAN13 in barcode_types or BarcodeType.UPCA in barcode_types

    def test_detect_code39(self, detector):
        """Detect Code39 barcode."""
        image = load_image(BARCODES_DIR / "code39.png")
        result = detector.detect(image)

        assert result.barcodes_detected >= 1
        assert BarcodeType.CODE39 in [d.barcode_type for d in result.detections]

    def test_code128_high_risk(self, detector):
        """CODE128 should be flagged as high-risk (used for patient wristbands)."""
        image = load_image(BARCODES_DIR / "code128.png")
        result = detector.detect(image)

        code128_det = [d for d in result.detections if d.barcode_type == BarcodeType.CODE128][0]
        assert is_high_risk_barcode(code128_det)


# =============================================================================
# BARCODE IN DOCUMENT CONTEXT TESTS
# =============================================================================

class TestBarcodeInDocument:
    """Test barcode detection in document-like images."""

    def test_detect_in_document(self, detector):
        """Detect barcode embedded in a document."""
        image = load_image(BARCODES_DIR / "barcode_in_document.png")
        result = detector.detect(image)

        # Should find at least one barcode
        assert result.barcodes_detected >= 1

    def test_bounding_box_valid(self, detector):
        """Detected barcodes should have valid bounding boxes."""
        image = load_image(BARCODES_DIR / "barcode_in_document.png")
        result = detector.detect(image)

        for det in result.detections:
            # Bounding box should be positive
            assert det.x >= 0
            assert det.y >= 0
            assert det.width > 0
            assert det.height > 0

            # Bounding box should be within image
            assert det.x2 <= result.image_width
            assert det.y2 <= result.image_height


# =============================================================================
# NEGATIVE/CLEAN IMAGE TESTS
# =============================================================================

class TestCleanImages:
    """Test that clean images produce no false positives."""

    def test_no_barcode_in_solid_gray(self, detector):
        """Solid gray image should have no barcodes."""
        image = load_image(CLEAN_DIR / "solid_gray.png")
        result = detector.detect(image)

        assert result.barcodes_detected == 0

    def test_no_barcode_in_gradient(self, detector):
        """Gradient image should have no barcodes."""
        image = load_image(CLEAN_DIR / "gradient.png")
        result = detector.detect(image)

        assert result.barcodes_detected == 0

    def test_no_barcode_in_landscape(self, detector):
        """Natural-looking landscape should have no barcodes."""
        image = load_image(CLEAN_DIR / "landscape.png")
        result = detector.detect(image)

        assert result.barcodes_detected == 0

    def test_no_barcode_in_blank_document(self, detector):
        """Blank document-like image should have no barcodes."""
        image = load_image(CLEAN_DIR / "blank_document.png")
        result = detector.detect(image)

        assert result.barcodes_detected == 0


# =============================================================================
# DETECTION RESULT TESTS
# =============================================================================

class TestBarcodeDetectionResult:
    """Test BarcodeDetectionResult dataclass."""

    def test_result_fields(self, detector):
        """Result should have all expected fields."""
        image = load_image(BARCODES_DIR / "qr_url.png")
        result = detector.detect(image)

        assert hasattr(result, 'barcodes_detected')
        assert hasattr(result, 'detections')
        assert hasattr(result, 'processing_time_ms')
        assert hasattr(result, 'image_width')
        assert hasattr(result, 'image_height')
        assert hasattr(result, 'barcode_types_found')

    def test_processing_time_recorded(self, detector):
        """Processing time should be positive."""
        image = load_image(BARCODES_DIR / "qr_url.png")
        result = detector.detect(image)

        assert result.processing_time_ms > 0
        assert result.processing_time_ms < 10000  # Should be under 10s

    def test_image_dimensions_recorded(self, detector):
        """Image dimensions should be recorded."""
        image = load_image(BARCODES_DIR / "qr_url.png")
        result = detector.detect(image)

        assert result.image_width > 0
        assert result.image_height > 0

    def test_to_audit_dict(self, detector):
        """Result should convert to audit dict."""
        image = load_image(BARCODES_DIR / "qr_url.png")
        result = detector.detect(image)

        audit = result.to_audit_dict()

        assert "barcodes_detected" in audit
        assert "barcode_types" in audit
        assert "processing_time_ms" in audit
        assert "image_size" in audit


# =============================================================================
# INPUT FORMAT TESTS
# =============================================================================

class TestInputFormats:
    """Test different input formats."""

    def test_detect_from_path(self, detector):
        """Detect from file path."""
        path = BARCODES_DIR / "qr_url.png"
        assert path.exists(), f"Required fixture not found: {path}"

        result = detector.detect_from_path(str(path))
        assert result.barcodes_detected >= 1

    def test_detect_from_bytes(self, detector):
        """Detect from image bytes."""
        data = load_image_bytes(BARCODES_DIR / "qr_url.png")
        result = detector.detect_from_bytes(data)
        assert result.barcodes_detected >= 1

    def test_detect_from_pil(self, detector):
        """Detect from PIL Image."""
        path = BARCODES_DIR / "qr_url.png"
        assert path.exists(), f"Required fixture not found: {path}"

        pil_img = Image.open(path)
        result = detector.detect_from_pil(pil_img)
        assert result.barcodes_detected >= 1

    def test_detect_grayscale(self, detector):
        """Detect from grayscale image."""
        path = BARCODES_DIR / "qr_url.png"
        assert path.exists(), f"Required fixture not found: {path}"

        img = Image.open(path).convert('L')  # Convert to grayscale
        image = np.array(img)
        result = detector.detect(image)
        assert result.barcodes_detected >= 1


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_empty_image(self, detector):
        """Empty/None image should not crash."""
        result = detector.detect(np.array([]))

        assert result.barcodes_detected == 0
        assert result.image_width == 0
        assert result.image_height == 0

    def test_none_image(self, detector):
        """None image should not crash."""
        result = detector.detect(None)

        assert result.barcodes_detected == 0

    def test_tiny_image(self, detector):
        """Very small image should not crash."""
        tiny = np.zeros((10, 10, 3), dtype=np.uint8)
        result = detector.detect(tiny)

        assert result.barcodes_detected == 0

    def test_invalid_path(self, detector):
        """Invalid path should raise ValueError."""
        with pytest.raises(ValueError, match="Could not load image"):
            detector.detect_from_path("/nonexistent/path.png")

    def test_invalid_bytes(self, detector):
        """Invalid bytes should raise ValueError."""
        with pytest.raises(ValueError, match="Could not decode"):
            detector.detect_from_bytes(b"not an image")


# =============================================================================
# REDACTION TESTS
# =============================================================================

class TestBarcodeRedaction:
    """Test barcode redaction functionality."""

    def test_redact_black(self, detector):
        """Black redaction should zero out barcode region."""
        image = load_image(BARCODES_DIR / "qr_url.png")
        result = detector.detect(image)

        assert result.barcodes_detected >= 1

        redacted = redact_barcodes(image, result.detections, method="black")

        # Check that region is now black (or mostly black)
        det = result.detections[0]
        roi = redacted[det.y:det.y2, det.x:det.x2]
        mean_val = np.mean(roi)
        assert mean_val < 10, "Redacted region should be mostly black"

    def test_redact_blur(self, detector):
        """Blur redaction should blur the barcode region."""
        image = load_image(BARCODES_DIR / "qr_url.png")
        result = detector.detect(image)

        assert result.barcodes_detected >= 1
        original_count = result.barcodes_detected

        redacted = redact_barcodes(image, result.detections, method="blur")

        # Image should be same size
        assert redacted.shape == image.shape

        # The blurred region should visually differ from original
        det = result.detections[0]
        original_roi = image[det.y:det.y2, det.x:det.x2]
        blurred_roi = redacted[det.y:det.y2, det.x:det.x2]
        assert not np.array_equal(original_roi, blurred_roi), "Blur didn't change the region"

    def test_redact_blur_prevents_decoding(self, detector):
        """SECURITY: Blurred barcode should not be decodable."""
        image = load_image(BARCODES_DIR / "qr_url.png")
        result = detector.detect(image)

        assert result.barcodes_detected >= 1

        # Apply blur redaction
        redacted = redact_barcodes(image, result.detections, method="blur")

        # Attempt to decode the blurred image
        recheck = detector.detect(redacted)

        # The barcode should no longer be decodable (or have fewer detections)
        # This is a security-critical test
        assert recheck.barcodes_detected < result.barcodes_detected, \
            "SECURITY ISSUE: Blurred barcode is still decodable!"

    def test_redact_with_padding(self, detector):
        """Redaction with padding should extend beyond barcode bounds."""
        image = load_image(BARCODES_DIR / "qr_url.png")
        result = detector.detect(image)

        assert result.barcodes_detected >= 1

        redacted = redact_barcodes(
            image, result.detections,
            method="black", padding=0.2, use_polygon=False
        )

        det = result.detections[0]
        pad_w = int(det.width * 0.2)
        pad_h = int(det.height * 0.2)

        # Calculate padded bounds (clipped to image)
        h, w = image.shape[:2]
        x1 = max(0, det.x - pad_w)
        y1 = max(0, det.y - pad_h)
        x2 = min(w, det.x2 + pad_w)
        y2 = min(h, det.y2 + pad_h)

        # The padded region should be black
        padded_roi = redacted[y1:y2, x1:x2]
        assert np.mean(padded_roi) < 10, "Padded region should be mostly black"

        # The padding should extend beyond the original barcode bounds
        # Check a point that's in padding but outside original barcode
        if det.x > pad_w:
            padding_point = redacted[det.y + det.height // 2, det.x - pad_w // 2]
            assert np.mean(padding_point) < 10, "Padding area should be black"

    def test_redact_no_detections(self, detector):
        """Redaction with no detections should return unchanged image."""
        image = load_image(CLEAN_DIR / "solid_gray.png")

        redacted = redact_barcodes(image, [], method="black")

        assert np.array_equal(redacted, image)


# =============================================================================
# SINGLETON AND CONVENIENCE FUNCTION TESTS
# =============================================================================

class TestConvenienceFunctions:
    """Test module-level convenience functions."""

    def test_get_detector_singleton(self):
        """get_detector should return same instance."""
        det1 = get_detector()
        det2 = get_detector()
        assert det1 is det2

    def test_detect_barcodes_function(self):
        """detect_barcodes convenience function should work."""
        image = load_image(BARCODES_DIR / "qr_url.png")
        result = detect_barcodes(image)

        assert result.barcodes_detected >= 1


# =============================================================================
# HIGH RISK TYPE TESTS
# =============================================================================

class TestHighRiskTypes:
    """Test PHI high-risk barcode type detection."""

    def test_phi_high_risk_types_defined(self):
        """PHI_HIGH_RISK_TYPES should be defined."""
        assert BarcodeType.PDF417 in PHI_HIGH_RISK_TYPES
        assert BarcodeType.QRCODE in PHI_HIGH_RISK_TYPES
        assert BarcodeType.CODE128 in PHI_HIGH_RISK_TYPES

    def test_ean13_not_high_risk(self):
        """EAN13 should not be high-risk (product codes, not PHI)."""
        det = BarcodeDetection(
            x=0, y=0, width=100, height=50,
            barcode_type=BarcodeType.EAN13
        )
        assert not is_high_risk_barcode(det)

    def test_pdf417_high_risk(self):
        """PDF417 should be high-risk (driver's licenses)."""
        det = BarcodeDetection(
            x=0, y=0, width=100, height=50,
            barcode_type=BarcodeType.PDF417
        )
        assert is_high_risk_barcode(det)


# =============================================================================
# DATA HASHING TESTS (PHI PROTECTION)
# =============================================================================

class TestDataHashing:
    """Test that barcode data is hashed, not stored raw."""

    def test_data_hash_not_raw_data(self, detector):
        """data_hash should be a hash, not the raw data."""
        image = load_image(BARCODES_DIR / "qr_patient_data.png")
        result = detector.detect(image)

        det = result.detections[0]

        # Hash should be 16 chars (truncated SHA256)
        assert len(det.data_hash) == 16

        # Hash should be hexadecimal
        assert all(c in '0123456789abcdef' for c in det.data_hash)

        # Data length should be recorded
        assert det.data_length > 0

    def test_different_data_different_hash(self, detector):
        """Different barcode data should produce different hashes."""
        # Load two different QR codes
        image1 = load_image(BARCODES_DIR / "qr_url.png")
        image2 = load_image(BARCODES_DIR / "qr_patient_data.png")

        result1 = detector.detect(image1)
        result2 = detector.detect(image2)

        assert result1.detections, "QR code should be detected in qr_url.png"
        assert result2.detections, "QR code should be detected in qr_patient_data.png"

        hash1 = result1.detections[0].data_hash
        hash2 = result2.detections[0].data_hash
        assert hash1 != hash2, "Different data should have different hashes"


# =============================================================================
# POLYGON TESTS
# =============================================================================

class TestPolygonDetection:
    """Test polygon-based barcode boundary detection."""

    def test_polygon_detected(self, detector):
        """Barcode polygon should be detected."""
        image = load_image(BARCODES_DIR / "qr_url.png")
        result = detector.detect(image)

        assert result.detections, "QR code should be detected in qr_url.png"
        det = result.detections[0]
        # Polygon should have at least 3 points (triangle minimum)
        assert len(det.polygon) >= 3

    def test_polygon_points_valid(self, detector):
        """Polygon points should be valid coordinates."""
        image = load_image(BARCODES_DIR / "qr_url.png")
        result = detector.detect(image)

        assert result.detections, "QR code should be detected in qr_url.png"
        det = result.detections[0]
        for point in det.polygon:
            x, y = point
            assert x >= 0
            assert y >= 0
            assert x <= result.image_width
            assert y <= result.image_height


# =============================================================================
# ADDITIONAL REDACTION TESTS
# =============================================================================

class TestAdditionalRedaction:
    """Additional redaction tests for full coverage."""

    def test_redact_pixelate(self, detector):
        """Pixelate redaction should create blocky effect."""
        image = load_image(BARCODES_DIR / "qr_url.png")

        # Handle bool arrays from 1-bit images
        if image.dtype == bool:
            image = image.astype(np.uint8) * 255

        result = detector.detect(image)

        assert result.barcodes_detected >= 1

        redacted = redact_barcodes(image, result.detections, method="pixelate")

        # Image should be same size
        assert redacted.shape == image.shape

        # Region should be changed
        det = result.detections[0]
        original_roi = image[det.y:det.y2, det.x:det.x2]
        pixelated_roi = redacted[det.y:det.y2, det.x:det.x2]
        assert not np.array_equal(original_roi, pixelated_roi), "Pixelate didn't change region"

        # Pixelated region should have fewer unique values (due to downsampling)
        if pixelated_roi.size > 0:
            # Handle both grayscale and color images
            if len(pixelated_roi.shape) == 2:
                # Grayscale
                unique_pixelated = len(np.unique(pixelated_roi))
                unique_original = len(np.unique(original_roi))
            else:
                # Color - reshape to get unique colors
                unique_pixelated = len(np.unique(pixelated_roi.reshape(-1, pixelated_roi.shape[-1]), axis=0))
                unique_original = len(np.unique(original_roi.reshape(-1, original_roi.shape[-1]), axis=0))
            assert unique_pixelated <= unique_original, "Pixelate should reduce color variation"

    def test_redact_pixelate_changes_data(self, detector):
        """Pixelate redaction should significantly alter barcode data."""
        image = load_image(BARCODES_DIR / "qr_url.png")

        # Handle bool arrays from 1-bit images
        if image.dtype == bool:
            image = image.astype(np.uint8) * 255

        result = detector.detect(image)
        assert result.barcodes_detected >= 1

        redacted = redact_barcodes(image, result.detections, method="pixelate")

        # The redacted image should be visually different in the barcode region
        det = result.detections[0]
        original_roi = image[det.y:det.y2, det.x:det.x2]
        redacted_roi = redacted[det.y:det.y2, det.x:det.x2]

        # Calculate structural difference
        diff = np.abs(original_roi.astype(float) - redacted_roi.astype(float))
        mean_diff = np.mean(diff)

        # Pixelation should cause measurable visual difference
        assert mean_diff > 1.0, "Pixelation should cause visible changes"

        # Note: For security-critical PHI redaction, use "black" method
        # Pixelation may still be decodable by advanced reconstruction techniques

    def test_redact_grayscale_image(self, detector):
        """Redaction should work on grayscale images."""
        image = load_image(BARCODES_DIR / "qr_url.png")

        # Handle bool arrays from 1-bit images
        if image.dtype == bool:
            image = image.astype(np.uint8) * 255

        # Convert to grayscale if needed
        import cv2
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image  # Already grayscale

        result = detector.detect(gray)
        # HARDCORE: Must detect barcodes even in grayscale
        assert result.barcodes_detected > 0, "Should detect barcodes in grayscale image"

        redacted = redact_barcodes(gray, result.detections, method="black")

        # Should still work
        assert redacted.shape == gray.shape

    def test_redact_multiple_barcodes(self, detector):
        """Multiple barcodes should all be redacted."""
        # Use barcode_in_document which may have multiple barcodes
        image = load_image(BARCODES_DIR / "barcode_in_document.png")
        result = detector.detect(image)

        # HARDCORE: Must have barcodes in barcode_in_document fixture
        assert result.barcodes_detected >= 1, "barcode_in_document should contain barcodes"

        redacted = redact_barcodes(image, result.detections, method="black")

        # All detected barcodes should be redacted
        for det in result.detections:
            roi = redacted[det.y:det.y2, det.x:det.x2]
            assert np.mean(roi) < 10, f"Barcode at ({det.x},{det.y}) not fully redacted"


# =============================================================================
# HIGH RISK BARCODE TESTS
# =============================================================================

class TestHighRiskBarcodesExtended:
    """Extended tests for high-risk barcode identification."""

    def test_all_high_risk_types(self):
        """All high-risk types should be properly identified."""
        from chief_resident.image_protection.barcode_detection import is_high_risk_barcode

        # These are the actual high-risk types defined in PHI_HIGH_RISK_TYPES
        high_risk_types = [BarcodeType.QRCODE, BarcodeType.PDF417, BarcodeType.CODE128]

        for barcode_type in high_risk_types:
            det = BarcodeDetection(
                x=0, y=0, width=100, height=100,
                barcode_type=barcode_type, data_hash="abc123",
                data_length=50, confidence=1.0, polygon=[]
            )
            assert is_high_risk_barcode(det), f"{barcode_type} should be high-risk"

    def test_low_risk_types(self):
        """Low-risk types should not be flagged."""
        from chief_resident.image_protection.barcode_detection import is_high_risk_barcode

        low_risk_types = [BarcodeType.EAN13, BarcodeType.EAN8, BarcodeType.UPCA, BarcodeType.UPCE]

        for barcode_type in low_risk_types:
            det = BarcodeDetection(
                x=0, y=0, width=100, height=100,
                barcode_type=barcode_type, data_hash="abc123",
                data_length=13, confidence=1.0, polygon=[]
            )
            assert not is_high_risk_barcode(det), f"{barcode_type} should NOT be high-risk"


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

class TestBarcodeEdgeCases:
    """Edge case tests for barcode detection."""

    def test_very_small_barcode_region(self, detector):
        """Very small barcode should be handled gracefully."""
        # Create tiny image
        tiny = np.zeros((20, 20, 3), dtype=np.uint8)
        result = detector.detect(tiny)

        # Should not crash
        assert result is not None
        assert result.barcodes_detected == 0

    def test_empty_detection_list_redact(self):
        """Redacting empty detection list should return original."""
        image = np.ones((100, 100, 3), dtype=np.uint8) * 128
        redacted = redact_barcodes(image, [], method="black")
        assert np.array_equal(image, redacted)

    def test_detection_at_image_boundary(self, detector):
        """Detection at image edge should be handled properly."""
        # Use real barcode image
        image = load_image(BARCODES_DIR / "qr_url.png")
        result = detector.detect(image)

        assert result.detections, "QR code should be detected in qr_url.png"
        det = result.detections[0]
        # Verify bounds are within image
        assert det.x >= 0
        assert det.y >= 0
        assert det.x2 <= result.image_width
        assert det.y2 <= result.image_height


# =============================================================================
# SECURITY-CRITICAL REDACTION TESTS
# =============================================================================

class TestRedactionSecurity:
    """
    SECURITY-CRITICAL: Verify redaction methods actually destroy barcode data.

    These tests ensure PHI encoded in barcodes cannot be recovered after redaction.
    Failures here indicate a potential PHI leak vulnerability.
    """

    def test_black_redaction_prevents_decoding(self, detector):
        """SECURITY: Black redaction must make barcode completely undecodable."""
        image = load_image(BARCODES_DIR / "qr_url.png")
        result = detector.detect(image)

        assert result.barcodes_detected >= 1, "Test requires detectable barcode"

        # Apply black redaction
        redacted = redact_barcodes(image, result.detections, method="black")

        # Attempt to decode the redacted image
        recheck = detector.detect(redacted)

        assert recheck.barcodes_detected == 0, \
            "SECURITY VULNERABILITY: Black-redacted barcode is still decodable!"

    def test_pixelate_redaction_prevents_decoding(self, detector):
        """SECURITY: Pixelate redaction must make barcode undecodable."""
        image = load_image(BARCODES_DIR / "qr_url.png")

        # Handle bool arrays from 1-bit images
        if image.dtype == bool:
            image = image.astype(np.uint8) * 255

        result = detector.detect(image)

        assert result.barcodes_detected >= 1, "Test requires detectable barcode"

        # Apply pixelate redaction (block_size=16 after security fix)
        redacted = redact_barcodes(image, result.detections, method="pixelate")

        # Attempt to decode the pixelated image
        recheck = detector.detect(redacted)

        assert recheck.barcodes_detected == 0, \
            "SECURITY VULNERABILITY: Pixelated barcode is still decodable! " \
            "Increase block_size in redact_barcodes()."

    def test_all_redaction_methods_destroy_data(self, detector):
        """SECURITY: All redaction methods must prevent barcode recovery."""
        for method in ["black", "blur", "pixelate"]:
            image = load_image(BARCODES_DIR / "qr_url.png")

            if image.dtype == bool:
                image = image.astype(np.uint8) * 255

            result = detector.detect(image)
            assert result.barcodes_detected >= 1

            redacted = redact_barcodes(image, result.detections, method=method)
            recheck = detector.detect(redacted)

            assert recheck.barcodes_detected == 0, \
                f"SECURITY VULNERABILITY: {method} redaction still allows decoding!"

    def test_redaction_on_multiple_barcode_types(self, detector):
        """SECURITY: Redaction must work on all barcode types."""
        barcode_files = [
            "qr_url.png",
            "code128.png",
            "code39.png",
        ]

        for filename in barcode_files:
            image = load_image(BARCODES_DIR / filename)

            if image.dtype == bool:
                image = image.astype(np.uint8) * 255

            result = detector.detect(image)
            assert result.barcodes_detected > 0, \
                f"Barcode should be detected in {filename}"

            redacted = redact_barcodes(image, result.detections, method="black")
            recheck = detector.detect(redacted)

            assert recheck.barcodes_detected == 0, \
                f"SECURITY VULNERABILITY: {filename} still decodable after redaction!"
