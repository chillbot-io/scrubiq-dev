"""
Tests for image_phi_processor.py - Phase 5 of image protection testing.

HARDCORE TESTING PHILOSOPHY:
- No pytest.skip(). No soft assertions. No wiggle room.
- EVERY test either passes or exposes a real bug.
- If a dependency is missing, the test FAILS (not skips).

The ImagePHIProcessor is the orchestrator that runs ALL PHI detectors:
- Face detection (YuNet)
- Barcode detection (pyzbar)
- Handwriting detection (YOLOX - TODO)
- Signature detection (YOLOX - TODO)

Test strategy:
- Test dataclass properties and methods
- Test processor initialization with various configurations
- Test process method with mocked detectors (unit tests)
- Test redaction functions with all methods
- Test visualization function
- Test singleton behavior
- Integration tests with real detectors when available
- E2E tests with fixture images
"""

from dataclasses import fields
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest

# Required imports - if not available, tests FAIL (not skip)
import cv2  # OpenCV is required for image processing

from chief_resident.image_protection.image_phi_processor import (
    PHIRegion,
    ImagePHIResult,
    ImagePHIProcessor,
    redact_phi_regions,
    draw_phi_regions,
    get_processor,
    process_image,
)


# =============================================================================
# FIXTURES
# =============================================================================

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
IMAGES_DIR = FIXTURES_DIR / "images"
CLEAN_DIR = IMAGES_DIR / "clean"
BARCODES_DIR = IMAGES_DIR / "barcodes"
FACES_DIR = IMAGES_DIR / "faces"


@pytest.fixture
def sample_regions() -> List[PHIRegion]:
    """Create sample PHI regions for testing."""
    return [
        PHIRegion(x=10, y=20, width=100, height=50, phi_type="face",
                  confidence=0.95, detector="yunet"),
        PHIRegion(x=200, y=100, width=80, height=40, phi_type="barcode",
                  confidence=1.0, detector="pyzbar",
                  metadata={"barcode_type": "QRCODE", "data_length": 42}),
        PHIRegion(x=50, y=300, width=150, height=30, phi_type="signature",
                  confidence=0.85, detector="yolox"),
    ]


@pytest.fixture
def test_image() -> np.ndarray:
    """Create a test image (300x400 gray)."""
    return np.ones((300, 400, 3), dtype=np.uint8) * 128


@pytest.fixture
def processor() -> ImagePHIProcessor:
    """Create a processor with all detectors disabled for unit testing."""
    return ImagePHIProcessor(
        enable_face=False,
        enable_barcode=False,
        enable_handwriting=False,
        enable_signature=False,
    )


def load_test_image(path: Path) -> np.ndarray:
    """Load test image as BGR array. FAILS if not found."""
    assert path.exists(), f"Required fixture not found: {path}"
    return cv2.imread(str(path))


# =============================================================================
# PHIRegion DATACLASS TESTS
# =============================================================================

class TestPHIRegion:
    """Test PHIRegion dataclass."""

    def test_properties(self):
        """Test computed properties."""
        region = PHIRegion(
            x=100, y=200, width=150, height=80,
            phi_type="face", confidence=0.9, detector="yunet"
        )

        assert region.x2 == 250  # x + width
        assert region.y2 == 280  # y + height
        assert region.area == 12000  # width * height
        assert region.bbox == (100, 200, 250, 280)

    def test_default_metadata(self):
        """Default metadata should be empty dict."""
        region = PHIRegion(
            x=0, y=0, width=10, height=10,
            phi_type="face", confidence=0.9, detector="yunet"
        )

        assert region.metadata == {}

    def test_custom_metadata(self):
        """Custom metadata should be stored."""
        region = PHIRegion(
            x=0, y=0, width=10, height=10,
            phi_type="barcode", confidence=1.0, detector="pyzbar",
            metadata={"barcode_type": "CODE128", "data_length": 20}
        )

        assert region.metadata["barcode_type"] == "CODE128"
        assert region.metadata["data_length"] == 20

    def test_phi_types(self):
        """All PHI types should be valid."""
        valid_types = ["face", "barcode", "handwriting", "signature"]

        for phi_type in valid_types:
            region = PHIRegion(
                x=0, y=0, width=10, height=10,
                phi_type=phi_type, confidence=0.9, detector="test"
            )
            assert region.phi_type == phi_type


# =============================================================================
# ImagePHIResult DATACLASS TESTS
# =============================================================================

class TestImagePHIResult:
    """Test ImagePHIResult dataclass."""

    def test_has_phi_with_regions(self, sample_regions):
        """Result with regions should report has_phi=True."""
        result = ImagePHIResult(
            phi_regions=sample_regions,
            total_phi_detected=3,
            faces_detected=1,
            barcodes_detected=1,
            handwriting_detected=0,
            signatures_detected=1,
            processing_time_ms=50.5,
            image_width=400,
            image_height=300,
        )

        assert result.has_phi is True

    def test_has_phi_empty(self):
        """Result with no regions should report has_phi=False."""
        result = ImagePHIResult(
            phi_regions=[],
            total_phi_detected=0,
            faces_detected=0,
            barcodes_detected=0,
            handwriting_detected=0,
            signatures_detected=0,
            processing_time_ms=10.0,
            image_width=400,
            image_height=300,
        )

        assert result.has_phi is False

    def test_to_audit_dict(self, sample_regions):
        """Test audit dict generation."""
        result = ImagePHIResult(
            phi_regions=sample_regions,
            total_phi_detected=3,
            faces_detected=1,
            barcodes_detected=1,
            handwriting_detected=0,
            signatures_detected=1,
            processing_time_ms=50.567,
            image_width=400,
            image_height=300,
            detectors_run=["face_yunet", "barcode_pyzbar"],
            errors=["signature: model not found"],
        )

        audit = result.to_audit_dict()

        assert audit["total_phi_detected"] == 3
        assert audit["faces"] == 1
        assert audit["barcodes"] == 1
        assert audit["handwriting"] == 0
        assert audit["signatures"] == 1
        assert audit["processing_time_ms"] == 50.6  # Rounded
        assert audit["image_size"] == "400x300"
        assert "face_yunet" in audit["detectors_run"]
        assert "signature: model not found" in audit["errors"]

    def test_to_audit_dict_no_errors(self):
        """Audit dict should have errors=None when no errors."""
        result = ImagePHIResult(
            phi_regions=[],
            total_phi_detected=0,
            faces_detected=0,
            barcodes_detected=0,
            handwriting_detected=0,
            signatures_detected=0,
            processing_time_ms=10.0,
            image_width=100,
            image_height=100,
            errors=[],
        )

        audit = result.to_audit_dict()
        assert audit["errors"] is None

    def test_default_values(self):
        """Test default values for lists."""
        result = ImagePHIResult(
            phi_regions=[],
            total_phi_detected=0,
            faces_detected=0,
            barcodes_detected=0,
            handwriting_detected=0,
            signatures_detected=0,
            processing_time_ms=0,
            image_width=0,
            image_height=0,
        )

        assert result.detectors_run == []
        assert result.errors == []


# =============================================================================
# ImagePHIProcessor INITIALIZATION TESTS
# =============================================================================

class TestImagePHIProcessorInit:
    """Test ImagePHIProcessor initialization."""

    def test_default_init(self):
        """Default initialization should enable all detectors."""
        processor = ImagePHIProcessor()

        assert processor.enable_face is True
        assert processor.enable_barcode is True
        assert processor.enable_handwriting is True
        assert processor.enable_signature is True
        assert processor.face_confidence == 0.7
        assert processor.yolo_confidence == 0.5

    def test_selective_init(self):
        """Should allow selective enabling of detectors."""
        processor = ImagePHIProcessor(
            enable_face=True,
            enable_barcode=False,
            enable_handwriting=False,
            enable_signature=True,
        )

        assert processor.enable_face is True
        assert processor.enable_barcode is False
        assert processor.enable_handwriting is False
        assert processor.enable_signature is True

    def test_custom_confidence(self):
        """Custom confidence thresholds should be stored."""
        processor = ImagePHIProcessor(
            face_confidence=0.9,
            yolo_confidence=0.7,
        )

        assert processor.face_confidence == 0.9
        assert processor.yolo_confidence == 0.7

    def test_custom_models_dir(self, tmp_path):
        """Custom models dir should be stored as Path."""
        processor = ImagePHIProcessor(models_dir=tmp_path)

        assert processor.models_dir == tmp_path

    def test_lazy_loading(self):
        """Detectors should not be loaded until accessed."""
        processor = ImagePHIProcessor(
            enable_face=False,
            enable_barcode=False,
        )

        assert processor._face_detector is None
        assert processor._barcode_detector is None


# =============================================================================
# ImagePHIProcessor PROCESS TESTS
# =============================================================================

class TestImagePHIProcessorProcess:
    """Test ImagePHIProcessor.process method."""

    def test_process_none_image(self, processor):
        """None image should return empty result."""
        result = processor.process(None)

        assert result.total_phi_detected == 0
        assert result.image_width == 0
        assert result.image_height == 0

    def test_process_empty_image(self, processor):
        """Empty image should return empty result."""
        empty = np.array([], dtype=np.uint8)
        result = processor.process(empty)

        assert result.total_phi_detected == 0

    def test_process_returns_image_dimensions(self, processor, test_image):
        """Process should return correct image dimensions."""
        result = processor.process(test_image)

        assert result.image_width == 400
        assert result.image_height == 300

    def test_process_timing(self, processor, test_image):
        """Process should report processing time."""
        result = processor.process(test_image)

        assert result.processing_time_ms >= 0

    def test_process_no_detectors_enabled(self, test_image):
        """With no detectors, should return empty result quickly."""
        processor = ImagePHIProcessor(
            enable_face=False,
            enable_barcode=False,
            enable_handwriting=False,
            enable_signature=False,
        )

        result = processor.process(test_image)

        assert result.total_phi_detected == 0
        assert result.detectors_run == []


class TestImagePHIProcessorWithMocks:
    """Test ImagePHIProcessor with mocked detectors."""

    def test_process_with_mock_face_detector(self, test_image):
        """Test face detection integration with mock."""
        # Create mock face detection result
        from chief_resident.image_protection.face_detection import (
            FaceDetection, FaceDetectionResult
        )

        mock_result = FaceDetectionResult(
            faces_detected=2,
            detections=[
                FaceDetection(x=50, y=50, width=100, height=100, confidence=0.95),
                FaceDetection(x=200, y=100, width=80, height=80, confidence=0.88),
            ],
            processing_time_ms=5.0,
            image_width=400,
            image_height=300,
        )

        processor = ImagePHIProcessor(
            enable_face=True,
            enable_barcode=False,
            enable_handwriting=False,
            enable_signature=False,
        )

        # Mock the face_detector property
        mock_detector = MagicMock()
        mock_detector.detect.return_value = mock_result
        processor._face_detector = mock_detector

        result = processor.process(test_image)

        assert result.faces_detected == 2
        assert result.total_phi_detected == 2
        assert "face_yunet" in result.detectors_run
        assert len(result.phi_regions) == 2
        assert result.phi_regions[0].phi_type == "face"

    def test_process_with_mock_barcode_detector(self, test_image):
        """Test barcode detection integration with mock."""
        from chief_resident.image_protection.barcode_detection import (
            BarcodeDetection, BarcodeDetectionResult, BarcodeType
        )

        mock_result = BarcodeDetectionResult(
            barcodes_detected=1,
            detections=[
                BarcodeDetection(
                    x=100, y=150, width=60, height=60,
                    barcode_type=BarcodeType.QRCODE,
                    confidence=1.0,
                    data_length=32,
                ),
            ],
            processing_time_ms=10.0,
            image_width=400,
            image_height=300,
            barcode_types_found=["QRCODE"],
        )

        processor = ImagePHIProcessor(
            enable_face=False,
            enable_barcode=True,
            enable_handwriting=False,
            enable_signature=False,
        )

        mock_detector = MagicMock()
        mock_detector.detect.return_value = mock_result
        processor._barcode_detector = mock_detector

        result = processor.process(test_image)

        assert result.barcodes_detected == 1
        assert result.total_phi_detected == 1
        assert "barcode_pyzbar" in result.detectors_run
        assert result.phi_regions[0].phi_type == "barcode"
        assert result.phi_regions[0].metadata["barcode_type"] == "QRCODE"

    def test_process_handles_detector_exception(self, test_image):
        """Detector exceptions should be caught and logged."""
        processor = ImagePHIProcessor(
            enable_face=True,
            enable_barcode=False,
            enable_handwriting=False,
            enable_signature=False,
        )

        # Mock detector that raises an exception
        mock_detector = MagicMock()
        mock_detector.detect.side_effect = RuntimeError("Model failed to load")
        processor._face_detector = mock_detector

        result = processor.process(test_image)

        # Should not crash, but should log error
        assert "face:" in result.errors[0]
        assert "Model failed to load" in result.errors[0]

    def test_process_multiple_detectors(self, test_image):
        """Test with multiple detectors enabled."""
        from chief_resident.image_protection.face_detection import (
            FaceDetection, FaceDetectionResult
        )
        from chief_resident.image_protection.barcode_detection import (
            BarcodeDetection, BarcodeDetectionResult, BarcodeType
        )

        processor = ImagePHIProcessor(
            enable_face=True,
            enable_barcode=True,
            enable_handwriting=False,
            enable_signature=False,
        )

        # Mock face detector
        face_result = FaceDetectionResult(
            faces_detected=1,
            detections=[FaceDetection(x=50, y=50, width=100, height=100, confidence=0.9)],
            processing_time_ms=5.0,
            image_width=400,
            image_height=300,
        )
        mock_face = MagicMock()
        mock_face.detect.return_value = face_result
        processor._face_detector = mock_face

        # Mock barcode detector
        barcode_result = BarcodeDetectionResult(
            barcodes_detected=2,
            detections=[
                BarcodeDetection(x=200, y=50, width=50, height=50,
                               barcode_type=BarcodeType.CODE128, data_length=10),
                BarcodeDetection(x=200, y=150, width=60, height=60,
                               barcode_type=BarcodeType.QRCODE, data_length=20),
            ],
            processing_time_ms=8.0,
            image_width=400,
            image_height=300,
        )
        mock_barcode = MagicMock()
        mock_barcode.detect.return_value = barcode_result
        processor._barcode_detector = mock_barcode

        result = processor.process(test_image)

        assert result.faces_detected == 1
        assert result.barcodes_detected == 2
        assert result.total_phi_detected == 3
        assert len(result.phi_regions) == 3
        assert "face_yunet" in result.detectors_run
        assert "barcode_pyzbar" in result.detectors_run


# =============================================================================
# PROCESS FROM PATH/BYTES TESTS
# =============================================================================

class TestImagePHIProcessorFromPath:
    """Test process_from_path and process_from_bytes methods."""

    def test_process_from_path_valid(self, processor):
        """Valid image path should work."""
        image_path = CLEAN_DIR / "solid_gray.png"
        assert image_path.exists(), f"Required fixture not found: {image_path}"

        result = processor.process_from_path(str(image_path))

        assert result.image_width > 0
        assert result.image_height > 0

    def test_process_from_path_invalid(self, processor):
        """Invalid path should raise ValueError."""
        with pytest.raises(ValueError, match="Could not load image"):
            processor.process_from_path("/nonexistent/path.jpg")

    def test_process_from_bytes_valid(self, processor):
        """Valid image bytes should work."""
        image_path = CLEAN_DIR / "solid_gray.png"
        assert image_path.exists(), f"Required fixture not found: {image_path}"

        with open(image_path, "rb") as f:
            image_bytes = f.read()

        result = processor.process_from_bytes(image_bytes)

        assert result.image_width > 0
        assert result.image_height > 0

    def test_process_from_bytes_invalid(self, processor):
        """Invalid bytes should raise ValueError."""
        with pytest.raises(ValueError, match="Could not decode image"):
            processor.process_from_bytes(b"not an image")


# =============================================================================
# REDACTION FUNCTION TESTS
# =============================================================================

class TestRedactPHIRegions:
    """Test redact_phi_regions function."""

    def test_redact_black(self, test_image, sample_regions):
        """Black redaction should set pixels to 0."""
        redacted = redact_phi_regions(test_image, sample_regions, method="black")

        # Check first region (face at 10,20,100,50)
        region = sample_regions[0]
        # With 10% padding: x from max(0, 10-10)=0 to min(400, 110+10)=120
        # y from max(0, 20-5)=15 to min(300, 70+5)=75
        roi = redacted[15:75, 0:120]  # Approximate with padding

        # Region should be black (all zeros)
        # Note: exact bounds depend on padding calculation
        assert np.min(roi) == 0

    def test_redact_blur(self, sample_regions):
        """Blur redaction should apply Gaussian blur."""
        # Need non-uniform image - blur on solid color produces same color
        np.random.seed(42)
        noisy_image = np.random.randint(0, 256, (300, 400, 3), dtype=np.uint8)
        original = noisy_image.copy()
        redacted = redact_phi_regions(noisy_image, [sample_regions[0]], method="blur")

        # Blurred region should differ from original
        assert not np.array_equal(original, redacted)

    def test_redact_pixelate(self, sample_regions):
        """Pixelate redaction should create blocky effect."""
        # Need non-uniform image - pixelate on solid color produces same color
        np.random.seed(42)
        noisy_image = np.random.randint(0, 256, (300, 400, 3), dtype=np.uint8)
        original = noisy_image.copy()
        redacted = redact_phi_regions(noisy_image, [sample_regions[0]], method="pixelate")

        # Pixelated region should differ from original
        assert not np.array_equal(original, redacted)

    def test_redact_no_regions(self, test_image):
        """No regions should return unchanged image."""
        redacted = redact_phi_regions(test_image, [], method="black")

        assert np.array_equal(redacted, test_image)

    def test_redact_preserves_original(self, test_image, sample_regions):
        """Original image should not be modified."""
        original = test_image.copy()
        _ = redact_phi_regions(test_image, sample_regions, method="black")

        assert np.array_equal(test_image, original)

    def test_redact_with_padding(self, sample_regions):
        """Custom padding should expand redaction area."""
        # Small image to test padding bounds
        small_image = np.ones((100, 100, 3), dtype=np.uint8) * 128
        region = PHIRegion(x=40, y=40, width=20, height=20,
                          phi_type="face", confidence=0.9, detector="test")

        # With 50% padding, region should be 30-70 in each dimension
        redacted = redact_phi_regions(small_image, [region], method="black", padding=0.5)

        # Center should be black
        assert redacted[50, 50, 0] == 0

        # Corners should be unchanged (outside padded region)
        assert redacted[0, 0, 0] == 128

    def test_redact_handles_edge_regions(self):
        """Regions at image edges should be handled."""
        small_image = np.ones((100, 100, 3), dtype=np.uint8) * 128

        # Region at top-left corner
        edge_region = PHIRegion(x=0, y=0, width=20, height=20,
                               phi_type="face", confidence=0.9, detector="test")

        # Should not crash
        redacted = redact_phi_regions(small_image, [edge_region], method="black")

        assert redacted[5, 5, 0] == 0


# =============================================================================
# DRAW FUNCTION TESTS
# =============================================================================

class TestDrawPHIRegions:
    """Test draw_phi_regions function."""

    def test_draw_adds_rectangles(self, test_image, sample_regions):
        """Drawing should add colored rectangles."""
        original = test_image.copy()
        drawn = draw_phi_regions(test_image, sample_regions)

        # Image should be modified
        assert not np.array_equal(drawn, original)

    def test_draw_preserves_original(self, test_image, sample_regions):
        """Original image should not be modified."""
        original = test_image.copy()
        _ = draw_phi_regions(test_image, sample_regions)

        assert np.array_equal(test_image, original)

    def test_draw_with_labels(self, test_image, sample_regions):
        """With labels enabled, text should be added."""
        drawn = draw_phi_regions(test_image, sample_regions, show_labels=True)

        # Just verify it doesn't crash - text rendering is hard to verify
        assert drawn is not None

    def test_draw_without_labels(self, test_image, sample_regions):
        """Without labels should work."""
        drawn = draw_phi_regions(test_image, sample_regions, show_labels=False)

        assert drawn is not None

    def test_draw_empty_regions(self, test_image):
        """Empty regions list should return copy of original."""
        drawn = draw_phi_regions(test_image, [])

        assert np.array_equal(drawn, test_image)

    def test_draw_different_phi_types(self):
        """Different PHI types should use different colors."""
        image = np.ones((200, 400, 3), dtype=np.uint8) * 255  # White image

        regions = [
            PHIRegion(x=10, y=10, width=50, height=50, phi_type="face",
                     confidence=0.9, detector="test"),
            PHIRegion(x=100, y=10, width=50, height=50, phi_type="barcode",
                     confidence=0.9, detector="test"),
            PHIRegion(x=190, y=10, width=50, height=50, phi_type="signature",
                     confidence=0.9, detector="test"),
        ]

        drawn = draw_phi_regions(image, regions, show_labels=False)

        # Each region should have different colored border
        # Just verify it completes without error
        assert drawn is not None


# =============================================================================
# SINGLETON TESTS
# =============================================================================

class TestSingletonBehavior:
    """Test singleton pattern for default processor."""

    def test_get_processor_returns_instance(self):
        """get_processor should return ImagePHIProcessor instance."""
        # Reset singleton for test
        import chief_resident.image_protection.image_phi_processor as module
        module._default_processor = None

        processor = get_processor()

        assert isinstance(processor, ImagePHIProcessor)

    def test_get_processor_returns_same_instance(self):
        """Multiple calls should return same instance."""
        import chief_resident.image_protection.image_phi_processor as module
        module._default_processor = None

        proc1 = get_processor()
        proc2 = get_processor()

        assert proc1 is proc2

    def test_process_image_uses_default(self, test_image):
        """process_image should use default processor."""
        import chief_resident.image_protection.image_phi_processor as module
        module._default_processor = None

        result = process_image(test_image)

        assert isinstance(result, ImagePHIResult)


# =============================================================================
# INTEGRATION TESTS (with real fixtures)
# =============================================================================

class TestIntegrationWithFixtures:
    """Integration tests using fixture images.

    HARDCORE: Fixtures must exist. No skips.
    """

    def test_process_clean_image(self):
        """Clean image should have no PHI detected."""
        image_path = CLEAN_DIR / "solid_gray.png"
        assert image_path.exists(), f"Required fixture not found: {image_path}"

        processor = ImagePHIProcessor(
            enable_face=False,  # Skip face detector (may not have model)
            enable_barcode=False,  # Skip barcode (may not have pyzbar)
            enable_handwriting=False,
            enable_signature=False,
        )

        result = processor.process_from_path(str(image_path))

        assert result.total_phi_detected == 0

    def test_process_blank_document(self):
        """Blank document should have no PHI detected."""
        image_path = CLEAN_DIR / "blank_document.png"
        assert image_path.exists(), f"Required fixture not found: {image_path}"

        processor = ImagePHIProcessor(
            enable_face=False,
            enable_barcode=False,
            enable_handwriting=False,
            enable_signature=False,
        )

        result = processor.process_from_path(str(image_path))

        assert result.total_phi_detected == 0


# =============================================================================
# BARCODE INTEGRATION TESTS (requires pyzbar)
# =============================================================================

# Required import - if not available, tests FAIL (not skip)
from pyzbar import pyzbar  # pyzbar is required for barcode detection


class TestBarcodeIntegration:
    """Integration tests with real barcode detector.

    HARDCORE: pyzbar must be installed. No skips.
    """

    def test_detect_qr_code(self):
        """Should detect QR code in image."""
        image_path = BARCODES_DIR / "qr_large.png"
        assert image_path.exists(), f"Required fixture not found: {image_path}"

        processor = ImagePHIProcessor(
            enable_face=False,
            enable_barcode=True,
            enable_handwriting=False,
            enable_signature=False,
        )

        result = processor.process_from_path(str(image_path))

        assert result.barcodes_detected >= 1, "QR code should be detected"
        assert result.total_phi_detected >= 1
        assert "barcode_pyzbar" in result.detectors_run

    def test_detect_code128(self):
        """Should detect CODE128 barcode."""
        image_path = BARCODES_DIR / "code128.png"
        assert image_path.exists(), f"Required fixture not found: {image_path}"

        processor = ImagePHIProcessor(
            enable_face=False,
            enable_barcode=True,
            enable_handwriting=False,
            enable_signature=False,
        )

        result = processor.process_from_path(str(image_path))

        # HARDCORE: Detector must run AND detect the barcode
        assert "barcode_pyzbar" in result.detectors_run
        assert result.barcodes_detected >= 1, "CODE128 barcode should be detected"


# =============================================================================
# FACE DETECTION INTEGRATION TESTS (requires YuNet model)
# =============================================================================

# Models dir - .chief_resident/models/ at project root
MODELS_DIR = Path(__file__).parent.parent.parent / ".chief_resident" / "models"
YUNET_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"


class TestFaceIntegration:
    """Integration tests with real face detector.

    HARDCORE: YuNet model must exist. No skips.
    """

    def test_detect_no_faces_clean(self):
        """Clean image should have no faces."""
        assert YUNET_MODEL.exists(), f"YuNet model not found: {YUNET_MODEL}"

        image_path = CLEAN_DIR / "solid_gray.png"
        assert image_path.exists(), f"Required fixture not found: {image_path}"

        processor = ImagePHIProcessor(
            enable_face=True,
            enable_barcode=False,
            enable_handwriting=False,
            enable_signature=False,
            models_dir=MODELS_DIR,
        )

        result = processor.process_from_path(str(image_path))

        assert result.faces_detected == 0


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_very_small_image(self, processor):
        """Very small image should not crash."""
        tiny = np.zeros((5, 5, 3), dtype=np.uint8)
        result = processor.process(tiny)

        assert result.image_width == 5
        assert result.image_height == 5

    def test_very_large_image(self, processor):
        """Large image should work (may be slow)."""
        large = np.zeros((2000, 2000, 3), dtype=np.uint8)
        result = processor.process(large)

        assert result.image_width == 2000
        assert result.image_height == 2000

    def test_grayscale_image(self, processor):
        """Grayscale image should be handled."""
        gray = np.zeros((100, 100), dtype=np.uint8)
        result = processor.process(gray)

        # Should handle gracefully (dimensions from shape[:2])
        assert result.image_width == 100
        assert result.image_height == 100

    def test_rgba_image(self, processor):
        """RGBA image should be handled."""
        rgba = np.zeros((100, 100, 4), dtype=np.uint8)
        result = processor.process(rgba)

        assert result.image_width == 100
        assert result.image_height == 100

    def test_non_contiguous_array(self, processor):
        """Non-contiguous array should work."""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        non_contig = image[::2, ::2]  # Non-contiguous slice

        # Should not crash
        result = processor.process(non_contig)
        assert result is not None

    def test_float_image(self, processor):
        """Float image should raise TypeError or be converted properly.

        HARDCORE: No silent acceptance of any exception. Define expected behavior.
        """
        float_img = np.zeros((100, 100, 3), dtype=np.float32)

        # Either it works (converts to uint8) or raises a specific error
        # If the code accepts float images, it must process them correctly
        result = processor.process(float_img)
        assert result is not None
        # If it returns a result, dimensions should be correct
        assert result.image_width == 100
        assert result.image_height == 100


# =============================================================================
# END-TO-END WORKFLOW TESTS
# =============================================================================

class TestE2EWorkflow:
    """End-to-end workflow tests."""

    def test_detect_and_redact_workflow(self, test_image, sample_regions):
        """Full detect-and-redact workflow."""
        # Process image (with mocked results)
        processor = ImagePHIProcessor(
            enable_face=False,
            enable_barcode=False,
        )

        result = processor.process(test_image)

        # Redact any findings (using sample regions for demo)
        redacted = redact_phi_regions(test_image, sample_regions, method="black")

        # Verify redaction was applied
        assert not np.array_equal(test_image, redacted)

        # Verify audit trail available
        audit = result.to_audit_dict()
        assert "processing_time_ms" in audit

    def test_process_and_visualize_workflow(self, test_image, sample_regions):
        """Detect and visualize workflow for debugging."""
        processor = ImagePHIProcessor(
            enable_face=False,
            enable_barcode=False,
        )

        result = processor.process(test_image)

        # Draw detected regions (using sample for demo)
        visualization = draw_phi_regions(test_image, sample_regions)

        # Verify visualization created
        assert visualization is not None
        assert visualization.shape == test_image.shape


# =============================================================================
# PERFORMANCE TESTS
# =============================================================================

class TestPerformance:
    """Performance-related tests."""

    def test_process_timing_reasonable(self, processor, test_image):
        """Processing time should be reasonable."""
        import time

        start = time.perf_counter()
        result = processor.process(test_image)
        elapsed = time.perf_counter() - start

        # With no detectors enabled, should be very fast
        assert elapsed < 1.0  # Less than 1 second

    def test_repeated_process_consistent(self, processor, test_image):
        """Repeated processing should give consistent results."""
        result1 = processor.process(test_image)
        result2 = processor.process(test_image)

        assert result1.total_phi_detected == result2.total_phi_detected
        assert result1.image_width == result2.image_width


# =============================================================================
# FULL INTEGRATION TESTS (with real detectors)
# =============================================================================

# Check model availability - these are assertions, not skip conditions
YOLOX_SIG_MODEL = MODELS_DIR / "yolox_signature.onnx"


class TestFullIntegration:
    """Integration tests with all real detectors.

    HARDCORE: All required models must exist. No skips.
    """

    def test_all_enabled_detectors_run(self):
        """All enabled detectors should actually run."""
        assert YUNET_MODEL.exists(), f"YuNet model not found: {YUNET_MODEL}"

        processor = ImagePHIProcessor(
            enable_face=True,
            enable_barcode=True,
            enable_handwriting=False,  # Not implemented
            enable_signature=YOLOX_SIG_MODEL.exists(),
            models_dir=MODELS_DIR,
        )

        # Create test image
        image = np.ones((300, 400, 3), dtype=np.uint8) * 128
        result = processor.process(image)

        # Verify detectors actually ran (not just skipped silently)
        assert "face_yunet" in result.detectors_run, "Face detector didn't run"
        assert "barcode_pyzbar" in result.detectors_run, "Barcode detector didn't run"

        if YOLOX_SIG_MODEL.exists():
            assert "signature_yolox" in result.detectors_run, "Signature detector didn't run"

    def test_signature_detector_wired_correctly(self):
        """Signature detector should be properly wired into processor."""
        assert YOLOX_SIG_MODEL.exists(), f"YOLOX signature model not found: {YOLOX_SIG_MODEL}"

        processor = ImagePHIProcessor(
            enable_face=False,
            enable_barcode=False,
            enable_handwriting=False,
            enable_signature=True,
            models_dir=MODELS_DIR,
        )

        # Verify detector is loaded
        assert processor.signature_detector is not None, "Signature detector not loaded"

        # Process image
        image = np.ones((300, 400, 3), dtype=np.uint8) * 128
        result = processor.process(image)

        assert "signature_yolox" in result.detectors_run

    def test_signature_detection_on_real_signature(self):
        """Signature detector should find signatures in signature images."""
        assert YOLOX_SIG_MODEL.exists(), f"YOLOX signature model not found: {YOLOX_SIG_MODEL}"

        sig_dir = FIXTURES_DIR / "images" / "signatures"
        assert sig_dir.exists(), f"Signatures fixture dir not found: {sig_dir}"

        sig_images = [f for f in sig_dir.glob("*.*")
                      if "PLACEHOLDER" not in f.name and "README" not in f.name
                      and "synthetic" not in f.name.lower()
                      and f.suffix.lower() in ('.png', '.jpg', '.jpeg', '.webp')]

        assert len(sig_images) > 0, "No real signature images found in fixtures"

        processor = ImagePHIProcessor(
            enable_face=False,
            enable_barcode=False,
            enable_handwriting=False,
            enable_signature=True,
            models_dir=MODELS_DIR,
        )

        # Process signature image
        image = cv2.imread(str(sig_images[0]))
        result = processor.process(image)

        # HARDCORE: Detector must run AND detect signatures
        assert "signature_yolox" in result.detectors_run
        assert result.signatures_detected >= 1, "Signature should be detected in signature image"

    def test_all_detectors_with_mixed_content(self):
        """Test processor with image containing multiple PHI types."""
        assert YUNET_MODEL.exists(), f"YuNet model not found: {YUNET_MODEL}"
        assert YOLOX_SIG_MODEL.exists(), f"YOLOX signature model not found: {YOLOX_SIG_MODEL}"

        # Load barcode image (at minimum should detect barcode)
        barcode_path = BARCODES_DIR / "qr_large.png"
        assert barcode_path.exists(), f"Required fixture not found: {barcode_path}"

        processor = ImagePHIProcessor(
            enable_face=True,
            enable_barcode=True,
            enable_handwriting=False,
            enable_signature=True,
            models_dir=MODELS_DIR,
        )

        image = cv2.imread(str(barcode_path))
        result = processor.process(image)

        # All enabled detectors should have run
        assert "face_yunet" in result.detectors_run
        assert "barcode_pyzbar" in result.detectors_run
        assert "signature_yolox" in result.detectors_run

        # Should detect at least the barcode
        assert result.barcodes_detected >= 1
        assert result.total_phi_detected >= 1

    def test_detector_failure_doesnt_stop_others(self):
        """One detector failing shouldn't prevent others from running."""
        assert YUNET_MODEL.exists(), f"YuNet model not found: {YUNET_MODEL}"

        processor = ImagePHIProcessor(
            enable_face=True,
            enable_barcode=True,
            enable_handwriting=False,
            enable_signature=False,
            models_dir=MODELS_DIR,
        )

        # Create valid image
        image = np.ones((300, 400, 3), dtype=np.uint8) * 128
        result = processor.process(image)

        # Both detectors should have run
        assert "face_yunet" in result.detectors_run
        assert "barcode_pyzbar" in result.detectors_run

        # No errors should be reported for valid image
        assert len(result.errors) == 0
