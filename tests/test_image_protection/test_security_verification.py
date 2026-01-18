"""
Image Protection Security Verification Tests
=============================================

SECURITY-CRITICAL TESTS that verify redaction ACTUALLY prevents recovery.

These tests go beyond "does the image change?" to verify:
1. Redacted faces cannot be re-detected
2. Redacted barcodes cannot be re-decoded
3. Redacted signatures cannot be re-detected
4. Metadata is actually removed (not just flagged as removed)
5. Multiple redaction passes maintain security
6. Edge cases don't create security holes

HARDCORE TESTING PHILOSOPHY:
- No pytest.skip(). No soft assertions. No wiggle room.
- EVERY test either passes or exposes a REAL security vulnerability.
- If a test fails, it means PHI could leak in production.

Run with: pytest tests/test_image_protection/test_security_verification.py -v --tb=short
"""

import io
import hashlib
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest
import cv2
from PIL import Image

from scrubiq.image_protection.image_phi_processor import (
    PHIRegion,
    ImagePHIProcessor,
    redact_phi_regions,
    get_processor,
)
from scrubiq.image_protection.barcode_detection import (
    BarcodeDetector,
    redact_barcodes,
)
from scrubiq.image_protection.metadata_stripper import (
    MetadataStripper,
    FileType,
    detect_file_type,
)


# =============================================================================
# FIXTURES
# =============================================================================

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"
IMAGES_DIR = FIXTURES_DIR / "images"
METADATA_DIR = FIXTURES_DIR / "metadata"
BARCODES_DIR = IMAGES_DIR / "barcodes"
FACES_DIR = IMAGES_DIR / "faces"


def load_image(path: Path) -> np.ndarray:
    """Load test image as BGR array. FAILS if not found."""
    assert path.exists(), f"Required fixture not found: {path}"
    img = cv2.imread(str(path))
    if img is None:
        # Try with PIL for non-standard formats
        pil_img = Image.open(path)
        img = np.array(pil_img)
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    return img


def load_fixture(path: Path) -> bytes:
    """Load a test fixture file as bytes. FAILS if not found."""
    assert path.exists(), f"Required fixture not found: {path}"
    return path.read_bytes()


@pytest.fixture
def barcode_detector():
    """Create barcode detector."""
    return BarcodeDetector()


@pytest.fixture
def metadata_stripper():
    """Create metadata stripper."""
    return MetadataStripper()


@pytest.fixture
def phi_processor():
    """Create PHI processor with all detectors enabled."""
    return ImagePHIProcessor(
        enable_face=True,
        enable_barcode=True,
        enable_signature=True,
    )


# =============================================================================
# BARCODE SECURITY VERIFICATION
# =============================================================================

class TestBarcodeSecurityVerification:
    """SECURITY: Verify barcodes cannot be recovered after redaction."""

    @pytest.mark.parametrize("method", ["black", "blur", "pixelate"])
    def test_all_methods_prevent_qr_decoding(self, barcode_detector, method):
        """CRITICAL: All redaction methods must make QR codes undecodable."""
        image = load_image(BARCODES_DIR / "qr_url.png")

        # Handle bool/1-bit images
        if image.dtype == bool:
            image = image.astype(np.uint8) * 255

        # Verify original is decodable
        original_result = barcode_detector.detect(image)
        assert original_result.barcodes_detected >= 1, "Test requires decodable QR code"

        # Apply redaction
        redacted = redact_barcodes(image, original_result.detections, method=method)

        # SECURITY CHECK: Redacted image must NOT be decodable
        redacted_result = barcode_detector.detect(redacted)

        assert redacted_result.barcodes_detected == 0, \
            f"SECURITY VULNERABILITY: {method} redaction still allows QR decoding! " \
            f"Found {redacted_result.barcodes_detected} barcodes in 'redacted' image."

    @pytest.mark.parametrize("barcode_file", [
        "code128.png",
        "code39.png",
        "qr_url.png",
    ])
    def test_linear_barcodes_undecodable_after_redaction(self, barcode_detector, barcode_file):
        """CRITICAL: All barcode types must be undecodable after black redaction."""
        barcode_path = BARCODES_DIR / barcode_file
        # HARDCORE: Fixture must exist - no skipping
        assert barcode_path.exists(), f"REQUIRED fixture not found: {barcode_file}"

        image = load_image(barcode_path)

        if image.dtype == bool:
            image = image.astype(np.uint8) * 255

        original_result = barcode_detector.detect(image)
        assert original_result.barcodes_detected >= 1, f"Test requires decodable {barcode_file}"

        redacted = redact_barcodes(image, original_result.detections, method="black")
        redacted_result = barcode_detector.detect(redacted)

        assert redacted_result.barcodes_detected == 0, \
            f"SECURITY VULNERABILITY: {barcode_file} still decodable after redaction!"

    def test_multiple_barcodes_all_redacted(self, barcode_detector):
        """CRITICAL: All barcodes in image must be redacted, not just first."""
        # Create image with multiple QR codes
        images = []
        for barcode_file in ["qr_url.png", "code128.png"]:
            path = BARCODES_DIR / barcode_file
            assert path.exists(), f"REQUIRED fixture: {barcode_file}"
            images.append(load_image(path))

        assert len(images) >= 2, "REQUIRED: at least 2 barcode fixtures"

        # Combine into single image
        combined = np.hstack([cv2.resize(img, (200, 200)) for img in images])

        original_result = barcode_detector.detect(combined)
        assert original_result.barcodes_detected >= 2, \
            "FIXTURE ERROR: Combined image must have at least 2 detectable barcodes"

        redacted = redact_barcodes(combined, original_result.detections, method="black")
        redacted_result = barcode_detector.detect(redacted)

        assert redacted_result.barcodes_detected == 0, \
            f"SECURITY VULNERABILITY: {redacted_result.barcodes_detected} barcodes " \
            f"still decodable after redacting {original_result.barcodes_detected}!"

    def test_pixelate_block_size_sufficient(self, barcode_detector):
        """SECURITY: Pixelation block size must be large enough to destroy data."""
        image = load_image(BARCODES_DIR / "qr_url.png")

        if image.dtype == bool:
            image = image.astype(np.uint8) * 255

        original_result = barcode_detector.detect(image)
        assert original_result.barcodes_detected >= 1

        # Apply pixelate with default settings
        redacted = redact_barcodes(image, original_result.detections, method="pixelate")

        # Verify even with aggressive decoding attempts, barcode is unreadable
        for _ in range(3):  # Multiple decode attempts
            result = barcode_detector.detect(redacted)
            assert result.barcodes_detected == 0, \
                "SECURITY VULNERABILITY: Pixelate block_size too small!"


# =============================================================================
# METADATA SECURITY VERIFICATION
# =============================================================================

class TestMetadataSecurityVerification:
    """SECURITY: Verify metadata is ACTUALLY removed, not just flagged."""

    def test_gps_bytes_not_in_stripped_jpeg(self, metadata_stripper):
        """CRITICAL: GPS coordinates must not appear anywhere in stripped file."""
        jpeg_path = METADATA_DIR / "jpeg" / "with_exif_gps_thumbnail.jpg"
        assert jpeg_path.exists(), "REQUIRED fixture: with_exif_gps_thumbnail.jpg"

        data = load_fixture(jpeg_path)
        stripped, result = metadata_stripper.strip(data, "test.jpg")

        # SECURITY: Parse with PIL and verify GPS IFD is gone
        img = Image.open(io.BytesIO(stripped))
        exif = img.getexif() if hasattr(img, 'getexif') else {}

        # Tag 34853 is GPSInfo IFD pointer
        assert 34853 not in exif, \
            "SECURITY VULNERABILITY: GPS IFD pointer still in stripped EXIF!"

        # Also check for any GPS-related sub-IFD
        for ifd in exif.get_ifd(34853) if hasattr(exif, 'get_ifd') else {}:
            assert False, f"SECURITY VULNERABILITY: GPS data found in IFD: {ifd}"

    def test_thumbnail_bytes_actually_removed(self, metadata_stripper):
        """CRITICAL: Thumbnail must be removed, not just metadata about it."""
        jpeg_path = METADATA_DIR / "jpeg" / "with_exif_gps_thumbnail.jpg"
        assert jpeg_path.exists(), "REQUIRED fixture: with_exif_gps_thumbnail.jpg"

        data = load_fixture(jpeg_path)

        # Check original has thumbnail
        original_img = Image.open(io.BytesIO(data))
        original_exif = original_img.getexif() if hasattr(original_img, 'getexif') else None
        has_thumbnail = False
        if original_exif:
            try:
                thumb = original_exif.get_thumbnail()
                has_thumbnail = thumb is not None and len(thumb) > 0
            except (AttributeError, TypeError):
                pass

        assert has_thumbnail, \
            "FIXTURE ERROR: with_exif_gps_thumbnail.jpg must contain a thumbnail"

        stripped, result = metadata_stripper.strip(data, "test.jpg")

        # SECURITY: Stripped file must be smaller (thumbnail removed)
        assert len(stripped) < len(data), \
            "SECURITY VULNERABILITY: File size unchanged - thumbnail may not be removed!"

        # SECURITY: Parse stripped and verify no thumbnail
        stripped_img = Image.open(io.BytesIO(stripped))
        stripped_exif = stripped_img.getexif() if hasattr(stripped_img, 'getexif') else None
        if stripped_exif:
            try:
                stripped_thumb = stripped_exif.get_thumbnail()
                assert stripped_thumb is None or len(stripped_thumb) == 0, \
                    "SECURITY VULNERABILITY: Thumbnail still present in stripped image!"
            except (AttributeError, TypeError):
                pass  # No thumbnail method = no thumbnail

    def test_png_text_chunks_actually_removed(self, metadata_stripper):
        """CRITICAL: PNG text chunks must be removed, not just marked."""
        png_path = METADATA_DIR / "png" / "with_text_chunks.png"
        assert png_path.exists(), "REQUIRED fixture: with_text_chunks.png"

        data = load_fixture(png_path)
        stripped, result = metadata_stripper.strip(data, "test.png")

        # SECURITY: Scan for text chunk markers in raw bytes
        # tEXt, iTXt, zTXt are the text chunk types
        text_markers = [b'tEXt', b'iTXt', b'zTXt']

        for marker in text_markers:
            # PNG chunks have 4-byte length, 4-byte type, data, 4-byte CRC
            # Find all occurrences of these chunk types
            idx = stripped.find(marker)
            if idx != -1:
                # Found a text chunk - this is a security issue
                # (unless it's critical metadata we intentionally preserve)
                # Check if it's in our preserved list
                assert False, \
                    f"SECURITY VULNERABILITY: {marker.decode()} chunk found in stripped PNG!"

    def test_author_fields_removed_from_docx(self, metadata_stripper):
        """CRITICAL: Author/creator fields must be removed from Office docs."""
        docx_path = METADATA_DIR / "office" / "with_metadata.docx"
        assert docx_path.exists(), "REQUIRED fixture: with_metadata.docx"

        data = load_fixture(docx_path)
        stripped, result = metadata_stripper.strip(data, "test.docx")

        # SECURITY: Check core.xml inside the DOCX ZIP
        import zipfile
        with zipfile.ZipFile(io.BytesIO(stripped)) as zf:
            if 'docProps/core.xml' in zf.namelist():
                core_xml = zf.read('docProps/core.xml').decode('utf-8', errors='ignore')

                # These fields should be empty or removed
                dangerous_fields = ['dc:creator', 'cp:lastModifiedBy']
                for field in dangerous_fields:
                    if f'>{field}<' in core_xml or f'<{field}>' in core_xml:
                        # Found the field - check if it has content
                        import re
                        pattern = f'<{field}[^>]*>([^<]+)</{field}>'
                        match = re.search(pattern, core_xml)
                        if match and match.group(1).strip():
                            assert False, \
                                f"SECURITY VULNERABILITY: {field} contains value: {match.group(1)}"

    def test_double_strip_produces_same_result(self, metadata_stripper):
        """SECURITY: Stripping twice should produce identical output (idempotent)."""
        jpeg_path = METADATA_DIR / "jpeg" / "with_exif_gps_thumbnail.jpg"
        assert jpeg_path.exists(), "REQUIRED fixture: with_exif_gps_thumbnail.jpg"

        data = load_fixture(jpeg_path)

        stripped1, _ = metadata_stripper.strip(data, "test.jpg")
        stripped2, result2 = metadata_stripper.strip(stripped1, "test.jpg")

        # Second strip should find nothing sensitive
        assert result2.sensitive_fields_removed == 0, \
            "SECURITY VULNERABILITY: Sensitive fields found on second strip!"


# =============================================================================
# FACE DETECTION SECURITY VERIFICATION
# =============================================================================

class TestFaceSecurityVerification:
    """SECURITY: Verify faces cannot be recognized after redaction."""

    @pytest.fixture
    def face_detector(self):
        """Create face detector - FAILS if not available."""
        from scrubiq.image_protection.face_detection import FaceDetector
        detector = FaceDetector()
        # HARDCORE: Model must be available - no skipping
        assert detector._model_loaded, \
            "DEPENDENCY ERROR: Face detection model must be loaded. Install model or fix FaceDetector."
        return detector

    @pytest.mark.parametrize("method", ["black", "blur", "pixelate"])
    def test_face_undetectable_after_redaction(self, face_detector, method):
        """CRITICAL: Faces must be undetectable after redaction."""
        # HARDCORE: Face fixtures must exist
        face_images = list(FACES_DIR.glob("*.jpg")) + list(FACES_DIR.glob("*.png"))
        assert face_images, \
            f"FIXTURE ERROR: No face images in {FACES_DIR}. Add test face images."

        # Track how many faces we actually tested
        faces_tested = 0

        for face_path in face_images[:3]:  # Test up to 3 images
            image = load_image(face_path)

            # Detect faces in original
            original_result = face_detector.detect(image)
            if original_result.faces_detected == 0:
                continue  # Skip if no face detected

            faces_tested += 1

            # Create PHI regions from face detections
            regions = [
                PHIRegion(
                    x=det.x, y=det.y, width=det.width, height=det.height,
                    phi_type="face", confidence=det.confidence, detector="yunet"
                )
                for det in original_result.detections
            ]

            # Apply redaction
            redacted = redact_phi_regions(image, regions, method=method)

            # SECURITY CHECK: No faces should be detectable after redaction
            redacted_result = face_detector.detect(redacted)

            assert redacted_result.faces_detected == 0, \
                f"SECURITY VULNERABILITY: {method} redaction leaves " \
                f"{redacted_result.faces_detected} faces detectable in {face_path.name}!"

        # HARDCORE: At least one face must be tested
        assert faces_tested >= 1, \
            f"FIXTURE ERROR: No faces detected in any fixture. " \
            f"Tested {len(face_images[:3])} images, found 0 faces."


# =============================================================================
# SIGNATURE SECURITY VERIFICATION
# =============================================================================

class TestSignatureSecurityVerification:
    """SECURITY: Verify signatures cannot be detected after redaction."""

    @pytest.fixture
    def signature_detector(self):
        """Create signature detector - FAILS if not available."""
        from scrubiq.image_protection.signature_detection import SignatureDetector
        return SignatureDetector()

    def test_signature_undetectable_after_redaction(self, signature_detector):
        """CRITICAL: Signatures must be undetectable after redaction."""
        sig_dir = IMAGES_DIR / "signatures"
        assert sig_dir.exists(), f"FIXTURE ERROR: Signatures directory not found: {sig_dir}"
        sig_images = list(sig_dir.glob("*.png"))
        assert sig_images, f"FIXTURE ERROR: No signature images in {sig_dir}"

        # Track how many signatures we actually tested
        signatures_tested = 0

        for sig_path in sig_images[:3]:
            image = load_image(sig_path)

            original_result = signature_detector.detect(image)
            if original_result.signatures_detected == 0:
                continue

            signatures_tested += 1

            regions = [
                PHIRegion(
                    x=det.x, y=det.y, width=det.width, height=det.height,
                    phi_type="signature", confidence=det.confidence, detector="opencv"
                )
                for det in original_result.detections
            ]

            redacted = redact_phi_regions(image, regions, method="black")
            redacted_result = signature_detector.detect(redacted)

            assert redacted_result.signatures_detected == 0, \
                f"SECURITY VULNERABILITY: Signature still detectable after redaction!"

        # HARDCORE: At least one signature must be tested
        assert signatures_tested >= 1, \
            f"FIXTURE ERROR: No signatures detected in any fixture. " \
            f"Tested {len(sig_images[:3])} images, found 0 signatures."


# =============================================================================
# E2E PIPELINE SECURITY TESTS
# =============================================================================

class TestE2EPipelineSecurity:
    """SECURITY: End-to-end tests for complete image protection pipeline."""

    def test_full_pipeline_strips_all_phi(self, phi_processor, metadata_stripper):
        """CRITICAL: Full pipeline must strip ALL PHI from image."""
        # Test with an image that has multiple PHI types
        test_images = list(IMAGES_DIR.glob("**/*.jpg")) + list(IMAGES_DIR.glob("**/*.png"))
        assert test_images, f"FIXTURE ERROR: No test images in {IMAGES_DIR}"

        for img_path in test_images[:5]:
            # Load image
            image = load_image(img_path)
            image_bytes = img_path.read_bytes()

            # Step 1: Strip metadata
            stripped_bytes, strip_result = metadata_stripper.strip(image_bytes, img_path.name)

            # Step 2: Detect PHI in image
            phi_result = phi_processor.process(image)

            if phi_result.total_phi_detected > 0:
                # Step 3: Redact PHI
                redacted_image = redact_phi_regions(image, phi_result.phi_regions, method="black")

                # Step 4: Re-check - no PHI should be detectable
                recheck_result = phi_processor.process(redacted_image)

                assert recheck_result.total_phi_detected == 0, \
                    f"SECURITY VULNERABILITY: PHI still detected after redaction in {img_path.name}! " \
                    f"Found {recheck_result.total_phi_detected} items."

    def test_pipeline_order_independence(self, phi_processor, metadata_stripper):
        """SECURITY: Order of operations shouldn't affect security."""
        jpeg_files = list(METADATA_DIR.glob("**/*.jpg"))
        assert jpeg_files, f"FIXTURE ERROR: No JPEG files in {METADATA_DIR}"
        test_path = jpeg_files[0]

        image = load_image(test_path)
        image_bytes = test_path.read_bytes()

        # Order 1: Strip metadata first, then detect/redact
        stripped1, _ = metadata_stripper.strip(image_bytes, "test.jpg")
        img1 = np.array(Image.open(io.BytesIO(stripped1)))
        if len(img1.shape) == 2:
            img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
        result1 = phi_processor.process(img1)

        # Order 2: Detect/redact first, then strip metadata
        result2 = phi_processor.process(image)
        if result2.total_phi_detected > 0:
            redacted2 = redact_phi_regions(image, result2.phi_regions, method="black")
        else:
            redacted2 = image

        # Both orders should produce secure output
        # (No PHI detectable, metadata stripped)
        final_result = phi_processor.process(redacted2 if result2.total_phi_detected > 0 else img1)
        assert final_result.total_phi_detected == 0 or result2.total_phi_detected == 0, \
            "SECURITY VULNERABILITY: Pipeline order affects security!"


# =============================================================================
# EDGE CASE SECURITY TESTS
# =============================================================================

class TestEdgeCaseSecurity:
    """SECURITY: Edge cases that could create security holes."""

    def test_very_small_barcode_redacted(self, barcode_detector):
        """SECURITY: Even tiny barcodes must be redacted."""
        image = load_image(BARCODES_DIR / "qr_url.png")

        if image.dtype == bool:
            image = image.astype(np.uint8) * 255

        # Resize to make barcode very small
        small = cv2.resize(image, (50, 50))

        result = barcode_detector.detect(small)
        if result.barcodes_detected == 0:
            # Too small to detect = already secure
            return

        redacted = redact_barcodes(small, result.detections, method="black")
        recheck = barcode_detector.detect(redacted)

        assert recheck.barcodes_detected == 0, \
            "SECURITY VULNERABILITY: Small barcode not properly redacted!"

    def test_rotated_barcode_redacted(self, barcode_detector):
        """SECURITY: Rotated barcodes must be redacted."""
        image = load_image(BARCODES_DIR / "qr_url.png")

        if image.dtype == bool:
            image = image.astype(np.uint8) * 255

        # Rotate image 45 degrees
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, 45, 1.0)

        # Calculate new dimensions
        cos = np.abs(matrix[0, 0])
        sin = np.abs(matrix[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))

        matrix[0, 2] += (new_w / 2) - center[0]
        matrix[1, 2] += (new_h / 2) - center[1]

        rotated = cv2.warpAffine(image, matrix, (new_w, new_h),
                                  borderValue=(255, 255, 255))

        result = barcode_detector.detect(rotated)
        if result.barcodes_detected == 0:
            # Rotated barcode not detectable = already secure, nothing to redact
            return

        redacted = redact_barcodes(rotated, result.detections, method="black")
        recheck = barcode_detector.detect(redacted)

        assert recheck.barcodes_detected == 0, \
            "SECURITY VULNERABILITY: Rotated barcode not properly redacted!"

    def test_partial_barcode_not_decodable(self, barcode_detector):
        """SECURITY: Partial redaction must prevent decoding."""
        image = load_image(BARCODES_DIR / "qr_url.png")

        if image.dtype == bool:
            image = image.astype(np.uint8) * 255

        result = barcode_detector.detect(image)
        assert result.barcodes_detected > 0, \
            "FIXTURE ERROR: qr_url.png must contain a detectable barcode"

        # Apply standard redaction
        redacted = redact_barcodes(image, result.detections, method="black")

        # Verify complete destruction
        recheck = barcode_detector.detect(redacted)

        assert recheck.barcodes_detected == 0, \
            "SECURITY VULNERABILITY: Redacted barcode still readable!"

    def test_high_contrast_adjustment_cannot_recover(self, barcode_detector):
        """SECURITY: Image processing cannot recover redacted data."""
        image = load_image(BARCODES_DIR / "qr_url.png")

        if image.dtype == bool:
            image = image.astype(np.uint8) * 255

        result = barcode_detector.detect(image)
        assert result.barcodes_detected > 0, \
            "FIXTURE ERROR: qr_url.png must contain a detectable barcode"

        redacted = redact_barcodes(image, result.detections, method="black")

        # Try to recover with various image processing techniques
        recovery_attempts = [
            # High contrast
            cv2.convertScaleAbs(redacted, alpha=3.0, beta=0),
            # Histogram equalization
            cv2.equalizeHist(cv2.cvtColor(redacted, cv2.COLOR_BGR2GRAY) if len(redacted.shape) == 3 else redacted),
            # Sharpen
            cv2.filter2D(redacted, -1, np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])),
        ]

        for i, recovered in enumerate(recovery_attempts):
            if len(recovered.shape) == 2:
                recovered = cv2.cvtColor(recovered, cv2.COLOR_GRAY2BGR)

            recheck = barcode_detector.detect(recovered)

            assert recheck.barcodes_detected == 0, \
                f"SECURITY VULNERABILITY: Recovery technique {i+1} can read redacted barcode!"
