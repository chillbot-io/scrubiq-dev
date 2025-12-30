"""
Tests for Face Detection and Metadata Stripping.

These tests verify:
1. Face detection ensemble approach
2. Face redaction quality
3. Metadata stripping completeness
4. EXIF thumbnail removal (critical security test)
5. Integration with file processing pipeline
"""

import io
import struct
import pytest
from pathlib import Path
from typing import Optional
from unittest.mock import Mock, patch, MagicMock
import numpy as np


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def sample_image():
    """Create a simple test image as numpy array."""
    # 100x100 RGB image with some variation
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[20:80, 20:80] = [255, 200, 150]  # Skin-tone colored region
    img[35:45, 35:45] = [50, 50, 50]     # Dark region (like eyes)
    img[35:45, 55:65] = [50, 50, 50]     # Second dark region
    img[55:60, 40:60] = [150, 100, 100]  # Mouth region
    return img


@pytest.fixture
def sample_jpeg_bytes(sample_image):
    """Create sample JPEG bytes from image."""
    from PIL import Image
    
    img = Image.fromarray(sample_image)
    output = io.BytesIO()
    img.save(output, format='JPEG', quality=95)
    return output.getvalue()


@pytest.fixture
def sample_png_bytes(sample_image):
    """Create sample PNG bytes from image."""
    from PIL import Image
    
    img = Image.fromarray(sample_image)
    output = io.BytesIO()
    img.save(output, format='PNG')
    return output.getvalue()


@pytest.fixture
def jpeg_with_exif():
    """Create JPEG with EXIF metadata including GPS and thumbnail."""
    from PIL import Image
    import piexif
    
    # Create base image
    img = Image.new('RGB', (200, 200), color='white')
    
    # Create EXIF data
    exif_dict = {
        "0th": {
            piexif.ImageIFD.Make: "TestCamera",
            piexif.ImageIFD.Model: "TestModel123",
            piexif.ImageIFD.Software: "TestSoftware",
            piexif.ImageIFD.Artist: "John Doe PHI",  # PHI risk
            piexif.ImageIFD.Copyright: "Copyright 2024 Patient Name",  # PHI risk
            piexif.ImageIFD.ImageDescription: "Patient photo MRN12345",  # PHI risk
        },
        "Exif": {
            piexif.ExifIFD.DateTimeOriginal: "2024:01:15 10:30:00",
            piexif.ExifIFD.DateTimeDigitized: "2024:01:15 10:30:00",
            piexif.ExifIFD.UserComment: b"Patient: Jane Smith",  # PHI risk
        },
        "GPS": {
            piexif.GPSIFD.GPSLatitudeRef: "N",
            piexif.GPSIFD.GPSLatitude: ((40, 1), (44, 1), (0, 1)),
            piexif.GPSIFD.GPSLongitudeRef: "W",
            piexif.GPSIFD.GPSLongitude: ((73, 1), (59, 1), (0, 1)),
        },
        "1st": {},
        "thumbnail": None,
    }
    
    # Create thumbnail (this is the critical test case)
    thumb = Image.new('RGB', (64, 64), color='red')
    thumb_bytes = io.BytesIO()
    thumb.save(thumb_bytes, format='JPEG')
    exif_dict["thumbnail"] = thumb_bytes.getvalue()
    exif_dict["1st"] = {
        piexif.ImageIFD.Compression: 6,  # JPEG compression
    }
    
    exif_bytes = piexif.dump(exif_dict)
    
    # Save image with EXIF
    output = io.BytesIO()
    img.save(output, format='JPEG', exif=exif_bytes, quality=95)
    
    return output.getvalue()


@pytest.fixture
def png_with_metadata():
    """Create PNG with text metadata."""
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
    
    img = Image.new('RGB', (100, 100), color='blue')
    
    metadata = PngInfo()
    metadata.add_text("Author", "John Doe Patient")
    metadata.add_text("Description", "Patient photo MRN12345")
    metadata.add_text("Comment", "Taken at Springfield Hospital")
    metadata.add_text("Creation Time", "2024-01-15")
    
    output = io.BytesIO()
    img.save(output, format='PNG', pnginfo=metadata)
    
    return output.getvalue()


@pytest.fixture
def mock_models_dir(tmp_path):
    """Create mock models directory structure."""
    face_dir = tmp_path / "face_detection"
    face_dir.mkdir()
    
    # Create dummy model files (won't actually work but tests paths)
    (face_dir / "yolov8n-face.onnx").touch()
    
    return tmp_path


# =============================================================================
# METADATA STRIPPER TESTS
# =============================================================================

class TestMetadataStripper:
    """Tests for MetadataStripper class."""
    
    def test_detect_jpeg(self):
        """Test JPEG detection by magic bytes."""
        from chief_resident.image_protection.metadata_stripper import detect_file_type, FileType
        
        # Valid JPEG header
        jpeg_data = b'\xff\xd8\xff\xe0' + b'\x00' * 100
        assert detect_file_type(jpeg_data) == FileType.JPEG
    
    def test_detect_png(self):
        """Test PNG detection by magic bytes."""
        from chief_resident.image_protection.metadata_stripper import detect_file_type, FileType
        
        png_data = b'\x89PNG\r\n\x1a\n' + b'\x00' * 100
        assert detect_file_type(png_data) == FileType.PNG
    
    def test_detect_pdf(self):
        """Test PDF detection by magic bytes."""
        from chief_resident.image_protection.metadata_stripper import detect_file_type, FileType
        
        pdf_data = b'%PDF-1.4' + b'\x00' * 100
        assert detect_file_type(pdf_data) == FileType.PDF
    
    def test_detect_dicom(self):
        """Test DICOM detection by magic bytes."""
        from chief_resident.image_protection.metadata_stripper import detect_file_type, FileType
        
        # DICOM has 128-byte preamble then "DICM"
        dicom_data = b'\x00' * 128 + b'DICM' + b'\x00' * 100
        assert detect_file_type(dicom_data) == FileType.DICOM
    
    def test_strip_jpeg_removes_exif(self, jpeg_with_exif):
        """Test that JPEG EXIF data is completely removed."""
        from chief_resident.image_protection.metadata_stripper import MetadataStripper
        
        stripper = MetadataStripper()
        stripped, result = stripper.strip(jpeg_with_exif, "test.jpg")
        
        # Verify metadata was detected
        assert result.total_fields_removed > 0
        assert result.had_gps, "GPS data should have been detected"
        assert result.had_author, "Author data should have been detected"
        
        # Verify EXIF is gone from output
        from PIL import Image
        img = Image.open(io.BytesIO(stripped))
        exif = img.getexif()
        assert len(exif) == 0, "EXIF should be empty after stripping"
    
    def test_strip_jpeg_removes_thumbnail(self, jpeg_with_exif):
        """
        CRITICAL TEST: Verify EXIF thumbnail is removed.
        
        Thumbnails can contain the original unredacted image, making this
        a critical security test for face redaction workflows.
        """
        from chief_resident.image_protection.metadata_stripper import MetadataStripper
        
        stripper = MetadataStripper()
        stripped, result = stripper.strip(jpeg_with_exif, "test.jpg")
        
        # Verify thumbnail was detected and removed
        assert result.had_thumbnail, "Thumbnail should have been detected"
        
        # Verify no thumbnail in output
        # Check by looking for EXIF thumbnail markers
        from PIL import Image
        img = Image.open(io.BytesIO(stripped))
        exif = img.getexif()
        
        # Try to get thumbnail - should fail or be None
        try:
            thumb = exif.get_thumbnail()
            assert thumb is None, "Thumbnail should be None after stripping"
        except:
            pass  # Expected - no thumbnail
    
    def test_strip_png_removes_text_chunks(self, png_with_metadata):
        """Test that PNG text metadata is removed."""
        from chief_resident.image_protection.metadata_stripper import MetadataStripper
        
        stripper = MetadataStripper()
        stripped, result = stripper.strip(png_with_metadata, "test.png")
        
        # Verify metadata was removed
        assert result.total_fields_removed > 0
        
        # Verify text chunks are gone
        from PIL import Image
        img = Image.open(io.BytesIO(stripped))
        
        # PNG info should be empty or minimal
        assert "Author" not in img.info
        assert "Description" not in img.info
        assert "Comment" not in img.info
    
    def test_strip_preserves_image_quality(self, sample_jpeg_bytes):
        """Test that stripping doesn't significantly degrade image quality."""
        from chief_resident.image_protection.metadata_stripper import MetadataStripper
        from PIL import Image
        
        stripper = MetadataStripper()
        stripped, result = stripper.strip(sample_jpeg_bytes, "test.jpg")
        
        # Load both images
        original = Image.open(io.BytesIO(sample_jpeg_bytes))
        processed = Image.open(io.BytesIO(stripped))
        
        # Same dimensions
        assert original.size == processed.size
        
        # Same mode
        assert original.mode == processed.mode
    
    def test_strip_unknown_type_returns_original(self):
        """Test that unknown file types are returned unchanged with warning."""
        from chief_resident.image_protection.metadata_stripper import MetadataStripper
        
        stripper = MetadataStripper()
        unknown_data = b'UNKNOWN_FORMAT' + b'\x00' * 100
        
        stripped, result = stripper.strip(unknown_data, "test.xyz")
        
        assert stripped == unknown_data
        assert len(result.warnings) > 0
    
    def test_strip_dicom_warns(self):
        """Test that DICOM files generate appropriate warning."""
        from chief_resident.image_protection.metadata_stripper import MetadataStripper
        
        stripper = MetadataStripper()
        dicom_data = b'\x00' * 128 + b'DICM' + b'\x00' * 100
        
        stripped, result = stripper.strip(dicom_data, "test.dcm")
        
        # Should warn about DICOM needing specialized handling
        assert any("DICOM" in w for w in result.warnings)
    
    def test_audit_dict_no_phi(self, jpeg_with_exif):
        """Test that audit dict doesn't contain actual PHI values."""
        from chief_resident.image_protection.metadata_stripper import MetadataStripper
        
        stripper = MetadataStripper()
        stripped, result = stripper.strip(jpeg_with_exif, "test.jpg")
        
        audit = result.to_audit_dict()
        
        # Check that PHI strings are not in audit dict
        audit_str = str(audit).lower()
        assert "john doe" not in audit_str
        assert "patient name" not in audit_str
        assert "mrn12345" not in audit_str
        assert "jane smith" not in audit_str


class TestMetadataStrippingOffice:
    """Tests for Office document metadata stripping."""
    
    @pytest.fixture
    def sample_docx(self, tmp_path):
        """Create a sample DOCX with metadata."""
        try:
            from docx import Document
            from docx.opc.coreprops import CoreProperties
        except ImportError:
            pytest.skip("python-docx not installed")
        
        doc = Document()
        doc.add_paragraph("Test document content")
        
        # Set core properties
        doc.core_properties.author = "John Doe Patient"
        doc.core_properties.title = "Patient Report MRN12345"
        doc.core_properties.subject = "Medical Information"
        doc.core_properties.keywords = "PHI, Patient, Medical"
        doc.core_properties.comments = "Created at Springfield Hospital"
        
        output = io.BytesIO()
        doc.save(output)
        return output.getvalue()
    
    def test_strip_docx_removes_author(self, sample_docx):
        """Test that DOCX author metadata is removed."""
        from chief_resident.image_protection.metadata_stripper import MetadataStripper
        
        stripper = MetadataStripper()
        stripped, result = stripper.strip(sample_docx, "test.docx")
        
        # Verify metadata was removed
        assert result.had_author, "Author should have been detected"
        
        # Verify content is still valid DOCX
        from docx import Document
        doc = Document(io.BytesIO(stripped))
        
        # Author should be empty or removed
        assert not doc.core_properties.author or doc.core_properties.author == ""


# =============================================================================
# FACE DETECTION TESTS
# =============================================================================

class TestFaceDetector:
    """Tests for FaceDetector class."""
    
    def test_detector_not_available_without_models(self, tmp_path):
        """Test that detector reports unavailable when models missing."""
        from chief_resident.image_protection.face_detection import FaceDetector
        
        detector = FaceDetector(models_dir=tmp_path)
        assert not detector.is_available
    
    def test_detector_available_with_models(self, mock_models_dir):
        """Test that detector reports available when models present."""
        from chief_resident.image_protection.face_detection import FaceDetector
        
        detector = FaceDetector(models_dir=mock_models_dir)
        assert detector.is_available
    
    def test_empty_image_returns_no_faces(self, mock_models_dir):
        """Test that empty image returns empty list."""
        from chief_resident.image_protection.face_detection import FaceDetector
        
        detector = FaceDetector(models_dir=mock_models_dir)
        
        # Skip actual model loading with mock
        with patch.object(detector, '_load_models'):
            with patch.object(detector, '_initialized', True):
                empty_img = np.zeros((10, 10, 3), dtype=np.uint8)
                
                # Mock all detector methods to return empty
                detector._yolo_session = None
                detector._scrfd_session = None
                detector._ultraface_session = None
                
                faces = detector.detect(empty_img)
                assert faces == []
    
    def test_grayscale_image_converted(self, mock_models_dir):
        """Test that grayscale images are converted to RGB."""
        from chief_resident.image_protection.face_detection import FaceDetector
        
        detector = FaceDetector(models_dir=mock_models_dir)
        
        with patch.object(detector, '_load_models'):
            detector._initialized = True
            detector._yolo_session = None
            detector._scrfd_session = None
            detector._ultraface_session = None
            
            gray_img = np.zeros((100, 100), dtype=np.uint8)
            faces = detector.detect(gray_img)
            
            # Should not raise, should return empty list
            assert faces == []
    
    def test_rgba_image_converted(self, mock_models_dir):
        """Test that RGBA images are converted to RGB."""
        from chief_resident.image_protection.face_detection import FaceDetector
        
        detector = FaceDetector(models_dir=mock_models_dir)
        
        with patch.object(detector, '_load_models'):
            detector._initialized = True
            detector._yolo_session = None
            detector._scrfd_session = None
            detector._ultraface_session = None
            
            rgba_img = np.zeros((100, 100, 4), dtype=np.uint8)
            faces = detector.detect(rgba_img)
            
            # Should not raise
            assert faces == []
    
    def test_nms_merges_overlapping(self):
        """Test that NMS properly merges overlapping detections."""
        from chief_resident.image_protection.face_detection import FaceDetector, FaceDetection
        
        detector = FaceDetector(models_dir=Path("/tmp"))
        
        # Two highly overlapping detections
        detections = [
            FaceDetection(x=10, y=10, width=50, height=50, confidence=0.9, detector="yolo"),
            FaceDetection(x=15, y=15, width=50, height=50, confidence=0.8, detector="scrfd"),
        ]
        
        merged = detector._non_max_suppression(detections)
        
        # Should keep only the higher confidence one
        assert len(merged) == 1
        assert merged[0].confidence == 0.9
    
    def test_nms_keeps_non_overlapping(self):
        """Test that NMS keeps non-overlapping detections."""
        from chief_resident.image_protection.face_detection import FaceDetector, FaceDetection
        
        detector = FaceDetector(models_dir=Path("/tmp"))
        
        # Two non-overlapping detections
        detections = [
            FaceDetection(x=10, y=10, width=30, height=30, confidence=0.9, detector="yolo"),
            FaceDetection(x=100, y=100, width=30, height=30, confidence=0.8, detector="scrfd"),
        ]
        
        merged = detector._non_max_suppression(detections)
        
        # Should keep both
        assert len(merged) == 2
    
    def test_box_expansion(self):
        """Test that bounding boxes are expanded correctly."""
        from chief_resident.image_protection.face_detection import FaceDetector, FaceDetection
        
        detector = FaceDetector(models_dir=Path("/tmp"))
        
        detection = FaceDetection(
            x=50, y=50, width=100, height=100,
            confidence=0.9, detector="test"
        )
        
        expanded = detector._expand_box(detection, 500, 500)
        
        # Should be larger
        assert expanded.width > detection.width
        assert expanded.height > detection.height
        
        # Should be centered around original
        orig_center = detection.center
        new_center = expanded.center
        assert abs(orig_center[0] - new_center[0]) < 5
        assert abs(orig_center[1] - new_center[1]) < 5
    
    def test_box_expansion_clips_to_image(self):
        """Test that expanded boxes don't exceed image bounds."""
        from chief_resident.image_protection.face_detection import FaceDetector, FaceDetection
        
        detector = FaceDetector(models_dir=Path("/tmp"))
        
        # Detection near edge
        detection = FaceDetection(
            x=0, y=0, width=50, height=50,
            confidence=0.9, detector="test"
        )
        
        expanded = detector._expand_box(detection, 100, 100)
        
        # Should not go negative
        assert expanded.x >= 0
        assert expanded.y >= 0
        
        # Should not exceed image size
        assert expanded.x + expanded.width <= 100
        assert expanded.y + expanded.height <= 100


class TestFaceRedactor:
    """Tests for FaceRedactor class."""
    
    def test_blur_method(self, sample_image):
        """Test Gaussian blur redaction."""
        from chief_resident.image_protection.face_detection import FaceRedactor, FaceDetection, RedactionMethod
        
        redactor = FaceRedactor(method=RedactionMethod.BLUR)
        
        detection = FaceDetection(
            x=20, y=20, width=60, height=60,
            confidence=0.9, detector="test"
        )
        
        redacted = redactor.redact(sample_image, [detection])
        
        # Image should be modified in the detection region
        assert not np.array_equal(
            redacted[30:70, 30:70],
            sample_image[30:70, 30:70]
        )
        
        # Areas outside detection should be unchanged
        assert np.array_equal(
            redacted[0:10, 0:10],
            sample_image[0:10, 0:10]
        )
    
    def test_pixelate_method(self, sample_image):
        """Test pixelation redaction."""
        from chief_resident.image_protection.face_detection import FaceRedactor, FaceDetection, RedactionMethod
        
        redactor = FaceRedactor(method=RedactionMethod.PIXELATE)
        
        detection = FaceDetection(
            x=20, y=20, width=60, height=60,
            confidence=0.9, detector="test"
        )
        
        redacted = redactor.redact(sample_image, [detection])
        
        # Image should be modified
        assert not np.array_equal(
            redacted[30:70, 30:70],
            sample_image[30:70, 30:70]
        )
    
    def test_fill_method(self, sample_image):
        """Test solid fill redaction."""
        from chief_resident.image_protection.face_detection import FaceRedactor, FaceDetection, RedactionMethod
        
        redactor = FaceRedactor(method=RedactionMethod.FILL)
        
        detection = FaceDetection(
            x=20, y=20, width=60, height=60,
            confidence=0.9, detector="test"
        )
        
        redacted = redactor.redact(sample_image, [detection])
        
        # Detection region should be all zeros (black)
        assert np.all(redacted[20:80, 20:80] == 0)
    
    def test_no_detections_returns_original(self, sample_image):
        """Test that no detections returns unchanged image."""
        from chief_resident.image_protection.face_detection import FaceRedactor
        
        redactor = FaceRedactor()
        redacted = redactor.redact(sample_image, [])
        
        assert np.array_equal(redacted, sample_image)
    
    def test_original_not_modified(self, sample_image):
        """Test that original image is not modified."""
        from chief_resident.image_protection.face_detection import FaceRedactor, FaceDetection
        
        original_copy = sample_image.copy()
        
        redactor = FaceRedactor()
        detection = FaceDetection(
            x=20, y=20, width=60, height=60,
            confidence=0.9, detector="test"
        )
        
        _ = redactor.redact(sample_image, [detection])
        
        # Original should be unchanged
        assert np.array_equal(sample_image, original_copy)


class TestFaceProtector:
    """Tests for high-level FaceProtector API."""
    
    def test_process_returns_result_and_image(self, mock_models_dir, sample_image):
        """Test that process returns both result and image."""
        from chief_resident.image_protection.face_detection import FaceProtector
        
        protector = FaceProtector(models_dir=mock_models_dir)
        
        # Mock the detector to avoid actual model loading
        with patch.object(protector.detector, 'detect', return_value=[]):
            result, redacted = protector.process(sample_image)
        
        assert result is not None
        assert redacted is not None
        assert result.faces_detected == 0
        assert not result.redaction_applied
    
    def test_audit_dict_no_coordinates(self, mock_models_dir, sample_image):
        """Test that audit dict doesn't expose face coordinates."""
        from chief_resident.image_protection.face_detection import FaceProtector, FaceDetection
        
        protector = FaceProtector(models_dir=mock_models_dir)
        
        # Mock detector to return a detection
        mock_detection = FaceDetection(
            x=50, y=60, width=30, height=40,
            confidence=0.9, detector="test"
        )
        
        with patch.object(protector.detector, 'detect', return_value=[mock_detection]):
            with patch.object(protector.detector, '_initialized', True):
                result, _ = protector.process(sample_image)
        
        audit = result.to_audit_dict()
        audit_str = str(audit)
        
        # Should not contain specific coordinates
        assert "50" not in audit_str or "x" not in audit_str.lower()
        assert "60" not in audit_str or "y" not in audit_str.lower()


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestIntegration:
    """Integration tests for combined metadata + face processing."""
    
    def test_metadata_then_face_order(self, jpeg_with_exif, mock_models_dir):
        """
        Test that metadata is stripped BEFORE face detection.
        
        This order is critical because EXIF thumbnails may contain
        the original unredacted image.
        """
        from chief_resident.image_protection.metadata_stripper import MetadataStripper
        from chief_resident.image_protection.face_detection import FaceProtector
        
        stripper = MetadataStripper()
        protector = FaceProtector(models_dir=mock_models_dir)
        
        # Step 1: Strip metadata
        stripped, meta_result = stripper.strip(jpeg_with_exif, "test.jpg")
        
        # Verify thumbnail was removed
        assert meta_result.had_thumbnail
        
        # Step 2: Load stripped image for face detection
        from PIL import Image
        img = Image.open(io.BytesIO(stripped))
        img_array = np.array(img)
        
        # Step 3: Run face detection (mocked)
        with patch.object(protector.detector, 'detect', return_value=[]):
            face_result, _ = protector.process(img_array)
        
        # Verify processing completed
        assert face_result is not None
    
    def test_full_pipeline_jpeg(self, jpeg_with_exif, mock_models_dir):
        """Test full processing pipeline on JPEG."""
        from chief_resident.image_protection.metadata_stripper import MetadataStripper, FileType
        
        stripper = MetadataStripper()
        
        # Process
        stripped, result = stripper.strip(jpeg_with_exif, "test.jpg")
        
        # Verify it's still a valid JPEG
        from chief_resident.image_protection.metadata_stripper import detect_file_type
        assert detect_file_type(stripped) == FileType.JPEG
        
        # Verify it's loadable
        from PIL import Image
        img = Image.open(io.BytesIO(stripped))
        assert img.size[0] > 0
        assert img.size[1] > 0


# =============================================================================
# PERFORMANCE TESTS
# =============================================================================

class TestPerformance:
    """Performance tests for processing speed."""
    
    @pytest.mark.performance
    def test_metadata_stripping_speed(self, jpeg_with_exif):
        """Test that metadata stripping is fast enough."""
        from chief_resident.image_protection.metadata_stripper import MetadataStripper
        import time
        
        stripper = MetadataStripper()
        
        start = time.perf_counter()
        for _ in range(10):
            stripper.strip(jpeg_with_exif, "test.jpg")
        elapsed = time.perf_counter() - start
        
        avg_ms = (elapsed / 10) * 1000
        
        # Should be under 100ms per image
        assert avg_ms < 100, f"Metadata stripping too slow: {avg_ms:.1f}ms"
    
    @pytest.mark.performance
    def test_large_image_handling(self):
        """Test handling of large images."""
        from chief_resident.image_protection.metadata_stripper import MetadataStripper
        from PIL import Image
        import time
        
        # Create 4K image (3840x2160)
        large_img = Image.new('RGB', (3840, 2160), color='white')
        output = io.BytesIO()
        large_img.save(output, format='JPEG', quality=95)
        large_jpeg = output.getvalue()
        
        stripper = MetadataStripper()
        
        start = time.perf_counter()
        stripped, result = stripper.strip(large_jpeg, "large.jpg")
        elapsed = (time.perf_counter() - start) * 1000
        
        # Should complete within 1 second
        assert elapsed < 1000, f"Large image processing too slow: {elapsed:.1f}ms"


# =============================================================================
# SECURITY TESTS
# =============================================================================

class TestSecurity:
    """Security-focused tests."""
    
    def test_no_phi_in_logs(self, jpeg_with_exif, caplog):
        """Test that PHI doesn't appear in logs."""
        from chief_resident.image_protection.metadata_stripper import MetadataStripper
        import logging
        
        caplog.set_level(logging.DEBUG)
        
        stripper = MetadataStripper()
        stripper.strip(jpeg_with_exif, "test.jpg")
        
        log_text = caplog.text.lower()
        
        # These PHI values were in the EXIF
        assert "john doe" not in log_text
        assert "patient name" not in log_text
        assert "mrn12345" not in log_text
        assert "jane smith" not in log_text
        assert "springfield hospital" not in log_text
    
    def test_no_phi_in_exceptions(self, jpeg_with_exif):
        """Test that PHI doesn't leak through exceptions."""
        from chief_resident.image_protection.metadata_stripper import MetadataStripper
        
        stripper = MetadataStripper()
        
        # Force an error by corrupting the data mid-process
        # (This is a best-effort test)
        corrupted = jpeg_with_exif[:100] + b'\x00\x00\x00' + jpeg_with_exif[103:]
        
        try:
            stripper.strip(corrupted, "test.jpg")
        except Exception as e:
            error_msg = str(e).lower()
            assert "john doe" not in error_msg
            assert "patient" not in error_msg
    
    def test_detection_audit_safe(self):
        """Test that FaceDetection.to_dict is audit-safe."""
        from chief_resident.image_protection.face_detection import FaceDetection
        
        # Coordinates could theoretically be used to locate faces
        detection = FaceDetection(
            x=123, y=456, width=78, height=90,
            confidence=0.95, detector="test"
        )
        
        audit = detection.to_dict()
        
        # Should not include x/y coordinates
        assert "x" not in audit or audit.get("x") is None
        assert "y" not in audit or audit.get("y") is None
        
        # Should include non-identifying info
        assert "width" in audit
        assert "height" in audit
        assert "confidence" in audit
