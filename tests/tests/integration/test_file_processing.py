"""
Chief Resident - File Processing Tests
=======================================

Comprehensive tests for file upload, extraction, and PHI detection
across all supported formats:
- Documents: PDF, DOCX, DOC, RTF, TXT
- Spreadsheets: XLSX, XLS, CSV
- Images: JPEG, PNG, TIFF, HEIC, GIF, BMP, WEBP

These tests verify:
1. File validation (type, size, extension)
2. Text extraction from each format
3. OCR for images and scanned documents
4. PHI detection in extracted text
5. Error handling for malformed files
"""

import io
import pytest
from pathlib import Path
from typing import Optional

# Try to import file processing modules
try:
    from chief_resident.files.validators import (
        validate_file,
        FileValidationError,
        is_allowed_extension,
        is_allowed_mime,
        infer_content_type,
        ALLOWED_TYPES,
    )
    from chief_resident.files.extractor import (
        PDFExtractor,
        DOCXExtractor,
        XLSXExtractor,
        ImageExtractor,
        TextExtractor,
        RTFExtractor,
        ExtractionResult,
    )
    FILE_PROCESSING_AVAILABLE = True
except ImportError:
    FILE_PROCESSING_AVAILABLE = False


# =============================================================================
# FILE VALIDATION TESTS
# =============================================================================

@pytest.mark.skipif(not FILE_PROCESSING_AVAILABLE, reason="File processing not available")
class TestFileValidation:
    """Tests for file validation before processing."""
    
    # -------------------------------------------------------------------------
    # Extension Validation
    # -------------------------------------------------------------------------
    
    @pytest.mark.parametrize("filename,expected", [
        # Allowed extensions
        ("document.pdf", True),
        ("report.docx", True),
        ("notes.txt", True),
        ("data.xlsx", True),
        ("scan.jpg", True),
        ("scan.jpeg", True),
        ("image.png", True),
        ("scan.tiff", True),
        ("photo.heic", True),
        ("chart.csv", True),
        ("document.rtf", True),
        
        # Not allowed
        ("script.exe", False),
        ("archive.zip", False),
        ("data.json", False),
        ("style.css", False),
        ("code.py", False),
        ("noextension", False),
    ])
    def test_extension_allowed(self, filename, expected):
        """Test extension allowlist."""
        result = is_allowed_extension(filename)
        assert result == expected, f"Extension check failed for {filename}"
    
    # -------------------------------------------------------------------------
    # MIME Type Validation
    # -------------------------------------------------------------------------
    
    @pytest.mark.parametrize("mime,expected", [
        # Allowed MIME types
        ("application/pdf", True),
        ("application/vnd.openxmlformats-officedocument.wordprocessingml.document", True),
        ("text/plain", True),
        ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", True),
        ("image/jpeg", True),
        ("image/png", True),
        ("image/tiff", True),
        ("text/csv", True),
        
        # With charset
        ("text/plain; charset=utf-8", True),
        ("text/csv; charset=utf-8", True),
        
        # Not allowed
        ("application/javascript", False),
        ("application/x-executable", False),
        ("text/html", False),
    ])
    def test_mime_allowed(self, mime, expected):
        """Test MIME type allowlist."""
        result = is_allowed_mime(mime)
        assert result == expected, f"MIME check failed for {mime}"
    
    # -------------------------------------------------------------------------
    # Size Validation
    # -------------------------------------------------------------------------
    
    def test_empty_file_rejected(self):
        """Empty files should be rejected."""
        with pytest.raises(FileValidationError, match="empty"):
            validate_file("document.pdf", "application/pdf", 0)
    
    def test_oversized_file_rejected(self):
        """Files exceeding size limit should be rejected."""
        # PDF limit is 50MB
        huge_size = 100 * 1024 * 1024  # 100MB
        
        with pytest.raises(FileValidationError, match="too large"):
            validate_file("document.pdf", "application/pdf", huge_size)
    
    def test_valid_file_accepted(self):
        """Valid file should pass validation."""
        # Should not raise
        validate_file("document.pdf", "application/pdf", 1024 * 1024)  # 1MB
    
    # -------------------------------------------------------------------------
    # Extension/MIME Mismatch
    # -------------------------------------------------------------------------
    
    def test_extension_mime_mismatch_rejected(self):
        """Files with mismatched extension and MIME type should be rejected."""
        with pytest.raises(FileValidationError, match="does not match"):
            # .pdf extension but image/jpeg MIME type
            validate_file("document.pdf", "image/jpeg", 1024)
    
    # -------------------------------------------------------------------------
    # Content Type Inference
    # -------------------------------------------------------------------------
    
    @pytest.mark.parametrize("filename,expected_mime", [
        ("file.pdf", "application/pdf"),
        ("file.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        ("file.txt", "text/plain"),
        ("file.jpg", "image/jpeg"),
        ("file.png", "image/png"),
        ("file.csv", "text/csv"),
        ("file.unknown", None),
    ])
    def test_content_type_inference(self, filename, expected_mime):
        """Test MIME type inference from extension."""
        result = infer_content_type(filename)
        assert result == expected_mime


# =============================================================================
# TEXT EXTRACTION TESTS
# =============================================================================

@pytest.mark.skipif(not FILE_PROCESSING_AVAILABLE, reason="File processing not available")
class TestTextExtractor:
    """Tests for plain text file extraction."""
    
    @pytest.fixture
    def extractor(self):
        return TextExtractor()
    
    def test_can_handle_txt(self, extractor):
        """Should handle .txt files."""
        assert extractor.can_handle("text/plain", ".txt")
    
    def test_extract_simple_text(self, extractor):
        """Should extract text from plain text file."""
        content = b"Patient John Smith, DOB 01/15/1980"
        
        result = extractor.extract(content, "note.txt")
        
        assert isinstance(result, ExtractionResult)
        assert "John Smith" in result.text
        assert result.pages == 1
        assert not result.needs_ocr
    
    def test_extract_utf8_text(self, extractor):
        """Should handle UTF-8 encoded text."""
        content = "Patient José García, diagnosis: café-au-lait spots".encode("utf-8")
        
        result = extractor.extract(content, "note.txt")
        
        assert "José García" in result.text
        assert "café-au-lait" in result.text
    
    def test_extract_large_text(self, extractor):
        """Should handle large text files."""
        content = ("Line of text with patient data. " * 10000).encode("utf-8")
        
        result = extractor.extract(content, "large.txt")
        
        assert len(result.text) > 100000


@pytest.mark.skipif(not FILE_PROCESSING_AVAILABLE, reason="File processing not available")
class TestPDFExtractor:
    """Tests for PDF extraction."""
    
    @pytest.fixture
    def extractor(self):
        return PDFExtractor(ocr_engine=None)
    
    def test_can_handle_pdf(self, extractor):
        """Should handle PDF files."""
        assert extractor.can_handle("application/pdf", ".pdf")
        assert not extractor.can_handle("text/plain", ".txt")
    
    @pytest.mark.skip(reason="Requires actual PDF file")
    def test_extract_text_layer_pdf(self, extractor, test_data_dir):
        """Should extract text from PDF with text layer."""
        pdf_path = test_data_dir / "sample_files" / "text_layer.pdf"
        if not pdf_path.exists():
            pytest.skip("Sample PDF not available")
        
        content = pdf_path.read_bytes()
        result = extractor.extract(content, "text_layer.pdf")
        
        assert len(result.text) > 0
        assert not result.needs_ocr


@pytest.mark.skipif(not FILE_PROCESSING_AVAILABLE, reason="File processing not available")
class TestDOCXExtractor:
    """Tests for DOCX extraction."""
    
    @pytest.fixture
    def extractor(self):
        return DOCXExtractor()
    
    def test_can_handle_docx(self, extractor):
        """Should handle DOCX files."""
        mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        assert extractor.can_handle(mime, ".docx")
        assert not extractor.can_handle("text/plain", ".txt")


@pytest.mark.skipif(not FILE_PROCESSING_AVAILABLE, reason="File processing not available")
class TestXLSXExtractor:
    """Tests for XLSX extraction."""
    
    @pytest.fixture
    def extractor(self):
        return XLSXExtractor()
    
    def test_can_handle_xlsx(self, extractor):
        """Should handle XLSX files."""
        mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        assert extractor.can_handle(mime, ".xlsx")
    
    def test_can_handle_csv(self, extractor):
        """Should handle CSV files."""
        assert extractor.can_handle("text/csv", ".csv")


@pytest.mark.skipif(not FILE_PROCESSING_AVAILABLE, reason="File processing not available")  
class TestImageExtractor:
    """Tests for image extraction (OCR)."""
    
    @pytest.fixture
    def extractor(self):
        # Would need OCR engine for actual extraction
        return ImageExtractor(ocr_engine=None)
    
    @pytest.mark.parametrize("mime,ext,expected", [
        ("image/jpeg", ".jpg", True),
        ("image/jpeg", ".jpeg", True),
        ("image/png", ".png", True),
        ("image/tiff", ".tiff", True),
        ("image/tiff", ".tif", True),
        ("image/heic", ".heic", True),
        ("image/gif", ".gif", True),
        ("image/bmp", ".bmp", True),
        ("image/webp", ".webp", True),
        ("text/plain", ".txt", False),
    ])
    def test_can_handle_images(self, extractor, mime, ext, expected):
        """Should handle all supported image formats."""
        assert extractor.can_handle(mime, ext) == expected


# =============================================================================
# FILE PROCESSING INTEGRATION TESTS
# =============================================================================

@pytest.mark.skipif(not FILE_PROCESSING_AVAILABLE, reason="File processing not available")
class TestFileProcessingIntegration:
    """Integration tests for file upload and processing."""
    
    def test_process_text_file(self, chief_resident_unlocked):
        """Should process plain text file and detect PHI."""
        content = b"Patient John Smith (SSN: 123-45-6789) was seen today."
        
        try:
            result = chief_resident_unlocked.process_file(
                content=content,
                filename="note.txt",
                content_type="text/plain",
            )
        except RuntimeError as e:
            if "MODELS_LOADING" in str(e):
                pytest.skip("Models still loading")
            raise
        
        assert "redacted_text" in result
        assert "John Smith" not in result["redacted_text"]
        assert "123-45-6789" not in result["redacted_text"]
    
    def test_process_csv_file(self, chief_resident_unlocked):
        """Should process CSV file and detect PHI in cells."""
        csv_content = b"""Name,SSN,DOB
John Smith,123-45-6789,01/15/1980
Jane Doe,987-65-4321,03/22/1975
"""
        
        try:
            result = chief_resident_unlocked.process_file(
                content=csv_content,
                filename="patients.csv",
                content_type="text/csv",
            )
        except RuntimeError as e:
            if "MODELS_LOADING" in str(e):
                pytest.skip("Models still loading")
            raise
        
        assert "redacted_text" in result
        # Should detect SSNs and names
        assert "123-45-6789" not in result["redacted_text"]
        assert "987-65-4321" not in result["redacted_text"]
    
    def test_process_unsupported_file(self, chief_resident_unlocked):
        """Should reject unsupported file types."""
        content = b"#!/bin/bash\necho 'hello'"
        
        with pytest.raises(Exception):
            chief_resident_unlocked.process_file(
                content=content,
                filename="script.sh",
                content_type="application/x-sh",
            )
    
    def test_async_file_processing(self, chief_resident_unlocked):
        """Should support async file processing."""
        content = b"Patient data for async test."
        
        try:
            job_id = chief_resident_unlocked.process_file_async(
                content=content,
                filename="async_test.txt",
                content_type="text/plain",
            )
        except RuntimeError as e:
            if "MODELS_LOADING" in str(e):
                pytest.skip("Models still loading")
            raise
        
        assert job_id is not None
        assert len(job_id) > 0
        
        # Check job status
        status = chief_resident_unlocked.get_upload_job(job_id)
        assert status is not None
        assert "status" in status


# =============================================================================
# OCR-SPECIFIC TESTS
# =============================================================================

@pytest.mark.skipif(not FILE_PROCESSING_AVAILABLE, reason="File processing not available")
class TestOCRIntegration:
    """Tests for OCR functionality."""
    
    @pytest.fixture
    def ocr_engine(self):
        """Create OCR engine if available."""
        try:
            from chief_resident.files.ocr import OCREngine
            from chief_resident.config import Config
            config = Config()
            engine = OCREngine(config.models_dir)
            if not engine.is_available:
                pytest.skip("OCR engine not available")
            return engine
        except ImportError:
            pytest.skip("OCR module not available")
    
    def test_ocr_engine_available(self, ocr_engine):
        """OCR engine should be available."""
        assert ocr_engine.is_available
    
    @pytest.mark.skip(reason="Requires actual image file")
    def test_ocr_extracts_text(self, ocr_engine, test_data_dir):
        """OCR should extract text from image."""
        image_path = test_data_dir / "sample_files" / "scanned_note.png"
        if not image_path.exists():
            pytest.skip("Sample image not available")
        
        content = image_path.read_bytes()
        result = ocr_engine.process_image(content)
        
        assert len(result.text) > 0
        assert result.confidence > 0.5


# =============================================================================
# ERROR HANDLING TESTS
# =============================================================================

@pytest.mark.skipif(not FILE_PROCESSING_AVAILABLE, reason="File processing not available")
class TestFileProcessingErrors:
    """Tests for error handling in file processing."""
    
    def test_corrupted_pdf_handled(self, chief_resident_unlocked):
        """Corrupted PDF should raise appropriate error."""
        # Not a valid PDF
        corrupted = b"%PDF-1.4\nthis is not valid pdf content\n%%EOF"
        
        with pytest.raises(Exception):
            chief_resident_unlocked.process_file(
                content=corrupted,
                filename="corrupted.pdf",
                content_type="application/pdf",
            )
    
    def test_password_protected_pdf_handled(self):
        """Password-protected PDF should be handled gracefully."""
        # This would need an actual password-protected PDF
        pytest.skip("Requires password-protected PDF sample")
    
    def test_empty_extraction_result(self, chief_resident_unlocked):
        """Empty extraction should be handled gracefully."""
        # Minimal valid text file
        content = b"   \n   \n   "  # Only whitespace
        
        try:
            result = chief_resident_unlocked.process_file(
                content=content,
                filename="empty.txt",
                content_type="text/plain",
            )
        except RuntimeError as e:
            if "MODELS_LOADING" in str(e):
                pytest.skip("Models still loading")
            raise
        
        # Should return result even if empty
        assert result is not None
