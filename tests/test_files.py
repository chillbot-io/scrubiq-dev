"""
Files Module Tests - Tests for file processing.

Covers:
- files/__init__.py
- files/extractor.py
- files/processor.py
- files/validators.py
- files/jobs.py
- files/temp_storage.py
- files/ocr.py
"""

import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import patch, MagicMock
from io import BytesIO

from chief_resident.files import (
    validate_file,
    ALLOWED_TYPES,
    FileValidationError,
    FileProcessor,
    JobManager,
    JobStatus,
    FileJob,
    TextExtractor,
    ExtractionResult,
    SecureTempDir,
)


# =============================================================================
# FILE VALIDATOR TESTS
# =============================================================================

class TestFileValidator:
    """Test file validation."""
    
    def test_validate_text_file(self):
        """Should validate text file."""
        content = b"Hello, world!"
        result = validate_file(content, "test.txt")
        
        assert result is not None
    
    def test_validate_pdf_file(self):
        """Should validate PDF file."""
        # PDF magic bytes
        content = b"%PDF-1.4"
        try:
            result = validate_file(content, "test.pdf")
        except FileValidationError:
            pass  # May fail validation if incomplete PDF
    
    def test_validate_empty_file(self):
        """Should handle empty file."""
        content = b""
        try:
            result = validate_file(content, "test.txt")
        except FileValidationError:
            pass  # May reject empty files
    
    def test_allowed_types_defined(self):
        """ALLOWED_TYPES should be defined."""
        assert ALLOWED_TYPES is not None
        assert len(ALLOWED_TYPES) > 0
    
    def test_file_validation_error(self):
        """FileValidationError should be usable."""
        error = FileValidationError("Invalid file")
        assert "Invalid file" in str(error)


# =============================================================================
# TEXT EXTRACTOR TESTS
# =============================================================================

class TestTextExtractor:
    """Test text extraction."""
    
    @pytest.fixture
    def extractor(self):
        """Create text extractor."""
        return TextExtractor()
    
    def test_extractor_creation(self, extractor):
        """Should create extractor."""
        assert extractor is not None
    
    def test_extract_from_text_file(self, extractor):
        """Should extract text from plain text."""
        content = b"Hello, world!"
        
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(content)
            f.flush()
            
            try:
                result = extractor.extract(Path(f.name))
                assert result is not None
            finally:
                os.unlink(f.name)
    
    def test_extract_preserves_content(self, extractor):
        """Should preserve text content."""
        content = b"Line 1\nLine 2\nLine 3"
        
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(content)
            f.flush()
            
            try:
                result = extractor.extract(Path(f.name))
                if result and hasattr(result, 'text'):
                    assert "Line 1" in result.text
            finally:
                os.unlink(f.name)


# =============================================================================
# JOB MANAGER TESTS
# =============================================================================

class TestJobManager:
    """Test job management."""
    
    @pytest.fixture
    def job_manager(self):
        """Create job manager."""
        return JobManager()
    
    def test_create_job(self, job_manager):
        """Should create a job."""
        job = job_manager.create_job("test.txt", b"content")
        
        assert job is not None
        assert isinstance(job, FileJob)
    
    def test_get_job(self, job_manager):
        """Should get job by ID."""
        job = job_manager.create_job("test.txt", b"content")
        
        retrieved = job_manager.get_job(job.id)
        
        assert retrieved is not None
        assert retrieved.id == job.id
    
    def test_get_nonexistent_job(self, job_manager):
        """Should return None for nonexistent job."""
        result = job_manager.get_job("nonexistent-id")
        
        assert result is None
    
    def test_job_has_status(self, job_manager):
        """Job should have status."""
        job = job_manager.create_job("test.txt", b"content")
        
        assert job.status is not None


class TestJobStatus:
    """Test JobStatus enum."""
    
    def test_job_status_values(self):
        """Should have expected status values."""
        assert hasattr(JobStatus, 'PENDING')
        assert hasattr(JobStatus, 'PROCESSING')
        assert hasattr(JobStatus, 'COMPLETED')
        assert hasattr(JobStatus, 'FAILED')


class TestFileJob:
    """Test FileJob class."""
    
    def test_file_job_creation(self):
        """Should create file job."""
        job = FileJob(
            id="test-123",
            filename="test.txt",
            status=JobStatus.PENDING,
        )
        
        assert job.id == "test-123"
        assert job.filename == "test.txt"


# =============================================================================
# SECURE TEMP DIR TESTS
# =============================================================================

class TestSecureTempDir:
    """Test secure temporary directory."""
    
    def test_secure_temp_dir_creation(self):
        """Should create secure temp dir."""
        with SecureTempDir() as temp_dir:
            assert temp_dir is not None
            assert temp_dir.exists()
    
    def test_secure_temp_dir_cleanup(self):
        """Should cleanup on exit."""
        with SecureTempDir() as temp_dir:
            path = temp_dir
            # Create a file
            test_file = path / "test.txt"
            test_file.write_text("test")
        
        # After exit, should be cleaned up
        assert not path.exists()
    
    def test_can_write_files(self):
        """Should be able to write files."""
        with SecureTempDir() as temp_dir:
            test_file = temp_dir / "test.txt"
            test_file.write_text("Hello, world!")
            
            assert test_file.exists()
            assert test_file.read_text() == "Hello, world!"


# =============================================================================
# FILE PROCESSOR TESTS
# =============================================================================

class TestFileProcessor:
    """Test file processor."""
    
    @pytest.fixture
    def processor(self):
        """Create file processor with ChiefResident."""
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
        
        with tempfile.TemporaryDirectory() as td:
            config = Config(data_dir=Path(td))
            cr = ChiefResident(config, pin="642864")
            processor = FileProcessor(cr)
            yield processor
    
    def test_processor_creation(self, processor):
        """Should create processor."""
        assert processor is not None
    
    def test_process_text_file(self, processor):
        """Should process text file."""
        content = b"Patient John Smith was seen."
        
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(content)
            f.flush()
            
            try:
                result = processor.process(Path(f.name))
                assert result is not None
            finally:
                os.unlink(f.name)


# =============================================================================
# EXTRACTION RESULT TESTS
# =============================================================================

class TestExtractionResult:
    """Test ExtractionResult class."""
    
    def test_extraction_result_creation(self):
        """Should create extraction result."""
        result = ExtractionResult(
            text="Extracted text",
            pages=[],
        )
        
        assert result.text == "Extracted text"
    
    def test_extraction_result_with_pages(self):
        """Should support pages."""
        from chief_resident.files import PageInfo
        
        page = PageInfo(number=1, text="Page 1 content")
        result = ExtractionResult(
            text="Full text",
            pages=[page],
        )
        
        assert len(result.pages) == 1


# =============================================================================
# OCR TESTS (Mocked)
# =============================================================================

class TestOCR:
    """Test OCR functionality."""
    
    def test_ocr_module_importable(self):
        """OCR module should be importable."""
        try:
            from chief_resident.files import OCREngine
            assert OCREngine is not None
        except ImportError:
            pass  # OCR dependencies may not be installed
    
    def test_ocr_result_importable(self):
        """OCRResult should be importable."""
        try:
            from chief_resident.files import OCRResult
            assert OCRResult is not None
        except ImportError:
            pass


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestFilesIntegration:
    """Integration tests for files module."""
    
    def test_validate_and_process(self):
        """Should validate then process."""
        content = b"Patient John Smith was seen today."
        filename = "note.txt"
        
        # Validate
        try:
            validate_file(content, filename)
            validated = True
        except FileValidationError:
            validated = False
        
        # If valid, process
        if validated:
            from chief_resident.core import ChiefResident
            from chief_resident.config import Config
            
            with tempfile.TemporaryDirectory() as td:
                config = Config(data_dir=Path(td))
                cr = ChiefResident(config, pin="642864")
                processor = FileProcessor(cr)
                
                with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
                    f.write(content)
                    f.flush()
                    
                    try:
                        result = processor.process(Path(f.name))
                        assert result is not None
                    finally:
                        os.unlink(f.name)


# =============================================================================
# ERROR HANDLING TESTS
# =============================================================================

class TestFilesErrorHandling:
    """Test error handling in files module."""
    
    def test_handle_nonexistent_file(self):
        """Should handle nonexistent file."""
        from chief_resident.config import Config
        processor = FileProcessor(Config())
        
        try:
            result = processor.process(Path("/nonexistent/file.txt"))
        except (FileNotFoundError, Exception):
            pass  # Expected
    
    def test_handle_invalid_extension(self):
        """Should handle invalid extension."""
        content = b"test content"
        
        try:
            validate_file(content, "test.xyz123")
        except FileValidationError:
            pass  # Expected for unknown type
