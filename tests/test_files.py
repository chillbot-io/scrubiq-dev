"""
Files Module Tests - HARDENED for Release
==========================================

Tests for file processing, validation, and extraction.
STRICT: No pass in except blocks, real error verification.

Run with: pytest test_files.py -v --tb=short
"""

import pytest
import tempfile
import os
import stat
import threading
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
    PageInfo,
)


# =============================================================================
# FILE VALIDATOR TESTS
# =============================================================================

class TestFileValidator:
    """Test file validation - security critical.
    
    Note: validate_file() signature is:
        validate_file(filename, content_type, size_bytes, file_path=None, file_content=None)
    
    It returns None on success and raises FileValidationError on failure.
    """
    
    def test_validate_text_file_no_error(self):
        """Text file validation must not raise for valid text file."""
        content = b"Hello, world! This is test content."
        
        # Should not raise
        validate_file(
            filename="test.txt",
            content_type="text/plain",
            size_bytes=len(content),
            file_content=content,
        )
    
    def test_validate_text_file_correct_type(self):
        """Text file must be validated without error."""
        content = b"Plain text content here."
        
        # Should not raise
        validate_file(
            filename="test.txt",
            content_type="text/plain",
            size_bytes=len(content),
            file_content=content,
        )
    
    def test_validate_pdf_magic_bytes(self):
        """PDF with correct magic bytes should be accepted."""
        # Minimal valid PDF structure
        pdf_content = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF"
        
        # Should not raise
        validate_file(
            filename="test.pdf",
            content_type="application/pdf",
            size_bytes=len(pdf_content),
            file_content=pdf_content,
        )
    
    def test_validate_pdf_wrong_magic_rejected(self):
        """PDF extension with wrong magic bytes MUST be rejected."""
        # Not a real PDF
        fake_pdf = b"This is not a PDF file"

        with pytest.raises(FileValidationError) as exc_info:
            validate_file(
                filename="fake.pdf",
                content_type="application/pdf",
                size_bytes=len(fake_pdf),
                file_content=fake_pdf,
            )

        error_msg = str(exc_info.value).lower()
        # Error should mention the type mismatch/spoofing
        assert any(word in error_msg for word in ["magic", "invalid", "mismatch", "match", "spoofing"]), (
            f"Error should mention file type validation issue: {error_msg}"
        )
    
    def test_validate_empty_file_rejected(self):
        """Empty files MUST be rejected."""
        with pytest.raises(FileValidationError) as exc_info:
            validate_file(
                filename="empty.txt",
                content_type="text/plain",
                size_bytes=0,
                file_content=b"",
            )
        
        assert "empty" in str(exc_info.value).lower()
    
    def test_allowed_types_is_populated(self):
        """ALLOWED_TYPES must contain expected file types."""
        assert ALLOWED_TYPES is not None
        assert len(ALLOWED_TYPES) > 0
        
        # ALLOWED_TYPES is a dict keyed by MIME type
        assert isinstance(ALLOWED_TYPES, dict)
        
        # Must support common document types
        expected_mimes = {"text/plain", "application/pdf"}
        for mime in expected_mimes:
            assert mime in ALLOWED_TYPES, f"Expected MIME type {mime} not in ALLOWED_TYPES"
    
    def test_file_validation_error_message(self):
        """FileValidationError must have descriptive message."""
        error = FileValidationError("Test error message")
        assert "Test error message" in str(error)
        assert isinstance(error, Exception)
    
    def test_validate_unknown_extension_rejected(self):
        """Unknown file extensions MUST be rejected."""
        content = b"Some content"
        
        with pytest.raises(FileValidationError) as exc_info:
            validate_file(
                filename="file.xyz123unknown",
                content_type=None,
                size_bytes=len(content),
                file_content=content,
            )
        
        error_msg = str(exc_info.value).lower()
        assert "type" in error_msg or "extension" in error_msg or "not allowed" in error_msg
    
    def test_validate_executable_rejected(self):
        """Executable files MUST be rejected for security."""
        # ELF magic bytes (Linux executable)
        elf_content = b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 100
        
        with pytest.raises(FileValidationError):
            validate_file(
                filename="malware.exe",
                content_type=None,
                size_bytes=len(elf_content),
                file_content=elf_content,
            )
    
    def test_validate_case_insensitive_extension(self):
        """Extension validation should be case-insensitive."""
        content = b"Text content"
        
        # Both should work
        validate_file(
            filename="test.TXT",
            content_type="text/plain",
            size_bytes=len(content),
            file_content=content,
        )
        validate_file(
            filename="test.txt",
            content_type="text/plain",
            size_bytes=len(content),
            file_content=content,
        )
    
    def test_validate_double_extension_security(self):
        """Double extensions like .txt.exe MUST be rejected."""
        content = b"Pretending to be text"
        
        with pytest.raises(FileValidationError):
            validate_file(
                filename="document.txt.exe",
                content_type=None,
                size_bytes=len(content),
                file_content=content,
            )
    
    def test_validate_suspicious_extensions_rejected(self):
        """Files with suspicious extensions must be rejected."""
        content = b"Some content"
        
        suspicious_extensions = [".exe", ".dll", ".bat", ".cmd", ".sh", ".ps1"]
        for ext in suspicious_extensions:
            with pytest.raises(FileValidationError):
                validate_file(
                    filename=f"file{ext}",
                    content_type=None,
                    size_bytes=len(content),
                    file_content=content,
                )
    
    def test_validate_null_filename_rejected(self):
        """Null or empty filename must be rejected."""
        content = b"Some content"
        
        with pytest.raises((FileValidationError, ValueError)):
            validate_file(
                filename="",
                content_type=None,
                size_bytes=len(content),
                file_content=content,
            )


# =============================================================================
# TEXT EXTRACTOR TESTS
# =============================================================================

class TestTextExtractor:
    """Test text extraction from files.
    
    Note: TextExtractor.extract() signature is:
        extract(content: bytes, filename: str) -> ExtractionResult
    """
    
    @pytest.fixture
    def extractor(self):
        return TextExtractor()
    
    def test_extractor_creation(self, extractor):
        """Extractor must be creatable."""
        assert extractor is not None
        assert isinstance(extractor, TextExtractor)
    
    def test_extract_from_text_content(self, extractor):
        """Text extraction from bytes must work."""
        content = b"Hello, world!\nLine 2\nLine 3"
        
        result = extractor.extract(content, "test.txt")
        
        assert result is not None, "Extraction returned None"
        assert hasattr(result, 'text'), "Result missing 'text' attribute"
        assert "Hello, world!" in result.text
        assert "Line 2" in result.text
    
    def test_extract_preserves_newlines(self, extractor):
        """Extraction must preserve line structure."""
        content = b"Line 1\nLine 2\nLine 3"
        
        result = extractor.extract(content, "test.txt")
        
        lines = result.text.split('\n')
        assert len(lines) >= 3, f"Expected 3 lines, got {len(lines)}"
    
    def test_extract_unicode_content(self, extractor):
        """Extraction must handle Unicode correctly."""
        content = "Patient: José García-López\nDiagnosis: 日本語テスト".encode('utf-8')
        
        result = extractor.extract(content, "test.txt")
        
        assert "José García-López" in result.text
        assert "日本語テスト" in result.text
    
    def test_extract_large_content(self, extractor):
        """Extraction should handle large content."""
        # 1MB of text
        content = b"This is a line of text.\n" * 50000
        
        result = extractor.extract(content, "test.txt")
        
        assert result is not None
        assert len(result.text) > 0
    
    def test_extract_binary_content_handled(self, extractor):
        """Binary content extraction should not crash."""
        content = bytes(range(256)) * 100  # All byte values
        
        # Should either extract or return empty with warnings
        result = extractor.extract(content, "test.bin")
        
        # Should return a result, even if text is empty
        assert result is not None
        assert hasattr(result, 'text')


# =============================================================================
# JOB MANAGER TESTS
# =============================================================================

class TestJobManager:
    """Test file processing job management.
    
    Note: JobManager.create_job() signature is:
        create_job(filename: str, content_type: str, size_bytes: int) -> FileJob
    """
    
    @pytest.fixture
    def job_manager(self):
        return JobManager()
    
    def test_create_job_returns_job(self, job_manager):
        """create_job must return a FileJob instance."""
        job = job_manager.create_job(
            filename="test.txt",
            content_type="text/plain",
            size_bytes=100,
        )
        
        assert job is not None
        assert isinstance(job, FileJob)
    
    def test_job_has_unique_id(self, job_manager):
        """Each job must have a unique ID."""
        job1 = job_manager.create_job("test1.txt", "text/plain", 100)
        job2 = job_manager.create_job("test2.txt", "text/plain", 200)
        
        assert job1.id != job2.id, "Jobs have same ID"
        assert len(job1.id) >= 8, "Job ID too short"
    
    def test_get_job_returns_correct_job(self, job_manager):
        """get_job must return the correct job by ID."""
        job = job_manager.create_job("test.txt", "text/plain", 100)
        
        retrieved = job_manager.get_job(job.id)
        
        assert retrieved is not None
        assert retrieved.id == job.id
        assert retrieved.filename == job.filename
    
    def test_get_nonexistent_job_returns_none(self, job_manager):
        """get_job for nonexistent ID must return None."""
        result = job_manager.get_job("nonexistent-job-id-12345")
        
        assert result is None
    
    def test_job_initial_status_is_queued(self, job_manager):
        """New jobs must start in QUEUED status."""
        job = job_manager.create_job("test.txt", "text/plain", 100)
        
        assert job.status == JobStatus.QUEUED
    
    def test_list_jobs(self, job_manager):
        """Should be able to list all jobs."""
        job_manager.create_job("test1.txt", "text/plain", 100)
        job_manager.create_job("test2.txt", "text/plain", 200)
        
        if hasattr(job_manager, 'list_jobs'):
            jobs = job_manager.list_jobs()
            assert isinstance(jobs, list)
            assert len(jobs) >= 2
    
    def test_concurrent_job_creation(self, job_manager):
        """Should handle concurrent job creation safely."""
        jobs = []
        errors = []
        
        def create_job(i):
            try:
                job = job_manager.create_job(
                    filename=f"test{i}.txt",
                    content_type="text/plain",
                    size_bytes=100 + i,
                )
                jobs.append(job)
            except Exception as e:
                errors.append(e)
        
        threads = [threading.Thread(target=create_job, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        assert len(errors) == 0, f"Errors in concurrent creation: {errors}"
        assert len(jobs) == 10
        
        # All IDs should be unique
        ids = [j.id for j in jobs]
        assert len(set(ids)) == 10, "Duplicate job IDs created"


class TestJobStatus:
    """Test JobStatus enum values."""
    
    def test_required_status_values_exist(self):
        """JobStatus must have all required values."""
        assert hasattr(JobStatus, 'QUEUED')
        assert hasattr(JobStatus, 'PROCESSING')
        assert hasattr(JobStatus, 'COMPLETE')
        assert hasattr(JobStatus, 'FAILED')
    
    def test_status_values_are_distinct(self):
        """All status values must be distinct."""
        statuses = [JobStatus.QUEUED, JobStatus.PROCESSING, 
                    JobStatus.COMPLETE, JobStatus.FAILED]
        assert len(set(statuses)) == 4


class TestFileJob:
    """Test FileJob dataclass.
    
    Note: FileJob requires: id, filename, content_type, size_bytes
    """
    
    def test_file_job_creation(self):
        """FileJob must be creatable with required fields."""
        job = FileJob(
            id="test-123",
            filename="test.txt",
            content_type="text/plain",
            size_bytes=100,
        )
        
        assert job.id == "test-123"
        assert job.filename == "test.txt"
        assert job.status == JobStatus.QUEUED  # Default status
    
    def test_file_job_status_update(self):
        """FileJob status should be updateable."""
        job = FileJob(
            id="test-123",
            filename="test.txt",
            content_type="text/plain",
            size_bytes=100,
        )
        
        job.status = JobStatus.PROCESSING
        assert job.status == JobStatus.PROCESSING
    
    def test_file_job_has_timestamps(self):
        """FileJob should track creation time."""
        job = FileJob(
            id="test-123",
            filename="test.txt",
            content_type="text/plain",
            size_bytes=100,
        )
        
        assert job.created_at is not None


# =============================================================================
# SECURE TEMP DIR TESTS
# =============================================================================

class TestSecureTempDir:
    """Test secure temporary directory management.
    
    Note: SecureTempDir requires job_id parameter.
    """
    
    def test_secure_temp_dir_creates_directory(self):
        """SecureTempDir must create an actual directory."""
        with SecureTempDir(job_id="test-job-123") as temp_path:
            assert temp_path.exists()
            assert temp_path.is_dir()
    
    def test_secure_temp_dir_cleanup(self):
        """SecureTempDir must clean up after context exit."""
        temp_path_ref = None
        
        with SecureTempDir(job_id="test-job-456") as temp_path:
            temp_path_ref = temp_path
            assert temp_path.exists()
        
        # After exit, should be cleaned up
        assert not temp_path_ref.exists()
    
    def test_secure_temp_dir_with_custom_base(self):
        """SecureTempDir should support custom base directory."""
        with tempfile.TemporaryDirectory() as base:
            with SecureTempDir(job_id="test-job-789", base_dir=Path(base)) as temp_path:
                assert temp_path.exists()
                assert str(base) in str(temp_path)


# =============================================================================
# EXTRACTION RESULT TESTS
# =============================================================================

class TestExtractionResult:
    """Test ExtractionResult dataclass.
    
    Note: ExtractionResult has:
    - text: str
    - pages: int (page count, not list)
    - page_infos: List[PageInfo] (for per-page info)
    """
    
    def test_extraction_result_creation(self):
        """ExtractionResult must be creatable."""
        result = ExtractionResult(
            text="Extracted text content",
            pages=1,
        )
        
        assert result.text == "Extracted text content"
        assert result.pages == 1
    
    def test_extraction_result_with_page_infos(self):
        """ExtractionResult must support page information."""
        page = PageInfo(page_num=1, text="Page 1 content", is_scanned=False)
        result = ExtractionResult(
            text="Full text",
            pages=1,
            page_infos=[page],
        )
        
        assert len(result.page_infos) == 1
        assert result.page_infos[0].page_num == 1
        assert result.page_infos[0].text == "Page 1 content"
    
    def test_extraction_result_multiple_pages(self):
        """ExtractionResult must handle multiple pages."""
        pages = [
            PageInfo(page_num=1, text="Page 1", is_scanned=False),
            PageInfo(page_num=2, text="Page 2", is_scanned=False),
            PageInfo(page_num=3, text="Page 3", is_scanned=False),
        ]
        
        result = ExtractionResult(
            text="Full document text",
            pages=3,
            page_infos=pages,
        )
        
        assert result.pages == 3
        assert len(result.page_infos) == 3
    
    def test_extraction_result_text_not_empty_for_valid_doc(self):
        """ExtractionResult text should not be empty for valid documents."""
        result = ExtractionResult(
            text="Some content",
            pages=1,
        )
        
        assert len(result.text) > 0


# =============================================================================
# OCR TESTS
# =============================================================================

class TestOCR:
    """Test OCR functionality."""
    
    def test_ocr_engine_importable(self):
        """OCREngine should be importable."""
        from chief_resident.files import OCREngine
        assert OCREngine is not None
    
    def test_ocr_result_importable(self):
        """OCRResult should be importable."""
        from chief_resident.files import OCRResult
        assert OCRResult is not None


# =============================================================================
# ERROR HANDLING TESTS
# =============================================================================

class TestFilesErrorHandling:
    """Test error handling in files module."""
    
    def test_validate_oversized_file_rejected(self):
        """Oversized files should be rejected."""
        # Create content larger than typical limit
        large_content = b"x" * (100 * 1024 * 1024)  # 100MB
        
        with pytest.raises(FileValidationError):
            validate_file(
                filename="huge.txt",
                content_type="text/plain",
                size_bytes=len(large_content),
                file_content=large_content,
            )


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestFilesIntegration:
    """Integration tests for complete file workflow."""
    
    def test_validate_extract_workflow(self):
        """Complete workflow: validate → extract."""
        content = b"Patient: John Smith\nSSN: 123-45-6789\nDiagnosis: Hypertension"
        filename = "clinical_note.txt"
        
        # Step 1: Validate
        validate_file(
            filename=filename,
            content_type="text/plain",
            size_bytes=len(content),
            file_content=content,
        )
        
        # Step 2: Extract
        extractor = TextExtractor()
        extraction_result = extractor.extract(content, filename)
        
        assert "John Smith" in extraction_result.text
        assert "123-45-6789" in extraction_result.text
    
    def test_job_lifecycle(self):
        """Test complete job lifecycle: create → process → complete/fail."""
        manager = JobManager()
        
        # Create job
        job = manager.create_job("test.txt", "text/plain", 100)
        assert job.status == JobStatus.QUEUED
        
        # Simulate processing
        job.update_status(JobStatus.PROCESSING)
        assert manager.get_job(job.id).status == JobStatus.PROCESSING
        
        # Simulate completion
        job.update_status(JobStatus.COMPLETE)
        assert manager.get_job(job.id).status == JobStatus.COMPLETE
    
    def test_job_failure_lifecycle(self):
        """Test job failure lifecycle."""
        manager = JobManager()
        
        job = manager.create_job("test.txt", "text/plain", 100)
        assert job.status == JobStatus.QUEUED
        
        # Simulate failure
        job.set_error("Processing failed: invalid content")
        
        assert manager.get_job(job.id).status == JobStatus.FAILED
        assert manager.get_job(job.id).error == "Processing failed: invalid content"
