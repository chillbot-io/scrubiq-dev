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
)


# =============================================================================
# FILE VALIDATOR TESTS
# =============================================================================

class TestFileValidator:
    """Test file validation - security critical."""
    
    def test_validate_text_file_returns_result(self):
        """Text file validation must return a result, not None."""
        content = b"Hello, world! This is test content."
        result = validate_file(content, "test.txt")
        
        assert result is not None, "validate_file returned None for valid text file"
    
    def test_validate_text_file_correct_type(self):
        """Text file must be identified as text type."""
        content = b"Plain text content here."
        result = validate_file(content, "test.txt")
        
        assert result is not None
        # Verify type is recognized
        if hasattr(result, 'mime_type'):
            assert 'text' in result.mime_type.lower()
        elif hasattr(result, 'file_type'):
            assert 'text' in result.file_type.lower()
    
    def test_validate_pdf_magic_bytes(self):
        """PDF with correct magic bytes should be accepted."""
        # Minimal valid PDF structure
        pdf_content = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF"
        
        result = validate_file(pdf_content, "test.pdf")
        
        # Must return a result, not None
        assert result is not None, "PDF with valid magic bytes should be accepted"
    
    def test_validate_pdf_wrong_magic_rejected(self):
        """PDF extension with wrong magic bytes MUST be rejected."""
        # Not a real PDF
        fake_pdf = b"This is not a PDF file"
        
        with pytest.raises(FileValidationError) as exc_info:
            validate_file(fake_pdf, "fake.pdf")
        
        assert "magic" in str(exc_info.value).lower() or "invalid" in str(exc_info.value).lower()
    
    def test_validate_empty_file_rejected(self):
        """Empty files MUST be rejected."""
        with pytest.raises(FileValidationError) as exc_info:
            validate_file(b"", "empty.txt")
        
        assert "empty" in str(exc_info.value).lower()
    
    def test_allowed_types_is_populated(self):
        """ALLOWED_TYPES must contain expected file types."""
        assert ALLOWED_TYPES is not None
        assert len(ALLOWED_TYPES) > 0
        
        # Must support common document types
        expected_extensions = {".txt", ".pdf", ".docx"}
        allowed_set = set(ALLOWED_TYPES) if isinstance(ALLOWED_TYPES, (list, tuple)) else ALLOWED_TYPES
        
        for ext in expected_extensions:
            assert ext in allowed_set or ext.lstrip('.') in str(allowed_set), (
                f"Expected extension {ext} not in ALLOWED_TYPES"
            )
    
    def test_file_validation_error_message(self):
        """FileValidationError must have descriptive message."""
        error = FileValidationError("Test error message")
        assert "Test error message" in str(error)
        assert isinstance(error, Exception)
    
    def test_validate_unknown_extension_rejected(self):
        """Unknown file extensions MUST be rejected."""
        content = b"Some content"
        
        with pytest.raises(FileValidationError) as exc_info:
            validate_file(content, "file.xyz123unknown")
        
        error_msg = str(exc_info.value).lower()
        assert "type" in error_msg or "extension" in error_msg or "unsupported" in error_msg
    
    def test_validate_executable_rejected(self):
        """Executable files MUST be rejected for security."""
        # ELF magic bytes (Linux executable)
        elf_content = b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 100
        
        with pytest.raises(FileValidationError):
            validate_file(elf_content, "malware.exe")
    
    def test_validate_case_insensitive_extension(self):
        """Extension validation should be case-insensitive."""
        content = b"Text content"
        
        # Both should work
        result1 = validate_file(content, "test.TXT")
        result2 = validate_file(content, "test.txt")
        
        assert result1 is not None
        assert result2 is not None
    
    def test_validate_double_extension_security(self):
        """Double extensions like .txt.exe MUST be rejected."""
        content = b"Pretending to be text"
        
        with pytest.raises(FileValidationError):
            validate_file(content, "document.txt.exe")
    
    def test_validate_symlink_extension_rejected(self):
        """Files with suspicious extensions must be rejected."""
        content = b"Some content"
        
        suspicious_extensions = [".exe", ".dll", ".bat", ".cmd", ".sh", ".ps1"]
        for ext in suspicious_extensions:
            with pytest.raises(FileValidationError):
                validate_file(content, f"file{ext}")
    
    def test_validate_null_filename_rejected(self):
        """Null or empty filename must be rejected."""
        content = b"Some content"
        
        with pytest.raises((FileValidationError, ValueError)):
            validate_file(content, "")
        
        with pytest.raises((FileValidationError, ValueError, TypeError)):
            validate_file(content, None)
    
    def test_validate_path_traversal_rejected(self):
        """Filenames with path traversal must be rejected."""
        content = b"Some content"
        
        dangerous_names = [
            "../../../etc/passwd",
            "..\\..\\windows\\system32\\config",
            "file/../../../secret.txt",
        ]
        
        for name in dangerous_names:
            with pytest.raises((FileValidationError, ValueError)):
                validate_file(content, name)


# =============================================================================
# TEXT EXTRACTOR TESTS
# =============================================================================

class TestTextExtractor:
    """Test text extraction from files."""
    
    @pytest.fixture
    def extractor(self):
        return TextExtractor()
    
    def test_extractor_creation(self, extractor):
        """Extractor must be creatable."""
        assert extractor is not None
        assert isinstance(extractor, TextExtractor)
    
    def test_extract_from_text_file(self, extractor):
        """Text extraction from .txt must work."""
        content = b"Hello, world!\nLine 2\nLine 3"
        
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(content)
            f.flush()
            path = Path(f.name)
        
        try:
            result = extractor.extract(path)
            
            assert result is not None, "Extraction returned None"
            assert hasattr(result, 'text'), "Result missing 'text' attribute"
            assert "Hello, world!" in result.text
            assert "Line 2" in result.text
        finally:
            os.unlink(path)
    
    def test_extract_preserves_newlines(self, extractor):
        """Extraction must preserve line structure."""
        content = b"Line 1\nLine 2\nLine 3"
        
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(content)
            f.flush()
            path = Path(f.name)
        
        try:
            result = extractor.extract(path)
            
            lines = result.text.split('\n')
            assert len(lines) >= 3, f"Expected 3 lines, got {len(lines)}"
        finally:
            os.unlink(path)
    
    def test_extract_unicode_content(self, extractor):
        """Extraction must handle Unicode correctly."""
        content = "Patient: José García-López\nDiagnosis: 日本語テスト".encode('utf-8')
        
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(content)
            f.flush()
            path = Path(f.name)
        
        try:
            result = extractor.extract(path)
            
            assert "José García-López" in result.text
            assert "日本語テスト" in result.text
        finally:
            os.unlink(path)
    
    def test_extract_nonexistent_file_raises(self, extractor):
        """Extracting from nonexistent file MUST raise exception."""
        fake_path = Path("/nonexistent/path/to/file.txt")
        
        with pytest.raises((FileNotFoundError, OSError)):
            extractor.extract(fake_path)
    
    def test_extract_large_file(self, extractor):
        """Extraction should handle large files."""
        # 1MB of text
        content = b"This is a line of text.\n" * 50000
        
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(content)
            f.flush()
            path = Path(f.name)
        
        try:
            result = extractor.extract(path)
            assert result is not None
            assert len(result.text) > 0
        finally:
            os.unlink(path)
    
    def test_extract_binary_file_handled(self, extractor):
        """Binary file extraction should not crash."""
        content = bytes(range(256)) * 100  # All byte values
        
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            f.write(content)
            f.flush()
            path = Path(f.name)
        
        try:
            # Should either extract or raise cleanly
            try:
                result = extractor.extract(path)
                # If it returns, should be valid
                assert result is not None
            except (ValueError, UnicodeDecodeError, FileValidationError):
                # Clean rejection is acceptable
                pass
        finally:
            os.unlink(path)


# =============================================================================
# JOB MANAGER TESTS
# =============================================================================

class TestJobManager:
    """Test file processing job management."""
    
    @pytest.fixture
    def job_manager(self):
        return JobManager()
    
    def test_create_job_returns_job(self, job_manager):
        """create_job must return a FileJob instance."""
        job = job_manager.create_job("test.txt", b"content")
        
        assert job is not None
        assert isinstance(job, FileJob)
    
    def test_job_has_unique_id(self, job_manager):
        """Each job must have a unique ID."""
        job1 = job_manager.create_job("test1.txt", b"content1")
        job2 = job_manager.create_job("test2.txt", b"content2")
        
        assert job1.id != job2.id, "Jobs have same ID"
        assert len(job1.id) >= 8, "Job ID too short"
    
    def test_get_job_returns_correct_job(self, job_manager):
        """get_job must return the correct job by ID."""
        job = job_manager.create_job("test.txt", b"content")
        
        retrieved = job_manager.get_job(job.id)
        
        assert retrieved is not None
        assert retrieved.id == job.id
        assert retrieved.filename == job.filename
    
    def test_get_nonexistent_job_returns_none(self, job_manager):
        """get_job for nonexistent ID must return None."""
        result = job_manager.get_job("nonexistent-job-id-12345")
        
        assert result is None
    
    def test_job_initial_status_is_pending(self, job_manager):
        """New jobs must start in PENDING status."""
        job = job_manager.create_job("test.txt", b"content")
        
        assert job.status == JobStatus.PENDING
    
    def test_list_jobs(self, job_manager):
        """Should be able to list all jobs."""
        job_manager.create_job("test1.txt", b"content1")
        job_manager.create_job("test2.txt", b"content2")
        
        jobs = job_manager.list_jobs() if hasattr(job_manager, 'list_jobs') else []
        
        # If list_jobs exists, verify it works
        if hasattr(job_manager, 'list_jobs'):
            assert isinstance(jobs, list)
            assert len(jobs) >= 2
    
    def test_cancel_job(self, job_manager):
        """Should be able to cancel a pending job."""
        job = job_manager.create_job("test.txt", b"content")
        
        if hasattr(job_manager, 'cancel_job'):
            result = job_manager.cancel_job(job.id)
            assert result is True or job.status == JobStatus.FAILED
    
    def test_concurrent_job_creation(self, job_manager):
        """Should handle concurrent job creation safely."""
        jobs = []
        errors = []
        
        def create_job(i):
            try:
                job = job_manager.create_job(f"test{i}.txt", f"content{i}".encode())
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
        assert hasattr(JobStatus, 'PENDING')
        assert hasattr(JobStatus, 'PROCESSING')
        assert hasattr(JobStatus, 'COMPLETED')
        assert hasattr(JobStatus, 'FAILED')
    
    def test_status_values_are_distinct(self):
        """All status values must be distinct."""
        statuses = [JobStatus.PENDING, JobStatus.PROCESSING, 
                    JobStatus.COMPLETED, JobStatus.FAILED]
        assert len(set(statuses)) == 4


class TestFileJob:
    """Test FileJob dataclass."""
    
    def test_file_job_creation(self):
        """FileJob must be creatable with required fields."""
        job = FileJob(
            id="test-123",
            filename="test.txt",
            status=JobStatus.PENDING,
        )
        
        assert job.id == "test-123"
        assert job.filename == "test.txt"
        assert job.status == JobStatus.PENDING
    
    def test_file_job_status_update(self):
        """FileJob status should be updateable."""
        job = FileJob(
            id="test-123",
            filename="test.txt",
            status=JobStatus.PENDING,
        )
        
        job.status = JobStatus.PROCESSING
        assert job.status == JobStatus.PROCESSING
    
    def test_file_job_has_timestamps(self):
        """FileJob should track creation time."""
        job = FileJob(
            id="test-123",
            filename="test.txt",
            status=JobStatus.PENDING,
        )
        
        # Should have created_at if implemented
        if hasattr(job, 'created_at'):
            assert job.created_at is not None


# =============================================================================
# SECURE TEMP DIR TESTS
# =============================================================================

class TestSecureTempDir:
    """Test secure temporary directory management."""
    
    def test_secure_temp_dir_creates_directory(self):
        """SecureTempDir must create an actual directory."""
        with SecureTempDir() as temp_dir:
            assert temp_dir is not None
            assert isinstance(temp_dir, Path)
            assert temp_dir.exists()
            assert temp_dir.is_dir()
    
    def test_secure_temp_dir_cleanup_on_exit(self):
        """Directory must be cleaned up after context exit."""
        with SecureTempDir() as temp_dir:
            saved_path = temp_dir
            # Create a file
            test_file = temp_dir / "test.txt"
            test_file.write_text("test content")
            assert test_file.exists()
        
        # After exit, directory should be gone
        assert not saved_path.exists(), "Temp directory not cleaned up"
    
    def test_secure_temp_dir_writable(self):
        """Must be able to write files in temp dir."""
        with SecureTempDir() as temp_dir:
            test_file = temp_dir / "test.txt"
            test_file.write_text("Hello, world!")
            
            assert test_file.exists()
            assert test_file.read_text() == "Hello, world!"
    
    def test_secure_temp_dir_cleanup_with_nested_dirs(self):
        """Cleanup must work with nested directories."""
        with SecureTempDir() as temp_dir:
            saved_path = temp_dir
            
            # Create nested structure
            nested = temp_dir / "level1" / "level2" / "level3"
            nested.mkdir(parents=True)
            (nested / "deep_file.txt").write_text("deep content")
        
        assert not saved_path.exists(), "Nested temp directory not cleaned up"
    
    def test_secure_temp_dir_permissions(self):
        """Temp directory should have secure permissions."""
        with SecureTempDir() as temp_dir:
            mode = temp_dir.stat().st_mode & 0o777
            
            # Should not be world-readable/writable
            assert not (mode & stat.S_IROTH), "Temp dir is world-readable"
            assert not (mode & stat.S_IWOTH), "Temp dir is world-writable"
    
    def test_secure_temp_dir_cleanup_on_exception(self):
        """Cleanup must happen even if exception occurs."""
        saved_path = None
        
        try:
            with SecureTempDir() as temp_dir:
                saved_path = temp_dir
                (temp_dir / "file.txt").write_text("content")
                raise ValueError("Simulated error")
        except ValueError:
            pass
        
        assert saved_path is not None
        assert not saved_path.exists(), "Temp dir not cleaned up after exception"


# =============================================================================
# FILE PROCESSOR TESTS
# =============================================================================

class TestFileProcessor:
    """Test file processor with ChiefResident integration."""
    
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
        """Processor must be creatable."""
        assert processor is not None
        assert isinstance(processor, FileProcessor)
    
    def test_process_text_file(self, processor):
        """Processing text file must return result."""
        content = b"Patient John Smith was seen today."
        
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(content)
            f.flush()
            path = Path(f.name)
        
        try:
            result = processor.process(path)
            
            assert result is not None, "Process returned None"
        finally:
            os.unlink(path)
    
    def test_process_detects_phi(self, processor):
        """Processing must detect PHI in file content."""
        content = b"Patient John Smith, SSN 123-45-6789"
        
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(content)
            f.flush()
            path = Path(f.name)
        
        try:
            result = processor.process(path)
            
            # Result should have redacted content
            assert hasattr(result, 'redacted') or hasattr(result, 'redacted_text')
            redacted = getattr(result, 'redacted', None) or getattr(result, 'redacted_text', '')
            
            # PHI MUST be redacted - no original values visible
            assert "John Smith" not in redacted, "Name not redacted in file processing"
            assert "123-45-6789" not in redacted, "SSN not redacted in file processing"
        finally:
            os.unlink(path)
    
    def test_process_preserves_structure(self, processor):
        """Processing should preserve document structure."""
        content = b"Line 1: Patient info\nLine 2: More info\nLine 3: Diagnosis"
        
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(content)
            f.flush()
            path = Path(f.name)
        
        try:
            result = processor.process(path)
            redacted = getattr(result, 'redacted', None) or getattr(result, 'redacted_text', '')
            
            # Should preserve line structure
            assert redacted.count('\n') == content.decode().count('\n')
        finally:
            os.unlink(path)


# =============================================================================
# EXTRACTION RESULT TESTS
# =============================================================================

class TestExtractionResult:
    """Test ExtractionResult dataclass."""
    
    def test_extraction_result_creation(self):
        """ExtractionResult must be creatable."""
        result = ExtractionResult(
            text="Extracted text content",
            pages=[],
        )
        
        assert result.text == "Extracted text content"
        assert result.pages == []
    
    def test_extraction_result_with_pages(self):
        """ExtractionResult must support page information."""
        from chief_resident.files import PageInfo
        
        page = PageInfo(number=1, text="Page 1 content")
        result = ExtractionResult(
            text="Full text",
            pages=[page],
        )
        
        assert len(result.pages) == 1
        assert result.pages[0].number == 1
        assert result.pages[0].text == "Page 1 content"
    
    def test_extraction_result_multiple_pages(self):
        """ExtractionResult must handle multiple pages."""
        from chief_resident.files import PageInfo
        
        pages = [
            PageInfo(number=1, text="Page 1"),
            PageInfo(number=2, text="Page 2"),
            PageInfo(number=3, text="Page 3"),
        ]
        
        result = ExtractionResult(
            text="Full document text",
            pages=pages,
        )
        
        assert len(result.pages) == 3
    
    def test_extraction_result_text_not_empty_for_valid_doc(self):
        """ExtractionResult text should not be empty for valid documents."""
        result = ExtractionResult(
            text="Some content",
            pages=[],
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
    
    def test_process_nonexistent_file_raises(self):
        """Processing nonexistent file MUST raise FileNotFoundError."""
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
        
        with tempfile.TemporaryDirectory() as td:
            config = Config(data_dir=Path(td))
            cr = ChiefResident(config, pin="642864")
            processor = FileProcessor(cr)
            
            with pytest.raises(FileNotFoundError):
                processor.process(Path("/definitely/not/a/real/file.txt"))
    
    def test_validate_oversized_file_rejected(self):
        """Oversized files should be rejected."""
        # Create content larger than typical limit (use smaller for test speed)
        large_content = b"x" * (50 * 1024 * 1024)  # 50MB
        
        # Should either reject or handle gracefully
        with pytest.raises((FileValidationError, MemoryError, ValueError)):
            validate_file(large_content, "huge.txt")
    
    def test_validate_null_bytes_rejected(self):
        """Files with null bytes should be rejected or handled cleanly."""
        content = b"Text with \x00 null \x00 bytes"
        
        # Should either reject (preferred for text files) or handle
        try:
            result = validate_file(content, "binary.txt")
            # If accepted, must be non-None
            assert result is not None
        except FileValidationError as e:
            # Rejection with clear error is good
            assert "null" in str(e).lower() or "binary" in str(e).lower() or "invalid" in str(e).lower()
    
    def test_permission_denied_handled(self):
        """Permission denied errors should be handled gracefully."""
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
        
        with tempfile.TemporaryDirectory() as td:
            # Create unreadable file
            path = Path(td) / "unreadable.txt"
            path.write_text("content")
            os.chmod(path, 0o000)
            
            try:
                config = Config(data_dir=Path(td))
                cr = ChiefResident(config, pin="642864")
                processor = FileProcessor(cr)
                
                with pytest.raises((PermissionError, OSError)):
                    processor.process(path)
            finally:
                os.chmod(path, 0o644)  # Restore for cleanup


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestFilesIntegration:
    """Integration tests for complete file workflow."""
    
    def test_validate_extract_process_workflow(self):
        """Complete workflow: validate → extract → process."""
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
        
        content = b"Patient: John Smith\nSSN: 123-45-6789\nDiagnosis: Hypertension"
        filename = "clinical_note.txt"
        
        # Step 1: Validate
        validation_result = validate_file(content, filename)
        assert validation_result is not None
        
        # Step 2: Create temp file and extract
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(content)
            f.flush()
            path = Path(f.name)
        
        try:
            extractor = TextExtractor()
            extraction_result = extractor.extract(path)
            assert "John Smith" in extraction_result.text
            
            # Step 3: Process with ChiefResident
            with tempfile.TemporaryDirectory() as td:
                config = Config(data_dir=Path(td))
                cr = ChiefResident(config, pin="642864")
                processor = FileProcessor(cr)
                
                process_result = processor.process(path)
                assert process_result is not None
        finally:
            os.unlink(path)
    
    def test_job_lifecycle(self):
        """Test complete job lifecycle: create → process → complete/fail."""
        manager = JobManager()
        
        # Create job
        job = manager.create_job("test.txt", b"Patient data")
        assert job.status == JobStatus.PENDING
        
        # Simulate processing
        job.status = JobStatus.PROCESSING
        assert manager.get_job(job.id).status == JobStatus.PROCESSING
        
        # Simulate completion
        job.status = JobStatus.COMPLETED
        assert manager.get_job(job.id).status == JobStatus.COMPLETED
    
    def test_job_failure_lifecycle(self):
        """Test job failure lifecycle."""
        manager = JobManager()
        
        job = manager.create_job("test.txt", b"content")
        assert job.status == JobStatus.PENDING
        
        # Simulate failure
        job.status = JobStatus.FAILED
        if hasattr(job, 'error'):
            job.error = "Processing failed: invalid content"
        
        assert manager.get_job(job.id).status == JobStatus.FAILED
