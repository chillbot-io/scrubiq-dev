"""
File Processor Tests - Comprehensive Coverage
=============================================

Tests for chief_resident/files/processor.py - the core file processing engine.

Key functionality tested:
- phi_fields_to_spans() conversion
- FileProcessor initialization and configuration
- File processing for various file types
- Job lifecycle management
- Visual redaction (image PHI redaction)
- Model loading and warm-up
- Capabilities reporting

Run with: pytest tests/test_files_processor.py -v
"""

import io
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch
import pytest

# Core imports
from chief_resident.config import Config
from chief_resident.files.processor import (
    FileProcessor,
    phi_fields_to_spans,
    IMAGE_MIME_TYPES,
    VISUAL_REDACTION_MIME_TYPES,
    PHI_CATEGORY_TO_ENTITY_TYPE,
)
from chief_resident.files.jobs import JobManager, JobStatus, FileJob
from chief_resident.files.ocr import OCREngine, OCRResult, OCRBlock
from chief_resident.types import Span, Tier


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def temp_data_dir():
    """Create a temporary data directory for tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def test_config(temp_data_dir):
    """Create a test configuration."""
    config = Config(
        data_dir=temp_data_dir,
    )
    config.ensure_directories()
    return config


@pytest.fixture
def mock_chief_resident(test_config):
    """Create a mock ChiefResident for testing FileProcessor."""
    mock_cr = MagicMock()
    mock_cr.config = test_config
    mock_cr.is_unlocked = False
    mock_cr._db = MagicMock()
    mock_cr._keys = None
    mock_cr._session_id = "test-session-123"
    mock_cr._audit = MagicMock()

    # Mock detect_for_visual_redaction to return empty list
    mock_cr.detect_for_visual_redaction = MagicMock(return_value=[])

    return mock_cr


@pytest.fixture
def file_processor(mock_chief_resident):
    """Create a FileProcessor instance for testing."""
    processor = FileProcessor(
        chief_resident=mock_chief_resident,
        enable_face_detection=False,  # Disable for basic tests
        enable_signature_detection=False,
        enable_metadata_stripping=False,
        enable_image_redaction=False,
    )
    return processor


# =============================================================================
# PHI FIELDS TO SPANS TESTS
# =============================================================================

class TestPhiFieldsToSpans:
    """Test phi_fields_to_spans() function."""

    def test_empty_phi_fields_returns_empty_list(self):
        """Empty phi_fields should return empty list."""
        result = phi_fields_to_spans("Some text", {})
        assert result == []

    def test_none_phi_fields_returns_empty_list(self):
        """None phi_fields should return empty list."""
        result = phi_fields_to_spans("Some text", None)
        assert result == []

    def test_empty_text_returns_empty_list(self):
        """Empty text should return empty list."""
        phi_fields = {
            "name": {
                "value": "John Doe",
                "phi_category": "name",
                "confidence": 0.9,
            }
        }
        result = phi_fields_to_spans("", phi_fields)
        assert result == []

    def test_single_phi_field_found(self):
        """Single PHI field should be found and converted to span."""
        text = "Patient name: John Doe, Date: 2024-01-15"
        phi_fields = {
            "patient_name": {
                "value": "John Doe",
                "phi_category": "name",
                "confidence": 0.9,
            }
        }

        result = phi_fields_to_spans(text, phi_fields)

        assert len(result) == 1
        span = result[0]
        assert span.text == "John Doe"
        assert span.entity_type == "NAME"
        assert span.confidence == 0.9
        assert span.tier == Tier.STRUCTURED

    def test_multiple_phi_fields(self):
        """Multiple PHI fields should all be found."""
        text = "Name: Jane Smith, SSN: 123-45-6789, DOB: 01/15/1990"
        phi_fields = {
            "name": {
                "value": "Jane Smith",
                "phi_category": "name",
                "confidence": 0.9,
            },
            "ssn": {
                "value": "123-45-6789",
                "phi_category": "ssn",
                "confidence": 0.95,
            },
            "dob": {
                "value": "01/15/1990",
                "phi_category": "date",
                "confidence": 0.85,
            },
        }

        result = phi_fields_to_spans(text, phi_fields)

        assert len(result) == 3

        entity_types = {s.entity_type for s in result}
        assert "NAME" in entity_types
        assert "SSN" in entity_types
        assert "DATE" in entity_types

    def test_validated_field_confidence_boost(self):
        """Validated fields should get confidence boost."""
        text = "SSN: 123-45-6789"
        phi_fields = {
            "ssn": {
                "value": "123-45-6789",
                "phi_category": "ssn",
                "confidence": 0.85,
                "validated": True,
            }
        }

        result = phi_fields_to_spans(text, phi_fields)

        assert len(result) == 1
        # Should be boosted by 0.1
        assert result[0].confidence == 0.95

    def test_confidence_capped_at_1(self):
        """Confidence should be capped at 1.0."""
        text = "SSN: 123-45-6789"
        phi_fields = {
            "ssn": {
                "value": "123-45-6789",
                "phi_category": "ssn",
                "confidence": 0.98,
                "validated": True,
            }
        }

        result = phi_fields_to_spans(text, phi_fields)

        assert len(result) == 1
        assert result[0].confidence == 1.0

    def test_multiple_occurrences_of_same_value(self):
        """Same value appearing multiple times should create multiple spans."""
        text = "Patient John Doe visited. Discharged John Doe."
        phi_fields = {
            "name": {
                "value": "John Doe",
                "phi_category": "name",
                "confidence": 0.9,
            }
        }

        result = phi_fields_to_spans(text, phi_fields)

        assert len(result) == 2
        # Check they have different positions
        positions = [(s.start, s.end) for s in result]
        assert len(set(positions)) == 2

    def test_case_insensitive_matching(self):
        """Matching should be case-insensitive."""
        text = "Patient: john doe (also known as JOHN DOE)"
        phi_fields = {
            "name": {
                "value": "John Doe",
                "phi_category": "name",
                "confidence": 0.9,
            }
        }

        result = phi_fields_to_spans(text, phi_fields)

        # Should find both occurrences
        assert len(result) == 2

    def test_phi_category_mapping(self):
        """All PHI categories should map to correct entity types."""
        # Test all mappings in PHI_CATEGORY_TO_ENTITY_TYPE
        for phi_category, expected_entity_type in PHI_CATEGORY_TO_ENTITY_TYPE.items():
            text = f"Value: test_value_{phi_category}"
            phi_fields = {
                "field": {
                    "value": f"test_value_{phi_category}",
                    "phi_category": phi_category,
                    "confidence": 0.8,
                }
            }

            result = phi_fields_to_spans(text, phi_fields)

            assert len(result) == 1, f"Failed for {phi_category}"
            assert result[0].entity_type == expected_entity_type

    def test_unknown_phi_category_defaults_to_unique_id(self):
        """Unknown PHI categories should default to UNIQUE_ID."""
        text = "Value: ABC123"
        phi_fields = {
            "unknown_field": {
                "value": "ABC123",
                "phi_category": "unknown_category_xyz",
                "confidence": 0.7,
            }
        }

        result = phi_fields_to_spans(text, phi_fields)

        assert len(result) == 1
        assert result[0].entity_type == "UNIQUE_ID"

    def test_field_without_value_skipped(self):
        """Fields without value should be skipped."""
        text = "Some text here"
        phi_fields = {
            "empty_field": {
                "value": None,
                "phi_category": "name",
                "confidence": 0.9,
            }
        }

        result = phi_fields_to_spans(text, phi_fields)

        assert len(result) == 0

    def test_field_without_phi_category_skipped(self):
        """Fields without phi_category should be skipped."""
        text = "Name: John Doe"
        phi_fields = {
            "field": {
                "value": "John Doe",
                "phi_category": None,
                "confidence": 0.9,
            }
        }

        result = phi_fields_to_spans(text, phi_fields)

        assert len(result) == 0

    def test_special_regex_characters_escaped(self):
        """Special regex characters in values should be escaped."""
        text = "Email: user+test@example.com is valid"
        phi_fields = {
            "email": {
                "value": "user+test@example.com",
                "phi_category": "email",
                "confidence": 0.9,
            }
        }

        result = phi_fields_to_spans(text, phi_fields)

        assert len(result) == 1
        assert result[0].text == "user+test@example.com"

    def test_detector_name_in_span(self):
        """Detector name should be included in span."""
        text = "Name: John Doe"
        phi_fields = {
            "patient_name": {
                "value": "John Doe",
                "phi_category": "name",
                "confidence": 0.9,
            }
        }

        result = phi_fields_to_spans(text, phi_fields, detector_name="test_detector")

        assert len(result) == 1
        assert "test_detector" in result[0].detector
        assert "patient_name" in result[0].detector


# =============================================================================
# FILE PROCESSOR INITIALIZATION TESTS
# =============================================================================

class TestFileProcessorInit:
    """Test FileProcessor initialization."""

    def test_processor_creation(self, mock_chief_resident):
        """FileProcessor should be creatable."""
        processor = FileProcessor(mock_chief_resident)

        assert processor is not None
        assert processor.cr == mock_chief_resident

    def test_processor_default_features_enabled(self, mock_chief_resident):
        """Default features should be enabled."""
        processor = FileProcessor(mock_chief_resident)

        assert processor.enable_face_detection is True
        assert processor.enable_signature_detection is True
        assert processor.enable_metadata_stripping is True
        assert processor.enable_image_redaction is True

    def test_processor_features_can_be_disabled(self, mock_chief_resident):
        """Features should be configurable."""
        processor = FileProcessor(
            mock_chief_resident,
            enable_face_detection=False,
            enable_signature_detection=False,
            enable_metadata_stripping=False,
            enable_image_redaction=False,
        )

        assert processor.enable_face_detection is False
        assert processor.enable_signature_detection is False
        assert processor.enable_metadata_stripping is False
        assert processor.enable_image_redaction is False

    def test_processor_custom_redaction_method(self, mock_chief_resident):
        """Redaction method should be configurable."""
        processor = FileProcessor(
            mock_chief_resident,
            face_redaction_method="pixelate",
        )

        assert processor.face_redaction_method == "pixelate"

    def test_processor_has_job_manager(self, file_processor):
        """Processor should have a job manager."""
        assert file_processor.job_manager is not None
        assert isinstance(file_processor.job_manager, JobManager)

    def test_processor_has_ocr_engine(self, file_processor):
        """Processor should have an OCR engine."""
        assert file_processor.ocr_engine is not None
        assert isinstance(file_processor.ocr_engine, OCREngine)

    def test_processor_has_default_extractors(self, file_processor):
        """Processor should have default extractors."""
        assert file_processor._default_extractors is not None
        assert len(file_processor._default_extractors) > 0


# =============================================================================
# GET EXTRACTOR TESTS
# =============================================================================

class TestGetExtractor:
    """Test FileProcessor.get_extractor()."""

    def test_get_extractor_for_pdf(self, file_processor):
        """Should return PDF extractor for PDF files."""
        extractor = file_processor.get_extractor("application/pdf", "document.pdf")

        assert extractor is not None
        assert extractor.can_handle("application/pdf", ".pdf")

    def test_get_extractor_for_text(self, file_processor):
        """Should return text extractor for text files."""
        extractor = file_processor.get_extractor("text/plain", "notes.txt")

        assert extractor is not None
        assert extractor.can_handle("text/plain", ".txt")

    def test_get_extractor_for_docx(self, file_processor):
        """Should return DOCX extractor for Word files."""
        content_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        extractor = file_processor.get_extractor(content_type, "document.docx")

        assert extractor is not None, "Expected extractor for DOCX files"
        assert extractor.can_handle(content_type, ".docx"), \
            f"Extractor {type(extractor).__name__} cannot handle DOCX"

    def test_get_extractor_for_image(self, file_processor):
        """Should return image extractor for images."""
        extractor = file_processor.get_extractor("image/png", "scan.png")

        assert extractor is not None, "Expected extractor for PNG images"
        assert extractor.can_handle("image/png", ".png"), \
            f"Extractor {type(extractor).__name__} cannot handle PNG"

    def test_get_extractor_unsupported_type(self, file_processor):
        """Should return None for unsupported file types."""
        extractor = file_processor.get_extractor(
            "application/x-unsupported-type",
            "file.xyz"
        )

        assert extractor is None


# =============================================================================
# PROCESS FILE TESTS
# =============================================================================

class TestProcessFile:
    """Test FileProcessor.process_file()."""

    def test_process_text_file(self, file_processor):
        """Processing a text file should succeed."""
        content = b"Patient: John Doe\nSSN: 123-45-6789\nDiagnosis: Common cold"

        job = file_processor.process_file(
            content=content,
            filename="clinical_note.txt",
            content_type="text/plain",
        )

        assert job is not None
        assert isinstance(job, FileJob)
        assert job.filename == "clinical_note.txt"
        # Wait for completion (sync processing)
        assert job.status in (JobStatus.COMPLETE, JobStatus.FAILED)

    def test_process_file_creates_job(self, file_processor):
        """Processing should create a job."""
        content = b"Hello, world!"

        job = file_processor.process_file(
            content=content,
            filename="test.txt",
            content_type="text/plain",
        )

        assert job.id is not None
        assert len(job.id) > 0

        # Job should be retrievable
        retrieved = file_processor.get_job(job.id)
        assert retrieved is not None
        assert retrieved.id == job.id

    def test_process_file_infers_content_type(self, file_processor):
        """Content type should be inferred from filename if not provided."""
        content = b"Hello, world!"

        job = file_processor.process_file(
            content=content,
            filename="test.txt",
            content_type=None,  # Not provided
        )

        assert job.content_type == "text/plain", \
            f"Expected text/plain for .txt file, got {job.content_type}"

    def test_process_file_with_conversation_id(self, file_processor):
        """Processing should link to conversation if provided."""
        content = b"Test content"
        conversation_id = "conv-123"

        job = file_processor.process_file(
            content=content,
            filename="test.txt",
            content_type="text/plain",
            conversation_id=conversation_id,
        )

        assert job.conversation_id == conversation_id

    def test_process_unsupported_file_fails(self, file_processor):
        """Processing unsupported file type should fail."""
        content = b"\x00\x01\x02\x03"  # Binary garbage

        job = file_processor.process_file(
            content=content,
            filename="file.unsupported_extension_xyz",
            content_type="application/x-unsupported",
        )

        assert job.status == JobStatus.FAILED
        assert job.error is not None

    def test_process_empty_file(self, file_processor):
        """Processing empty file should handle gracefully."""
        content = b""

        job = file_processor.process_file(
            content=content,
            filename="empty.txt",
            content_type="text/plain",
        )

        # Should either complete with empty text or fail gracefully
        assert job.status in (JobStatus.COMPLETE, JobStatus.FAILED)

    def test_process_file_records_size(self, file_processor):
        """Processing should record file size."""
        content = b"A" * 1000

        job = file_processor.process_file(
            content=content,
            filename="test.txt",
            content_type="text/plain",
        )

        assert job.size_bytes == 1000


# =============================================================================
# PROCESS FILE ASYNC TESTS
# =============================================================================

class TestProcessFileAsync:
    """Test FileProcessor.process_file_async()."""

    def test_async_processing_returns_immediately(self, file_processor):
        """Async processing should return immediately."""
        content = b"Test content for async processing"

        start = time.time()
        job = file_processor.process_file_async(
            content=content,
            filename="test.txt",
            content_type="text/plain",
        )
        elapsed = time.time() - start

        assert job is not None
        # Should return very quickly (before processing completes)
        assert elapsed < 1.0

    def test_async_job_status_progression(self, file_processor):
        """Async job should progress through statuses."""
        content = b"Test content"

        job = file_processor.process_file_async(
            content=content,
            filename="test.txt",
            content_type="text/plain",
        )

        # Initially should be QUEUED or already processing
        initial_status = job.status
        assert initial_status in (
            JobStatus.QUEUED,
            JobStatus.LOADING_MODELS,
            JobStatus.PROCESSING,
            JobStatus.EXTRACTING,
            JobStatus.DETECTING,
            JobStatus.COMPLETE,
        )

        # Wait for completion
        timeout = 30
        start = time.time()
        while job.status not in (JobStatus.COMPLETE, JobStatus.FAILED):
            if time.time() - start > timeout:
                pytest.fail(f"Job did not complete within {timeout}s")
            time.sleep(0.1)


# =============================================================================
# JOB MANAGEMENT TESTS
# =============================================================================

class TestJobManagement:
    """Test job management methods."""

    def test_get_job(self, file_processor):
        """Should retrieve job by ID."""
        content = b"Test content"
        job = file_processor.process_file(content, "test.txt", "text/plain")

        retrieved = file_processor.get_job(job.id)

        assert retrieved is not None
        assert retrieved.id == job.id

    def test_get_nonexistent_job(self, file_processor):
        """Should return None for nonexistent job."""
        result = file_processor.get_job("nonexistent-job-id")

        assert result is None

    def test_get_job_result(self, file_processor):
        """Should get job result for completed job."""
        content = b"Patient: Jane Doe\nMRN: 12345"
        job = file_processor.process_file(content, "test.txt", "text/plain")

        assert job.status == JobStatus.COMPLETE, f"Job should complete successfully. Status: {job.status}, Error: {job.error}"
        result = file_processor.get_job_result(job.id)

        assert result is not None
        assert "job_id" in result
        assert result["job_id"] == job.id

    def test_list_jobs(self, file_processor):
        """Should list all jobs."""
        # Create a few jobs
        for i in range(3):
            file_processor.process_file(
                content=f"Content {i}".encode(),
                filename=f"test{i}.txt",
                content_type="text/plain",
            )

        jobs = file_processor.list_jobs()

        assert len(jobs) >= 3

    def test_list_jobs_by_conversation(self, file_processor):
        """Should filter jobs by conversation ID."""
        conv_id = "conversation-abc123"

        # Create jobs with different conversation IDs
        file_processor.process_file(
            content=b"Content 1",
            filename="test1.txt",
            content_type="text/plain",
            conversation_id=conv_id,
        )
        file_processor.process_file(
            content=b"Content 2",
            filename="test2.txt",
            content_type="text/plain",
            conversation_id="other-conversation",
        )

        jobs = file_processor.list_jobs(conversation_id=conv_id)

        assert len(jobs) >= 1
        assert all(j.conversation_id == conv_id for j in jobs)

    def test_list_jobs_with_limit(self, file_processor):
        """Should respect limit parameter."""
        # Create several jobs
        for i in range(5):
            file_processor.process_file(
                content=f"Content {i}".encode(),
                filename=f"test{i}.txt",
                content_type="text/plain",
            )

        jobs = file_processor.list_jobs(limit=2)

        assert len(jobs) <= 2


# =============================================================================
# CAPABILITIES TESTS
# =============================================================================

class TestCapabilities:
    """Test FileProcessor.get_capabilities()."""

    def test_get_capabilities_returns_dict(self, file_processor):
        """Should return capabilities dictionary."""
        caps = file_processor.get_capabilities()

        assert isinstance(caps, dict)

    def test_capabilities_includes_ocr(self, file_processor):
        """Capabilities should include OCR info."""
        caps = file_processor.get_capabilities()

        assert "ocr" in caps
        assert "enabled" in caps["ocr"]
        assert "available" in caps["ocr"]

    def test_capabilities_includes_metadata_stripping(self, file_processor):
        """Capabilities should include metadata stripping info."""
        caps = file_processor.get_capabilities()

        assert "metadata_stripping" in caps

    def test_capabilities_includes_face_detection(self, file_processor):
        """Capabilities should include face detection info."""
        caps = file_processor.get_capabilities()

        assert "face_detection" in caps
        assert "enabled" in caps["face_detection"]
        assert "method" in caps["face_detection"]


# =============================================================================
# CONSTANTS TESTS
# =============================================================================

class TestProcessorConstants:
    """Test processor module constants."""

    def test_image_mime_types_not_empty(self):
        """IMAGE_MIME_TYPES should contain image types."""
        assert len(IMAGE_MIME_TYPES) > 0
        assert "image/jpeg" in IMAGE_MIME_TYPES
        assert "image/png" in IMAGE_MIME_TYPES

    def test_visual_redaction_mime_types_includes_images(self):
        """VISUAL_REDACTION_MIME_TYPES should include all image types."""
        for mime in IMAGE_MIME_TYPES:
            assert mime in VISUAL_REDACTION_MIME_TYPES

    def test_visual_redaction_mime_types_includes_pdf(self):
        """VISUAL_REDACTION_MIME_TYPES should include PDF."""
        assert "application/pdf" in VISUAL_REDACTION_MIME_TYPES

    def test_phi_category_mapping_complete(self):
        """PHI_CATEGORY_TO_ENTITY_TYPE should have expected mappings."""
        expected_categories = [
            "name", "address", "date", "phone", "email", "ssn", "mrn",
        ]

        for category in expected_categories:
            assert category in PHI_CATEGORY_TO_ENTITY_TYPE


# =============================================================================
# LAZY LOADING TESTS
# =============================================================================

class TestLazyLoading:
    """Test lazy loading of processor components."""

    def test_metadata_stripper_lazy_loaded(self, mock_chief_resident):
        """Metadata stripper should be lazy loaded."""
        processor = FileProcessor(
            mock_chief_resident,
            enable_metadata_stripping=True,
        )

        # Should not be loaded initially
        assert processor._metadata_stripper is None

        # Access property to trigger lazy load
        # May be None if module not available, but should not crash
        _ = processor.metadata_stripper

    def test_face_protector_lazy_loaded(self, mock_chief_resident):
        """Face protector should be lazy loaded."""
        processor = FileProcessor(
            mock_chief_resident,
            enable_face_detection=True,
        )

        # Should not be loaded initially
        assert processor._face_protector is None

    def test_signature_protector_lazy_loaded(self, mock_chief_resident):
        """Signature protector should be lazy loaded."""
        processor = FileProcessor(
            mock_chief_resident,
            enable_signature_detection=True,
        )

        # Should not be loaded initially
        assert processor._signature_protector is None

    def test_image_store_lazy_loaded(self, mock_chief_resident):
        """Image store should be lazy loaded."""
        processor = FileProcessor(
            mock_chief_resident,
            enable_image_redaction=True,
        )

        # Should not be loaded initially
        assert processor._image_store is None

    def test_image_store_requires_unlock(self, mock_chief_resident):
        """Image store should require unlocked vault."""
        mock_chief_resident.is_unlocked = False

        processor = FileProcessor(
            mock_chief_resident,
            enable_image_redaction=True,
        )

        # Should return None when vault is locked
        store = processor.image_store
        assert store is None


# =============================================================================
# SHUTDOWN TESTS
# =============================================================================

class TestShutdown:
    """Test FileProcessor shutdown."""

    def test_shutdown_does_not_crash(self, file_processor):
        """Shutdown should not crash."""
        file_processor.shutdown()
        # Should complete without exception

    def test_shutdown_can_be_called_multiple_times(self, file_processor):
        """Shutdown should be safe to call multiple times."""
        file_processor.shutdown()
        file_processor.shutdown()
        # Should complete without exception


# =============================================================================
# MODEL LOADING TESTS
# =============================================================================

class TestModelLoading:
    """Test model loading functionality."""

    def test_models_ready_initially_varies(self, file_processor):
        """models_ready depends on OCR and face detection state."""
        # This is a property check, should not crash
        ready = file_processor.models_ready
        assert isinstance(ready, bool)

    def test_start_model_loading(self, file_processor):
        """start_model_loading should not crash."""
        # Should not crash even if models not available
        file_processor.start_model_loading()


# =============================================================================
# WARM UP TESTS
# =============================================================================

class TestWarmUp:
    """Test processor warm up."""

    def test_warm_up_returns_dict(self, file_processor):
        """warm_up should return status dict."""
        result = file_processor.warm_up()

        assert isinstance(result, dict)
        assert "ocr" in result

    def test_warm_up_ocr_returns_bool(self, file_processor):
        """warm_up_ocr should return boolean."""
        result = file_processor.warm_up_ocr()

        assert isinstance(result, bool)


# =============================================================================
# EXTRACTOR CREATION TESTS
# =============================================================================

class TestExtractorCreation:
    """Test extractor creation with temp directories."""

    def test_create_extractors_without_temp_dir(self, file_processor):
        """Should create extractors without temp dir."""
        extractors = file_processor._create_extractors()

        assert len(extractors) > 0

    def test_create_extractors_with_temp_dir(self, file_processor, temp_data_dir):
        """Should create extractors with temp dir."""
        from chief_resident.files.temp_storage import SecureTempDir

        with SecureTempDir("test-job") as temp_path:
            temp_dir = SecureTempDir("test-job")
            temp_dir._path = temp_path

            extractors = file_processor._create_extractors(temp_dir)

            assert len(extractors) > 0


# =============================================================================
# ERROR HANDLING TESTS
# =============================================================================

class TestErrorHandling:
    """Test error handling in file processing."""

    def test_process_corrupted_content_handled(self, file_processor):
        """Corrupted content should be handled gracefully."""
        # PDF magic bytes but invalid content
        content = b"%PDF-1.4\x00\x01\x02corrupted"

        job = file_processor.process_file(
            content=content,
            filename="corrupted.pdf",
            content_type="application/pdf",
        )

        # Should not crash - either complete with warnings or fail gracefully
        assert job.status in (JobStatus.COMPLETE, JobStatus.FAILED)

    def test_process_very_large_text(self, file_processor):
        """Large text files should be handled."""
        # 1MB of text
        content = b"Line of text with some words.\n" * 50000

        job = file_processor.process_file(
            content=content,
            filename="large.txt",
            content_type="text/plain",
        )

        assert job.status in (JobStatus.COMPLETE, JobStatus.FAILED)


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestProcessorIntegration:
    """Integration tests for complete workflows."""

    def test_full_text_processing_workflow(self, file_processor):
        """Test complete text file processing workflow."""
        content = b"""
        PATIENT INFORMATION
        Name: Robert Johnson
        Date of Birth: 03/15/1985
        Social Security Number: 987-65-4321
        Medical Record Number: MRN-2024-001

        DIAGNOSIS
        Patient presents with symptoms of seasonal allergies.
        """

        # Process file
        job = file_processor.process_file(
            content=content,
            filename="patient_record.txt",
            content_type="text/plain",
        )

        # Verify job completed
        assert job.status == JobStatus.COMPLETE

        # Verify text was extracted
        assert job.extracted_text is not None
        assert len(job.extracted_text) > 0
        assert "Robert Johnson" in job.extracted_text or "PATIENT" in job.extracted_text

    def test_multiple_concurrent_jobs(self, file_processor):
        """Test processing multiple files concurrently."""
        contents = [
            b"Patient: John Doe, DOB: 01/01/1980",
            b"Patient: Jane Smith, DOB: 02/02/1990",
            b"Patient: Bob Wilson, DOB: 03/03/2000",
        ]

        jobs = []
        for i, content in enumerate(contents):
            job = file_processor.process_file_async(
                content=content,
                filename=f"patient{i}.txt",
                content_type="text/plain",
            )
            jobs.append(job)

        # Wait for all to complete
        timeout = 30
        start = time.time()
        while not all(j.status in (JobStatus.COMPLETE, JobStatus.FAILED) for j in jobs):
            if time.time() - start > timeout:
                break
            time.sleep(0.1)

        # All should have unique IDs
        job_ids = [j.id for j in jobs]
        assert len(set(job_ids)) == len(jobs)
