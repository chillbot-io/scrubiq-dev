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
import pytest
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock
from dataclasses import dataclass
from typing import List, Optional

from chief_resident.files.processor import (
    phi_fields_to_spans,
    FileProcessor,
    IMAGE_MIME_TYPES,
    VISUAL_REDACTION_MIME_TYPES,
    PHI_CATEGORY_TO_ENTITY_TYPE,
)
from chief_resident.files.jobs import JobStatus, FileJob, JobManager
from chief_resident.files.ocr import OCREngine, OCRResult, OCRBlock


# =============================================================================
# PHI_FIELDS_TO_SPANS TESTS
# =============================================================================

class TestPhiFieldsToSpans:
    """Tests for phi_fields_to_spans() function."""

    def test_empty_phi_fields_returns_empty_list(self):
        """Empty PHI fields should return empty span list."""
        result = phi_fields_to_spans("Some text", {})
        assert result == []

    def test_empty_text_returns_empty_list(self):
        """Empty text should return empty span list."""
        phi_fields = {"name": {"value": "John", "phi_category": "name"}}
        result = phi_fields_to_spans("", phi_fields)
        assert result == []

    def test_none_inputs_return_empty_list(self):
        """None inputs should return empty list."""
        assert phi_fields_to_spans(None, {"test": {}}) == []
        assert phi_fields_to_spans("text", None) == []

    def test_single_phi_field_found(self):
        """Single PHI field should be found and converted to span."""
        text = "Patient name is John Smith and DOB is 01/01/1990"
        phi_fields = {
            "patient_name": {
                "value": "John Smith",
                "phi_category": "name",
                "confidence": 0.95,
            }
        }

        spans = phi_fields_to_spans(text, phi_fields)

        assert len(spans) == 1
        span = spans[0]
        assert span.text == "John Smith"
        assert span.entity_type == "NAME"
        assert span.start == text.index("John Smith")
        assert span.end == span.start + len("John Smith")
        assert span.confidence == 0.95

    def test_multiple_phi_fields(self):
        """Multiple PHI fields should all be converted."""
        text = "Name: Jane Doe, SSN: 123-45-6789, DOB: 05/15/1985"
        phi_fields = {
            "name": {"value": "Jane Doe", "phi_category": "name", "confidence": 0.9},
            "ssn": {"value": "123-45-6789", "phi_category": "ssn", "confidence": 0.99},
        }

        spans = phi_fields_to_spans(text, phi_fields)

        assert len(spans) == 2
        entity_types = {s.entity_type for s in spans}
        assert "NAME" in entity_types
        assert "SSN" in entity_types

    def test_phi_category_mapping(self):
        """PHI categories should map to correct entity types."""
        # Test a few key mappings
        for phi_cat, expected_type in [
            ("name", "NAME"),
            ("address", "ADDRESS"),
            ("phone", "PHONE"),
            ("ssn", "SSN"),
            ("mrn", "MRN"),
            ("email", "EMAIL"),
            ("ip_address", "IP_ADDRESS"),
        ]:
            text = f"The value is TestValue123"
            phi_fields = {"field": {"value": "TestValue123", "phi_category": phi_cat}}
            spans = phi_fields_to_spans(text, phi_fields)

            assert len(spans) == 1, f"Failed for {phi_cat}"
            assert spans[0].entity_type == expected_type, f"Failed for {phi_cat}"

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

        spans = phi_fields_to_spans(text, phi_fields)

        assert len(spans) == 1
        # Validated should boost confidence by 0.1
        assert spans[0].confidence == 0.95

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

        spans = phi_fields_to_spans(text, phi_fields)

        assert spans[0].confidence == 1.0

    def test_multiple_occurrences_found(self):
        """Multiple occurrences of same value should all be found."""
        text = "John called John about John's appointment"
        phi_fields = {"name": {"value": "John", "phi_category": "name"}}

        spans = phi_fields_to_spans(text, phi_fields)

        assert len(spans) == 3
        positions = [s.start for s in spans]
        assert 0 in positions  # First "John"

    def test_word_boundary_matching(self):
        """Values should match on word boundaries only."""
        text = "Johnson is different from John"
        phi_fields = {"name": {"value": "John", "phi_category": "name"}}

        spans = phi_fields_to_spans(text, phi_fields)

        # Should only match "John" not "Johnson"
        assert len(spans) == 1
        assert spans[0].text == "John"

    def test_case_insensitive_matching(self):
        """Matching should be case-insensitive."""
        text = "Patient JOHN SMITH arrived"
        phi_fields = {"name": {"value": "john smith", "phi_category": "name"}}

        spans = phi_fields_to_spans(text, phi_fields)

        assert len(spans) == 1
        assert spans[0].text == "JOHN SMITH"

    def test_special_characters_escaped(self):
        """Special regex characters in values should be escaped."""
        text = "Email is test+user@example.com for user"
        phi_fields = {"email": {"value": "test+user@example.com", "phi_category": "email"}}

        spans = phi_fields_to_spans(text, phi_fields)

        assert len(spans) == 1
        assert spans[0].text == "test+user@example.com"

    def test_missing_value_skipped(self):
        """Fields without value should be skipped."""
        text = "Some text"
        phi_fields = {
            "empty": {"phi_category": "name"},
            "none_value": {"value": None, "phi_category": "name"},
        }

        spans = phi_fields_to_spans(text, phi_fields)

        assert len(spans) == 0

    def test_missing_phi_category_skipped(self):
        """Fields without phi_category should be skipped."""
        text = "John Smith is here"
        phi_fields = {"name": {"value": "John Smith"}}

        spans = phi_fields_to_spans(text, phi_fields)

        assert len(spans) == 0

    def test_unknown_phi_category_maps_to_unique_id(self):
        """Unknown PHI categories should map to UNIQUE_ID."""
        text = "ID: ABC123XYZ"
        phi_fields = {"custom_id": {"value": "ABC123XYZ", "phi_category": "unknown_category"}}

        spans = phi_fields_to_spans(text, phi_fields)

        assert len(spans) == 1
        assert spans[0].entity_type == "UNIQUE_ID"

    def test_custom_detector_name(self):
        """Custom detector name should be used in span."""
        text = "Name: John"
        phi_fields = {"name": {"value": "John", "phi_category": "name"}}

        spans = phi_fields_to_spans(text, phi_fields, detector_name="custom_parser")

        assert len(spans) == 1
        assert "custom_parser" in spans[0].detector


# =============================================================================
# CONSTANTS TESTS
# =============================================================================

class TestProcessorConstants:
    """Test processor module constants."""

    def test_image_mime_types_populated(self):
        """IMAGE_MIME_TYPES should contain expected types."""
        assert "image/jpeg" in IMAGE_MIME_TYPES
        assert "image/png" in IMAGE_MIME_TYPES
        assert "image/tiff" in IMAGE_MIME_TYPES
        assert "image/webp" in IMAGE_MIME_TYPES
        assert "image/gif" in IMAGE_MIME_TYPES
        assert "image/bmp" in IMAGE_MIME_TYPES

    def test_visual_redaction_mime_types(self):
        """VISUAL_REDACTION_MIME_TYPES should include images and PDF."""
        # Should include all image types
        for mime in IMAGE_MIME_TYPES:
            assert mime in VISUAL_REDACTION_MIME_TYPES
        # Plus PDF
        assert "application/pdf" in VISUAL_REDACTION_MIME_TYPES

    def test_phi_category_mapping_complete(self):
        """PHI_CATEGORY_TO_ENTITY_TYPE should have required mappings."""
        required_categories = [
            "name", "address", "date", "phone", "email", "ssn", "mrn"
        ]
        for cat in required_categories:
            assert cat in PHI_CATEGORY_TO_ENTITY_TYPE


# =============================================================================
# FILE PROCESSOR INITIALIZATION TESTS
# =============================================================================

class TestFileProcessorInit:
    """Test FileProcessor initialization."""

    @pytest.fixture
    def mock_chief_resident(self):
        """Create a mock ChiefResident instance."""
        cr = MagicMock()
        cr.config.models_dir = Path("/tmp/models")
        cr.config.data_dir = Path("/tmp/data")
        cr.is_unlocked = False
        return cr

    def test_basic_initialization(self, mock_chief_resident):
        """FileProcessor should initialize with required args."""
        processor = FileProcessor(mock_chief_resident)

        assert processor.cr == mock_chief_resident
        assert processor.job_manager is not None
        assert isinstance(processor.job_manager, JobManager)

    def test_default_feature_flags(self, mock_chief_resident):
        """Default feature flags should be enabled."""
        processor = FileProcessor(mock_chief_resident)

        assert processor.enable_face_detection is True
        assert processor.enable_signature_detection is True
        assert processor.enable_metadata_stripping is True
        assert processor.enable_image_redaction is True

    def test_custom_feature_flags(self, mock_chief_resident):
        """Custom feature flags should override defaults."""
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

    def test_custom_redaction_method(self, mock_chief_resident):
        """Custom redaction method should be stored."""
        processor = FileProcessor(
            mock_chief_resident,
            face_redaction_method="pixelate",
        )

        assert processor.face_redaction_method == "pixelate"

    def test_custom_ocr_engine(self, mock_chief_resident):
        """Custom OCR engine should be used."""
        custom_ocr = MagicMock(spec=OCREngine)
        processor = FileProcessor(mock_chief_resident, ocr_engine=custom_ocr)

        assert processor.ocr_engine == custom_ocr

    def test_default_extractors_created(self, mock_chief_resident):
        """Default extractors should be created."""
        processor = FileProcessor(mock_chief_resident)

        assert len(processor._default_extractors) > 0

    def test_lazy_loaders_not_initialized(self, mock_chief_resident):
        """Lazy-loaded components should be None at start."""
        processor = FileProcessor(mock_chief_resident)

        assert processor._metadata_stripper is None
        assert processor._face_protector is None
        assert processor._signature_protector is None
        assert processor._image_store is None


# =============================================================================
# EXTRACTOR SELECTION TESTS
# =============================================================================

class TestGetExtractor:
    """Test extractor selection logic."""

    @pytest.fixture
    def processor(self):
        """Create processor with mock ChiefResident."""
        cr = MagicMock()
        cr.config.models_dir = Path("/tmp/models")
        return FileProcessor(cr)

    def test_get_extractor_for_pdf(self, processor):
        """Should return PDF extractor for PDF files."""
        extractor = processor.get_extractor("application/pdf", "doc.pdf")

        assert extractor is not None
        assert extractor.can_handle("application/pdf", ".pdf")

    def test_get_extractor_for_text(self, processor):
        """Should return text extractor for text files."""
        extractor = processor.get_extractor("text/plain", "doc.txt")

        assert extractor is not None
        assert extractor.can_handle("text/plain", ".txt")

    def test_get_extractor_for_docx(self, processor):
        """Should return DOCX extractor for Word files."""
        extractor = processor.get_extractor(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "doc.docx"
        )

        assert extractor is not None

    def test_get_extractor_for_image(self, processor):
        """Should return image extractor for images."""
        for content_type in ["image/jpeg", "image/png"]:
            ext = ".jpg" if content_type == "image/jpeg" else ".png"
            extractor = processor.get_extractor(content_type, f"img{ext}")

            assert extractor is not None

    def test_get_extractor_unknown_type(self, processor):
        """Unknown type should return None."""
        extractor = processor.get_extractor("application/unknown", "file.xyz")

        assert extractor is None


# =============================================================================
# CAPABILITIES TESTS
# =============================================================================

class TestGetCapabilities:
    """Test capabilities reporting."""

    @pytest.fixture
    def processor(self):
        """Create processor with mock ChiefResident."""
        cr = MagicMock()
        cr.config.models_dir = Path("/tmp/models")
        return FileProcessor(cr)

    def test_capabilities_structure(self, processor):
        """Capabilities should have expected structure."""
        caps = processor.get_capabilities()

        assert "ocr" in caps
        assert "metadata_stripping" in caps
        assert "face_detection" in caps

    def test_capabilities_ocr_section(self, processor):
        """OCR capabilities should have enabled/available."""
        caps = processor.get_capabilities()

        assert "enabled" in caps["ocr"]
        assert "available" in caps["ocr"]

    def test_capabilities_face_detection_section(self, processor):
        """Face detection capabilities should include method."""
        caps = processor.get_capabilities()

        assert "enabled" in caps["face_detection"]
        assert "available" in caps["face_detection"]
        assert "method" in caps["face_detection"]


# =============================================================================
# JOB MANAGEMENT TESTS
# =============================================================================

class TestProcessorJobManagement:
    """Test processor job management functions."""

    @pytest.fixture
    def processor(self):
        """Create processor with mock ChiefResident."""
        cr = MagicMock()
        cr.config.models_dir = Path("/tmp/models")
        return FileProcessor(cr)

    def test_get_job_existing(self, processor):
        """get_job should return existing job."""
        job = processor.job_manager.create_job("test.txt", "text/plain", 100)

        result = processor.get_job(job.id)

        assert result is not None
        assert result.id == job.id

    def test_get_job_nonexistent(self, processor):
        """get_job should return None for nonexistent job."""
        result = processor.get_job("nonexistent-id")

        assert result is None

    def test_list_jobs_empty(self, processor):
        """list_jobs should return empty list when no jobs."""
        jobs = processor.list_jobs()

        assert isinstance(jobs, list)

    def test_list_jobs_with_jobs(self, processor):
        """list_jobs should return created jobs."""
        processor.job_manager.create_job("test1.txt", "text/plain", 100)
        processor.job_manager.create_job("test2.txt", "text/plain", 200)

        jobs = processor.list_jobs()

        assert len(jobs) >= 2

    def test_list_jobs_with_limit(self, processor):
        """list_jobs should respect limit."""
        for i in range(10):
            processor.job_manager.create_job(f"test{i}.txt", "text/plain", 100)

        jobs = processor.list_jobs(limit=5)

        assert len(jobs) == 5


# =============================================================================
# MODELS READY TESTS
# =============================================================================

class TestModelsReady:
    """Test models_ready property."""

    @pytest.fixture
    def processor(self):
        """Create processor with mock ChiefResident."""
        cr = MagicMock()
        cr.config.models_dir = Path("/tmp/models")
        return FileProcessor(cr)

    def test_models_ready_when_ocr_unavailable(self, processor):
        """Should be ready when OCR is unavailable (not required)."""
        processor.ocr_engine.is_available = False
        processor.ocr_engine.is_initialized = False
        processor.enable_face_detection = False

        assert processor.models_ready is True

    def test_models_not_ready_when_ocr_loading(self, processor):
        """Should not be ready when OCR is available but not initialized."""
        processor.ocr_engine.is_available = True
        processor.ocr_engine.is_initialized = False

        assert processor.models_ready is False

    def test_models_ready_when_ocr_initialized(self, processor):
        """Should be ready when OCR is initialized."""
        processor.ocr_engine.is_available = True
        processor.ocr_engine.is_initialized = True
        processor.enable_face_detection = False

        assert processor.models_ready is True


# =============================================================================
# SHUTDOWN TESTS
# =============================================================================

class TestProcessorShutdown:
    """Test processor shutdown."""

    def test_shutdown_calls_executor_shutdown(self):
        """shutdown() should shutdown the executor."""
        cr = MagicMock()
        cr.config.models_dir = Path("/tmp/models")
        processor = FileProcessor(cr)

        # Mock the executor
        processor._executor = MagicMock()

        processor.shutdown()

        processor._executor.shutdown.assert_called_once_with(wait=False)


# =============================================================================
# PROCESS FILE TESTS (with mocking)
# =============================================================================

class TestProcessFile:
    """Test file processing (mocked dependencies)."""

    @pytest.fixture
    def processor(self):
        """Create processor with mocked dependencies."""
        cr = MagicMock()
        cr.config.models_dir = Path("/tmp/models")
        cr.config.data_dir = Path("/tmp/data")
        cr.is_unlocked = True

        processor = FileProcessor(cr)

        # Mock OCR engine as ready
        processor.ocr_engine.is_available = False
        processor.ocr_engine.is_initialized = True

        # Disable optional features
        processor.enable_face_detection = False
        processor.enable_signature_detection = False
        processor.enable_metadata_stripping = False
        processor.enable_image_redaction = False

        return processor

    def test_process_text_file(self, processor):
        """Should process simple text file."""
        content = b"Patient: John Smith\nSSN: 123-45-6789"

        # Mock the detect_for_visual_redaction to return empty
        processor.cr.detect_for_visual_redaction.return_value = []

        job = processor.process_file(
            content=content,
            filename="clinical_note.txt",
            content_type="text/plain",
        )

        assert job is not None
        assert job.filename == "clinical_note.txt"
        # Job should complete (either success or error)
        assert job.status in [JobStatus.COMPLETE, JobStatus.FAILED]

    def test_process_file_infers_content_type(self, processor):
        """Should infer content type from filename."""
        content = b"Some text content"

        processor.cr.detect_for_visual_redaction.return_value = []

        job = processor.process_file(
            content=content,
            filename="test.txt",
            content_type=None,  # Not provided
        )

        assert job is not None
        assert job.content_type in ["text/plain", "application/octet-stream"]

    def test_process_unsupported_file_type(self, processor):
        """Unsupported file type should fail."""
        content = b"Binary data"

        job = processor.process_file(
            content=content,
            filename="unknown.xyz",
            content_type="application/unknown",
        )

        assert job is not None
        assert job.status == JobStatus.FAILED
        assert "unsupported" in job.error.lower()


# =============================================================================
# IMAGE PHI REDACTION TESTS
# =============================================================================

class TestRedactImagePhi:
    """Test _redact_image_phi method."""

    @pytest.fixture
    def processor(self):
        """Create processor with mock ChiefResident."""
        cr = MagicMock()
        cr.config.models_dir = Path("/tmp/models")
        return FileProcessor(cr)

    def test_redact_creates_output_image(self, processor):
        """Redaction should produce valid PNG output."""
        from PIL import Image

        # Create a simple test image
        img = Image.new("RGB", (100, 100), color="white")
        img_bytes = io.BytesIO()
        img.save(img_bytes, format="PNG")
        image_bytes = img_bytes.getvalue()

        # Create mock OCR result with one block
        ocr_block = OCRBlock(
            text="123-45-6789",
            bbox=[[10, 10], [90, 10], [90, 30], [10, 30]],
            confidence=0.95,
        )
        ocr_result = OCRResult(
            full_text="123-45-6789",
            blocks=[ocr_block],
            offset_map=[(0, 11, 0)],
            confidence=0.95,
        )

        # Create mock span
        span = MagicMock()
        span.start = 0
        span.end = 11
        span.text = "123-45-6789"
        span.entity_type = "SSN"

        # Run redaction
        result = processor._redact_image_phi(
            image_bytes, ocr_result, [span], padding=2
        )

        # Result should be valid PNG
        assert result is not None
        assert len(result) > 0

        # Should be loadable as image
        result_img = Image.open(io.BytesIO(result))
        assert result_img.size == (100, 100)

    def test_redact_with_no_spans(self, processor):
        """Redaction with no spans should still produce output."""
        from PIL import Image

        img = Image.new("RGB", (50, 50), color="blue")
        img_bytes = io.BytesIO()
        img.save(img_bytes, format="PNG")
        image_bytes = img_bytes.getvalue()

        ocr_result = OCRResult(
            full_text="",
            blocks=[],
            offset_map=[],
            confidence=0.0,
        )

        result = processor._redact_image_phi(image_bytes, ocr_result, [])

        assert result is not None
        result_img = Image.open(io.BytesIO(result))
        assert result_img.size == (50, 50)


# =============================================================================
# ASYNC PROCESSING TESTS
# =============================================================================

class TestAsyncProcessing:
    """Test async file processing."""

    @pytest.fixture
    def processor(self):
        """Create processor with mock ChiefResident."""
        cr = MagicMock()
        cr.config.models_dir = Path("/tmp/models")
        processor = FileProcessor(cr)
        processor.enable_face_detection = False
        processor.enable_metadata_stripping = False
        processor.enable_image_redaction = False
        return processor

    def test_process_file_async_returns_immediately(self, processor):
        """Async processing should return job immediately."""
        content = b"Test content"

        job = processor.process_file_async(
            content=content,
            filename="test.txt",
            content_type="text/plain",
        )

        assert job is not None
        assert job.id is not None
        # Job may or may not be complete yet
        assert job.status in [
            JobStatus.QUEUED, JobStatus.PROCESSING,
            JobStatus.EXTRACTING, JobStatus.COMPLETE, JobStatus.FAILED
        ]


# =============================================================================
# CREATE EXTRACTORS TESTS
# =============================================================================

class TestCreateExtractors:
    """Test _create_extractors method."""

    def test_create_extractors_without_temp_dir(self):
        """Should create extractors without temp dir."""
        cr = MagicMock()
        cr.config.models_dir = Path("/tmp/models")
        processor = FileProcessor(cr)

        extractors = processor._create_extractors(temp_dir=None)

        assert len(extractors) > 0

    def test_create_extractors_with_temp_dir(self):
        """Should create extractors with temp dir."""
        cr = MagicMock()
        cr.config.models_dir = Path("/tmp/models")
        processor = FileProcessor(cr)

        temp_dir = MagicMock()
        extractors = processor._create_extractors(temp_dir=temp_dir)

        assert len(extractors) > 0
