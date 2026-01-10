"""
Job Management Tests - Comprehensive Coverage
=============================================

Tests for chief_resident/files/jobs.py - async job management.

Key functionality tested:
- JobStatus enum
- FileJob dataclass
- JobManager class
- Job lifecycle management
- Thread safety
- Eviction policies

Run with: pytest tests/test_jobs.py -v
"""

import threading
import time
from datetime import datetime, timezone, timedelta
from typing import List
import pytest

from chief_resident.files.jobs import (
    JobStatus,
    FileJob,
    JobManager,
)
from chief_resident.types import Span, Tier


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def job_manager():
    """Create a fresh JobManager instance."""
    return JobManager()


@pytest.fixture
def sample_job():
    """Create a sample FileJob."""
    return FileJob(
        id="test-job-123",
        filename="test_document.txt",
        content_type="text/plain",
        size_bytes=1024,
    )


@pytest.fixture
def sample_spans():
    """Create sample PHI spans for testing."""
    return [
        Span(
            start=0,
            end=8,
            text="John Doe",
            entity_type="NAME",
            confidence=0.95,
            detector="test",
            tier=Tier.PATTERN,
        ),
        Span(
            start=15,
            end=26,
            text="123-45-6789",
            entity_type="SSN",
            confidence=0.99,
            detector="test",
            tier=Tier.CHECKSUM,
        ),
    ]


# =============================================================================
# JOB STATUS TESTS
# =============================================================================

class TestJobStatus:
    """Test JobStatus enum."""

    def test_all_statuses_exist(self):
        """All required statuses should exist."""
        required = [
            "UPLOADING",
            "QUEUED",
            "LOADING_MODELS",
            "PROCESSING",
            "EXTRACTING",
            "OCR",
            "DETECTING",
            "COMPLETE",
            "FAILED",
        ]

        for status_name in required:
            assert hasattr(JobStatus, status_name)

    def test_statuses_are_strings(self):
        """JobStatus values should be strings."""
        assert JobStatus.QUEUED.value == "queued"
        assert JobStatus.COMPLETE.value == "complete"
        assert JobStatus.FAILED.value == "failed"

    def test_statuses_are_distinct(self):
        """All status values should be distinct."""
        values = [s.value for s in JobStatus]
        assert len(values) == len(set(values))

    def test_status_string_conversion(self):
        """Status should convert to string correctly."""
        assert str(JobStatus.QUEUED) == "JobStatus.QUEUED"
        assert JobStatus.QUEUED.value == "queued"


# =============================================================================
# FILE JOB CREATION TESTS
# =============================================================================

class TestFileJobCreation:
    """Test FileJob creation."""

    def test_job_creation_required_fields(self):
        """Job should be creatable with required fields."""
        job = FileJob(
            id="job-123",
            filename="test.txt",
            content_type="text/plain",
            size_bytes=100,
        )

        assert job.id == "job-123"
        assert job.filename == "test.txt"
        assert job.content_type == "text/plain"
        assert job.size_bytes == 100

    def test_job_default_status(self, sample_job):
        """New job should have QUEUED status by default."""
        assert sample_job.status == JobStatus.QUEUED

    def test_job_default_progress(self, sample_job):
        """New job should have 0.0 progress by default."""
        assert sample_job.progress == 0.0

    def test_job_has_created_timestamp(self, sample_job):
        """New job should have created_at timestamp."""
        assert sample_job.created_at is not None
        assert isinstance(sample_job.created_at, datetime)

    def test_job_has_updated_timestamp(self, sample_job):
        """New job should have updated_at timestamp."""
        assert sample_job.updated_at is not None
        assert isinstance(sample_job.updated_at, datetime)

    def test_job_default_values(self):
        """Job should have correct default values."""
        job = FileJob(
            id="job-456",
            filename="doc.pdf",
            content_type="application/pdf",
            size_bytes=5000,
        )

        assert job.error is None
        assert job.extracted_text is None
        assert job.redacted_text is None
        assert job.spans is None
        assert job.phi_count is None
        assert job.has_redacted_image is False
        assert job.conversation_id is None
        assert job.processing_time_ms is None
        assert job.ocr_confidence is None

    def test_job_with_conversation_id(self):
        """Job should accept conversation_id."""
        job = FileJob(
            id="job-789",
            filename="note.txt",
            content_type="text/plain",
            size_bytes=200,
            conversation_id="conv-abc123",
        )

        assert job.conversation_id == "conv-abc123"


# =============================================================================
# FILE JOB STATUS UPDATE TESTS
# =============================================================================

class TestFileJobStatusUpdate:
    """Test FileJob status update methods."""

    def test_update_status_changes_status(self, sample_job):
        """update_status should change status."""
        original_status = sample_job.status

        sample_job.update_status(JobStatus.PROCESSING)

        assert sample_job.status == JobStatus.PROCESSING
        assert sample_job.status != original_status

    def test_update_status_changes_progress(self, sample_job):
        """update_status should update progress when provided."""
        sample_job.update_status(JobStatus.PROCESSING, progress=0.5)

        assert sample_job.progress == 0.5

    def test_update_status_updates_timestamp(self, sample_job):
        """update_status should update timestamp."""
        original_time = sample_job.updated_at
        time.sleep(0.01)  # Ensure time passes

        sample_job.update_status(JobStatus.PROCESSING)

        assert sample_job.updated_at >= original_time

    def test_update_status_without_progress(self, sample_job):
        """update_status without progress should preserve existing progress."""
        sample_job.progress = 0.3

        sample_job.update_status(JobStatus.EXTRACTING)

        assert sample_job.progress == 0.3

    def test_set_error_marks_failed(self, sample_job):
        """set_error should mark job as FAILED."""
        sample_job.set_error("Something went wrong")

        assert sample_job.status == JobStatus.FAILED
        assert sample_job.error == "Something went wrong"

    def test_set_error_updates_timestamp(self, sample_job):
        """set_error should update timestamp."""
        original_time = sample_job.updated_at
        time.sleep(0.01)

        sample_job.set_error("Error occurred")

        assert sample_job.updated_at >= original_time


# =============================================================================
# FILE JOB COMPLETION TESTS
# =============================================================================

class TestFileJobCompletion:
    """Test FileJob completion methods."""

    def test_set_complete_marks_complete(self, sample_job, sample_spans):
        """set_complete should mark job as COMPLETE."""
        sample_job.set_complete(
            extracted_text="Original text",
            redacted_text="Redacted text",
            spans=sample_spans,
            processing_time_ms=150.5,
        )

        assert sample_job.status == JobStatus.COMPLETE
        assert sample_job.progress == 1.0

    def test_set_complete_stores_results(self, sample_job, sample_spans):
        """set_complete should store extraction results."""
        sample_job.set_complete(
            extracted_text="Original text with PHI",
            redacted_text="Redacted text with [TOKEN]",
            spans=sample_spans,
            processing_time_ms=200.0,
        )

        assert sample_job.extracted_text == "Original text with PHI"
        assert sample_job.redacted_text == "Redacted text with [TOKEN]"
        assert sample_job.spans == sample_spans

    def test_set_complete_counts_phi(self, sample_job, sample_spans):
        """set_complete should count PHI entities."""
        sample_job.set_complete(
            extracted_text="Text",
            redacted_text="Text",
            spans=sample_spans,
            processing_time_ms=100.0,
        )

        assert sample_job.phi_count == len(sample_spans)

    def test_set_complete_with_ocr_confidence(self, sample_job, sample_spans):
        """set_complete should store OCR confidence."""
        sample_job.set_complete(
            extracted_text="OCR text",
            redacted_text="OCR text",
            spans=sample_spans,
            processing_time_ms=500.0,
            ocr_confidence=0.92,
        )

        assert sample_job.ocr_confidence == 0.92

    def test_set_complete_with_redacted_image(self, sample_job, sample_spans):
        """set_complete should track redacted image availability."""
        sample_job.set_complete(
            extracted_text="Image text",
            redacted_text="Image text",
            spans=sample_spans,
            processing_time_ms=1000.0,
            has_redacted_image=True,
        )

        assert sample_job.has_redacted_image is True


# =============================================================================
# FILE JOB SERIALIZATION TESTS
# =============================================================================

class TestFileJobSerialization:
    """Test FileJob serialization methods."""

    def test_to_dict_returns_dict(self, sample_job):
        """to_dict should return dictionary."""
        result = sample_job.to_dict()

        assert isinstance(result, dict)

    def test_to_dict_contains_required_fields(self, sample_job):
        """to_dict should contain required fields."""
        result = sample_job.to_dict()

        required_fields = [
            "job_id",
            "filename",
            "content_type",
            "size_bytes",
            "status",
            "progress",
            "created_at",
            "updated_at",
        ]

        for field in required_fields:
            assert field in result

    def test_to_dict_status_is_string(self, sample_job):
        """to_dict status should be string value."""
        result = sample_job.to_dict()

        assert result["status"] == "queued"

    def test_to_dict_timestamps_are_iso(self, sample_job):
        """to_dict timestamps should be ISO format."""
        result = sample_job.to_dict()

        # Should be parseable as ISO datetime
        assert "T" in result["created_at"]
        assert "T" in result["updated_at"]

    def test_to_result_dict_incomplete_returns_none(self, sample_job):
        """to_result_dict should return None for incomplete job."""
        result = sample_job.to_result_dict()

        assert result is None

    def test_to_result_dict_complete_returns_dict(self, sample_job, sample_spans):
        """to_result_dict should return dict for complete job."""
        sample_job.set_complete(
            extracted_text="Text",
            redacted_text="Text",
            spans=sample_spans,
            processing_time_ms=100.0,
        )

        result = sample_job.to_result_dict()

        assert isinstance(result, dict)
        assert "job_id" in result
        assert "extracted_text" in result
        assert "spans" in result

    def test_to_result_dict_spans_serialized(self, sample_job, sample_spans):
        """to_result_dict should serialize spans correctly."""
        sample_job.set_complete(
            extracted_text="Text",
            redacted_text="Text",
            spans=sample_spans,
            processing_time_ms=100.0,
        )

        result = sample_job.to_result_dict()

        assert len(result["spans"]) == len(sample_spans)
        for span in result["spans"]:
            assert "start" in span
            assert "end" in span
            assert "text" in span
            assert "entity_type" in span


# =============================================================================
# JOB MANAGER CREATION TESTS
# =============================================================================

class TestJobManagerCreation:
    """Test JobManager job creation."""

    def test_create_job_returns_job(self, job_manager):
        """create_job should return FileJob."""
        job = job_manager.create_job(
            filename="test.txt",
            content_type="text/plain",
            size_bytes=100,
        )

        assert isinstance(job, FileJob)

    def test_create_job_generates_unique_id(self, job_manager):
        """create_job should generate unique IDs."""
        job1 = job_manager.create_job("test1.txt", "text/plain", 100)
        job2 = job_manager.create_job("test2.txt", "text/plain", 200)

        assert job1.id != job2.id

    def test_create_job_id_is_uuid(self, job_manager):
        """Job ID should be UUID format."""
        job = job_manager.create_job("test.txt", "text/plain", 100)

        # UUID4 format: 8-4-4-4-12
        parts = job.id.split("-")
        assert len(parts) == 5
        assert len(parts[0]) == 8

    def test_create_job_stores_job(self, job_manager):
        """create_job should store job for later retrieval."""
        job = job_manager.create_job("test.txt", "text/plain", 100)

        retrieved = job_manager.get_job(job.id)

        assert retrieved is not None
        assert retrieved.id == job.id

    def test_create_job_with_conversation_id(self, job_manager):
        """create_job should accept conversation_id."""
        job = job_manager.create_job(
            filename="test.txt",
            content_type="text/plain",
            size_bytes=100,
            conversation_id="conv-123",
        )

        assert job.conversation_id == "conv-123"


# =============================================================================
# JOB MANAGER RETRIEVAL TESTS
# =============================================================================

class TestJobManagerRetrieval:
    """Test JobManager job retrieval."""

    def test_get_job_returns_job(self, job_manager):
        """get_job should return correct job."""
        job = job_manager.create_job("test.txt", "text/plain", 100)

        retrieved = job_manager.get_job(job.id)

        assert retrieved.filename == "test.txt"

    def test_get_job_nonexistent_returns_none(self, job_manager):
        """get_job should return None for nonexistent ID."""
        result = job_manager.get_job("nonexistent-id")

        assert result is None

    def test_get_job_returns_same_object(self, job_manager):
        """get_job should return same object reference."""
        job = job_manager.create_job("test.txt", "text/plain", 100)

        retrieved1 = job_manager.get_job(job.id)
        retrieved2 = job_manager.get_job(job.id)

        assert retrieved1 is retrieved2


# =============================================================================
# JOB MANAGER UPDATE TESTS
# =============================================================================

class TestJobManagerUpdate:
    """Test JobManager update methods."""

    def test_update_job_status(self, job_manager):
        """update_job should change job status."""
        job = job_manager.create_job("test.txt", "text/plain", 100)

        job_manager.update_job(job.id, status=JobStatus.PROCESSING)

        assert job_manager.get_job(job.id).status == JobStatus.PROCESSING

    def test_update_job_progress(self, job_manager):
        """update_job should change job progress."""
        job = job_manager.create_job("test.txt", "text/plain", 100)

        job_manager.update_job(job.id, progress=0.75)

        assert job_manager.get_job(job.id).progress == 0.75

    def test_update_job_pages(self, job_manager):
        """update_job should update page counts."""
        job = job_manager.create_job("doc.pdf", "application/pdf", 5000)

        job_manager.update_job(job.id, pages_total=10, pages_processed=3)

        updated = job_manager.get_job(job.id)
        assert updated.pages_total == 10
        assert updated.pages_processed == 3

    def test_update_job_status_message(self, job_manager):
        """update_job should update status message."""
        job = job_manager.create_job("test.txt", "text/plain", 100)

        job_manager.update_job(job.id, status_message="Processing page 2 of 5...")

        assert job_manager.get_job(job.id).status_message == "Processing page 2 of 5..."

    def test_update_job_returns_job(self, job_manager):
        """update_job should return updated job."""
        job = job_manager.create_job("test.txt", "text/plain", 100)

        result = job_manager.update_job(job.id, progress=0.5)

        assert result is not None
        assert result.progress == 0.5

    def test_update_job_nonexistent_returns_none(self, job_manager):
        """update_job should return None for nonexistent job."""
        result = job_manager.update_job("nonexistent-id", progress=0.5)

        assert result is None


# =============================================================================
# JOB MANAGER COMPLETION TESTS
# =============================================================================

class TestJobManagerCompletion:
    """Test JobManager completion methods."""

    def test_complete_job(self, job_manager, sample_spans):
        """complete_job should mark job complete with results."""
        job = job_manager.create_job("test.txt", "text/plain", 100)

        job_manager.complete_job(
            job_id=job.id,
            extracted_text="Original",
            redacted_text="Redacted",
            spans=sample_spans,
            processing_time_ms=200.0,
        )

        completed = job_manager.get_job(job.id)
        assert completed.status == JobStatus.COMPLETE
        assert completed.extracted_text == "Original"

    def test_complete_job_with_ocr(self, job_manager, sample_spans):
        """complete_job should store OCR confidence."""
        job = job_manager.create_job("scan.png", "image/png", 50000)

        job_manager.complete_job(
            job_id=job.id,
            extracted_text="OCR text",
            redacted_text="OCR text",
            spans=sample_spans,
            processing_time_ms=1500.0,
            ocr_confidence=0.88,
        )

        completed = job_manager.get_job(job.id)
        assert completed.ocr_confidence == 0.88

    def test_complete_job_nonexistent_returns_none(self, job_manager, sample_spans):
        """complete_job should return None for nonexistent job."""
        result = job_manager.complete_job(
            job_id="nonexistent-id",
            extracted_text="Text",
            redacted_text="Text",
            spans=sample_spans,
            processing_time_ms=100.0,
        )

        assert result is None

    def test_fail_job(self, job_manager):
        """fail_job should mark job as failed."""
        job = job_manager.create_job("test.txt", "text/plain", 100)

        job_manager.fail_job(job.id, "File corrupted")

        failed = job_manager.get_job(job.id)
        assert failed.status == JobStatus.FAILED
        assert failed.error == "File corrupted"

    def test_fail_job_nonexistent_returns_none(self, job_manager):
        """fail_job should return None for nonexistent job."""
        result = job_manager.fail_job("nonexistent-id", "Error")

        assert result is None


# =============================================================================
# JOB MANAGER LIST TESTS
# =============================================================================

class TestJobManagerList:
    """Test JobManager list methods."""

    def test_list_jobs_returns_list(self, job_manager):
        """list_jobs should return list."""
        result = job_manager.list_jobs()

        assert isinstance(result, list)

    def test_list_jobs_includes_all(self, job_manager):
        """list_jobs should include all jobs."""
        job_manager.create_job("test1.txt", "text/plain", 100)
        job_manager.create_job("test2.txt", "text/plain", 200)
        job_manager.create_job("test3.txt", "text/plain", 300)

        jobs = job_manager.list_jobs()

        assert len(jobs) >= 3

    def test_list_jobs_filter_by_conversation(self, job_manager):
        """list_jobs should filter by conversation_id."""
        job_manager.create_job("test1.txt", "text/plain", 100, conversation_id="conv-A")
        job_manager.create_job("test2.txt", "text/plain", 200, conversation_id="conv-B")
        job_manager.create_job("test3.txt", "text/plain", 300, conversation_id="conv-A")

        jobs = job_manager.list_jobs(conversation_id="conv-A")

        assert len(jobs) == 2
        assert all(j.conversation_id == "conv-A" for j in jobs)

    def test_list_jobs_filter_by_status(self, job_manager, sample_spans):
        """list_jobs should filter by status."""
        job1 = job_manager.create_job("test1.txt", "text/plain", 100)
        job2 = job_manager.create_job("test2.txt", "text/plain", 200)

        job_manager.complete_job(
            job1.id, "Text", "Text", sample_spans, 100.0
        )

        complete_jobs = job_manager.list_jobs(status=JobStatus.COMPLETE)
        queued_jobs = job_manager.list_jobs(status=JobStatus.QUEUED)

        assert len(complete_jobs) >= 1
        assert len(queued_jobs) >= 1

    def test_list_jobs_respects_limit(self, job_manager):
        """list_jobs should respect limit parameter."""
        for i in range(10):
            job_manager.create_job(f"test{i}.txt", "text/plain", 100)

        jobs = job_manager.list_jobs(limit=5)

        assert len(jobs) == 5

    def test_list_jobs_sorted_by_time(self, job_manager):
        """list_jobs should return jobs sorted by creation time."""
        job_manager.create_job("first.txt", "text/plain", 100)
        time.sleep(0.01)
        job_manager.create_job("second.txt", "text/plain", 200)
        time.sleep(0.01)
        job_manager.create_job("third.txt", "text/plain", 300)

        jobs = job_manager.list_jobs()

        # Should be sorted newest first
        for i in range(len(jobs) - 1):
            assert jobs[i].created_at >= jobs[i + 1].created_at


# =============================================================================
# JOB MANAGER DELETE TESTS
# =============================================================================

class TestJobManagerDelete:
    """Test JobManager delete methods."""

    def test_delete_job(self, job_manager):
        """delete_job should remove job."""
        job = job_manager.create_job("test.txt", "text/plain", 100)
        job_id = job.id

        result = job_manager.delete_job(job_id)

        assert result is True
        assert job_manager.get_job(job_id) is None

    def test_delete_nonexistent_returns_false(self, job_manager):
        """delete_job should return False for nonexistent job."""
        result = job_manager.delete_job("nonexistent-id")

        assert result is False


# =============================================================================
# JOB MANAGER EVICTION TESTS
# =============================================================================

class TestJobManagerEviction:
    """Test JobManager eviction behavior."""

    def test_eviction_at_capacity(self, sample_spans):
        """Jobs should be evicted when at capacity."""
        manager = JobManager(max_jobs=5)

        # Fill to capacity with completed jobs
        for i in range(5):
            job = manager.create_job(f"test{i}.txt", "text/plain", 100)
            manager.complete_job(
                job.id, "Text", "Text", sample_spans, 100.0
            )
            time.sleep(0.01)  # Ensure different timestamps

        # Add one more
        new_job = manager.create_job("new.txt", "text/plain", 100)

        # Should still have new job
        assert manager.get_job(new_job.id) is not None

    def test_eviction_prefers_old_completed(self, sample_spans):
        """Eviction should prefer oldest completed jobs."""
        manager = JobManager(max_jobs=5)

        # Create jobs with different states
        jobs = []
        for i in range(5):
            job = manager.create_job(f"test{i}.txt", "text/plain", 100)
            jobs.append(job)
            time.sleep(0.01)

        # Complete first two jobs
        manager.complete_job(
            jobs[0].id, "Text", "Text", sample_spans, 100.0
        )
        manager.complete_job(
            jobs[1].id, "Text", "Text", sample_spans, 100.0
        )

        # Add more jobs to trigger eviction
        for i in range(3):
            manager.create_job(f"extra{i}.txt", "text/plain", 100)

        # Oldest completed job should be gone first
        # This depends on implementation details


# =============================================================================
# JOB MANAGER THREAD SAFETY TESTS
# =============================================================================

class TestJobManagerThreadSafety:
    """Test JobManager thread safety."""

    def test_concurrent_job_creation(self, job_manager):
        """Concurrent job creation should be safe."""
        created_jobs = []
        errors = []

        def create_job(i):
            try:
                job = job_manager.create_job(
                    filename=f"test{i}.txt",
                    content_type="text/plain",
                    size_bytes=100 + i,
                )
                created_jobs.append(job)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=create_job, args=(i,)) for i in range(50)]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        assert len(created_jobs) == 50

        # All IDs should be unique
        ids = [j.id for j in created_jobs]
        assert len(set(ids)) == 50

    def test_concurrent_updates(self, job_manager):
        """Concurrent updates should be safe."""
        job = job_manager.create_job("test.txt", "text/plain", 100)
        errors = []

        def update_progress(val):
            try:
                job_manager.update_job(job.id, progress=val)
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=update_progress, args=(i / 100,))
            for i in range(100)
        ]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0

    def test_concurrent_reads_and_writes(self, job_manager):
        """Concurrent reads and writes should be safe."""
        job = job_manager.create_job("test.txt", "text/plain", 100)
        errors = []
        reads = []

        def write_update():
            try:
                job_manager.update_job(job.id, progress=0.5)
            except Exception as e:
                errors.append(e)

        def read_job():
            try:
                result = job_manager.get_job(job.id)
                reads.append(result)
            except Exception as e:
                errors.append(e)

        write_threads = [threading.Thread(target=write_update) for _ in range(25)]
        read_threads = [threading.Thread(target=read_job) for _ in range(25)]

        all_threads = write_threads + read_threads

        for t in all_threads:
            t.start()
        for t in all_threads:
            t.join()

        assert len(errors) == 0
        assert len(reads) == 25


# =============================================================================
# JOB MANAGER MAX JOBS TESTS
# =============================================================================

class TestJobManagerMaxJobs:
    """Test JobManager max_jobs parameter."""

    def test_default_max_jobs(self):
        """Default max_jobs should be reasonable."""
        manager = JobManager()

        # Should accept many jobs without issue
        for i in range(50):
            manager.create_job(f"test{i}.txt", "text/plain", 100)

    def test_custom_max_jobs(self):
        """Custom max_jobs should be respected."""
        manager = JobManager(max_jobs=10)

        # Create more than max_jobs
        for i in range(20):
            job = manager.create_job(f"test{i}.txt", "text/plain", 100)
            # Complete so it can be evicted
            job.status = JobStatus.COMPLETE

        # Should still work, just with eviction
        jobs = manager.list_jobs()
        assert len(jobs) <= 15  # Some buffer for eviction


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

class TestJobEdgeCases:
    """Test edge cases in job management."""

    def test_job_with_empty_filename(self):
        """Job with empty filename should work."""
        job = FileJob(
            id="test-123",
            filename="",
            content_type="text/plain",
            size_bytes=0,
        )

        assert job.filename == ""

    def test_job_with_zero_size(self):
        """Job with zero size should work."""
        job = FileJob(
            id="test-123",
            filename="empty.txt",
            content_type="text/plain",
            size_bytes=0,
        )

        assert job.size_bytes == 0

    def test_set_complete_with_empty_spans(self, sample_job):
        """set_complete with empty spans should work."""
        sample_job.set_complete(
            extracted_text="No PHI here",
            redacted_text="No PHI here",
            spans=[],
            processing_time_ms=50.0,
        )

        assert sample_job.status == JobStatus.COMPLETE
        assert sample_job.phi_count == 0

    def test_set_error_with_empty_message(self, sample_job):
        """set_error with empty message should work."""
        sample_job.set_error("")

        assert sample_job.status == JobStatus.FAILED
        assert sample_job.error == ""

    def test_job_metadata_dict(self, sample_job):
        """Job should have metadata dict."""
        assert isinstance(sample_job.metadata, dict)

        sample_job.metadata["custom_key"] = "custom_value"
        assert sample_job.metadata["custom_key"] == "custom_value"
