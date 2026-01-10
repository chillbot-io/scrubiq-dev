"""
Tests for ImageStore - encrypted image file storage.

Tests cover:
- Store/retrieve round-trip with encryption
- SHA-256 integrity verification
- Multiple image types (face_blurred, redacted, PDF)
- Metadata storage and retrieval
- File deletion (single and batch)
- Orphan file cleanup
- Storage statistics
- Error handling for corrupted/missing files
"""

import pytest
import hashlib
import tempfile
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch, PropertyMock

from chief_resident.storage.images import (
    ImageStore,
    ImageFileType,
    ImageFileInfo,
)


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def mock_db(temp_dir):
    """Create a mock database with the required schema."""
    db_path = temp_dir / "test.db"
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    # Create required table
    conn.execute("""
        CREATE TABLE image_files (
            job_id TEXT NOT NULL,
            file_type TEXT NOT NULL,
            encrypted_path TEXT,
            original_filename TEXT,
            content_type TEXT,
            sha256_hash TEXT,
            size_bytes INTEGER,
            session_id TEXT,
            created_at TEXT,
            PRIMARY KEY (job_id, file_type)
        )
    """)
    conn.commit()

    # Create a simple mock database object
    class MockDatabase:
        def __init__(self, connection):
            self.conn = connection

        def execute(self, sql, params=None):
            cursor = self.conn.cursor()
            if params:
                cursor.execute(sql, params)
            else:
                cursor.execute(sql)
            self.conn.commit()
            return cursor

        def fetchone(self, sql, params=None):
            cursor = self.conn.cursor()
            if params:
                cursor.execute(sql, params)
            else:
                cursor.execute(sql)
            return cursor.fetchone()

        def fetchall(self, sql, params=None):
            cursor = self.conn.cursor()
            if params:
                cursor.execute(sql, params)
            else:
                cursor.execute(sql)
            return cursor.fetchall()

    yield MockDatabase(conn)
    conn.close()


@pytest.fixture
def mock_keys():
    """Create a mock KeyManager that does simple XOR encryption."""
    class MockKeyManager:
        def __init__(self):
            self._key = b'testkeyforxor123'  # 16 bytes

        def encrypt(self, data: bytes) -> bytes:
            """Simple XOR encryption for testing."""
            key = self._key * (len(data) // len(self._key) + 1)
            return bytes(a ^ b for a, b in zip(data, key))

        def decrypt(self, data: bytes) -> bytes:
            """XOR is symmetric."""
            return self.encrypt(data)  # XOR is its own inverse

    return MockKeyManager()


@pytest.fixture
def image_store(temp_dir, mock_db, mock_keys):
    """Create an ImageStore instance for testing."""
    images_dir = temp_dir / "images"
    return ImageStore(
        db=mock_db,
        keys=mock_keys,
        images_dir=images_dir,
        session_id="test-session-123",
    )


# =============================================================================
# STORE AND RETRIEVE ROUND-TRIP
# =============================================================================

class TestStoreRetrieveRoundTrip:
    """Tests for storing and retrieving encrypted images."""

    def test_store_and_retrieve_image(self, image_store):
        """Store an image and retrieve it unchanged."""
        # Create test image data
        original_data = b"PNG\x89\x50\x4e\x47\x0d\x0a" + b"\x00" * 1000
        job_id = "job-001"

        # Store
        info = image_store.store(
            job_id=job_id,
            file_type=ImageFileType.REDACTED,
            image_bytes=original_data,
            original_filename="test.png",
            content_type="image/png",
        )

        assert info.job_id == job_id
        assert info.file_type == ImageFileType.REDACTED
        assert info.size_bytes == len(original_data)
        assert info.sha256_hash == hashlib.sha256(original_data).hexdigest()

        # Retrieve
        result = image_store.retrieve(job_id, ImageFileType.REDACTED)
        assert result is not None

        retrieved_data, retrieved_info = result
        assert retrieved_data == original_data
        assert retrieved_info.sha256_hash == info.sha256_hash

    def test_store_different_file_types(self, image_store):
        """Store different file types for same job."""
        job_id = "job-002"

        # Store face_blurred
        face_data = b"FACE" + b"\x00" * 100
        face_info = image_store.store(
            job_id=job_id,
            file_type=ImageFileType.FACE_BLURRED,
            image_bytes=face_data,
            original_filename="face.png",
            content_type="image/png",
        )

        # Store redacted
        redacted_data = b"REDACTED" + b"\x00" * 100
        redacted_info = image_store.store(
            job_id=job_id,
            file_type=ImageFileType.REDACTED,
            image_bytes=redacted_data,
            original_filename="redacted.png",
            content_type="image/png",
        )

        # Both should be retrievable
        face_result = image_store.retrieve(job_id, ImageFileType.FACE_BLURRED)
        redacted_result = image_store.retrieve(job_id, ImageFileType.REDACTED)

        assert face_result is not None
        assert redacted_result is not None
        assert face_result[0] == face_data
        assert redacted_result[0] == redacted_data

    def test_store_pdf_file_type(self, image_store):
        """Store redacted PDF."""
        job_id = "job-003"
        pdf_data = b"%PDF-1.4" + b"\x00" * 500

        info = image_store.store(
            job_id=job_id,
            file_type=ImageFileType.REDACTED_PDF,
            image_bytes=pdf_data,
            original_filename="document.pdf",
            content_type="application/pdf",
        )

        assert info.file_type == ImageFileType.REDACTED_PDF
        assert "pdf.enc" in info.encrypted_path

        result = image_store.retrieve(job_id, ImageFileType.REDACTED_PDF)
        assert result is not None
        assert result[0] == pdf_data


# =============================================================================
# INTEGRITY VERIFICATION
# =============================================================================

class TestIntegrityVerification:
    """Tests for SHA-256 integrity verification."""

    def test_sha256_hash_stored_correctly(self, image_store):
        """Verify SHA-256 hash is calculated and stored."""
        data = b"test image data with specific content"
        expected_hash = hashlib.sha256(data).hexdigest()

        info = image_store.store(
            job_id="hash-test",
            file_type=ImageFileType.REDACTED,
            image_bytes=data,
            original_filename="test.png",
            content_type="image/png",
        )

        assert info.sha256_hash == expected_hash

    def test_corrupted_file_detected(self, image_store, temp_dir):
        """Corrupted file should fail integrity check."""
        data = b"original uncorrupted data"

        info = image_store.store(
            job_id="corrupt-test",
            file_type=ImageFileType.REDACTED,
            image_bytes=data,
            original_filename="test.png",
            content_type="image/png",
        )

        # Corrupt the file on disk
        encrypted_path = temp_dir / info.encrypted_path
        corrupted = encrypted_path.read_bytes()
        encrypted_path.write_bytes(corrupted[:-10] + b"CORRUPTED!")

        # Retrieve should fail due to integrity check
        result = image_store.retrieve("corrupt-test", ImageFileType.REDACTED)
        assert result is None  # Should return None for failed integrity


# =============================================================================
# METADATA OPERATIONS
# =============================================================================

class TestMetadataOperations:
    """Tests for metadata storage and retrieval."""

    def test_get_info_without_decrypting(self, image_store):
        """Get metadata without decrypting file."""
        data = b"image data"

        image_store.store(
            job_id="info-test",
            file_type=ImageFileType.REDACTED,
            image_bytes=data,
            original_filename="original.png",
            content_type="image/png",
        )

        info = image_store.get_info("info-test", ImageFileType.REDACTED)

        assert info is not None
        assert info.job_id == "info-test"
        assert info.original_filename == "original.png"
        assert info.content_type == "image/png"
        assert info.size_bytes == len(data)

    def test_get_info_nonexistent(self, image_store):
        """Get info for nonexistent file returns None."""
        info = image_store.get_info("nonexistent", ImageFileType.REDACTED)
        assert info is None

    def test_has_redacted_image(self, image_store):
        """Check if redacted image exists."""
        # Initially no image
        assert image_store.has_redacted_image("check-test") is False

        # Store redacted image
        image_store.store(
            job_id="check-test",
            file_type=ImageFileType.REDACTED,
            image_bytes=b"data",
            original_filename="test.png",
            content_type="image/png",
        )

        assert image_store.has_redacted_image("check-test") is True

    def test_has_redacted_image_pdf(self, image_store):
        """has_redacted_image should also check for PDF."""
        image_store.store(
            job_id="pdf-check",
            file_type=ImageFileType.REDACTED_PDF,
            image_bytes=b"%PDF",
            original_filename="doc.pdf",
            content_type="application/pdf",
        )

        assert image_store.has_redacted_image("pdf-check") is True

    def test_list_for_job(self, image_store):
        """List all files for a job."""
        job_id = "list-test"

        # Store multiple types
        image_store.store(
            job_id=job_id,
            file_type=ImageFileType.FACE_BLURRED,
            image_bytes=b"face",
            original_filename="face.png",
            content_type="image/png",
        )

        image_store.store(
            job_id=job_id,
            file_type=ImageFileType.REDACTED,
            image_bytes=b"redacted",
            original_filename="redacted.png",
            content_type="image/png",
        )

        files = image_store.list_for_job(job_id)

        assert len(files) == 2
        types = {f.file_type for f in files}
        assert ImageFileType.FACE_BLURRED in types
        assert ImageFileType.REDACTED in types


# =============================================================================
# DELETION
# =============================================================================

class TestDeletion:
    """Tests for file deletion."""

    def test_delete_specific_type(self, image_store, temp_dir):
        """Delete specific file type for a job."""
        job_id = "delete-test"

        # Store both types
        face_info = image_store.store(
            job_id=job_id,
            file_type=ImageFileType.FACE_BLURRED,
            image_bytes=b"face",
            original_filename="face.png",
            content_type="image/png",
        )

        redacted_info = image_store.store(
            job_id=job_id,
            file_type=ImageFileType.REDACTED,
            image_bytes=b"redacted",
            original_filename="redacted.png",
            content_type="image/png",
        )

        # Delete only face_blurred
        deleted = image_store.delete(job_id, ImageFileType.FACE_BLURRED)
        assert deleted == 1

        # Face blurred should be gone
        assert image_store.retrieve(job_id, ImageFileType.FACE_BLURRED) is None

        # Redacted should still exist
        assert image_store.retrieve(job_id, ImageFileType.REDACTED) is not None

    def test_delete_all_for_job(self, image_store):
        """Delete all files for a job."""
        job_id = "delete-all-test"

        # Store multiple types
        image_store.store(
            job_id=job_id,
            file_type=ImageFileType.FACE_BLURRED,
            image_bytes=b"face",
            original_filename="face.png",
            content_type="image/png",
        )

        image_store.store(
            job_id=job_id,
            file_type=ImageFileType.REDACTED,
            image_bytes=b"redacted",
            original_filename="redacted.png",
            content_type="image/png",
        )

        # Delete all
        deleted = image_store.delete(job_id)
        assert deleted == 2

        # Both should be gone
        assert image_store.retrieve(job_id, ImageFileType.FACE_BLURRED) is None
        assert image_store.retrieve(job_id, ImageFileType.REDACTED) is None


# =============================================================================
# ORPHAN CLEANUP
# =============================================================================

class TestOrphanCleanup:
    """Tests for orphaned file cleanup."""

    def test_cleanup_orphaned_files(self, image_store, temp_dir):
        """Remove files not tracked in database."""
        # Create orphaned file directly on disk
        images_dir = temp_dir / "images"
        images_dir.mkdir(exist_ok=True)

        orphan_path = images_dir / "orphan_job_redacted.enc"
        orphan_path.write_bytes(b"orphaned encrypted data")

        # Also create a tracked file
        image_store.store(
            job_id="tracked-job",
            file_type=ImageFileType.REDACTED,
            image_bytes=b"tracked",
            original_filename="tracked.png",
            content_type="image/png",
        )

        # Run cleanup
        removed = image_store.cleanup_orphaned_files()

        assert removed == 1
        assert not orphan_path.exists()

        # Tracked file should still exist
        assert image_store.retrieve("tracked-job", ImageFileType.REDACTED) is not None


# =============================================================================
# STORAGE STATISTICS
# =============================================================================

class TestStorageStatistics:
    """Tests for storage statistics."""

    def test_get_storage_stats(self, image_store, temp_dir):
        """Get storage statistics."""
        # Store some files
        image_store.store(
            job_id="stats-1",
            file_type=ImageFileType.REDACTED,
            image_bytes=b"a" * 1000,
            original_filename="test1.png",
            content_type="image/png",
        )

        image_store.store(
            job_id="stats-2",
            file_type=ImageFileType.REDACTED,
            image_bytes=b"b" * 2000,
            original_filename="test2.png",
            content_type="image/png",
        )

        stats = image_store.get_storage_stats()

        assert stats["file_count"] == 2
        assert stats["job_count"] == 2
        assert stats["total_plaintext_bytes"] == 3000
        assert stats["total_encrypted_bytes"] > 0
        assert "images" in stats["images_dir"]

    def test_stats_empty_store(self, image_store):
        """Stats for empty store."""
        stats = image_store.get_storage_stats()

        assert stats["file_count"] == 0
        assert stats["job_count"] == 0
        assert stats["total_plaintext_bytes"] == 0


# =============================================================================
# ERROR HANDLING
# =============================================================================

class TestErrorHandling:
    """Tests for error handling scenarios."""

    def test_retrieve_nonexistent_job(self, image_store):
        """Retrieve returns None for nonexistent job."""
        result = image_store.retrieve("nonexistent-job", ImageFileType.REDACTED)
        assert result is None

    def test_retrieve_missing_file_on_disk(self, image_store, temp_dir):
        """Handle case where DB has record but file is missing."""
        # Store a file
        image_store.store(
            job_id="missing-file",
            file_type=ImageFileType.REDACTED,
            image_bytes=b"data",
            original_filename="test.png",
            content_type="image/png",
        )

        # Delete the file but not the DB record
        images_dir = temp_dir / "images"
        for f in images_dir.glob("*.enc"):
            f.unlink()

        # Retrieve should handle gracefully
        result = image_store.retrieve("missing-file", ImageFileType.REDACTED)
        assert result is None

    def test_store_overwrites_existing(self, image_store):
        """Storing same job/type overwrites existing."""
        job_id = "overwrite-test"

        # Store initial
        image_store.store(
            job_id=job_id,
            file_type=ImageFileType.REDACTED,
            image_bytes=b"original",
            original_filename="v1.png",
            content_type="image/png",
        )

        # Store replacement
        image_store.store(
            job_id=job_id,
            file_type=ImageFileType.REDACTED,
            image_bytes=b"replacement",
            original_filename="v2.png",
            content_type="image/png",
        )

        # Should get replacement
        result = image_store.retrieve(job_id, ImageFileType.REDACTED)
        assert result is not None
        assert result[0] == b"replacement"


# =============================================================================
# IMAGE FILE INFO DATACLASS
# =============================================================================

class TestImageFileInfo:
    """Tests for ImageFileInfo dataclass."""

    def test_image_file_info_creation(self):
        """Create ImageFileInfo with all fields."""
        now = datetime.now(timezone.utc)

        info = ImageFileInfo(
            job_id="test-job",
            file_type=ImageFileType.REDACTED,
            encrypted_path="images/test.enc",
            original_filename="original.png",
            content_type="image/png",
            sha256_hash="abc123" * 10 + "ab",  # 64 chars
            size_bytes=1024,
            created_at=now,
        )

        assert info.job_id == "test-job"
        assert info.file_type == ImageFileType.REDACTED
        assert info.size_bytes == 1024


class TestImageFileType:
    """Tests for ImageFileType enum."""

    def test_enum_values(self):
        """Verify enum values."""
        assert ImageFileType.FACE_BLURRED.value == "face_blurred"
        assert ImageFileType.REDACTED.value == "redacted"
        assert ImageFileType.REDACTED_PDF.value == "redacted_pdf"

    def test_enum_string_conversion(self):
        """Enum can be used as string."""
        ft = ImageFileType.REDACTED
        assert str(ft.value) == "redacted"


# =============================================================================
# ENCRYPTION VERIFICATION
# =============================================================================

class TestEncryptionVerification:
    """Tests to verify encryption is actually happening."""

    def test_stored_file_is_encrypted(self, image_store, temp_dir):
        """Verify stored file is not plaintext."""
        plaintext = b"PLAINTEXT_HEADER_EASILY_READABLE_CONTENT"

        info = image_store.store(
            job_id="encryption-test",
            file_type=ImageFileType.REDACTED,
            image_bytes=plaintext,
            original_filename="test.png",
            content_type="image/png",
        )

        # Read the encrypted file directly
        encrypted_path = temp_dir / info.encrypted_path
        encrypted_content = encrypted_path.read_bytes()

        # Encrypted content should NOT contain plaintext
        assert b"PLAINTEXT_HEADER" not in encrypted_content
        assert b"EASILY_READABLE" not in encrypted_content

    def test_encryption_is_reversible(self, image_store):
        """Verify encrypt/decrypt round-trip works."""
        original = b"Test data for encryption round-trip verification"

        info = image_store.store(
            job_id="roundtrip-test",
            file_type=ImageFileType.REDACTED,
            image_bytes=original,
            original_filename="test.png",
            content_type="image/png",
        )

        result = image_store.retrieve("roundtrip-test", ImageFileType.REDACTED)

        assert result is not None
        assert result[0] == original


# =============================================================================
# DIRECTORY HANDLING
# =============================================================================

class TestDirectoryHandling:
    """Tests for directory creation and handling."""

    def test_creates_images_directory(self, temp_dir, mock_db, mock_keys):
        """ImageStore creates images directory if not exists."""
        images_dir = temp_dir / "new_images_dir"
        assert not images_dir.exists()

        store = ImageStore(
            db=mock_db,
            keys=mock_keys,
            images_dir=images_dir,
            session_id="test",
        )

        assert images_dir.exists()

    def test_handles_existing_directory(self, temp_dir, mock_db, mock_keys):
        """ImageStore handles existing directory gracefully."""
        images_dir = temp_dir / "existing_dir"
        images_dir.mkdir()

        # Should not raise
        store = ImageStore(
            db=mock_db,
            keys=mock_keys,
            images_dir=images_dir,
            session_id="test",
        )

        assert images_dir.exists()
