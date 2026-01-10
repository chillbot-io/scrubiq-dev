"""
Secure Temp Storage Tests - Comprehensive Coverage
=================================================

Tests for chief_resident/files/temp_storage.py - secure temporary storage.

Key functionality tested:
- SecureTempDir creation and cleanup
- Page read/write operations
- Context manager behavior
- Permissions (restricted access)
- Cleanup on exit

Run with: pytest tests/test_temp_storage.py -v
"""

import os
import stat
import tempfile
import threading
from pathlib import Path
from typing import List
import pytest

from chief_resident.files.temp_storage import (
    SecureTempDir,
    _active_temp_dirs,
    _cleanup_on_exit,
)


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def temp_base_dir():
    """Create a temporary base directory for tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def secure_temp_dir(temp_base_dir):
    """Create a SecureTempDir instance."""
    return SecureTempDir(job_id="test-job-123", base_dir=temp_base_dir)


# =============================================================================
# CREATION TESTS
# =============================================================================

class TestSecureTempDirCreation:
    """Test SecureTempDir creation."""

    def test_creation_with_job_id(self, temp_base_dir):
        """SecureTempDir should be creatable with job_id."""
        temp_dir = SecureTempDir(job_id="job-abc", base_dir=temp_base_dir)

        assert temp_dir.job_id == "job-abc"
        assert temp_dir.base_dir == temp_base_dir

    def test_creation_uses_system_temp_by_default(self):
        """SecureTempDir should use system temp if base_dir not provided."""
        temp_dir = SecureTempDir(job_id="job-123")

        assert temp_dir.base_dir == Path(tempfile.gettempdir())

    def test_path_none_before_create(self, secure_temp_dir):
        """path should be None before create() is called."""
        assert secure_temp_dir.path is None

    def test_create_returns_path(self, secure_temp_dir):
        """create() should return Path to created directory."""
        try:
            path = secure_temp_dir.create()

            assert isinstance(path, Path)
            assert path.exists()
            assert path.is_dir()
        finally:
            secure_temp_dir.cleanup()

    def test_create_sets_path_property(self, secure_temp_dir):
        """create() should set the path property."""
        try:
            path = secure_temp_dir.create()

            assert secure_temp_dir.path == path
        finally:
            secure_temp_dir.cleanup()

    def test_create_includes_job_id_in_name(self, secure_temp_dir):
        """Created directory name should include job_id."""
        try:
            path = secure_temp_dir.create()

            assert "test-job-123" in str(path)
        finally:
            secure_temp_dir.cleanup()

    def test_create_includes_prefix(self, secure_temp_dir):
        """Created directory name should include 'chief_resident' prefix."""
        try:
            path = secure_temp_dir.create()

            assert "chief_resident" in str(path)
        finally:
            secure_temp_dir.cleanup()

    def test_create_idempotent(self, secure_temp_dir):
        """Multiple create() calls should return same path."""
        try:
            path1 = secure_temp_dir.create()
            path2 = secure_temp_dir.create()

            assert path1 == path2
        finally:
            secure_temp_dir.cleanup()


# =============================================================================
# PERMISSIONS TESTS
# =============================================================================

class TestSecureTempDirPermissions:
    """Test SecureTempDir permission settings."""

    def test_directory_has_restricted_permissions(self, secure_temp_dir):
        """Directory should have 700 permissions (owner only)."""
        try:
            path = secure_temp_dir.create()

            mode = path.stat().st_mode
            # Check owner permissions only (rwx)
            # 0o700 = owner rwx, group ---, others ---
            assert mode & 0o777 == 0o700
        finally:
            secure_temp_dir.cleanup()

    def test_directory_not_world_readable(self, secure_temp_dir):
        """Directory should not be world readable."""
        try:
            path = secure_temp_dir.create()

            mode = path.stat().st_mode

            # Should not have world read
            assert not (mode & stat.S_IROTH)
            # Should not have world write
            assert not (mode & stat.S_IWOTH)
            # Should not have world execute
            assert not (mode & stat.S_IXOTH)
        finally:
            secure_temp_dir.cleanup()


# =============================================================================
# CLEANUP TESTS
# =============================================================================

class TestSecureTempDirCleanup:
    """Test SecureTempDir cleanup behavior."""

    def test_cleanup_removes_directory(self, secure_temp_dir):
        """cleanup() should remove the directory."""
        path = secure_temp_dir.create()
        assert path.exists()

        secure_temp_dir.cleanup()

        assert not path.exists()

    def test_cleanup_sets_path_to_none(self, secure_temp_dir):
        """cleanup() should set path to None."""
        secure_temp_dir.create()

        secure_temp_dir.cleanup()

        assert secure_temp_dir.path is None

    def test_cleanup_removes_contents(self, secure_temp_dir):
        """cleanup() should remove all contents."""
        path = secure_temp_dir.create()

        # Create some files
        (path / "file1.txt").write_text("content1")
        (path / "file2.txt").write_text("content2")
        subdir = path / "subdir"
        subdir.mkdir()
        (subdir / "file3.txt").write_text("content3")

        secure_temp_dir.cleanup()

        assert not path.exists()

    def test_cleanup_safe_to_call_multiple_times(self, secure_temp_dir):
        """cleanup() should be safe to call multiple times."""
        secure_temp_dir.create()

        secure_temp_dir.cleanup()
        secure_temp_dir.cleanup()  # Should not raise
        secure_temp_dir.cleanup()  # Should not raise

    def test_cleanup_safe_without_create(self, secure_temp_dir):
        """cleanup() should be safe to call without create()."""
        secure_temp_dir.cleanup()  # Should not raise


# =============================================================================
# CONTEXT MANAGER TESTS
# =============================================================================

class TestSecureTempDirContextManager:
    """Test SecureTempDir context manager behavior."""

    def test_context_manager_creates_directory(self, temp_base_dir):
        """Context manager should create directory on enter."""
        with SecureTempDir("job-ctx", base_dir=temp_base_dir) as path:
            assert path.exists()
            assert path.is_dir()

    def test_context_manager_cleans_up_on_exit(self, temp_base_dir):
        """Context manager should cleanup on exit."""
        path_ref = None

        with SecureTempDir("job-ctx", base_dir=temp_base_dir) as path:
            path_ref = path
            assert path.exists()

        assert not path_ref.exists()

    def test_context_manager_cleans_up_on_exception(self, temp_base_dir):
        """Context manager should cleanup even on exception."""
        path_ref = None

        with pytest.raises(ValueError):
            with SecureTempDir("job-ctx", base_dir=temp_base_dir) as path:
                path_ref = path
                raise ValueError("Test exception")

        assert not path_ref.exists()

    def test_context_manager_with_file_operations(self, temp_base_dir):
        """Context manager should work with file operations."""
        with SecureTempDir("job-ctx", base_dir=temp_base_dir) as path:
            # Write a file
            test_file = path / "test.txt"
            test_file.write_text("Hello, World!")

            # Read it back
            content = test_file.read_text()
            assert content == "Hello, World!"


# =============================================================================
# PAGE OPERATIONS TESTS
# =============================================================================

class TestSecureTempDirPageOperations:
    """Test SecureTempDir page read/write operations."""

    def test_write_page(self, secure_temp_dir):
        """write_page should write page data."""
        try:
            secure_temp_dir.create()

            data = b"PNG image data here"
            path = secure_temp_dir.write_page(0, data)

            assert path.exists()
            assert path.read_bytes() == data
        finally:
            secure_temp_dir.cleanup()

    def test_write_page_naming(self, secure_temp_dir):
        """write_page should use correct naming convention."""
        try:
            secure_temp_dir.create()

            path = secure_temp_dir.write_page(5, b"data")

            assert "page_0005" in str(path)
            assert path.suffix == ".png"
        finally:
            secure_temp_dir.cleanup()

    def test_write_page_custom_extension(self, secure_temp_dir):
        """write_page should support custom extension."""
        try:
            secure_temp_dir.create()

            path = secure_temp_dir.write_page(0, b"data", ext=".jpg")

            assert path.suffix == ".jpg"
        finally:
            secure_temp_dir.cleanup()

    def test_write_page_without_create_raises(self, secure_temp_dir):
        """write_page should raise if not created."""
        with pytest.raises(RuntimeError):
            secure_temp_dir.write_page(0, b"data")

    def test_read_page(self, secure_temp_dir):
        """read_page should read page data."""
        try:
            secure_temp_dir.create()

            original_data = b"Original page content"
            secure_temp_dir.write_page(0, original_data)

            read_data = secure_temp_dir.read_page(0)

            assert read_data == original_data
        finally:
            secure_temp_dir.cleanup()

    def test_read_page_without_create_raises(self, secure_temp_dir):
        """read_page should raise if not created."""
        with pytest.raises(RuntimeError):
            secure_temp_dir.read_page(0)

    def test_read_nonexistent_page_raises(self, secure_temp_dir):
        """read_page should raise for nonexistent page."""
        try:
            secure_temp_dir.create()

            with pytest.raises(FileNotFoundError):
                secure_temp_dir.read_page(99)
        finally:
            secure_temp_dir.cleanup()

    def test_page_path(self, secure_temp_dir):
        """page_path should return path for page."""
        try:
            secure_temp_dir.create()

            path = secure_temp_dir.page_path(3)

            assert "page_0003" in str(path)
            assert path.suffix == ".png"
        finally:
            secure_temp_dir.cleanup()

    def test_page_path_without_create_raises(self, secure_temp_dir):
        """page_path should raise if not created."""
        with pytest.raises(RuntimeError):
            secure_temp_dir.page_path(0)


# =============================================================================
# LIST PAGES TESTS
# =============================================================================

class TestSecureTempDirListPages:
    """Test SecureTempDir list_pages method."""

    def test_list_pages_empty(self, secure_temp_dir):
        """list_pages should return empty list for empty directory."""
        try:
            secure_temp_dir.create()

            pages = secure_temp_dir.list_pages()

            assert pages == []
        finally:
            secure_temp_dir.cleanup()

    def test_list_pages_returns_pages(self, secure_temp_dir):
        """list_pages should return all page files."""
        try:
            secure_temp_dir.create()

            # Write some pages
            secure_temp_dir.write_page(0, b"page 0")
            secure_temp_dir.write_page(1, b"page 1")
            secure_temp_dir.write_page(2, b"page 2")

            pages = secure_temp_dir.list_pages()

            assert len(pages) == 3
        finally:
            secure_temp_dir.cleanup()

    def test_list_pages_sorted_by_number(self, secure_temp_dir):
        """list_pages should return pages sorted by number."""
        try:
            secure_temp_dir.create()

            # Write pages out of order
            secure_temp_dir.write_page(5, b"page 5")
            secure_temp_dir.write_page(2, b"page 2")
            secure_temp_dir.write_page(10, b"page 10")
            secure_temp_dir.write_page(1, b"page 1")

            pages = secure_temp_dir.list_pages()

            # Extract page numbers
            numbers = [int(p.stem.split("_")[1]) for p in pages]
            assert numbers == sorted(numbers)
        finally:
            secure_temp_dir.cleanup()

    def test_list_pages_filters_by_extension(self, secure_temp_dir):
        """list_pages should filter by extension."""
        try:
            secure_temp_dir.create()

            # Write pages with different extensions
            secure_temp_dir.write_page(0, b"data", ext=".png")
            secure_temp_dir.write_page(1, b"data", ext=".jpg")
            secure_temp_dir.write_page(2, b"data", ext=".png")

            png_pages = secure_temp_dir.list_pages(ext=".png")
            jpg_pages = secure_temp_dir.list_pages(ext=".jpg")

            assert len(png_pages) == 2
            assert len(jpg_pages) == 1
        finally:
            secure_temp_dir.cleanup()

    def test_list_pages_without_create(self, secure_temp_dir):
        """list_pages should return empty list if not created."""
        pages = secure_temp_dir.list_pages()

        assert pages == []


# =============================================================================
# ITER PAGES TESTS
# =============================================================================

class TestSecureTempDirIterPages:
    """Test SecureTempDir iter_pages method."""

    def test_iter_pages(self, secure_temp_dir):
        """iter_pages should iterate over page contents."""
        try:
            secure_temp_dir.create()

            # Write pages
            secure_temp_dir.write_page(0, b"content 0")
            secure_temp_dir.write_page(1, b"content 1")
            secure_temp_dir.write_page(2, b"content 2")

            contents = list(secure_temp_dir.iter_pages())

            assert len(contents) == 3
            assert b"content 0" in contents
            assert b"content 1" in contents
            assert b"content 2" in contents
        finally:
            secure_temp_dir.cleanup()

    def test_iter_pages_empty(self, secure_temp_dir):
        """iter_pages should yield nothing for empty directory."""
        try:
            secure_temp_dir.create()

            contents = list(secure_temp_dir.iter_pages())

            assert contents == []
        finally:
            secure_temp_dir.cleanup()

    def test_iter_pages_is_lazy(self, secure_temp_dir):
        """iter_pages should be lazy (memory efficient)."""
        try:
            secure_temp_dir.create()

            secure_temp_dir.write_page(0, b"data 0")
            secure_temp_dir.write_page(1, b"data 1")

            # Get iterator without consuming
            iterator = secure_temp_dir.iter_pages()

            # Iterator exists
            assert iterator is not None

            # Consume one at a time
            first = next(iterator)
            assert first in (b"data 0", b"data 1")
        finally:
            secure_temp_dir.cleanup()


# =============================================================================
# ACTIVE TEMP DIRS TRACKING TESTS
# =============================================================================

class TestActiveTempDirsTracking:
    """Test tracking of active temp directories."""

    def test_create_adds_to_tracking(self, temp_base_dir):
        """create() should add to active tracking list."""
        initial_count = len(_active_temp_dirs)

        temp_dir = SecureTempDir("track-test", base_dir=temp_base_dir)
        path = temp_dir.create()

        assert len(_active_temp_dirs) == initial_count + 1
        assert path in _active_temp_dirs

        temp_dir.cleanup()

    def test_cleanup_removes_from_tracking(self, temp_base_dir):
        """cleanup() should remove from active tracking list."""
        temp_dir = SecureTempDir("track-test", base_dir=temp_base_dir)
        path = temp_dir.create()

        assert path in _active_temp_dirs

        temp_dir.cleanup()

        assert path not in _active_temp_dirs

    def test_context_manager_removes_from_tracking(self, temp_base_dir):
        """Context manager exit should remove from tracking."""
        initial_count = len(_active_temp_dirs)

        with SecureTempDir("ctx-track", base_dir=temp_base_dir) as path:
            assert path in _active_temp_dirs

        assert len(_active_temp_dirs) == initial_count


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

class TestSecureTempDirEdgeCases:
    """Test edge cases in SecureTempDir."""

    def test_job_id_with_special_characters(self, temp_base_dir):
        """Should handle job IDs with special characters."""
        # UUID-style job ID
        temp_dir = SecureTempDir(
            job_id="550e8400-e29b-41d4-a716-446655440000",
            base_dir=temp_base_dir
        )

        try:
            path = temp_dir.create()
            assert path.exists()
        finally:
            temp_dir.cleanup()

    def test_very_long_job_id(self, temp_base_dir):
        """Should handle very long job IDs."""
        long_id = "x" * 100

        temp_dir = SecureTempDir(job_id=long_id, base_dir=temp_base_dir)

        try:
            path = temp_dir.create()
            assert path.exists()
        finally:
            temp_dir.cleanup()

    def test_multiple_temp_dirs_same_job_id(self, temp_base_dir):
        """Multiple temp dirs with same job ID should have unique paths."""
        temp_dir1 = SecureTempDir("same-job", base_dir=temp_base_dir)
        temp_dir2 = SecureTempDir("same-job", base_dir=temp_base_dir)

        try:
            path1 = temp_dir1.create()
            path2 = temp_dir2.create()

            # Should be different due to UUID suffix
            assert path1 != path2
        finally:
            temp_dir1.cleanup()
            temp_dir2.cleanup()

    def test_large_page_data(self, secure_temp_dir):
        """Should handle large page data."""
        try:
            secure_temp_dir.create()

            # 10MB of data
            large_data = b"x" * (10 * 1024 * 1024)

            path = secure_temp_dir.write_page(0, large_data)
            read_data = secure_temp_dir.read_page(0)

            assert len(read_data) == len(large_data)
        finally:
            secure_temp_dir.cleanup()

    def test_many_pages(self, secure_temp_dir):
        """Should handle many pages."""
        try:
            secure_temp_dir.create()

            # Write 100 pages
            for i in range(100):
                secure_temp_dir.write_page(i, f"page {i}".encode())

            pages = secure_temp_dir.list_pages()
            assert len(pages) == 100

            # Verify order
            for i, path in enumerate(pages):
                assert f"page_{i:04d}" in str(path)
        finally:
            secure_temp_dir.cleanup()


# =============================================================================
# THREAD SAFETY TESTS
# =============================================================================

class TestSecureTempDirThreadSafety:
    """Test SecureTempDir thread safety."""

    def test_concurrent_page_writes(self, secure_temp_dir):
        """Concurrent page writes should be safe."""
        try:
            secure_temp_dir.create()
            errors = []

            def write_page(page_num):
                try:
                    secure_temp_dir.write_page(page_num, f"content {page_num}".encode())
                except Exception as e:
                    errors.append(e)

            threads = [threading.Thread(target=write_page, args=(i,)) for i in range(20)]

            for t in threads:
                t.start()
            for t in threads:
                t.join()

            assert len(errors) == 0

            pages = secure_temp_dir.list_pages()
            assert len(pages) == 20
        finally:
            secure_temp_dir.cleanup()

    def test_concurrent_cleanup_calls(self, temp_base_dir):
        """Concurrent cleanup calls should be safe."""
        temp_dir = SecureTempDir("concurrent-cleanup", base_dir=temp_base_dir)
        temp_dir.create()

        errors = []

        def do_cleanup():
            try:
                temp_dir.cleanup()
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=do_cleanup) for _ in range(10)]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Should not crash, though only first cleanup does anything
        assert len(errors) == 0


# =============================================================================
# CLEANUP ON EXIT TESTS
# =============================================================================

class TestCleanupOnExit:
    """Test cleanup on process exit behavior."""

    def test_cleanup_on_exit_function_exists(self):
        """_cleanup_on_exit function should exist."""
        assert callable(_cleanup_on_exit)

    def test_cleanup_on_exit_handles_empty_list(self):
        """_cleanup_on_exit should handle empty active list."""
        # Save current state
        original = _active_temp_dirs.copy()
        _active_temp_dirs.clear()

        try:
            # Should not crash
            _cleanup_on_exit()
        finally:
            # Restore
            _active_temp_dirs.clear()
            _active_temp_dirs.extend(original)
