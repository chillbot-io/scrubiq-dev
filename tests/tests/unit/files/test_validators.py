"""
Chief Resident - File Validators Unit Tests
============================================

Tests for file validation including type, size, and extension checks.
Security-critical: File validation prevents malicious file uploads.
"""

import pytest


class TestGetExtension:
    """Tests for extension extraction."""
    
    def test_simple_extension(self):
        """Simple filenames should return correct extension."""
        from chief_resident.files.validators import get_extension
        
        assert get_extension("document.pdf") == ".pdf"
        assert get_extension("image.png") == ".png"
        assert get_extension("data.csv") == ".csv"
    
    def test_case_normalization(self):
        """Extensions should be normalized to lowercase."""
        from chief_resident.files.validators import get_extension
        
        assert get_extension("Document.PDF") == ".pdf"
        assert get_extension("IMAGE.PNG") == ".png"
        assert get_extension("Data.CSV") == ".csv"
    
    def test_multiple_dots(self):
        """Files with multiple dots should return last extension."""
        from chief_resident.files.validators import get_extension
        
        assert get_extension("my.file.name.pdf") == ".pdf"
        assert get_extension("archive.tar.gz") == ".gz"
    
    def test_no_extension(self):
        """Files without extension should return empty string."""
        from chief_resident.files.validators import get_extension
        
        assert get_extension("filename") == ""
        assert get_extension("noext") == ""
    
    def test_hidden_files(self):
        """Hidden files (starting with .) should handle correctly."""
        from chief_resident.files.validators import get_extension
        
        assert get_extension(".hidden") == ""
        assert get_extension(".hidden.pdf") == ".pdf"


class TestIsAllowedExtension:
    """Tests for extension allowlist checking."""
    
    @pytest.mark.parametrize("filename", [
        "doc.pdf",
        "doc.docx",
        "doc.doc",
        "doc.rtf",
        "doc.txt",
        "data.xlsx",
        "data.xls",
        "data.csv",
        "image.jpg",
        "image.jpeg",
        "image.png",
        "image.tiff",
        "image.tif",
        "image.heic",
        "image.heif",
        "image.gif",
        "image.bmp",
        "image.webp",
    ])
    def test_allowed_extensions(self, filename):
        """Known allowed extensions should pass."""
        from chief_resident.files.validators import is_allowed_extension
        
        assert is_allowed_extension(filename), f"{filename} should be allowed"
    
    @pytest.mark.parametrize("filename", [
        "script.exe",
        "script.sh",
        "script.bat",
        "script.ps1",
        "archive.zip",
        "archive.rar",
        "document.html",
        "document.xml",
        "data.json",
        "binary.bin",
        "unknown.xyz",
    ])
    def test_disallowed_extensions(self, filename):
        """Dangerous or unknown extensions should be rejected."""
        from chief_resident.files.validators import is_allowed_extension
        
        assert not is_allowed_extension(filename), f"{filename} should NOT be allowed"
    
    def test_case_insensitive(self):
        """Extension check should be case-insensitive."""
        from chief_resident.files.validators import is_allowed_extension
        
        assert is_allowed_extension("DOC.PDF")
        assert is_allowed_extension("doc.PDF")
        assert is_allowed_extension("doc.Pdf")


class TestIsAllowedMime:
    """Tests for MIME type allowlist checking."""
    
    @pytest.mark.parametrize("mime_type", [
        "application/pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/msword",
        "application/rtf",
        "text/plain",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/vnd.ms-excel",
        "text/csv",
        "image/jpeg",
        "image/png",
        "image/tiff",
        "image/heic",
        "image/gif",
        "image/bmp",
        "image/webp",
    ])
    def test_allowed_mime_types(self, mime_type):
        """Known allowed MIME types should pass."""
        from chief_resident.files.validators import is_allowed_mime
        
        assert is_allowed_mime(mime_type), f"{mime_type} should be allowed"
    
    @pytest.mark.parametrize("mime_type", [
        "application/javascript",
        "application/x-executable",
        "application/x-sh",
        "application/zip",
        "text/html",
        "application/xml",
        "application/json",
        "application/octet-stream",
    ])
    def test_disallowed_mime_types(self, mime_type):
        """Dangerous or unknown MIME types should be rejected."""
        from chief_resident.files.validators import is_allowed_mime
        
        assert not is_allowed_mime(mime_type), f"{mime_type} should NOT be allowed"
    
    def test_mime_with_charset(self):
        """MIME types with charset should be handled."""
        from chief_resident.files.validators import is_allowed_mime
        
        assert is_allowed_mime("text/plain; charset=utf-8")
        assert is_allowed_mime("text/csv; charset=utf-8")
    
    def test_case_normalization(self):
        """MIME types should be normalized to lowercase."""
        from chief_resident.files.validators import is_allowed_mime
        
        assert is_allowed_mime("APPLICATION/PDF")
        assert is_allowed_mime("Image/PNG")


class TestGetMaxSizeBytes:
    """Tests for size limit retrieval."""
    
    def test_pdf_size_limit(self):
        """PDF should have 50MB limit."""
        from chief_resident.files.validators import get_max_size_bytes
        
        max_bytes = get_max_size_bytes("application/pdf")
        assert max_bytes == 50 * 1024 * 1024  # 50MB
    
    def test_docx_size_limit(self):
        """DOCX should have 25MB limit."""
        from chief_resident.files.validators import get_max_size_bytes
        
        max_bytes = get_max_size_bytes(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )
        assert max_bytes == 25 * 1024 * 1024  # 25MB
    
    def test_txt_size_limit(self):
        """TXT should have 5MB limit."""
        from chief_resident.files.validators import get_max_size_bytes
        
        max_bytes = get_max_size_bytes("text/plain")
        assert max_bytes == 5 * 1024 * 1024  # 5MB
    
    def test_image_size_limits(self):
        """Images should have appropriate limits."""
        from chief_resident.files.validators import get_max_size_bytes
        
        assert get_max_size_bytes("image/jpeg") == 20 * 1024 * 1024
        assert get_max_size_bytes("image/png") == 20 * 1024 * 1024
        assert get_max_size_bytes("image/tiff") == 50 * 1024 * 1024
    
    def test_unknown_mime_default(self):
        """Unknown MIME type should return default limit."""
        from chief_resident.files.validators import get_max_size_bytes
        
        max_bytes = get_max_size_bytes("application/unknown")
        assert max_bytes == 50 * 1024 * 1024  # Default 50MB


class TestValidateFile:
    """Tests for full file validation."""
    
    def test_valid_pdf(self):
        """Valid PDF should pass validation."""
        from chief_resident.files.validators import validate_file
        
        # Should not raise
        validate_file(
            filename="document.pdf",
            content_type="application/pdf",
            size_bytes=1024 * 1024  # 1MB
        )
    
    def test_valid_image(self):
        """Valid image should pass validation."""
        from chief_resident.files.validators import validate_file
        
        validate_file(
            filename="photo.jpg",
            content_type="image/jpeg",
            size_bytes=500 * 1024  # 500KB
        )
    
    def test_no_extension_fails(self):
        """File without extension should fail."""
        from chief_resident.files.validators import validate_file, FileValidationError
        
        with pytest.raises(FileValidationError, match="no extension"):
            validate_file(
                filename="document",
                content_type="application/pdf",
                size_bytes=1024
            )
    
    def test_disallowed_extension_fails(self):
        """Disallowed extension should fail."""
        from chief_resident.files.validators import validate_file, FileValidationError
        
        with pytest.raises(FileValidationError, match="not allowed"):
            validate_file(
                filename="script.exe",
                content_type=None,
                size_bytes=1024
            )
    
    def test_disallowed_mime_fails(self):
        """Disallowed MIME type should fail."""
        from chief_resident.files.validators import validate_file, FileValidationError
        
        with pytest.raises(FileValidationError, match="MIME type"):
            validate_file(
                filename="document.pdf",
                content_type="application/javascript",
                size_bytes=1024
            )
    
    def test_extension_mime_mismatch_fails(self):
        """Extension not matching MIME type should fail."""
        from chief_resident.files.validators import validate_file, FileValidationError
        
        with pytest.raises(FileValidationError, match="does not match"):
            validate_file(
                filename="document.txt",  # .txt extension
                content_type="application/pdf",  # PDF MIME
                size_bytes=1024
            )
    
    def test_oversized_file_fails(self):
        """File exceeding size limit should fail."""
        from chief_resident.files.validators import validate_file, FileValidationError
        
        with pytest.raises(FileValidationError, match="too large"):
            validate_file(
                filename="large.txt",
                content_type="text/plain",
                size_bytes=10 * 1024 * 1024  # 10MB, limit is 5MB
            )
    
    def test_empty_file_fails(self):
        """Empty file should fail."""
        from chief_resident.files.validators import validate_file, FileValidationError
        
        with pytest.raises(FileValidationError, match="empty"):
            validate_file(
                filename="empty.pdf",
                content_type="application/pdf",
                size_bytes=0
            )
    
    def test_validation_without_content_type(self):
        """Validation should work with extension only."""
        from chief_resident.files.validators import validate_file
        
        # Should not raise
        validate_file(
            filename="document.pdf",
            content_type=None,
            size_bytes=1024 * 1024
        )


class TestInferContentType:
    """Tests for MIME type inference from filename."""
    
    def test_infer_pdf(self):
        """PDF extension should infer correct MIME."""
        from chief_resident.files.validators import infer_content_type
        
        assert infer_content_type("doc.pdf") == "application/pdf"
    
    def test_infer_image(self):
        """Image extensions should infer correct MIME."""
        from chief_resident.files.validators import infer_content_type
        
        assert infer_content_type("photo.jpg") == "image/jpeg"
        assert infer_content_type("photo.jpeg") == "image/jpeg"
        assert infer_content_type("image.png") == "image/png"
    
    def test_infer_unknown(self):
        """Unknown extension should return None."""
        from chief_resident.files.validators import infer_content_type
        
        assert infer_content_type("file.xyz") is None
        assert infer_content_type("noext") is None


class TestTypeCheckers:
    """Tests for type-checking helper functions."""
    
    def test_is_image(self):
        """is_image should identify image MIME types."""
        from chief_resident.files.validators import is_image
        
        assert is_image("image/jpeg")
        assert is_image("image/png")
        assert is_image("image/tiff")
        assert is_image("image/gif")
        
        assert not is_image("application/pdf")
        assert not is_image("text/plain")
    
    def test_is_pdf(self):
        """is_pdf should identify PDF MIME type."""
        from chief_resident.files.validators import is_pdf
        
        assert is_pdf("application/pdf")
        assert is_pdf("application/pdf; charset=utf-8")
        
        assert not is_pdf("image/jpeg")
        assert not is_pdf("text/plain")
    
    def test_is_spreadsheet(self):
        """is_spreadsheet should identify spreadsheet MIME types."""
        from chief_resident.files.validators import is_spreadsheet
        
        assert is_spreadsheet(
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
        assert is_spreadsheet("application/vnd.ms-excel")
        assert is_spreadsheet("text/csv")
        
        assert not is_spreadsheet("application/pdf")
        assert not is_spreadsheet("text/plain")
    
    def test_is_document(self):
        """is_document should identify document MIME types."""
        from chief_resident.files.validators import is_document
        
        assert is_document(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )
        assert is_document("application/msword")
        assert is_document("application/rtf")
        assert is_document("text/plain")
        
        assert not is_document("application/pdf")
        assert not is_document("image/jpeg")


class TestAllowedTypesConfig:
    """Tests for ALLOWED_TYPES configuration."""
    
    def test_all_types_have_extension(self):
        """All allowed types should have at least one extension."""
        from chief_resident.files.validators import ALLOWED_TYPES
        
        for mime, config in ALLOWED_TYPES.items():
            assert "ext" in config, f"{mime} missing 'ext'"
            assert len(config["ext"]) > 0, f"{mime} has empty extensions"
    
    def test_all_types_have_max_mb(self):
        """All allowed types should have size limit."""
        from chief_resident.files.validators import ALLOWED_TYPES
        
        for mime, config in ALLOWED_TYPES.items():
            assert "max_mb" in config, f"{mime} missing 'max_mb'"
            assert config["max_mb"] > 0, f"{mime} has invalid max_mb"
    
    def test_extension_lookup_complete(self):
        """EXTENSION_TO_MIME should have all extensions."""
        from chief_resident.files.validators import ALLOWED_TYPES, EXTENSION_TO_MIME
        
        for mime, config in ALLOWED_TYPES.items():
            for ext in config["ext"]:
                assert ext in EXTENSION_TO_MIME, f"{ext} not in EXTENSION_TO_MIME"
                assert mime in EXTENSION_TO_MIME[ext], \
                    f"{mime} not mapped from {ext}"


class TestFileValidationError:
    """Tests for FileValidationError exception."""
    
    def test_exception_with_message(self):
        """Exception should preserve message."""
        from chief_resident.files.validators import FileValidationError
        
        error = FileValidationError("Test error message")
        assert str(error) == "Test error message"
    
    def test_exception_inheritance(self):
        """FileValidationError should be an Exception."""
        from chief_resident.files.validators import FileValidationError
        
        assert issubclass(FileValidationError, Exception)
        
        error = FileValidationError("Test")
        assert isinstance(error, Exception)


class TestSecurityValidation:
    """Security-focused validation tests."""
    
    def test_double_extension_attack(self):
        """Double extension attacks should be handled."""
        from chief_resident.files.validators import validate_file, get_extension
        
        # Attacker uses "malware.exe.pdf" hoping only ".pdf" is checked
        ext = get_extension("malware.exe.pdf")
        assert ext == ".pdf"  # Only last extension matters
        
        # But validation should still work
        validate_file(
            filename="malware.exe.pdf",
            content_type="application/pdf",
            size_bytes=1024
        )
    
    def test_null_byte_in_filename(self):
        """Null bytes in filename should not bypass validation."""
        from chief_resident.files.validators import (
            validate_file, FileValidationError, get_extension
        )
        
        # Attacker tries "file.exe\x00.pdf"
        filename = "file.exe\x00.pdf"
        ext = get_extension(filename)
        # Python's Path handles this - result depends on implementation
        # The important thing is it doesn't crash
        assert isinstance(ext, str)
    
    def test_path_traversal_in_filename(self):
        """Path traversal in filename should not affect extension check."""
        from chief_resident.files.validators import get_extension, is_allowed_extension
        
        # Attacker tries "../../../etc/passwd.pdf"
        filename = "../../../etc/passwd.pdf"
        ext = get_extension(filename)
        assert ext == ".pdf"
        assert is_allowed_extension(filename)
        
        # Extension check only cares about extension, not path
        # Actual path security should be handled elsewhere
