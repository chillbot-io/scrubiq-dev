"""
Tests for File Validators Module (files/validators.py).

Comprehensive edge case testing for:
1. sanitize_filename() - Filename sanitization security
2. validate_magic_bytes() - Magic byte validation for all types
3. _validate_text_content() - Text content validation
4. validate_file() - Full file validation pipeline
5. Helper functions - get_extension, is_allowed_*, infer_content_type
"""

import pytest
import tempfile
from pathlib import Path
from unittest.mock import patch

from chief_resident.files.validators import (
    FileValidationError,
    sanitize_filename,
    validate_magic_bytes,
    _validate_text_content,
    _validate_text_file,
    validate_file,
    validate_uploaded_file,
    get_extension,
    is_allowed_extension,
    is_allowed_mime,
    get_max_size_bytes,
    infer_content_type,
    is_image,
    is_pdf,
    is_spreadsheet,
    is_document,
    MAGIC_SIGNATURES,
    ALLOWED_TYPES,
    EXTENSION_TO_MIME,
)


# =============================================================================
# SANITIZE FILENAME TESTS
# =============================================================================

class TestSanitizeFilename:
    """Tests for filename sanitization - security critical."""

    def test_sanitize_empty_returns_unknown(self):
        """Empty filename should return 'unknown'."""
        assert sanitize_filename("") == "unknown"
        assert sanitize_filename(None) == "unknown"  # type: ignore

    def test_sanitize_removes_path_traversal(self):
        """Path traversal attempts must be blocked."""
        dangerous = [
            "../../../etc/passwd",
            "..\\..\\windows\\system32",
            "/etc/passwd",
            "C:\\Windows\\System32\\config",
            "foo/../bar",
        ]
        for path in dangerous:
            result = sanitize_filename(path)
            # Should not contain path separators
            assert "/" not in result
            assert "\\" not in result
            assert ".." not in result or result.startswith("..") is False

    def test_sanitize_removes_null_bytes(self):
        """Null bytes must be removed."""
        result = sanitize_filename("test\x00.txt")
        assert "\x00" not in result

    def test_sanitize_removes_control_characters(self):
        """Control characters (0x00-0x1f) must be removed."""
        for i in range(32):
            char = chr(i)
            result = sanitize_filename(f"test{char}file.txt")
            assert char not in result

    def test_sanitize_removes_dangerous_chars(self):
        """Dangerous characters for HTML/shell must be removed."""
        dangerous_chars = '<>:"/\\|?*\'`$;!&()'
        for char in dangerous_chars:
            result = sanitize_filename(f"test{char}file.txt")
            assert char not in result

    def test_sanitize_collapses_multiple_underscores(self):
        """Multiple underscores should be collapsed."""
        result = sanitize_filename("test___file.txt")
        assert "___" not in result
        assert "__" not in result

    def test_sanitize_collapses_multiple_dots(self):
        """Multiple dots should be collapsed."""
        result = sanitize_filename("test...file.txt")
        assert "..." not in result
        assert ".." not in result

    def test_sanitize_strips_leading_trailing(self):
        """Leading/trailing underscores, dots, spaces should be stripped."""
        result = sanitize_filename("___test.txt___")
        assert not result.startswith("_")
        assert not result.endswith("_")

        result = sanitize_filename("...test.txt...")
        assert not result.startswith(".")
        assert not result.endswith(".")

    def test_sanitize_length_limit(self):
        """Filename length should be limited to 200 chars."""
        long_name = "a" * 300 + ".txt"
        result = sanitize_filename(long_name)
        assert len(result) <= 200

    def test_sanitize_preserves_extension_on_truncation(self):
        """Extension should be preserved when truncating."""
        long_name = "a" * 300 + ".docx"
        result = sanitize_filename(long_name)
        assert result.endswith(".docx")

    def test_sanitize_unicode_filename(self):
        """Unicode filenames should be handled."""
        result = sanitize_filename("文件.txt")
        assert result  # Should not be empty
        assert ".txt" in result or result == "unknown"

    def test_sanitize_mixed_path_separators(self):
        """Mixed path separators should be handled."""
        result = sanitize_filename("foo/bar\\baz/test.txt")
        assert "/" not in result
        assert "\\" not in result

    def test_sanitize_only_dots(self):
        """Filename with only dots should return unknown."""
        result = sanitize_filename("...")
        assert result == "unknown"

    def test_sanitize_only_underscores(self):
        """Filename with only underscores should return unknown."""
        result = sanitize_filename("___")
        assert result == "unknown"


# =============================================================================
# MAGIC BYTE VALIDATION TESTS
# =============================================================================

class TestValidateMagicBytes:
    """Tests for magic byte validation."""

    def test_pdf_magic_bytes(self):
        """PDF magic bytes (%PDF) should be detected."""
        pdf_content = b"%PDF-1.7\n1 0 obj\n<<>>\nendobj"
        assert validate_magic_bytes("application/pdf", file_content=pdf_content) is True

    def test_pdf_wrong_magic_rejected(self):
        """Non-PDF content with PDF MIME should be rejected."""
        fake_pdf = b"This is not a PDF file at all"
        assert validate_magic_bytes("application/pdf", file_content=fake_pdf) is False

    def test_jpeg_magic_bytes(self):
        """JPEG magic bytes (FF D8 FF) should be detected."""
        jpeg_header = b"\xFF\xD8\xFF\xE0\x00\x10JFIF"
        assert validate_magic_bytes("image/jpeg", file_content=jpeg_header) is True

    def test_png_magic_bytes(self):
        """PNG magic bytes should be detected."""
        png_header = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
        assert validate_magic_bytes("image/png", file_content=png_header) is True

    def test_gif87a_magic_bytes(self):
        """GIF87a magic bytes should be detected."""
        gif_header = b"GIF87a\x01\x00\x01\x00\x00\x00\x00"
        assert validate_magic_bytes("image/gif", file_content=gif_header) is True

    def test_gif89a_magic_bytes(self):
        """GIF89a magic bytes should be detected."""
        gif_header = b"GIF89a\x01\x00\x01\x00\x00\x00\x00"
        assert validate_magic_bytes("image/gif", file_content=gif_header) is True

    def test_tiff_little_endian(self):
        """Little-endian TIFF should be detected."""
        tiff_header = b"II\x2A\x00\x08\x00\x00\x00"
        assert validate_magic_bytes("image/tiff", file_content=tiff_header) is True

    def test_tiff_big_endian(self):
        """Big-endian TIFF should be detected."""
        tiff_header = b"MM\x00\x2A\x00\x00\x00\x08"
        assert validate_magic_bytes("image/tiff", file_content=tiff_header) is True

    def test_bmp_magic_bytes(self):
        """BMP magic bytes (BM) should be detected."""
        bmp_header = b"BM\x36\x00\x00\x00\x00\x00\x00\x00"
        assert validate_magic_bytes("image/bmp", file_content=bmp_header) is True

    def test_webp_magic_bytes(self):
        """WebP magic bytes (RIFF + WEBP) should be detected."""
        # WebP is RIFF container with WEBP at offset 8
        webp_header = b"RIFF\x00\x00\x00\x00WEBP"
        assert validate_magic_bytes("image/webp", file_content=webp_header) is True

    def test_webp_wrong_riff_rejected(self):
        """RIFF without WEBP should be rejected for image/webp."""
        # RIFF but not WebP (could be AVI or WAV)
        not_webp = b"RIFF\x00\x00\x00\x00WAVE"
        assert validate_magic_bytes("image/webp", file_content=not_webp) is False

    def test_docx_zip_magic(self):
        """DOCX (ZIP-based) should be detected by PK header."""
        zip_header = b"PK\x03\x04\x14\x00\x00\x00\x08\x00"
        docx_mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        assert validate_magic_bytes(docx_mime, file_content=zip_header) is True

    def test_xlsx_zip_magic(self):
        """XLSX (ZIP-based) should be detected by PK header."""
        zip_header = b"PK\x03\x04\x14\x00\x00\x00\x08\x00"
        xlsx_mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        assert validate_magic_bytes(xlsx_mime, file_content=zip_header) is True

    def test_legacy_doc_ole2(self):
        """Legacy .doc (OLE2) should be detected."""
        ole2_header = b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1" + b"\x00" * 50
        assert validate_magic_bytes("application/msword", file_content=ole2_header) is True

    def test_legacy_xls_ole2(self):
        """Legacy .xls (OLE2) should be detected."""
        ole2_header = b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1" + b"\x00" * 50
        assert validate_magic_bytes("application/vnd.ms-excel", file_content=ole2_header) is True

    def test_rtf_magic_bytes(self):
        """RTF magic bytes ({\\rtf) should be detected."""
        rtf_content = b"{\\rtf1\\ansi\\deff0 Hello World}"
        assert validate_magic_bytes("application/rtf", file_content=rtf_content) is True

    def test_text_plain_valid(self):
        """Plain text should be validated as text content."""
        text_content = b"Hello, this is plain text with UTF-8 characters."
        assert validate_magic_bytes("text/plain", file_content=text_content) is True

    def test_text_csv_valid(self):
        """CSV should be validated as text content."""
        csv_content = b"name,age,city\nJohn,30,NYC\nJane,25,LA"
        assert validate_magic_bytes("text/csv", file_content=csv_content) is True

    def test_empty_content_raises(self):
        """Empty file content should raise error."""
        with pytest.raises(FileValidationError, match="empty"):
            validate_magic_bytes("application/pdf", file_content=b"")

    def test_file_not_found_raises(self):
        """Non-existent file should raise error."""
        with pytest.raises(FileValidationError, match="not found"):
            validate_magic_bytes("application/pdf", file_path="/nonexistent/path/file.pdf")

    def test_neither_path_nor_content_raises(self):
        """Neither file_path nor file_content should raise ValueError."""
        with pytest.raises(ValueError, match="Must provide"):
            validate_magic_bytes("application/pdf")

    def test_unknown_mime_returns_true(self):
        """Unknown MIME type should return True (fail open)."""
        result = validate_magic_bytes(
            "application/x-unknown-type-xyz",
            file_content=b"any content"
        )
        assert result is True

    def test_heic_ftyp_magic(self):
        """HEIC should be detected by ftyp at offset 4."""
        # HEIC/HEIF uses ISO Base Media File Format with ftyp box
        heic_header = b"\x00\x00\x00\x18ftypheic" + b"\x00" * 50
        assert validate_magic_bytes("image/heic", file_content=heic_header) is True


# =============================================================================
# TEXT CONTENT VALIDATION TESTS
# =============================================================================

class TestValidateTextContent:
    """Tests for _validate_text_content function."""

    def test_valid_utf8_text(self):
        """Valid UTF-8 text should pass."""
        content = "Hello, world! 你好世界 Привет мир".encode("utf-8")
        assert _validate_text_content(content) is True

    def test_valid_ascii_text(self):
        """ASCII text should pass."""
        content = b"Simple ASCII text\nWith newlines\tand tabs."
        assert _validate_text_content(content) is True

    def test_empty_content_valid(self):
        """Empty content should be valid text."""
        assert _validate_text_content(b"") is True

    def test_null_bytes_rejected(self):
        """Content with null bytes should be rejected."""
        content = b"Text with \x00 null byte"
        assert _validate_text_content(content) is False

    def test_binary_data_rejected(self):
        """Binary data with high non-printable ratio should be rejected."""
        # High ratio of control characters
        binary_data = bytes(range(256)) * 10
        result = _validate_text_content(binary_data)
        # Either rejected for null bytes or high non-printable ratio
        assert result is False

    def test_latin1_text_valid(self):
        """Latin-1 encoded text should be valid."""
        # Latin-1 text without null bytes
        content = "Café résumé naïve".encode("latin-1")
        assert _validate_text_content(content) is True

    def test_sample_size_limit(self):
        """Only first sample_size bytes should be checked."""
        # First 8200 bytes are valid, rest has nulls (nulls are after sample)
        valid_start = b"A" * 8200
        invalid_rest = b"\x00" * 1000
        content = valid_start + invalid_rest
        # Default sample_size is 8192, so nulls at 8200 should be after sample
        result = _validate_text_content(content, sample_size=8192)
        # Should be True because null is after the 8192-byte sample window
        assert result is True

    def test_control_chars_allowed_in_moderation(self):
        """Some control characters (tab, newline, CR) should be allowed."""
        content = b"Line 1\nLine 2\tTabbed\rCarriage return"
        assert _validate_text_content(content) is True


class TestValidateTextFile:
    """Tests for _validate_text_file function."""

    def test_valid_text_file(self):
        """Valid text file should pass."""
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".txt", delete=False) as f:
            f.write(b"Hello, this is a test file.\nLine 2.")
            f.flush()
            try:
                assert _validate_text_file(Path(f.name)) is True
            finally:
                Path(f.name).unlink()

    def test_empty_file_valid(self):
        """Empty file should be valid text."""
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".txt", delete=False) as f:
            f.write(b"")
            f.flush()
            try:
                assert _validate_text_file(Path(f.name)) is True
            finally:
                Path(f.name).unlink()

    def test_binary_file_rejected(self):
        """Binary file should be rejected."""
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".txt", delete=False) as f:
            f.write(b"\x00\x01\x02\x03\x04\x05")
            f.flush()
            try:
                assert _validate_text_file(Path(f.name)) is False
            finally:
                Path(f.name).unlink()

    def test_nonexistent_file_raises(self):
        """Non-existent file should raise error."""
        with pytest.raises(FileValidationError):
            _validate_text_file(Path("/nonexistent/path/file.txt"))


# =============================================================================
# VALIDATE FILE TESTS
# =============================================================================

class TestValidateFile:
    """Tests for validate_file() - the main validation function."""

    def test_valid_text_file(self):
        """Valid text file should pass validation."""
        content = b"This is valid text content."
        validate_file(
            filename="test.txt",
            content_type="text/plain",
            size_bytes=len(content),
            file_content=content,
        )  # Should not raise

    def test_no_extension_rejected(self):
        """File without extension should be rejected."""
        with pytest.raises(FileValidationError, match="no extension"):
            validate_file(
                filename="noext",
                content_type="text/plain",
                size_bytes=10,
                file_content=b"content",
            )

    def test_disallowed_extension_rejected(self):
        """Disallowed extension should be rejected."""
        with pytest.raises(FileValidationError, match="not allowed"):
            validate_file(
                filename="malware.exe",
                content_type=None,
                size_bytes=100,
                file_content=b"MZ" + b"\x00" * 100,
            )

    def test_disallowed_mime_rejected(self):
        """Disallowed MIME type should be rejected."""
        with pytest.raises(FileValidationError, match="not allowed"):
            validate_file(
                filename="test.txt",
                content_type="application/x-executable",
                size_bytes=100,
                file_content=b"content",
            )

    def test_extension_mime_mismatch_rejected(self):
        """Extension not matching MIME type should be rejected."""
        with pytest.raises(FileValidationError, match="does not match"):
            validate_file(
                filename="test.txt",
                content_type="application/pdf",
                size_bytes=100,
                file_content=b"%PDF-1.4",
            )

    def test_file_too_large_rejected(self):
        """File exceeding size limit should be rejected."""
        with pytest.raises(FileValidationError, match="too large"):
            validate_file(
                filename="huge.txt",
                content_type="text/plain",
                size_bytes=100 * 1024 * 1024,  # 100 MB (limit is 5 MB)
                file_content=b"x",  # Actual content doesn't matter
            )

    def test_empty_file_rejected(self):
        """Empty file should be rejected."""
        with pytest.raises(FileValidationError, match="empty"):
            validate_file(
                filename="empty.txt",
                content_type="text/plain",
                size_bytes=0,
                file_content=b"",
            )

    def test_magic_bytes_mismatch_rejected(self):
        """Magic bytes not matching MIME type should be rejected."""
        with pytest.raises(FileValidationError, match="spoofing"):
            validate_file(
                filename="fake.pdf",
                content_type="application/pdf",
                size_bytes=100,
                file_content=b"This is not a PDF",
            )

    def test_mime_with_charset_parsed(self):
        """MIME type with charset should be parsed correctly."""
        content = b"UTF-8 text content"
        validate_file(
            filename="test.txt",
            content_type="text/plain; charset=utf-8",
            size_bytes=len(content),
            file_content=content,
        )  # Should not raise

    def test_no_content_type_uses_extension(self):
        """No content type should infer from extension."""
        content = b"Plain text"
        validate_file(
            filename="test.txt",
            content_type=None,
            size_bytes=len(content),
            file_content=content,
        )  # Should not raise

    def test_case_insensitive_extension(self):
        """Extension comparison should be case-insensitive."""
        content = b"Text content"
        validate_file(
            filename="TEST.TXT",
            content_type="text/plain",
            size_bytes=len(content),
            file_content=content,
        )  # Should not raise

    def test_jpeg_both_extensions(self):
        """Both .jpg and .jpeg should be valid for JPEG."""
        jpeg_content = b"\xFF\xD8\xFF\xE0" + b"\x00" * 100
        for ext in [".jpg", ".jpeg"]:
            validate_file(
                filename=f"photo{ext}",
                content_type="image/jpeg",
                size_bytes=len(jpeg_content),
                file_content=jpeg_content,
            )  # Should not raise


class TestValidateUploadedFile:
    """Tests for validate_uploaded_file() convenience function."""

    def test_valid_file(self):
        """Valid uploaded file should pass."""
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".txt", delete=False) as f:
            f.write(b"Test content for upload")
            f.flush()
            try:
                validate_uploaded_file(
                    filename="test.txt",
                    content_type="text/plain",
                    file_path=f.name,
                )  # Should not raise
            finally:
                Path(f.name).unlink()

    def test_nonexistent_file_raises(self):
        """Non-existent file should raise error."""
        with pytest.raises(FileValidationError, match="not found"):
            validate_uploaded_file(
                filename="test.txt",
                content_type="text/plain",
                file_path="/nonexistent/path/file.txt",
            )


# =============================================================================
# HELPER FUNCTION TESTS
# =============================================================================

class TestGetExtension:
    """Tests for get_extension()."""

    def test_simple_extension(self):
        """Simple extension should be extracted."""
        assert get_extension("file.txt") == ".txt"
        assert get_extension("file.pdf") == ".pdf"

    def test_case_normalized(self):
        """Extension should be lowercased."""
        assert get_extension("FILE.TXT") == ".txt"
        assert get_extension("Doc.PDF") == ".pdf"

    def test_double_extension(self):
        """Only last extension should be returned."""
        assert get_extension("file.tar.gz") == ".gz"
        assert get_extension("document.txt.pdf") == ".pdf"

    def test_no_extension(self):
        """No extension should return empty string."""
        assert get_extension("noext") == ""

    def test_hidden_file(self):
        """Hidden file (starts with dot) should work."""
        assert get_extension(".gitignore") == ""
        assert get_extension(".config.json") == ".json"

    def test_path_with_dirs(self):
        """Full path should extract filename extension."""
        assert get_extension("/path/to/file.txt") == ".txt"
        assert get_extension("relative/path/doc.pdf") == ".pdf"


class TestIsAllowedExtension:
    """Tests for is_allowed_extension()."""

    def test_allowed_extensions(self):
        """Common allowed extensions should return True."""
        allowed = [".txt", ".pdf", ".jpg", ".png", ".docx", ".xlsx"]
        for ext in allowed:
            assert is_allowed_extension(f"file{ext}") is True

    def test_disallowed_extensions(self):
        """Dangerous extensions should return False."""
        disallowed = [".exe", ".dll", ".bat", ".sh", ".php", ".js"]
        for ext in disallowed:
            assert is_allowed_extension(f"file{ext}") is False


class TestIsAllowedMime:
    """Tests for is_allowed_mime()."""

    def test_allowed_mimes(self):
        """Common allowed MIME types should return True."""
        allowed = [
            "text/plain",
            "application/pdf",
            "image/jpeg",
            "image/png",
        ]
        for mime in allowed:
            assert is_allowed_mime(mime) is True

    def test_disallowed_mimes(self):
        """Dangerous MIME types should return False."""
        disallowed = [
            "application/x-executable",
            "application/x-msdownload",
            "text/javascript",
        ]
        for mime in disallowed:
            assert is_allowed_mime(mime) is False

    def test_mime_with_charset(self):
        """MIME with charset parameter should work."""
        assert is_allowed_mime("text/plain; charset=utf-8") is True


class TestGetMaxSizeBytes:
    """Tests for get_max_size_bytes()."""

    def test_text_limit(self):
        """Text files should have 5MB limit."""
        limit = get_max_size_bytes("text/plain")
        assert limit == 5 * 1024 * 1024

    def test_pdf_limit(self):
        """PDFs should have 50MB limit."""
        limit = get_max_size_bytes("application/pdf")
        assert limit == 50 * 1024 * 1024

    def test_image_limit(self):
        """Images should have 20MB limit."""
        limit = get_max_size_bytes("image/jpeg")
        assert limit == 20 * 1024 * 1024

    def test_unknown_uses_default(self):
        """Unknown MIME type should use 50MB default."""
        limit = get_max_size_bytes("application/unknown")
        assert limit == 50 * 1024 * 1024


class TestInferContentType:
    """Tests for infer_content_type()."""

    def test_common_extensions(self):
        """Common extensions should infer MIME types."""
        assert infer_content_type("file.txt") == "text/plain"
        assert infer_content_type("file.pdf") == "application/pdf"
        assert infer_content_type("file.jpg") == "image/jpeg"
        assert infer_content_type("file.png") == "image/png"

    def test_unknown_extension(self):
        """Unknown extension should return None."""
        assert infer_content_type("file.xyz123") is None

    def test_case_insensitive(self):
        """Extension case should not matter."""
        assert infer_content_type("FILE.PDF") == "application/pdf"


class TestTypeCheckers:
    """Tests for is_image, is_pdf, is_spreadsheet, is_document."""

    def test_is_image(self):
        """is_image should detect image MIME types."""
        assert is_image("image/jpeg") is True
        assert is_image("image/png") is True
        assert is_image("image/gif") is True
        assert is_image("text/plain") is False
        assert is_image("application/pdf") is False

    def test_is_pdf(self):
        """is_pdf should detect PDF MIME type."""
        assert is_pdf("application/pdf") is True
        assert is_pdf("text/plain") is False
        assert is_pdf("image/png") is False

    def test_is_spreadsheet(self):
        """is_spreadsheet should detect spreadsheet MIME types."""
        assert is_spreadsheet("text/csv") is True
        assert is_spreadsheet("application/vnd.ms-excel") is True
        xlsx = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        assert is_spreadsheet(xlsx) is True
        assert is_spreadsheet("text/plain") is False

    def test_is_document(self):
        """is_document should detect document MIME types."""
        assert is_document("text/plain") is True
        assert is_document("application/msword") is True
        assert is_document("application/rtf") is True
        docx = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        assert is_document(docx) is True
        assert is_document("image/png") is False

    def test_mime_with_params(self):
        """Type checkers should handle MIME with params."""
        assert is_image("image/jpeg; charset=binary") is True
        assert is_pdf("application/pdf; version=1.4") is True


# =============================================================================
# CONFIGURATION TESTS
# =============================================================================

class TestMagicSignatures:
    """Tests for MAGIC_SIGNATURES configuration."""

    def test_all_allowed_types_have_signatures(self):
        """All allowed types should have magic signatures defined."""
        for mime in ALLOWED_TYPES:
            assert mime in MAGIC_SIGNATURES, f"Missing signature for {mime}"

    def test_signature_format(self):
        """Signatures should be list of (bytes, offset) tuples."""
        for mime, sigs in MAGIC_SIGNATURES.items():
            assert isinstance(sigs, list), f"Signatures for {mime} should be list"
            for sig in sigs:
                assert isinstance(sig, tuple), f"Signature for {mime} should be tuple"
                if len(sig) == 2:
                    assert isinstance(sig[0], bytes), f"Signature bytes for {mime}"
                    assert isinstance(sig[1], int), f"Signature offset for {mime}"


class TestAllowedTypes:
    """Tests for ALLOWED_TYPES configuration."""

    def test_required_keys(self):
        """Each type should have required configuration keys."""
        for mime, config in ALLOWED_TYPES.items():
            assert "ext" in config, f"Missing 'ext' for {mime}"
            assert "max_mb" in config, f"Missing 'max_mb' for {mime}"
            assert isinstance(config["ext"], list), f"'ext' should be list for {mime}"
            assert isinstance(config["max_mb"], (int, float)), f"'max_mb' should be number for {mime}"

    def test_extensions_start_with_dot(self):
        """All extensions should start with a dot."""
        for mime, config in ALLOWED_TYPES.items():
            for ext in config["ext"]:
                assert ext.startswith("."), f"Extension {ext} for {mime} should start with dot"

    def test_reasonable_size_limits(self):
        """Size limits should be reasonable (1-100 MB)."""
        for mime, config in ALLOWED_TYPES.items():
            assert 1 <= config["max_mb"] <= 100, f"Size limit for {mime} out of range"


class TestExtensionToMime:
    """Tests for EXTENSION_TO_MIME reverse lookup."""

    def test_reverse_lookup_populated(self):
        """Reverse lookup should be populated."""
        assert len(EXTENSION_TO_MIME) > 0

    def test_common_extensions_mapped(self):
        """Common extensions should be mapped."""
        common = [".txt", ".pdf", ".jpg", ".png", ".docx"]
        for ext in common:
            assert ext in EXTENSION_TO_MIME, f"Missing mapping for {ext}"

    def test_returns_list(self):
        """Each mapping should return a list of MIME types."""
        for ext, mimes in EXTENSION_TO_MIME.items():
            assert isinstance(mimes, list), f"Mapping for {ext} should be list"
            assert len(mimes) > 0, f"Mapping for {ext} should not be empty"
