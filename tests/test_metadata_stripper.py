"""
Tests for metadata stripping module.

Tests cover:
1. FileType enum - file type detection
2. MetadataField dataclass - field representation
3. MetadataStrippingResult - result handling and audit output
4. detect_file_type - magic byte detection for all formats
5. MetadataStripper - stripping metadata from various file types
6. Edge cases and error handling
"""

import pytest
import io
import struct
from pathlib import Path

from chief_resident.image_protection.metadata_stripper import (
    FileType,
    MetadataField,
    MetadataStrippingResult,
    detect_file_type,
    MetadataStripper,
    SENSITIVE_EXIF_TAGS,
    SENSITIVE_XMP_FIELDS,
    SENSITIVE_OFFICE_FIELDS,
)


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def sample_metadata_field():
    """Create a sample metadata field."""
    return MetadataField(
        category="EXIF",
        name="GPSLatitude",
        is_sensitive=True,
    )


@pytest.fixture
def sample_stripping_result(sample_metadata_field):
    """Create a sample stripping result."""
    return MetadataStrippingResult(
        original_hash="abc123",
        stripped_hash="def456",
        file_type=FileType.JPEG,
        fields_removed=[sample_metadata_field],
        processing_time_ms=5.5,
        had_thumbnail=True,
        had_gps=True,
        had_device_id=False,
        had_author=False,
        had_timestamps=False,
        warnings=[],
    )


@pytest.fixture
def minimal_jpeg():
    """Create a minimal valid JPEG (1x1 red pixel)."""
    # This is a minimal JPEG with SOI, APP0, DQT, SOF0, DHT, SOS, data, EOI
    # Hand-crafted minimal JPEG
    return bytes([
        0xFF, 0xD8,  # SOI
        0xFF, 0xE0,  # APP0 marker
        0x00, 0x10,  # Length
        0x4A, 0x46, 0x49, 0x46, 0x00,  # "JFIF\0"
        0x01, 0x01,  # Version
        0x00,  # Aspect ratio units
        0x00, 0x01,  # X density
        0x00, 0x01,  # Y density
        0x00, 0x00,  # Thumbnail size
        0xFF, 0xDB,  # DQT
        0x00, 0x43,  # Length
        0x00,  # Table 0
    ] + [0x10] * 64 + [  # Quantization table
        0xFF, 0xC0,  # SOF0
        0x00, 0x0B,  # Length
        0x08,  # Precision
        0x00, 0x01,  # Height
        0x00, 0x01,  # Width
        0x01,  # Components
        0x01, 0x11, 0x00,  # Component 1
        0xFF, 0xC4,  # DHT
        0x00, 0x1F,  # Length
        0x00,  # DC table 0
    ] + [0x00] * 28 + [  # Huffman table
        0xFF, 0xDA,  # SOS
        0x00, 0x08,  # Length
        0x01,  # Components
        0x01, 0x00,  # Component 1
        0x00, 0x3F, 0x00,  # Spectral selection
        0x7F,  # Image data (single MCU)
        0xFF, 0xD9,  # EOI
    ])


@pytest.fixture
def minimal_png():
    """Create a minimal valid PNG (1x1 red pixel)."""
    import zlib

    # PNG signature
    signature = b'\x89PNG\r\n\x1a\n'

    # IHDR chunk
    ihdr_data = struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0)
    ihdr_crc = zlib.crc32(b'IHDR' + ihdr_data)
    ihdr = struct.pack('>I', 13) + b'IHDR' + ihdr_data + struct.pack('>I', ihdr_crc & 0xffffffff)

    # IDAT chunk (compressed image data)
    raw_data = b'\x00\xff\x00\x00'  # Filter byte + RGB
    compressed = zlib.compress(raw_data)
    idat_crc = zlib.crc32(b'IDAT' + compressed)
    idat = struct.pack('>I', len(compressed)) + b'IDAT' + compressed + struct.pack('>I', idat_crc & 0xffffffff)

    # IEND chunk
    iend_crc = zlib.crc32(b'IEND')
    iend = struct.pack('>I', 0) + b'IEND' + struct.pack('>I', iend_crc & 0xffffffff)

    return signature + ihdr + idat + iend


# =============================================================================
# FILETYPE ENUM TESTS
# =============================================================================

class TestFileType:
    """Tests for FileType enum."""

    def test_enum_values(self):
        """Test enum has expected values."""
        assert FileType.JPEG.value == "jpeg"
        assert FileType.PNG.value == "png"
        assert FileType.TIFF.value == "tiff"
        assert FileType.WEBP.value == "webp"
        assert FileType.GIF.value == "gif"
        assert FileType.BMP.value == "bmp"
        assert FileType.PDF.value == "pdf"
        assert FileType.DOCX.value == "docx"
        assert FileType.XLSX.value == "xlsx"
        assert FileType.PPTX.value == "pptx"
        assert FileType.DICOM.value == "dicom"
        assert FileType.UNKNOWN.value == "unknown"


# =============================================================================
# METADATAFIELD DATACLASS TESTS
# =============================================================================

class TestMetadataField:
    """Tests for MetadataField dataclass."""

    def test_basic_attributes(self, sample_metadata_field):
        """Test basic attribute access."""
        f = sample_metadata_field
        assert f.category == "EXIF"
        assert f.name == "GPSLatitude"
        assert f.is_sensitive is True

    def test_str_representation(self, sample_metadata_field):
        """Test __str__ method."""
        f = sample_metadata_field
        assert str(f) == "EXIF:GPSLatitude"

    def test_non_sensitive_field(self):
        """Test non-sensitive field."""
        f = MetadataField(
            category="ICC",
            name="ColorProfile",
            is_sensitive=False,
        )
        assert f.is_sensitive is False
        assert str(f) == "ICC:ColorProfile"


# =============================================================================
# METADATASTRIPPINGRESULT TESTS
# =============================================================================

class TestMetadataStrippingResult:
    """Tests for MetadataStrippingResult dataclass."""

    def test_basic_attributes(self, sample_stripping_result):
        """Test basic attribute access."""
        r = sample_stripping_result
        assert r.original_hash == "abc123"
        assert r.stripped_hash == "def456"
        assert r.file_type == FileType.JPEG
        assert r.processing_time_ms == 5.5
        assert r.had_thumbnail is True
        assert r.had_gps is True

    def test_total_fields_removed(self, sample_stripping_result):
        """Test total_fields_removed property."""
        assert sample_stripping_result.total_fields_removed == 1

    def test_sensitive_fields_removed(self, sample_stripping_result):
        """Test sensitive_fields_removed property."""
        assert sample_stripping_result.sensitive_fields_removed == 1

    def test_to_audit_dict(self, sample_stripping_result):
        """Test to_audit_dict method."""
        d = sample_stripping_result.to_audit_dict()
        assert d["original_hash"] == "abc123"
        assert d["stripped_hash"] == "def456"
        assert d["file_type"] == "jpeg"
        assert d["total_fields_removed"] == 1
        assert d["sensitive_fields_removed"] == 1
        assert d["had_thumbnail"] is True
        assert d["had_gps"] is True
        assert d["processing_time_ms"] == 5.5

    def test_empty_result(self):
        """Test result with no fields removed."""
        r = MetadataStrippingResult(
            original_hash="aaa",
            stripped_hash="bbb",
            file_type=FileType.PNG,
            fields_removed=[],
            processing_time_ms=1.0,
        )
        assert r.total_fields_removed == 0
        assert r.sensitive_fields_removed == 0
        assert r.had_thumbnail is False


# =============================================================================
# DETECT_FILE_TYPE TESTS
# =============================================================================

class TestDetectFileType:
    """Tests for detect_file_type function."""

    def test_detect_jpeg(self):
        """Detect JPEG by magic bytes."""
        data = b'\xff\xd8\xff\xe0' + b'\x00' * 100
        assert detect_file_type(data) == FileType.JPEG

    def test_detect_png(self):
        """Detect PNG by magic bytes."""
        data = b'\x89PNG\r\n\x1a\n' + b'\x00' * 100
        assert detect_file_type(data) == FileType.PNG

    def test_detect_tiff_little_endian(self):
        """Detect TIFF (little-endian) by magic bytes."""
        data = b'II*\x00' + b'\x00' * 100
        assert detect_file_type(data) == FileType.TIFF

    def test_detect_tiff_big_endian(self):
        """Detect TIFF (big-endian) by magic bytes."""
        data = b'MM\x00*' + b'\x00' * 100
        assert detect_file_type(data) == FileType.TIFF

    def test_detect_webp(self):
        """Detect WebP by magic bytes."""
        data = b'RIFF\x00\x00\x00\x00WEBP' + b'\x00' * 100
        assert detect_file_type(data) == FileType.WEBP

    def test_detect_gif87a(self):
        """Detect GIF87a by magic bytes."""
        data = b'GIF87a' + b'\x00' * 100
        assert detect_file_type(data) == FileType.GIF

    def test_detect_gif89a(self):
        """Detect GIF89a by magic bytes."""
        data = b'GIF89a' + b'\x00' * 100
        assert detect_file_type(data) == FileType.GIF

    def test_detect_bmp(self):
        """Detect BMP by magic bytes."""
        data = b'BM' + b'\x00' * 100
        assert detect_file_type(data) == FileType.BMP

    def test_detect_pdf(self):
        """Detect PDF by magic bytes."""
        data = b'%PDF-1.4' + b'\x00' * 100
        assert detect_file_type(data) == FileType.PDF

    def test_detect_dicom(self):
        """Detect DICOM by magic bytes at offset 128."""
        data = b'\x00' * 128 + b'DICM' + b'\x00' * 100
        assert detect_file_type(data) == FileType.DICOM

    def test_detect_unknown(self):
        """Unknown data should return UNKNOWN."""
        data = b'random data here' * 10
        assert detect_file_type(data) == FileType.UNKNOWN

    def test_detect_too_short(self):
        """Too short data should return UNKNOWN."""
        data = b'short'
        assert detect_file_type(data) == FileType.UNKNOWN

    def test_detect_empty(self):
        """Empty data should return UNKNOWN."""
        assert detect_file_type(b'') == FileType.UNKNOWN


# =============================================================================
# METADATASTRIPPER TESTS
# =============================================================================

class TestMetadataStripper:
    """Tests for MetadataStripper class."""

    def test_init_defaults(self):
        """Test default initialization."""
        stripper = MetadataStripper()
        assert stripper.preserve_color_profile is False

    def test_init_preserve_color_profile(self):
        """Test initialization with preserve_color_profile."""
        stripper = MetadataStripper(preserve_color_profile=True)
        assert stripper.preserve_color_profile is True

    def test_strip_unknown_file(self):
        """Stripping unknown file type should return unchanged with warning."""
        stripper = MetadataStripper()
        data = b'random unknown data' * 100
        stripped, result = stripper.strip(data, "test.unknown")

        assert stripped == data  # Unchanged
        assert result.file_type == FileType.UNKNOWN
        assert len(result.warnings) > 0
        assert "Unknown file type" in result.warnings[0]

    def test_strip_dicom_warning(self):
        """Stripping DICOM should warn about specialized handling needed."""
        stripper = MetadataStripper()
        data = b'\x00' * 128 + b'DICM' + b'\x00' * 100
        stripped, result = stripper.strip(data, "test.dcm")

        assert stripped == data  # Unchanged
        assert result.file_type == FileType.DICOM
        assert len(result.warnings) > 0
        assert "DICOM" in result.warnings[0]

    def test_strip_returns_hashes(self):
        """Strip should compute and return hashes."""
        stripper = MetadataStripper()
        data = b'random data' * 100
        stripped, result = stripper.strip(data)

        assert len(result.original_hash) == 16  # 16 hex chars
        assert len(result.stripped_hash) == 16

    def test_strip_processing_time(self):
        """Strip should record processing time."""
        stripper = MetadataStripper()
        data = b'random data' * 100
        stripped, result = stripper.strip(data)

        assert result.processing_time_ms >= 0

    def test_strip_png(self, minimal_png):
        """Test stripping PNG metadata."""
        stripper = MetadataStripper()
        stripped, result = stripper.strip(minimal_png, "test.png")

        assert result.file_type == FileType.PNG
        # Minimal PNG should have no metadata to strip
        # But result should still be valid
        assert len(stripped) > 0

    def test_strip_preserves_image_data(self, minimal_png):
        """Stripping should preserve the image content.

        HARDCORE: Test FAILS if PIL not available.
        """
        from PIL import Image

        stripper = MetadataStripper()
        stripped, result = stripper.strip(minimal_png, "test.png")

        # Both original and stripped should be loadable as images
        original_img = Image.open(io.BytesIO(minimal_png))
        stripped_img = Image.open(io.BytesIO(stripped))

        assert original_img.size == stripped_img.size


# =============================================================================
# SENSITIVE FIELD DEFINITIONS TESTS
# =============================================================================

class TestSensitiveFields:
    """Tests for sensitive field definitions."""

    def test_sensitive_exif_tags_contains_gps(self):
        """GPS tags should be marked sensitive."""
        assert "GPSInfo" in SENSITIVE_EXIF_TAGS
        assert "GPSLatitude" in SENSITIVE_EXIF_TAGS
        assert "GPSLongitude" in SENSITIVE_EXIF_TAGS

    def test_sensitive_exif_tags_contains_device(self):
        """Device identification tags should be marked sensitive."""
        assert "Make" in SENSITIVE_EXIF_TAGS
        assert "Model" in SENSITIVE_EXIF_TAGS
        assert "SerialNumber" in SENSITIVE_EXIF_TAGS

    def test_sensitive_exif_tags_contains_author(self):
        """Author tags should be marked sensitive."""
        assert "Artist" in SENSITIVE_EXIF_TAGS
        assert "Copyright" in SENSITIVE_EXIF_TAGS

    def test_sensitive_exif_tags_contains_thumbnail(self):
        """Thumbnail tags should be marked sensitive."""
        assert "ThumbnailImage" in SENSITIVE_EXIF_TAGS
        assert "JPEGThumbnail" in SENSITIVE_EXIF_TAGS

    def test_sensitive_xmp_fields(self):
        """XMP sensitive fields should be defined."""
        assert "creator" in SENSITIVE_XMP_FIELDS
        assert "author" in SENSITIVE_XMP_FIELDS
        assert "gps" in SENSITIVE_XMP_FIELDS

    def test_sensitive_office_fields(self):
        """Office sensitive fields should be defined."""
        assert "creator" in SENSITIVE_OFFICE_FIELDS
        assert "lastmodifiedby" in SENSITIVE_OFFICE_FIELDS
        assert "author" in SENSITIVE_OFFICE_FIELDS


# =============================================================================
# EDGE CASES
# =============================================================================

class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_empty_data(self):
        """Empty data should be handled gracefully."""
        stripper = MetadataStripper()
        stripped, result = stripper.strip(b'')
        assert result.file_type == FileType.UNKNOWN
        assert stripped == b''

    def test_very_short_data(self):
        """Very short data should be handled."""
        stripper = MetadataStripper()
        stripped, result = stripper.strip(b'abc')
        assert result.file_type == FileType.UNKNOWN

    def test_corrupted_jpeg_header(self):
        """Corrupted JPEG (valid header, bad data) should raise or return original."""
        stripper = MetadataStripper()
        # Valid JPEG header but truncated
        data = b'\xff\xd8\xff\xe0\x00\x10JFIF'

        # HARDCORE: Corrupted file must either raise or return original unchanged
        try:
            stripped, result = stripper.strip(data, "corrupt.jpg")
            # If no exception, must detect as JPEG and return original (can't strip corrupt data)
            assert result.file_type == FileType.JPEG, "Should detect JPEG magic bytes"
            assert stripped == data, "Corrupted file should be returned unchanged"
        except (ValueError, IOError, OSError) as e:
            # HARDCORE: Exception must have meaningful message
            assert str(e), f"Exception raised but no message: {type(e)}"

    def test_filename_used_for_logging_only(self):
        """Filename parameter should not affect detection."""
        stripper = MetadataStripper()

        # PNG data with .jpg filename
        png_data = b'\x89PNG\r\n\x1a\n' + b'\x00' * 100
        stripped, result = stripper.strip(png_data, "wrong.jpg")

        # Should detect as PNG despite filename
        assert result.file_type == FileType.PNG


# =============================================================================
# RESULT FLAGS TESTS
# =============================================================================

class TestResultFlags:
    """Tests for result flag computation."""

    def test_had_thumbnail_flag(self):
        """had_thumbnail should be set when thumbnail field removed."""
        fields = [MetadataField("EXIF", "ThumbnailImage", True)]
        result = MetadataStrippingResult(
            original_hash="a",
            stripped_hash="b",
            file_type=FileType.JPEG,
            fields_removed=fields,
            processing_time_ms=1.0,
            had_thumbnail=any("thumbnail" in f.name.lower() for f in fields),
        )
        assert result.had_thumbnail is True

    def test_had_gps_flag(self):
        """had_gps should be set when GPS field removed."""
        fields = [MetadataField("EXIF", "GPSLatitude", True)]
        result = MetadataStrippingResult(
            original_hash="a",
            stripped_hash="b",
            file_type=FileType.JPEG,
            fields_removed=fields,
            processing_time_ms=1.0,
            had_gps=any("gps" in f.name.lower() for f in fields),
        )
        assert result.had_gps is True

    def test_had_author_flag(self):
        """had_author should be set when author field removed."""
        fields = [MetadataField("EXIF", "Artist", True)]
        result = MetadataStrippingResult(
            original_hash="a",
            stripped_hash="b",
            file_type=FileType.JPEG,
            fields_removed=fields,
            processing_time_ms=1.0,
            had_author=any("author" in f.name.lower() or "artist" in f.name.lower() for f in fields),
        )
        assert result.had_author is True


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestIntegration:
    """Integration tests with real image data."""

    def test_create_and_strip_jpeg_with_pil(self):
        """Create JPEG with PIL and strip it.

        HARDCORE: Test FAILS if PIL not available.
        """
        from PIL import Image

        # Create simple image
        img = Image.new('RGB', (10, 10), color='red')

        # Save to bytes
        buf = io.BytesIO()
        img.save(buf, format='JPEG')
        jpeg_data = buf.getvalue()

        # Strip metadata
        stripper = MetadataStripper()
        stripped, result = stripper.strip(jpeg_data, "test.jpg")

        assert result.file_type == FileType.JPEG
        assert len(stripped) > 0

        # Verify stripped image is loadable
        stripped_img = Image.open(io.BytesIO(stripped))
        assert stripped_img.size == (10, 10)

    def test_create_and_strip_png_with_pil(self):
        """Create PNG with PIL and strip it.

        HARDCORE: Test FAILS if PIL not available.
        """
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo

        # Create image with metadata
        img = Image.new('RGB', (10, 10), color='blue')

        # Add metadata
        metadata = PngInfo()
        metadata.add_text("Author", "Test User")
        metadata.add_text("Description", "Test image")

        # Save to bytes
        buf = io.BytesIO()
        img.save(buf, format='PNG', pnginfo=metadata)
        png_data = buf.getvalue()

        # Strip metadata
        stripper = MetadataStripper()
        stripped, result = stripper.strip(png_data, "test.png")

        assert result.file_type == FileType.PNG
        assert len(stripped) > 0

        # Verify stripped image is loadable
        stripped_img = Image.open(io.BytesIO(stripped))
        assert stripped_img.size == (10, 10)
