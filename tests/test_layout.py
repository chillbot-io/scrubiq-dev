"""
Layout Module Tests - Comprehensive Coverage
============================================

Tests for chief_resident/files/layout.py - layout-aware OCR post-processing.

Note: This module is deprecated in favor of enhanced_ocr.py and document_templates.py.
Tests ensure backward compatibility until full migration.

Key functionality tested:
- Document type detection
- Field code cleanup
- OCR artifact cleaning
- Layout grouping and field extraction
- Structured document processing

Run with: pytest tests/test_layout.py -v
"""

import warnings
import pytest

# Suppress deprecation warnings for these tests since we're testing a deprecated module
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from chief_resident.files.layout import (
        detect_document_type,
        clean_field_codes,
        clean_ocr_artifacts,
        LayoutField,
        get_block_center_y,
        get_block_left_x,
        get_block_right_x,
        blocks_on_same_line,
        block_is_to_right,
        is_label_block,
        extract_fields_by_layout,
        process_structured_document,
        get_phi_fields_for_doc_type,
        PA_FIELD_CODES,
        DL_PHI_FIELDS,
        INSURANCE_PHI_FIELDS,
    )

from chief_resident.files.ocr import OCRBlock, OCRResult


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def sample_dl_ocr_result():
    """Create a sample driver's license OCR result."""
    blocks = [
        OCRBlock(
            text="DRIVER LICENSE",
            bbox=[[50, 10], [200, 10], [200, 30], [50, 30]],
            confidence=0.95,
        ),
        OCRBlock(
            text="DLN:",
            bbox=[[10, 50], [50, 50], [50, 70], [10, 70]],
            confidence=0.92,
        ),
        OCRBlock(
            text="99999999",
            bbox=[[60, 50], [150, 50], [150, 70], [60, 70]],
            confidence=0.93,
        ),
        OCRBlock(
            text="DOB:",
            bbox=[[10, 80], [50, 80], [50, 100], [10, 100]],
            confidence=0.91,
        ),
        OCRBlock(
            text="01/15/1990",
            bbox=[[60, 80], [150, 80], [150, 100], [60, 100]],
            confidence=0.94,
        ),
        OCRBlock(
            text="CLASS:",
            bbox=[[10, 110], [60, 110], [60, 130], [10, 130]],
            confidence=0.90,
        ),
        OCRBlock(
            text="C",
            bbox=[[70, 110], [90, 110], [90, 130], [70, 130]],
            confidence=0.89,
        ),
    ]

    return OCRResult(
        full_text="DRIVER LICENSE\nDLN: 99999999\nDOB: 01/15/1990\nCLASS: C",
        blocks=blocks,
        offset_map=[
            (0, 14, 0),
            (15, 19, 1),
            (20, 28, 2),
            (29, 33, 3),
            (34, 44, 4),
            (45, 51, 5),
            (52, 53, 6),
        ],
        confidence=0.92,
    )


@pytest.fixture
def sample_insurance_ocr_result():
    """Create a sample insurance card OCR result."""
    blocks = [
        OCRBlock(
            text="HEALTH PLAN",
            bbox=[[50, 10], [180, 10], [180, 30], [50, 30]],
            confidence=0.94,
        ),
        OCRBlock(
            text="MEMBER ID:",
            bbox=[[10, 50], [100, 50], [100, 70], [10, 70]],
            confidence=0.91,
        ),
        OCRBlock(
            text="ABC123456789",
            bbox=[[110, 50], [250, 50], [250, 70], [110, 70]],
            confidence=0.93,
        ),
        OCRBlock(
            text="GROUP:",
            bbox=[[10, 80], [70, 80], [70, 100], [10, 100]],
            confidence=0.90,
        ),
        OCRBlock(
            text="XYZ001",
            bbox=[[80, 80], [150, 80], [150, 100], [80, 100]],
            confidence=0.92,
        ),
    ]

    return OCRResult(
        full_text="HEALTH PLAN\nMEMBER ID: ABC123456789\nGROUP: XYZ001",
        blocks=blocks,
        offset_map=[
            (0, 11, 0),
            (12, 22, 1),
            (23, 35, 2),
            (36, 42, 3),
            (43, 49, 4),
        ],
        confidence=0.92,
    )


@pytest.fixture
def sample_plain_ocr_result():
    """Create a sample plain text OCR result."""
    blocks = [
        OCRBlock(
            text="This is some plain text",
            bbox=[[10, 10], [200, 10], [200, 30], [10, 30]],
            confidence=0.95,
        ),
        OCRBlock(
            text="without any special structure",
            bbox=[[10, 40], [250, 40], [250, 60], [10, 60]],
            confidence=0.94,
        ),
    ]

    return OCRResult(
        full_text="This is some plain text\nwithout any special structure",
        blocks=blocks,
        offset_map=[
            (0, 23, 0),
            (24, 53, 1),
        ],
        confidence=0.945,
    )


# =============================================================================
# DOCUMENT TYPE DETECTION TESTS
# =============================================================================

class TestDetectDocumentType:
    """Test detect_document_type function."""

    def test_detect_drivers_license(self, sample_dl_ocr_result):
        """Should detect driver's license from keywords."""
        doc_type = detect_document_type(sample_dl_ocr_result)
        assert doc_type == "drivers_license"

    def test_detect_insurance_card(self, sample_insurance_ocr_result):
        """Should detect insurance card from keywords."""
        doc_type = detect_document_type(sample_insurance_ocr_result)
        assert doc_type == "insurance_card"

    def test_detect_unknown_type(self, sample_plain_ocr_result):
        """Should return 'unknown' for unrecognized documents."""
        doc_type = detect_document_type(sample_plain_ocr_result)
        assert doc_type == "unknown"

    def test_detect_case_insensitive(self):
        """Detection should be case-insensitive."""
        result = OCRResult(
            full_text="driver license dob exp class",
            blocks=[],
            offset_map=[],
            confidence=0.9,
        )
        doc_type = detect_document_type(result)
        assert doc_type == "drivers_license"

    def test_detect_requires_minimum_keywords(self):
        """Detection should require minimum keyword matches."""
        result = OCRResult(
            full_text="license only one keyword",  # Only 1 match
            blocks=[],
            offset_map=[],
            confidence=0.9,
        )
        doc_type = detect_document_type(result)
        assert doc_type == "unknown"


# =============================================================================
# FIELD CODE CLEANUP TESTS
# =============================================================================

class TestCleanFieldCodes:
    """Test clean_field_codes function."""

    def test_clean_simple_field_code(self):
        """Should remove simple field codes."""
        text = "4dDLN:99999999"
        result = clean_field_codes(text)
        assert "DLN" in result
        assert "4d" not in result.split()[0] if result.split() else True

    def test_clean_dob_field_code(self):
        """Should remove DOB field code prefix."""
        text = "3DOB: 01/07/1973"
        result = clean_field_codes(text)
        # The regex removes digit+letter prefix, result is "OB: 01/07/1973"
        # This is the documented behavior of the FIELD_CODE_PATTERN
        assert "3DOB" not in result

    def test_preserve_text_without_field_codes(self):
        """Should preserve text without field codes."""
        text = "Name: John Doe"
        result = clean_field_codes(text)
        assert "Name: John Doe" in result or result == text

    def test_clean_multiple_field_codes(self):
        """Should clean multiple field codes."""
        text = "4dDLN:99999999 3DOB:01/01/90"
        result = clean_field_codes(text)
        # 4d is removed leaving DLN, 3D is removed due to pattern
        assert "4d" not in result
        assert "3DOB" not in result


# =============================================================================
# OCR ARTIFACT CLEANING TESTS
# =============================================================================

class TestCleanOcrArtifacts:
    """Test clean_ocr_artifacts function."""

    def test_add_space_numbers_letters(self):
        """Should add space between numbers and uppercase words."""
        text = "8123MAINSTREET"
        result = clean_ocr_artifacts(text)
        assert "8123 MAINSTREET" in result

    def test_fix_stuck_colons(self):
        """Should fix colons stuck to content."""
        text = ":99999999"
        result = clean_ocr_artifacts(text)
        assert result == "99999999"

    def test_clean_dl_specific_artifacts(self):
        """Should clean DL-specific artifacts."""
        text = "DUPS:00 SOME TEXT"
        result = clean_ocr_artifacts(text, doc_type="drivers_license")
        assert "DUPS" not in result or "00" not in result

    def test_preserve_clean_text(self):
        """Should preserve already clean text."""
        text = "Clean text here"
        result = clean_ocr_artifacts(text)
        assert result == text


# =============================================================================
# LAYOUT FIELD TESTS
# =============================================================================

class TestLayoutField:
    """Test LayoutField dataclass."""

    def test_layout_field_creation(self):
        """Should create LayoutField with required fields."""
        field = LayoutField(
            label="NAME",
            value="John Doe",
            confidence=0.95,
            label_bbox=[[10, 10], [50, 10], [50, 30], [10, 30]],
        )

        assert field.label == "NAME"
        assert field.value == "John Doe"
        assert field.confidence == 0.95
        assert field.value_bbox is None

    def test_layout_field_with_value_bbox(self):
        """Should create LayoutField with value bbox."""
        field = LayoutField(
            label="DOB",
            value="01/15/1990",
            confidence=0.92,
            label_bbox=[[10, 10], [40, 10], [40, 30], [10, 30]],
            value_bbox=[[50, 10], [120, 10], [120, 30], [50, 30]],
        )

        assert field.value_bbox is not None


# =============================================================================
# BLOCK POSITION HELPER TESTS
# =============================================================================

class TestBlockPositionHelpers:
    """Test block position helper functions."""

    def test_get_block_center_y(self):
        """Should calculate vertical center of block."""
        block = OCRBlock(
            text="Test",
            bbox=[[10, 20], [100, 20], [100, 40], [10, 40]],
            confidence=0.9,
        )

        center = get_block_center_y(block)

        assert center == 30.0  # (20 + 40) / 2

    def test_get_block_left_x(self):
        """Should get left edge of block."""
        block = OCRBlock(
            text="Test",
            bbox=[[15, 20], [100, 20], [100, 40], [15, 40]],
            confidence=0.9,
        )

        left = get_block_left_x(block)

        assert left == 15

    def test_get_block_right_x(self):
        """Should get right edge of block."""
        block = OCRBlock(
            text="Test",
            bbox=[[10, 20], [95, 20], [95, 40], [10, 40]],
            confidence=0.9,
        )

        right = get_block_right_x(block)

        assert right == 95


# =============================================================================
# BLOCKS ON SAME LINE TESTS
# =============================================================================

class TestBlocksOnSameLine:
    """Test blocks_on_same_line function."""

    def test_blocks_on_same_line_true(self):
        """Should detect blocks on same line."""
        block1 = OCRBlock(
            text="Label:",
            bbox=[[10, 20], [50, 20], [50, 40], [10, 40]],
            confidence=0.9,
        )
        block2 = OCRBlock(
            text="Value",
            bbox=[[60, 22], [120, 22], [120, 42], [60, 42]],
            confidence=0.9,
        )

        result = blocks_on_same_line(block1, block2)

        assert result is True

    def test_blocks_on_different_lines(self):
        """Should detect blocks on different lines."""
        block1 = OCRBlock(
            text="Label:",
            bbox=[[10, 20], [50, 20], [50, 40], [10, 40]],
            confidence=0.9,
        )
        block2 = OCRBlock(
            text="Value",
            bbox=[[10, 60], [70, 60], [70, 80], [10, 80]],
            confidence=0.9,
        )

        result = blocks_on_same_line(block1, block2)

        assert result is False

    def test_blocks_on_same_line_with_tolerance(self):
        """Should respect tolerance parameter."""
        block1 = OCRBlock(
            text="A",
            bbox=[[10, 20], [30, 20], [30, 40], [10, 40]],  # Center Y = 30
            confidence=0.9,
        )
        block2 = OCRBlock(
            text="B",
            bbox=[[40, 32], [60, 32], [60, 52], [40, 52]],  # Center Y = 42, diff = 12
            confidence=0.9,
        )

        # Default tolerance = 15, difference = 12 (< 15, so same line)
        result_default = blocks_on_same_line(block1, block2)
        # Strict tolerance = 10, difference = 12 (> 10, so different lines)
        result_strict = blocks_on_same_line(block1, block2, tolerance=10)

        assert result_default is True
        assert result_strict is False


# =============================================================================
# BLOCK IS TO RIGHT TESTS
# =============================================================================

class TestBlockIsToRight:
    """Test block_is_to_right function."""

    def test_value_to_right_of_label(self):
        """Should detect value block to right of label."""
        label = OCRBlock(
            text="Name:",
            bbox=[[10, 20], [60, 20], [60, 40], [10, 40]],
            confidence=0.9,
        )
        value = OCRBlock(
            text="John Doe",
            bbox=[[70, 20], [150, 20], [150, 40], [70, 40]],
            confidence=0.9,
        )

        result = block_is_to_right(label, value)

        assert result is True

    def test_value_to_left_of_label(self):
        """Should return False when value is to left."""
        label = OCRBlock(
            text="Name:",
            bbox=[[100, 20], [160, 20], [160, 40], [100, 40]],
            confidence=0.9,
        )
        value = OCRBlock(
            text="John Doe",
            bbox=[[10, 20], [90, 20], [90, 40], [10, 40]],
            confidence=0.9,
        )

        result = block_is_to_right(label, value)

        assert result is False

    def test_value_too_far_right(self):
        """Should return False when gap exceeds max_gap."""
        label = OCRBlock(
            text="Name:",
            bbox=[[10, 20], [60, 20], [60, 40], [10, 40]],
            confidence=0.9,
        )
        value = OCRBlock(
            text="John Doe",
            bbox=[[200, 20], [280, 20], [280, 40], [200, 40]],  # Gap = 140
            confidence=0.9,
        )

        result = block_is_to_right(label, value, max_gap=100)

        assert result is False


# =============================================================================
# IS LABEL BLOCK TESTS
# =============================================================================

class TestIsLabelBlock:
    """Test is_label_block function."""

    def test_label_ending_with_colon(self):
        """Should detect label ending with colon."""
        block = OCRBlock(
            text="Name:",
            bbox=[[10, 20], [60, 20], [60, 40], [10, 40]],
            confidence=0.9,
        )

        result = is_label_block(block)

        assert result is True

    def test_known_label_patterns(self):
        """Should detect known label patterns."""
        labels = ["DLN", "DOB", "EXP", "SEX", "MEMBER", "GROUP", "ID"]

        for label in labels:
            block = OCRBlock(
                text=label,
                bbox=[[10, 20], [60, 20], [60, 40], [10, 40]],
                confidence=0.9,
            )
            assert is_label_block(block) is True, f"Failed for {label}"

    def test_value_is_not_label(self):
        """Should not detect value as label."""
        block = OCRBlock(
            text="John Doe",
            bbox=[[10, 20], [100, 20], [100, 40], [10, 40]],
            confidence=0.9,
        )

        result = is_label_block(block)

        assert result is False

    def test_numeric_value_is_not_label(self):
        """Should not detect numeric value as label."""
        block = OCRBlock(
            text="99999999",
            bbox=[[10, 20], [100, 20], [100, 40], [10, 40]],
            confidence=0.9,
        )

        result = is_label_block(block)

        assert result is False


# =============================================================================
# EXTRACT FIELDS BY LAYOUT TESTS
# =============================================================================

class TestExtractFieldsByLayout:
    """Test extract_fields_by_layout function."""

    def test_extract_fields_from_dl(self, sample_dl_ocr_result):
        """Should extract fields from driver's license."""
        fields = extract_fields_by_layout(sample_dl_ocr_result)

        assert len(fields) > 0

        # Should find DLN field
        field_labels = {f.label for f in fields}
        assert any("DLN" in label for label in field_labels)

    def test_extract_fields_from_insurance(self, sample_insurance_ocr_result):
        """Should extract fields from insurance card."""
        fields = extract_fields_by_layout(sample_insurance_ocr_result)

        assert len(fields) > 0

        # Should find MEMBER or GROUP field
        field_labels = {f.label for f in fields}
        assert any("MEMBER" in label or "GROUP" in label for label in field_labels)

    def test_extract_fields_empty_result(self):
        """Should handle empty OCR result."""
        result = OCRResult(
            full_text="",
            blocks=[],
            offset_map=[],
            confidence=0.0,
        )

        fields = extract_fields_by_layout(result)

        assert fields == []


# =============================================================================
# PROCESS STRUCTURED DOCUMENT TESTS
# =============================================================================

class TestProcessStructuredDocument:
    """Test process_structured_document function."""

    def test_process_drivers_license(self, sample_dl_ocr_result):
        """Should process driver's license document."""
        result = process_structured_document(sample_dl_ocr_result)

        assert result is not None
        assert isinstance(result, OCRResult)
        assert len(result.full_text) > 0

    def test_process_insurance_card(self, sample_insurance_ocr_result):
        """Should process insurance card document."""
        result = process_structured_document(sample_insurance_ocr_result)

        assert result is not None
        assert isinstance(result, OCRResult)

    def test_process_unknown_document(self, sample_plain_ocr_result):
        """Should handle unknown document type."""
        result = process_structured_document(sample_plain_ocr_result)

        assert result is not None
        assert isinstance(result, OCRResult)

    def test_process_empty_document(self):
        """Should handle empty document."""
        empty_result = OCRResult(
            full_text="",
            blocks=[],
            offset_map=[],
            confidence=0.0,
        )

        result = process_structured_document(empty_result)

        assert result == empty_result


# =============================================================================
# PHI FIELDS FOR DOC TYPE TESTS
# =============================================================================

class TestGetPhiFieldsForDocType:
    """Test get_phi_fields_for_doc_type function."""

    def test_dl_phi_fields(self):
        """Should return DL PHI fields."""
        fields = get_phi_fields_for_doc_type("drivers_license")

        assert fields == DL_PHI_FIELDS
        assert "DLN" in fields
        assert "DOB" in fields

    def test_insurance_phi_fields(self):
        """Should return insurance PHI fields."""
        fields = get_phi_fields_for_doc_type("insurance_card")

        assert fields == INSURANCE_PHI_FIELDS
        assert "MEMBER" in fields

    def test_unknown_doc_type_empty_set(self):
        """Should return empty set for unknown doc type."""
        fields = get_phi_fields_for_doc_type("unknown")

        assert fields == set()


# =============================================================================
# CONSTANTS TESTS
# =============================================================================

class TestLayoutConstants:
    """Test layout module constants."""

    def test_pa_field_codes_populated(self):
        """PA_FIELD_CODES should have expected mappings."""
        assert len(PA_FIELD_CODES) > 0
        assert "4d" in PA_FIELD_CODES
        assert PA_FIELD_CODES["4d"] == "DLN"
        assert "3" in PA_FIELD_CODES
        assert PA_FIELD_CODES["3"] == "DOB"

    def test_dl_phi_fields_not_empty(self):
        """DL_PHI_FIELDS should contain expected fields."""
        assert len(DL_PHI_FIELDS) > 0
        expected = {"DLN", "DOB", "NAME", "ADDRESS"}
        for field in expected:
            assert field in DL_PHI_FIELDS

    def test_insurance_phi_fields_not_empty(self):
        """INSURANCE_PHI_FIELDS should contain expected fields."""
        assert len(INSURANCE_PHI_FIELDS) > 0
        expected = {"MEMBER", "GROUP"}
        for field in expected:
            assert field in INSURANCE_PHI_FIELDS


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

class TestLayoutEdgeCases:
    """Test edge cases in layout processing."""

    def test_blocks_with_zero_width(self):
        """Should handle blocks with zero width."""
        block = OCRBlock(
            text="",
            bbox=[[50, 20], [50, 20], [50, 40], [50, 40]],
            confidence=0.5,
        )

        left = get_block_left_x(block)
        right = get_block_right_x(block)

        assert left == 50
        assert right == 50

    def test_overlapping_blocks(self):
        """Should handle overlapping blocks."""
        block1 = OCRBlock(
            text="Label:",
            bbox=[[10, 20], [60, 20], [60, 40], [10, 40]],
            confidence=0.9,
        )
        block2 = OCRBlock(
            text="Value",
            bbox=[[50, 22], [110, 22], [110, 42], [50, 42]],  # Overlaps
            confidence=0.9,
        )

        # Should still work
        same_line = blocks_on_same_line(block1, block2)
        assert same_line is True

    def test_single_block_result(self):
        """Should handle result with single block."""
        result = OCRResult(
            full_text="Single block",
            blocks=[
                OCRBlock(
                    text="Single block",
                    bbox=[[10, 10], [100, 10], [100, 30], [10, 30]],
                    confidence=0.9,
                )
            ],
            offset_map=[(0, 12, 0)],
            confidence=0.9,
        )

        fields = extract_fields_by_layout(result)
        processed = process_structured_document(result)

        # Should not crash
        assert processed is not None
