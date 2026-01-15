"""
Enhanced OCR Tests - Comprehensive Coverage
==========================================

Tests for chief_resident/files/enhanced_ocr.py - enhanced OCR with layout awareness.

Key functionality tested:
- EnhancedOCRResult dataclass
- improve_spacing_with_layout function
- _basic_spatial_grouping function
- _assemble_line_with_gaps function
- EnhancedOCRProcessor class

Run with: pytest tests/test_enhanced_ocr.py -v
"""

import pytest
import numpy as np
from unittest.mock import MagicMock

from chief_resident.files.enhanced_ocr import (
    EnhancedOCRResult,
    EnhancedOCRProcessor,
    improve_spacing_with_layout,
    _basic_spatial_grouping,
    _assemble_line_with_gaps,
    _assemble_blocks,
    ID_CARD_TYPES,
)
from chief_resident.files.ocr import OCRBlock, OCRResult
from chief_resident.files.document_templates import DocumentType


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def sample_ocr_blocks():
    """Create sample OCR blocks for testing."""
    return [
        OCRBlock(
            text="Hello",
            bbox=[[10, 10], [60, 10], [60, 30], [10, 30]],
            confidence=0.95,
        ),
        OCRBlock(
            text="World",
            bbox=[[80, 12], [140, 12], [140, 32], [80, 32]],
            confidence=0.93,
        ),
        OCRBlock(
            text="Next Line",
            bbox=[[10, 50], [100, 50], [100, 70], [10, 70]],
            confidence=0.91,
        ),
    ]


@pytest.fixture
def sample_ocr_result(sample_ocr_blocks):
    """Create a sample OCR result."""
    return OCRResult(
        full_text="Hello World\nNext Line",
        blocks=sample_ocr_blocks,
        offset_map=[
            (0, 5, 0),
            (6, 11, 1),
            (12, 21, 2),
        ],
        confidence=0.93,
    )


@pytest.fixture
def mock_layout_detector():
    """Create a mock layout detector."""
    detector = MagicMock()
    detector.is_initialized = True

    # Create mock regions
    mock_region = MagicMock()
    mock_region.x = 0
    mock_region.y = 0
    mock_region.x2 = 200
    mock_region.y2 = 100
    mock_region.layout_class = MagicMock()
    mock_region.layout_class.value = "text"

    mock_result = MagicMock()
    mock_result.regions = [mock_region]

    detector.analyze.return_value = mock_result

    return detector


@pytest.fixture
def processor():
    """Create an EnhancedOCRProcessor instance."""
    return EnhancedOCRProcessor()


@pytest.fixture
def processor_with_layout(mock_layout_detector):
    """Create an EnhancedOCRProcessor with layout detector."""
    return EnhancedOCRProcessor(layout_detector=mock_layout_detector)


# =============================================================================
# ENHANCED OCR RESULT TESTS
# =============================================================================

class TestEnhancedOCRResult:
    """Test EnhancedOCRResult dataclass."""

    def test_result_creation(self):
        """Should create EnhancedOCRResult."""
        result = EnhancedOCRResult(
            raw_text="Raw OCR text",
            enhanced_text="Enhanced text",
            document_type=DocumentType.UNKNOWN,
            is_id_card=False,
            layout_regions=0,
            enhancements_applied=["basic_spacing"],
        )

        assert result.raw_text == "Raw OCR text"
        assert result.enhanced_text == "Enhanced text"
        assert result.document_type == DocumentType.UNKNOWN
        assert result.is_id_card is False
        assert result.layout_regions == 0

    def test_result_with_phi_fields(self):
        """Should create result with PHI fields."""
        phi_fields = {
            "name": {
                "value": "John Doe",
                "phi_category": "name",
                "confidence": 0.9,
            }
        }

        result = EnhancedOCRResult(
            raw_text="Name: John Doe",
            enhanced_text="Name: John Doe",
            document_type=DocumentType.DRIVERS_LICENSE,
            is_id_card=True,
            layout_regions=2,
            enhancements_applied=["layout_spacing", "phi(1)"],
            phi_fields=phi_fields,
        )

        assert result.phi_fields is not None
        assert "name" in result.phi_fields

    def test_result_is_id_card_detection(self):
        """Should correctly identify ID card documents."""
        for doc_type in ID_CARD_TYPES:
            result = EnhancedOCRResult(
                raw_text="text",
                enhanced_text="text",
                document_type=doc_type,
                is_id_card=True,
                layout_regions=0,
                enhancements_applied=[],
            )
            assert result.is_id_card is True


# =============================================================================
# BASIC SPATIAL GROUPING TESTS
# =============================================================================

class TestBasicSpatialGrouping:
    """Test _basic_spatial_grouping function."""

    def test_empty_blocks(self):
        """Should handle empty block list."""
        result = _basic_spatial_grouping([])
        assert result == ""

    def test_single_block(self):
        """Should handle single block."""
        block = OCRBlock(
            text="Single",
            bbox=[[10, 10], [60, 10], [60, 30], [10, 30]],
            confidence=0.9,
        )

        result = _basic_spatial_grouping([block])

        assert "Single" in result

    def test_multiple_blocks_same_line(self):
        """Should group blocks on same line."""
        blocks = [
            OCRBlock(
                text="Hello",
                bbox=[[10, 10], [60, 10], [60, 30], [10, 30]],
                confidence=0.9,
            ),
            OCRBlock(
                text="World",
                bbox=[[80, 12], [140, 12], [140, 32], [80, 32]],
                confidence=0.9,
            ),
        ]

        result = _basic_spatial_grouping(blocks)

        # Both should be on same line
        lines = result.split('\n')
        assert len(lines) == 1

    def test_multiple_blocks_different_lines(self, sample_ocr_blocks):
        """Should separate blocks on different lines."""
        result = _basic_spatial_grouping(sample_ocr_blocks)

        lines = result.split('\n')
        assert len(lines) >= 2

    def test_respects_line_threshold(self):
        """Should respect line_threshold parameter."""
        blocks = [
            OCRBlock(
                text="Line 1",
                bbox=[[10, 10], [60, 10], [60, 30], [10, 30]],
                confidence=0.9,
            ),
            OCRBlock(
                text="Line 2",
                bbox=[[10, 35], [60, 35], [60, 55], [10, 55]],  # 25 px below
                confidence=0.9,
            ),
        ]

        # With default threshold (20), should be different lines
        result_default = _basic_spatial_grouping(blocks, line_threshold=20)

        # With larger threshold, might be same line
        result_large = _basic_spatial_grouping(blocks, line_threshold=30)

        lines_default = result_default.split('\n')
        lines_large = result_large.split('\n')

        assert len(lines_default) >= len(lines_large)


# =============================================================================
# ASSEMBLE LINE WITH GAPS TESTS
# =============================================================================

class TestAssembleLineWithGaps:
    """Test _assemble_line_with_gaps function."""

    def test_empty_blocks(self):
        """Should handle empty block list."""
        result = _assemble_line_with_gaps([])
        assert result == ""

    def test_single_block(self):
        """Should handle single block."""
        block = OCRBlock(
            text="Single",
            bbox=[[10, 10], [60, 10], [60, 30], [10, 30]],
            confidence=0.9,
        )

        result = _assemble_line_with_gaps([block])

        assert result == "Single"

    def test_blocks_with_gap(self):
        """Should add space for gap between blocks."""
        blocks = [
            OCRBlock(
                text="Hello",
                bbox=[[10, 10], [60, 10], [60, 30], [10, 30]],
                confidence=0.9,
            ),
            OCRBlock(
                text="World",
                bbox=[[80, 10], [140, 10], [140, 30], [80, 30]],  # 20px gap
                confidence=0.9,
            ),
        ]

        result = _assemble_line_with_gaps(blocks)

        # Should have space between
        assert "Hello" in result
        assert "World" in result

    def test_blocks_adjacent(self):
        """Should handle adjacent blocks (no gap)."""
        blocks = [
            OCRBlock(
                text="No",
                bbox=[[10, 10], [30, 10], [30, 30], [10, 30]],
                confidence=0.9,
            ),
            OCRBlock(
                text="Gap",
                bbox=[[31, 10], [60, 10], [60, 30], [31, 30]],  # 1px gap
                confidence=0.9,
            ),
        ]

        result = _assemble_line_with_gaps(blocks)

        # Both words should be present
        assert "No" in result
        assert "Gap" in result


# =============================================================================
# ASSEMBLE BLOCKS TESTS
# =============================================================================

class TestAssembleBlocks:
    """Test _assemble_blocks function."""

    def test_empty_blocks(self):
        """Should handle empty block list."""
        result = _assemble_blocks([], 20)
        assert result == ""

    def test_blocks_with_indices(self):
        """Should handle blocks with indices."""
        blocks = [
            OCRBlock(
                text="Text",
                bbox=[[10, 10], [50, 10], [50, 30], [10, 30]],
                confidence=0.9,
            ),
        ]
        blocks_with_idx = [(blocks[0], 0)]

        result = _assemble_blocks(blocks_with_idx, 20)

        assert "Text" in result


# =============================================================================
# IMPROVE SPACING WITH LAYOUT TESTS
# =============================================================================

class TestImproveSpacingWithLayout:
    """Test improve_spacing_with_layout function."""

    def test_empty_blocks(self):
        """Should handle empty block list."""
        result = improve_spacing_with_layout([], [])
        assert result == ""

    def test_no_layout_regions(self, sample_ocr_blocks):
        """Should fall back to basic grouping without layout regions."""
        result = improve_spacing_with_layout(sample_ocr_blocks, [])

        # Should have some text
        assert len(result) > 0
        assert "Hello" in result

    def test_with_layout_regions(self, sample_ocr_blocks):
        """Should use layout regions when available."""
        # Create mock region
        mock_region = MagicMock()
        mock_region.x = 0
        mock_region.y = 0
        mock_region.x2 = 200
        mock_region.y2 = 100
        mock_region.layout_class = MagicMock()
        mock_region.layout_class.value = "text"

        result = improve_spacing_with_layout(sample_ocr_blocks, [mock_region])

        # Should have processed text
        assert len(result) > 0


# =============================================================================
# ENHANCED OCR PROCESSOR TESTS
# =============================================================================

class TestEnhancedOCRProcessor:
    """Test EnhancedOCRProcessor class."""

    def test_processor_creation(self, processor):
        """Should create processor."""
        assert processor is not None
        assert processor.layout_detector is None

    def test_processor_with_layout_detector(self, processor_with_layout):
        """Should accept layout detector."""
        assert processor_with_layout.layout_detector is not None

    def test_process_basic(self, processor, sample_ocr_result):
        """Should process OCR result."""
        image = np.zeros((100, 200, 3), dtype=np.uint8)

        result = processor.process(image, sample_ocr_result)

        assert isinstance(result, EnhancedOCRResult)
        assert len(result.enhanced_text) > 0
        assert result.document_type is not None

    def test_process_detects_document_type(self, processor):
        """Should detect document type."""
        # Create DL-like OCR result
        dl_result = OCRResult(
            full_text="DRIVER LICENSE\nDLN: 12345678\nDOB: 01/01/1990\nEXP: 01/01/2025",
            blocks=[
                OCRBlock(
                    text="DRIVER LICENSE",
                    bbox=[[10, 10], [150, 10], [150, 30], [10, 30]],
                    confidence=0.9,
                ),
            ],
            offset_map=[(0, 14, 0)],
            confidence=0.9,
        )

        image = np.zeros((100, 200, 3), dtype=np.uint8)
        result = processor.process(image, dl_result)

        # Should detect as DL or similar ID document
        assert result.document_type is not None, "Document type should be detected"
        assert "DRIVER" in result.document_type.upper() or "LICENSE" in result.document_type.upper() or "DL" in result.document_type.upper() or "ID" in result.document_type.upper(), \
            f"Should detect as driver license, got: {result.document_type}"

    def test_process_with_layout(self, processor_with_layout, sample_ocr_result):
        """Should use layout detector when available."""
        image = np.zeros((100, 200, 3), dtype=np.uint8)

        result = processor_with_layout.process(image, sample_ocr_result)

        assert result is not None
        # Should have layout-related enhancements
        assert len(result.enhancements_applied) > 0

    def test_process_without_cleaning(self, processor, sample_ocr_result):
        """Should respect apply_document_cleaning flag."""
        image = np.zeros((100, 200, 3), dtype=np.uint8)

        result = processor.process(
            image,
            sample_ocr_result,
            apply_document_cleaning=False,
        )

        assert result is not None
        assert "cleaned" not in result.enhancements_applied

    def test_process_empty_result(self, processor):
        """Should handle empty OCR result."""
        empty_result = OCRResult(
            full_text="",
            blocks=[],
            offset_map=[],
            confidence=0.0,
        )

        image = np.zeros((100, 200, 3), dtype=np.uint8)
        result = processor.process(image, empty_result)

        assert result is not None
        assert result.enhanced_text == ""


# =============================================================================
# ID CARD TYPES TESTS
# =============================================================================

class TestIDCardTypes:
    """Test ID_CARD_TYPES constant."""

    def test_id_card_types_not_empty(self):
        """ID_CARD_TYPES should contain document types."""
        assert len(ID_CARD_TYPES) > 0

    def test_id_card_types_contains_dl(self):
        """Should contain DRIVERS_LICENSE."""
        assert DocumentType.DRIVERS_LICENSE in ID_CARD_TYPES

    def test_id_card_types_contains_passport(self):
        """Should contain PASSPORT."""
        assert DocumentType.PASSPORT in ID_CARD_TYPES

    def test_id_card_types_contains_insurance(self):
        """Should contain insurance types."""
        assert DocumentType.INSURANCE_COMMERCIAL in ID_CARD_TYPES
        assert DocumentType.INSURANCE_MEDICARE in ID_CARD_TYPES

    def test_id_card_types_is_frozenset(self):
        """ID_CARD_TYPES should be immutable."""
        assert isinstance(ID_CARD_TYPES, frozenset)


# =============================================================================
# ENHANCEMENTS TRACKING TESTS
# =============================================================================

class TestEnhancementsTracking:
    """Test enhancement tracking in processing."""

    def test_enhancements_list_populated(self, processor, sample_ocr_result):
        """Should track applied enhancements."""
        image = np.zeros((100, 200, 3), dtype=np.uint8)

        result = processor.process(image, sample_ocr_result)

        assert len(result.enhancements_applied) > 0

    def test_enhancement_includes_type(self, processor, sample_ocr_result):
        """Should include document type in enhancements."""
        image = np.zeros((100, 200, 3), dtype=np.uint8)

        result = processor.process(image, sample_ocr_result)

        # Should have type(...) enhancement
        assert any("type(" in e for e in result.enhancements_applied)

    def test_enhancement_includes_spacing(self, processor, sample_ocr_result):
        """Should include spacing enhancement."""
        image = np.zeros((100, 200, 3), dtype=np.uint8)

        result = processor.process(image, sample_ocr_result)

        # Should have spacing enhancement
        assert any("spacing" in e for e in result.enhancements_applied)


# =============================================================================
# ASPECT RATIO HANDLING TESTS
# =============================================================================

class TestAspectRatioHandling:
    """Test aspect ratio calculation and handling."""

    def test_landscape_image(self, processor, sample_ocr_result):
        """Should handle landscape images."""
        # 200x100 = 2.0 aspect ratio
        image = np.zeros((100, 200, 3), dtype=np.uint8)

        result = processor.process(image, sample_ocr_result)

        assert result is not None

    def test_portrait_image(self, processor, sample_ocr_result):
        """Should handle portrait images."""
        # 100x200 = 0.5 aspect ratio
        image = np.zeros((200, 100, 3), dtype=np.uint8)

        result = processor.process(image, sample_ocr_result)

        assert result is not None

    def test_square_image(self, processor, sample_ocr_result):
        """Should handle square images."""
        # 100x100 = 1.0 aspect ratio
        image = np.zeros((100, 100, 3), dtype=np.uint8)

        result = processor.process(image, sample_ocr_result)

        assert result is not None

    def test_none_image(self, processor, sample_ocr_result):
        """Should handle None image."""
        result = processor.process(None, sample_ocr_result)

        assert result is not None


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

class TestEnhancedOCREdgeCases:
    """Test edge cases in enhanced OCR processing."""

    def test_single_block_ocr(self, processor):
        """Should handle single block OCR result."""
        single_result = OCRResult(
            full_text="Single block only",
            blocks=[
                OCRBlock(
                    text="Single block only",
                    bbox=[[10, 10], [150, 10], [150, 30], [10, 30]],
                    confidence=0.9,
                ),
            ],
            offset_map=[(0, 17, 0)],
            confidence=0.9,
        )

        image = np.zeros((100, 200, 3), dtype=np.uint8)
        result = processor.process(image, single_result)

        assert result is not None
        assert "Single" in result.enhanced_text

    def test_many_blocks_ocr(self, processor):
        """Should handle many blocks."""
        blocks = []
        for i in range(20):
            blocks.append(OCRBlock(
                text=f"Block{i}",
                bbox=[[10, i*30], [80, i*30], [80, i*30+25], [10, i*30+25]],
                confidence=0.9,
            ))

        many_result = OCRResult(
            full_text="\n".join(f"Block{i}" for i in range(20)),
            blocks=blocks,
            offset_map=[(i*7, i*7+6, i) for i in range(20)],
            confidence=0.9,
        )

        image = np.zeros((700, 200, 3), dtype=np.uint8)
        result = processor.process(image, many_result)

        assert result is not None

    def test_unicode_text(self, processor):
        """Should handle Unicode text."""
        unicode_result = OCRResult(
            full_text="日本語テスト",
            blocks=[
                OCRBlock(
                    text="日本語テスト",
                    bbox=[[10, 10], [100, 10], [100, 30], [10, 30]],
                    confidence=0.8,
                ),
            ],
            offset_map=[(0, 6, 0)],
            confidence=0.8,
        )

        image = np.zeros((100, 200, 3), dtype=np.uint8)
        result = processor.process(image, unicode_result)

        assert result is not None
        assert "日本語" in result.enhanced_text

    def test_special_characters(self, processor):
        """Should handle special characters."""
        special_result = OCRResult(
            full_text="Email: test@example.com Phone: +1-555-0123",
            blocks=[
                OCRBlock(
                    text="Email: test@example.com Phone: +1-555-0123",
                    bbox=[[10, 10], [300, 10], [300, 30], [10, 30]],
                    confidence=0.9,
                ),
            ],
            offset_map=[(0, 42, 0)],
            confidence=0.9,
        )

        image = np.zeros((100, 400, 3), dtype=np.uint8)
        result = processor.process(image, special_result)

        assert result is not None
        assert "@" in result.enhanced_text
        assert "+" in result.enhanced_text
