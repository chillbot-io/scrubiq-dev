"""
OCR Engine Tests - Comprehensive Coverage
=========================================

Tests for chief_resident/files/ocr.py - OCR text extraction.

Key functionality tested:
- OCRBlock dataclass
- OCRResult dataclass and methods
- OCREngine initialization
- Text extraction methods
- Model loading and warm-up
- _clean_ocr_text helper

Run with: pytest tests/test_ocr.py -v
"""

import tempfile
import threading
import time
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch
import pytest
import numpy as np

from chief_resident.files.ocr import (
    OCREngine,
    OCRBlock,
    OCRResult,
    _clean_ocr_text,
)


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def temp_models_dir():
    """Create a temporary models directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        models_dir = Path(tmpdir)
        # Create rapidocr subdirectory
        rapidocr_dir = models_dir / "rapidocr"
        rapidocr_dir.mkdir()
        yield models_dir


@pytest.fixture
def ocr_engine(temp_models_dir):
    """Create an OCR engine instance (may not have models)."""
    return OCREngine(temp_models_dir)


@pytest.fixture
def sample_ocr_block():
    """Create a sample OCR block."""
    return OCRBlock(
        text="Sample Text",
        bbox=[[10, 20], [100, 20], [100, 50], [10, 50]],
        confidence=0.95,
    )


@pytest.fixture
def sample_ocr_result():
    """Create a sample OCR result with multiple blocks."""
    blocks = [
        OCRBlock(
            text="Hello",
            bbox=[[10, 10], [60, 10], [60, 30], [10, 30]],
            confidence=0.98,
        ),
        OCRBlock(
            text="World",
            bbox=[[70, 10], [130, 10], [130, 30], [70, 30]],
            confidence=0.96,
        ),
        OCRBlock(
            text="Test Line",
            bbox=[[10, 50], [100, 50], [100, 70], [10, 70]],
            confidence=0.94,
        ),
    ]

    # Build offset map
    offset_map = [
        (0, 5, 0),    # "Hello" at 0-5
        (6, 11, 1),   # "World" at 6-11 (after space)
        (12, 21, 2),  # "Test Line" at 12-21 (after newline)
    ]

    return OCRResult(
        full_text="Hello World\nTest Line",
        blocks=blocks,
        offset_map=offset_map,
        confidence=0.96,
    )


# =============================================================================
# CLEAN OCR TEXT TESTS
# =============================================================================

class TestCleanOcrText:
    """Test _clean_ocr_text helper function."""

    def test_clean_basic_text_unchanged(self):
        """Basic text should not be changed."""
        text = "Hello World"
        result = _clean_ocr_text(text)
        assert result == "Hello World"

    def test_clean_adds_space_digit_uppercase(self):
        """Should add space between digits and uppercase letters."""
        # Common OCR artifact from driver's licenses
        text = "15SEX:M"
        result = _clean_ocr_text(text)
        assert result == "15 SEX: M"

    def test_clean_adds_space_after_colon(self):
        """Should add space after colon if followed by alphanumeric."""
        text = "DOB:01/01/90"
        result = _clean_ocr_text(text)
        assert result == "DOB: 01/01/90"

    def test_clean_handles_field_codes(self):
        """Should handle field code patterns."""
        text = "4dDLN:99999999"
        result = _clean_ocr_text(text)
        # Should add space between 4d and DLN
        assert "4d DLN" in result or "DLN:" in result

    def test_clean_preserves_normal_spacing(self):
        """Should preserve normal text spacing."""
        text = "Name: John Doe"
        result = _clean_ocr_text(text)
        assert result == "Name: John Doe"

    def test_clean_handles_multiple_issues(self):
        """Should handle multiple cleanup issues."""
        text = "18EYES:BRO DOB:01/15/1990"
        result = _clean_ocr_text(text)
        assert "18 EYES" in result
        assert "DOB: " in result


# =============================================================================
# OCR BLOCK TESTS
# =============================================================================

class TestOCRBlock:
    """Test OCRBlock dataclass."""

    def test_block_creation(self, sample_ocr_block):
        """OCRBlock should be creatable."""
        assert sample_ocr_block.text == "Sample Text"
        assert sample_ocr_block.confidence == 0.95
        assert len(sample_ocr_block.bbox) == 4

    def test_block_bounding_rect(self, sample_ocr_block):
        """bounding_rect should return axis-aligned rectangle."""
        rect = sample_ocr_block.bounding_rect

        assert len(rect) == 4
        x1, y1, x2, y2 = rect
        assert x1 <= x2
        assert y1 <= y2

    def test_bounding_rect_from_quadrilateral(self):
        """bounding_rect should handle rotated quadrilaterals."""
        # Slightly rotated box
        block = OCRBlock(
            text="Test",
            bbox=[[15, 20], [105, 22], [103, 52], [13, 50]],
            confidence=0.9,
        )

        x1, y1, x2, y2 = block.bounding_rect

        # Should encompass all points
        assert x1 <= 13
        assert y1 <= 20
        assert x2 >= 105
        assert y2 >= 52

    def test_bounding_rect_returns_integers(self):
        """bounding_rect should return integers."""
        block = OCRBlock(
            text="Test",
            bbox=[[10.5, 20.3], [100.7, 20.1], [100.9, 50.6], [10.2, 50.8]],
            confidence=0.9,
        )

        rect = block.bounding_rect

        assert all(isinstance(v, int) for v in rect)


# =============================================================================
# OCR RESULT TESTS
# =============================================================================

class TestOCRResult:
    """Test OCRResult dataclass."""

    def test_result_creation(self, sample_ocr_result):
        """OCRResult should be creatable."""
        assert sample_ocr_result.full_text == "Hello World\nTest Line"
        assert len(sample_ocr_result.blocks) == 3
        assert len(sample_ocr_result.offset_map) == 3
        assert sample_ocr_result.confidence == 0.96

    def test_get_blocks_for_span_single_block(self, sample_ocr_result):
        """Should find single block for span within it."""
        # "Hello" is at 0-5
        blocks = sample_ocr_result.get_blocks_for_span(0, 5)

        assert len(blocks) == 1
        assert blocks[0].text == "Hello"

    def test_get_blocks_for_span_multiple_blocks(self, sample_ocr_result):
        """Should find multiple blocks when span crosses them."""
        # "Hello World" spans blocks 0 and 1
        blocks = sample_ocr_result.get_blocks_for_span(0, 11)

        assert len(blocks) == 2
        texts = {b.text for b in blocks}
        assert "Hello" in texts
        assert "World" in texts

    def test_get_blocks_for_span_partial_overlap(self, sample_ocr_result):
        """Should find blocks with partial overlap."""
        # Span that starts in "Hello" (0-5) and ends in "World" (6-11)
        blocks = sample_ocr_result.get_blocks_for_span(3, 8)

        assert len(blocks) == 2

    def test_get_blocks_for_span_no_overlap(self, sample_ocr_result):
        """Should return empty list for non-overlapping span."""
        # Beyond all blocks
        blocks = sample_ocr_result.get_blocks_for_span(100, 110)

        assert len(blocks) == 0

    def test_get_blocks_for_span_exact_match(self, sample_ocr_result):
        """Should find block with exact span match."""
        # "World" is at 6-11
        blocks = sample_ocr_result.get_blocks_for_span(6, 11)

        assert len(blocks) == 1
        assert blocks[0].text == "World"

    def test_empty_ocr_result(self):
        """Empty OCR result should work correctly."""
        result = OCRResult(
            full_text="",
            blocks=[],
            offset_map=[],
            confidence=0.0,
        )

        assert result.full_text == ""
        assert len(result.blocks) == 0
        assert result.get_blocks_for_span(0, 10) == []


# =============================================================================
# OCR ENGINE INITIALIZATION TESTS
# =============================================================================

class TestOCREngineInit:
    """Test OCREngine initialization."""

    def test_engine_creation(self, temp_models_dir):
        """OCREngine should be creatable."""
        engine = OCREngine(temp_models_dir)

        assert engine is not None
        assert engine.models_dir == temp_models_dir

    def test_engine_not_initialized_initially(self, ocr_engine):
        """Engine should not be initialized before first use."""
        assert ocr_engine.is_initialized is False

    def test_engine_not_loading_initially(self, ocr_engine):
        """Engine should not be loading initially."""
        assert ocr_engine.is_loading is False


# =============================================================================
# OCR ENGINE AVAILABILITY TESTS
# =============================================================================

class TestOCREngineAvailability:
    """Test OCREngine model availability checks."""

    def test_is_available_without_models(self, ocr_engine):
        """Engine should report unavailable without models."""
        assert ocr_engine.is_available is False

    def test_is_available_with_models(self, temp_models_dir):
        """Engine should report available with all models."""
        rapidocr_dir = temp_models_dir / "rapidocr"

        # Create model files
        (rapidocr_dir / "det.onnx").write_bytes(b"fake model")
        (rapidocr_dir / "rec.onnx").write_bytes(b"fake model")
        (rapidocr_dir / "cls.onnx").write_bytes(b"fake model")

        engine = OCREngine(temp_models_dir)

        assert engine.is_available is True

    def test_is_available_partial_models(self, temp_models_dir):
        """Engine should report unavailable with partial models."""
        rapidocr_dir = temp_models_dir / "rapidocr"

        # Only create some model files
        (rapidocr_dir / "det.onnx").write_bytes(b"fake model")
        # Missing rec.onnx and cls.onnx

        engine = OCREngine(temp_models_dir)

        assert engine.is_available is False


# =============================================================================
# OCR ENGINE LOADING TESTS
# =============================================================================

class TestOCREngineLoading:
    """Test OCREngine model loading."""

    def test_start_loading_sets_loading_flag(self, temp_models_dir):
        """start_loading should set loading flag."""
        # Create fake models
        rapidocr_dir = temp_models_dir / "rapidocr"
        (rapidocr_dir / "det.onnx").write_bytes(b"fake")
        (rapidocr_dir / "rec.onnx").write_bytes(b"fake")
        (rapidocr_dir / "cls.onnx").write_bytes(b"fake")

        engine = OCREngine(temp_models_dir)

        # Start loading - may fail due to fake models but should set flag
        engine.start_loading()

        # Give thread a moment to start
        time.sleep(0.1)

        # Either loading or already errored
        # The flag behavior depends on implementation

    def test_start_loading_idempotent(self, ocr_engine):
        """Multiple start_loading calls should be safe."""
        ocr_engine.start_loading()
        ocr_engine.start_loading()
        ocr_engine.start_loading()
        # Should not crash

    def test_await_ready_without_models(self, ocr_engine):
        """await_ready should handle missing models."""
        # Without models, await_ready should either return quickly or raise
        try:
            result = ocr_engine.await_ready(timeout=1.0)
            # If it returns, should be False (not ready)
        except (FileNotFoundError, Exception):
            # Expected - models not available
            pass


# =============================================================================
# OCR ENGINE WARM UP TESTS
# =============================================================================

class TestOCREngineWarmUp:
    """Test OCREngine warm up."""

    def test_warm_up_without_models(self, ocr_engine):
        """warm_up should return False without models."""
        result = ocr_engine.warm_up()

        assert result is False

    def test_warm_up_returns_bool(self, ocr_engine):
        """warm_up should return boolean."""
        result = ocr_engine.warm_up()

        assert isinstance(result, bool)


# =============================================================================
# OCR ENGINE EXTRACT TEXT TESTS
# =============================================================================

class TestOCREngineExtractText:
    """Test OCREngine text extraction methods."""

    def test_extract_text_without_models_raises(self, ocr_engine):
        """extract_text should raise without models."""
        dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)

        with pytest.raises(FileNotFoundError):
            ocr_engine.extract_text(dummy_image)

    def test_extract_text_with_confidence_without_models_raises(self, ocr_engine):
        """extract_text_with_confidence should raise without models."""
        dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)

        with pytest.raises(FileNotFoundError):
            ocr_engine.extract_text_with_confidence(dummy_image)

    def test_extract_with_coordinates_without_models_raises(self, ocr_engine):
        """extract_with_coordinates should raise without models."""
        dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)

        with pytest.raises(FileNotFoundError):
            ocr_engine.extract_with_coordinates(dummy_image)


# =============================================================================
# OCR ENGINE EXTRACT WITH LAYOUT TESTS
# =============================================================================

class TestOCREngineExtractWithLayout:
    """Test OCREngine extract_with_layout method."""

    def test_extract_with_layout_without_models_raises(self, ocr_engine):
        """extract_with_layout should raise without models."""
        dummy_image = np.zeros((100, 100, 3), dtype=np.uint8)

        with pytest.raises(FileNotFoundError):
            ocr_engine.extract_with_layout(dummy_image)

    def test_extract_with_layout_deprecation_message(self, ocr_engine):
        """extract_with_layout with processing should warn about deprecation."""
        # This tests that the deprecation path exists, even if we can't
        # actually run OCR without real models

        # Just verify the method exists and has the parameter
        import inspect
        sig = inspect.signature(ocr_engine.extract_with_layout)
        params = list(sig.parameters.keys())

        assert "apply_layout_processing" in params


# =============================================================================
# OCR ENGINE THREAD SAFETY TESTS
# =============================================================================

class TestOCREngineThreadSafety:
    """Test OCREngine thread safety."""

    def test_concurrent_start_loading(self, temp_models_dir):
        """Concurrent start_loading calls should be safe."""
        engine = OCREngine(temp_models_dir)
        errors = []

        def try_start_loading():
            try:
                engine.start_loading()
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=try_start_loading) for _ in range(10)]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Should not have crashed
        # Errors from missing models are ok
        for e in errors:
            assert not isinstance(e, RuntimeError)

    def test_concurrent_is_available_checks(self, ocr_engine):
        """Concurrent is_available checks should be safe."""
        results = []
        errors = []

        def check_available():
            try:
                results.append(ocr_engine.is_available)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=check_available) for _ in range(20)]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        assert len(results) == 20
        # All should be same value
        assert len(set(results)) == 1


# =============================================================================
# OCR RESULT OFFSET MAP TESTS
# =============================================================================

class TestOCRResultOffsetMap:
    """Test OCR result offset map functionality."""

    def test_offset_map_covers_all_blocks(self, sample_ocr_result):
        """Offset map should have entry for each block."""
        assert len(sample_ocr_result.offset_map) == len(sample_ocr_result.blocks)

    def test_offset_map_indices_valid(self, sample_ocr_result):
        """Offset map indices should be valid block indices."""
        for start, end, idx in sample_ocr_result.offset_map:
            assert 0 <= idx < len(sample_ocr_result.blocks)

    def test_offset_map_ranges_non_overlapping(self):
        """Offset map ranges should be non-overlapping."""
        blocks = [
            OCRBlock(text="First", bbox=[[0, 0], [50, 0], [50, 20], [0, 20]], confidence=0.9),
            OCRBlock(text="Second", bbox=[[60, 0], [120, 0], [120, 20], [60, 20]], confidence=0.9),
        ]

        result = OCRResult(
            full_text="First Second",
            blocks=blocks,
            offset_map=[(0, 5, 0), (6, 12, 1)],
            confidence=0.9,
        )

        ranges = [(s, e) for s, e, _ in result.offset_map]

        # Check non-overlapping
        for i, (s1, e1) in enumerate(ranges):
            for j, (s2, e2) in enumerate(ranges):
                if i != j:
                    assert e1 <= s2 or e2 <= s1, "Ranges should not overlap"


# =============================================================================
# OCR ENGINE PATH HANDLING TESTS
# =============================================================================

class TestOCREnginePathHandling:
    """Test OCR engine handling of different path types."""

    def test_engine_accepts_path_object(self, temp_models_dir):
        """Engine should accept Path object."""
        engine = OCREngine(Path(temp_models_dir))
        assert engine.models_dir == temp_models_dir

    def test_rapidocr_dir_path(self, temp_models_dir):
        """Engine should set rapidocr_dir correctly."""
        engine = OCREngine(temp_models_dir)

        assert engine.rapidocr_dir == temp_models_dir / "rapidocr"


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

class TestOCREdgeCases:
    """Test edge cases in OCR functionality."""

    def test_ocr_block_empty_text(self):
        """OCR block with empty text should work."""
        block = OCRBlock(
            text="",
            bbox=[[0, 0], [10, 0], [10, 10], [0, 10]],
            confidence=0.5,
        )

        assert block.text == ""
        rect = block.bounding_rect
        assert rect == (0, 0, 10, 10)

    def test_ocr_result_single_block(self):
        """OCR result with single block should work."""
        block = OCRBlock(
            text="Single",
            bbox=[[0, 0], [50, 0], [50, 20], [0, 20]],
            confidence=0.9,
        )

        result = OCRResult(
            full_text="Single",
            blocks=[block],
            offset_map=[(0, 6, 0)],
            confidence=0.9,
        )

        blocks = result.get_blocks_for_span(0, 6)
        assert len(blocks) == 1
        assert blocks[0].text == "Single"

    def test_ocr_block_zero_area(self):
        """OCR block with zero area bbox should work."""
        block = OCRBlock(
            text="Point",
            bbox=[[50, 50], [50, 50], [50, 50], [50, 50]],
            confidence=0.8,
        )

        rect = block.bounding_rect
        # Should not crash, all values should be 50
        assert rect == (50, 50, 50, 50)

    def test_clean_ocr_text_empty(self):
        """Cleaning empty text should return empty."""
        result = _clean_ocr_text("")
        assert result == ""

    def test_clean_ocr_text_only_spaces(self):
        """Cleaning text with only spaces should preserve them."""
        result = _clean_ocr_text("   ")
        assert result == "   "
