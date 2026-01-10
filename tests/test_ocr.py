"""
OCR Module Tests - Comprehensive Coverage
=========================================

Tests for chief_resident/files/ocr.py - RapidOCR wrapper.

Key functionality tested:
- OCRBlock and OCRResult dataclasses
- OCREngine initialization and configuration
- Text extraction methods
- Coordinate extraction for visual redaction
- Background loading and warm-up
- Text cleaning utilities

Run with: pytest tests/test_ocr.py -v
"""

import pytest
import threading
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch
from typing import List

from chief_resident.files.ocr import (
    OCRBlock,
    OCRResult,
    OCREngine,
    _clean_ocr_text,
)


# =============================================================================
# TEXT CLEANING TESTS
# =============================================================================

class TestCleanOcrText:
    """Tests for _clean_ocr_text helper function."""

    def test_adds_space_between_number_and_uppercase(self):
        """Should add space between digits and uppercase words."""
        assert _clean_ocr_text("15SEX") == "15 SEX"
        assert _clean_ocr_text("18EYES") == "18 EYES"

    def test_handles_letter_suffix_on_number(self):
        """Should handle numbers with letter suffixes."""
        assert _clean_ocr_text("4dDLN") == "4d DLN"

    def test_adds_space_after_colon(self):
        """Should add space after colon if missing."""
        assert _clean_ocr_text("DOB:01/01/90") == "DOB: 01/01/90"
        assert _clean_ocr_text("SEX:M") == "SEX: M"

    def test_preserves_existing_spaces(self):
        """Should preserve text that already has spaces."""
        assert _clean_ocr_text("DOB: 01/01/90") == "DOB: 01/01/90"
        assert _clean_ocr_text("15 SEX") == "15 SEX"

    def test_handles_empty_string(self):
        """Should handle empty string."""
        assert _clean_ocr_text("") == ""

    def test_handles_normal_text(self):
        """Should not modify normal text."""
        assert _clean_ocr_text("Hello World") == "Hello World"


# =============================================================================
# OCR BLOCK TESTS
# =============================================================================

class TestOCRBlock:
    """Tests for OCRBlock dataclass."""

    def test_basic_creation(self):
        """Should create OCRBlock with required fields."""
        block = OCRBlock(
            text="Hello",
            bbox=[[0, 0], [100, 0], [100, 20], [0, 20]],
            confidence=0.95,
        )

        assert block.text == "Hello"
        assert len(block.bbox) == 4
        assert block.confidence == 0.95

    def test_bounding_rect_simple(self):
        """Should compute bounding rect from quadrilateral."""
        block = OCRBlock(
            text="Test",
            bbox=[[10, 20], [100, 20], [100, 50], [10, 50]],
            confidence=0.9,
        )

        rect = block.bounding_rect

        assert rect == (10, 20, 100, 50)

    def test_bounding_rect_rotated(self):
        """Should handle rotated quadrilateral."""
        # Rotated box where corners aren't aligned with axes
        block = OCRBlock(
            text="Test",
            bbox=[[50, 10], [110, 50], [90, 90], [30, 50]],
            confidence=0.9,
        )

        rect = block.bounding_rect

        # Should be axis-aligned bounding box
        assert rect[0] == 30   # min x
        assert rect[1] == 10   # min y
        assert rect[2] == 110  # max x
        assert rect[3] == 90   # max y

    def test_bounding_rect_returns_integers(self):
        """Bounding rect should return integers."""
        block = OCRBlock(
            text="Test",
            bbox=[[10.5, 20.3], [100.7, 20.1], [100.9, 50.8], [10.2, 50.5]],
            confidence=0.9,
        )

        rect = block.bounding_rect

        assert all(isinstance(v, int) for v in rect)


# =============================================================================
# OCR RESULT TESTS
# =============================================================================

class TestOCRResult:
    """Tests for OCRResult dataclass."""

    def test_basic_creation(self):
        """Should create OCRResult with required fields."""
        result = OCRResult(
            full_text="Hello World",
            blocks=[],
            offset_map=[],
            confidence=0.95,
        )

        assert result.full_text == "Hello World"
        assert result.blocks == []
        assert result.confidence == 0.95

    def test_get_blocks_for_span_exact_match(self):
        """Should find block for exact span match."""
        block = OCRBlock(
            text="SAMPLE",
            bbox=[[0, 0], [50, 0], [50, 20], [0, 20]],
            confidence=0.9,
        )
        result = OCRResult(
            full_text="SAMPLE",
            blocks=[block],
            offset_map=[(0, 6, 0)],
            confidence=0.9,
        )

        found = result.get_blocks_for_span(0, 6)

        assert len(found) == 1
        assert found[0].text == "SAMPLE"

    def test_get_blocks_for_span_partial_overlap(self):
        """Should find block for partial overlap."""
        block = OCRBlock(
            text="SAMPLE",
            bbox=[[0, 0], [50, 0], [50, 20], [0, 20]],
            confidence=0.9,
        )
        result = OCRResult(
            full_text="SAMPLE",
            blocks=[block],
            offset_map=[(0, 6, 0)],
            confidence=0.9,
        )

        # Query partial overlap
        found = result.get_blocks_for_span(2, 4)

        assert len(found) == 1

    def test_get_blocks_for_span_no_overlap(self):
        """Should return empty for non-overlapping span."""
        block = OCRBlock(
            text="SAMPLE",
            bbox=[[0, 0], [50, 0], [50, 20], [0, 20]],
            confidence=0.9,
        )
        result = OCRResult(
            full_text="SAMPLE TEXT",
            blocks=[block],
            offset_map=[(0, 6, 0)],
            confidence=0.9,
        )

        # Query beyond the block
        found = result.get_blocks_for_span(7, 11)

        assert len(found) == 0

    def test_get_blocks_for_span_multiple_blocks(self):
        """Should find multiple overlapping blocks."""
        block1 = OCRBlock(text="Hello", bbox=[[0, 0], [50, 0], [50, 20], [0, 20]], confidence=0.9)
        block2 = OCRBlock(text="World", bbox=[[60, 0], [110, 0], [110, 20], [60, 20]], confidence=0.9)

        result = OCRResult(
            full_text="Hello World",
            blocks=[block1, block2],
            offset_map=[(0, 5, 0), (6, 11, 1)],
            confidence=0.9,
        )

        # Query span covering both blocks
        found = result.get_blocks_for_span(0, 11)

        assert len(found) == 2


# =============================================================================
# OCR ENGINE INITIALIZATION TESTS
# =============================================================================

class TestOCREngineInit:
    """Tests for OCREngine initialization."""

    def test_basic_initialization(self, tmp_path):
        """Should initialize with models directory."""
        engine = OCREngine(models_dir=tmp_path)

        assert engine.models_dir == tmp_path
        assert engine.rapidocr_dir == tmp_path / "rapidocr"
        assert engine._ocr is None
        assert engine._initialized is False

    def test_is_available_false_without_models(self, tmp_path):
        """Should not be available without model files."""
        engine = OCREngine(models_dir=tmp_path)

        assert engine.is_available is False

    def test_is_available_true_with_models(self, tmp_path):
        """Should be available with all model files."""
        rapidocr_dir = tmp_path / "rapidocr"
        rapidocr_dir.mkdir()

        # Create dummy model files
        (rapidocr_dir / "det.onnx").write_bytes(b"dummy")
        (rapidocr_dir / "rec.onnx").write_bytes(b"dummy")
        (rapidocr_dir / "cls.onnx").write_bytes(b"dummy")

        engine = OCREngine(models_dir=tmp_path)

        assert engine.is_available is True

    def test_is_initialized_false_at_start(self, tmp_path):
        """Should not be initialized at start."""
        engine = OCREngine(models_dir=tmp_path)

        assert engine.is_initialized is False

    def test_is_loading_false_at_start(self, tmp_path):
        """Should not be loading at start."""
        engine = OCREngine(models_dir=tmp_path)

        assert engine.is_loading is False


# =============================================================================
# OCR ENGINE LOADING TESTS
# =============================================================================

class TestOCREngineLoading:
    """Tests for OCR engine loading behavior."""

    def test_start_loading_sets_flag(self, tmp_path):
        """start_loading should set loading flag."""
        engine = OCREngine(models_dir=tmp_path)

        # Mock the background load to not actually run
        with patch.object(engine, '_background_load'):
            engine.start_loading()

        assert engine._loading is True

    def test_start_loading_idempotent(self, tmp_path):
        """Multiple start_loading calls should be idempotent."""
        engine = OCREngine(models_dir=tmp_path)

        with patch.object(engine, '_background_load'):
            engine.start_loading()
            engine.start_loading()  # Second call should be no-op

        # Should still work
        assert engine._loading is True

    def test_await_ready_starts_loading_if_needed(self, tmp_path):
        """await_ready should start loading if not already loading."""
        engine = OCREngine(models_dir=tmp_path)

        # Set up so it times out quickly
        engine._ready_event.set()  # Pretend loading finished

        result = engine.await_ready(timeout=0.1)

        # Should have attempted to start loading
        assert engine._loading is True

    def test_await_ready_returns_true_when_initialized(self, tmp_path):
        """await_ready should return True if already initialized."""
        engine = OCREngine(models_dir=tmp_path)
        engine._initialized = True

        result = engine.await_ready(timeout=0.1)

        assert result is True


# =============================================================================
# OCR ENGINE TEXT EXTRACTION TESTS (MOCKED)
# =============================================================================

class TestOCREngineExtract:
    """Tests for OCR text extraction (mocked)."""

    @pytest.fixture
    def mock_engine(self, tmp_path):
        """Create engine with mocked RapidOCR."""
        engine = OCREngine(models_dir=tmp_path)

        # Mock the internal OCR
        mock_ocr = MagicMock()
        engine._ocr = mock_ocr
        engine._initialized = True

        return engine

    def test_extract_text_empty_result(self, mock_engine):
        """Should return empty string when no text detected."""
        mock_engine._ocr.return_value = (None, None)

        result = mock_engine.extract_text(np.zeros((10, 10, 3), dtype=np.uint8))

        assert result == ""

    def test_extract_text_single_block(self, mock_engine):
        """Should extract text from single block."""
        mock_engine._ocr.return_value = (
            [
                ([[0, 0], [100, 0], [100, 20], [0, 20]], "Hello", 0.95),
            ],
            None
        )

        result = mock_engine.extract_text(np.zeros((100, 100, 3), dtype=np.uint8))

        assert "Hello" in result

    def test_extract_text_multiple_lines(self, mock_engine):
        """Should extract text from multiple lines."""
        mock_engine._ocr.return_value = (
            [
                ([[0, 0], [100, 0], [100, 20], [0, 20]], "Line1", 0.95),
                ([[0, 30], [100, 30], [100, 50], [0, 50]], "Line2", 0.95),
            ],
            None
        )

        result = mock_engine.extract_text(np.zeros((100, 100, 3), dtype=np.uint8))

        assert "Line1" in result
        assert "Line2" in result

    def test_extract_text_with_path(self, mock_engine, tmp_path):
        """Should accept Path object."""
        mock_engine._ocr.return_value = (
            [([[0, 0], [100, 0], [100, 20], [0, 20]], "Text", 0.95)],
            None
        )

        # Create a dummy image file
        img_path = tmp_path / "test.png"
        img_path.write_bytes(b"dummy")

        result = mock_engine.extract_text(img_path)

        assert "Text" in result


class TestOCREngineExtractWithConfidence:
    """Tests for extract_text_with_confidence method."""

    @pytest.fixture
    def mock_engine(self, tmp_path):
        """Create engine with mocked RapidOCR."""
        engine = OCREngine(models_dir=tmp_path)
        mock_ocr = MagicMock()
        engine._ocr = mock_ocr
        engine._initialized = True
        return engine

    def test_returns_tuple(self, mock_engine):
        """Should return tuple of (text, confidence)."""
        mock_engine._ocr.return_value = (
            [([[0, 0], [100, 0], [100, 20], [0, 20]], "Test", 0.85)],
            None
        )

        result = mock_engine.extract_text_with_confidence(
            np.zeros((100, 100, 3), dtype=np.uint8)
        )

        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_empty_result_confidence_zero(self, mock_engine):
        """Should return 0.0 confidence for empty result."""
        mock_engine._ocr.return_value = (None, None)

        text, confidence = mock_engine.extract_text_with_confidence(
            np.zeros((100, 100, 3), dtype=np.uint8)
        )

        assert text == ""
        assert confidence == 0.0

    def test_average_confidence(self, mock_engine):
        """Should return average confidence of all blocks."""
        mock_engine._ocr.return_value = (
            [
                ([[0, 0], [100, 0], [100, 20], [0, 20]], "A", 0.8),
                ([[0, 30], [100, 30], [100, 50], [0, 50]], "B", 0.9),
            ],
            None
        )

        text, confidence = mock_engine.extract_text_with_confidence(
            np.zeros((100, 100, 3), dtype=np.uint8)
        )

        # Average of 0.8 and 0.9 = 0.85
        assert confidence == pytest.approx(0.85)


class TestOCREngineExtractWithCoordinates:
    """Tests for extract_with_coordinates method."""

    @pytest.fixture
    def mock_engine(self, tmp_path):
        """Create engine with mocked RapidOCR."""
        engine = OCREngine(models_dir=tmp_path)
        mock_ocr = MagicMock()
        engine._ocr = mock_ocr
        engine._initialized = True
        return engine

    def test_returns_ocr_result(self, mock_engine):
        """Should return OCRResult object."""
        mock_engine._ocr.return_value = (
            [([[0, 0], [100, 0], [100, 20], [0, 20]], "Test", 0.9)],
            None
        )

        result = mock_engine.extract_with_coordinates(
            np.zeros((100, 100, 3), dtype=np.uint8)
        )

        assert isinstance(result, OCRResult)
        assert result.full_text == "Test"
        assert len(result.blocks) == 1

    def test_empty_result(self, mock_engine):
        """Should return empty OCRResult for no detections."""
        mock_engine._ocr.return_value = (None, None)

        result = mock_engine.extract_with_coordinates(
            np.zeros((100, 100, 3), dtype=np.uint8)
        )

        assert result.full_text == ""
        assert result.blocks == []
        assert result.offset_map == []
        assert result.confidence == 0.0

    def test_offset_map_correct(self, mock_engine):
        """Offset map should correctly map spans to blocks."""
        mock_engine._ocr.return_value = (
            [
                ([[0, 0], [50, 0], [50, 20], [0, 20]], "Hello", 0.9),
                ([[60, 0], [100, 0], [100, 20], [60, 20]], "World", 0.9),
            ],
            None
        )

        result = mock_engine.extract_with_coordinates(
            np.zeros((100, 100, 3), dtype=np.uint8)
        )

        # Full text should be "Hello World" (space between same-line blocks)
        assert "Hello" in result.full_text
        assert "World" in result.full_text

        # Offset map should have 2 entries
        assert len(result.offset_map) == 2


# =============================================================================
# OCR ENGINE WARM UP TESTS
# =============================================================================

class TestOCREngineWarmUp:
    """Tests for OCR engine warm-up functionality."""

    def test_warm_up_returns_bool(self, tmp_path):
        """warm_up should return boolean."""
        engine = OCREngine(models_dir=tmp_path)

        # Will fail because models not available
        result = engine.warm_up()

        assert isinstance(result, bool)

    def test_warm_up_fails_without_models(self, tmp_path):
        """warm_up should return False without models."""
        engine = OCREngine(models_dir=tmp_path)

        result = engine.warm_up()

        assert result is False


# =============================================================================
# OCR ENGINE ERROR HANDLING TESTS
# =============================================================================

class TestOCREngineErrors:
    """Tests for OCR engine error handling."""

    def test_extract_without_models_raises(self, tmp_path):
        """extract_text should raise without models."""
        engine = OCREngine(models_dir=tmp_path)

        with pytest.raises(FileNotFoundError):
            engine.extract_text(np.zeros((10, 10, 3), dtype=np.uint8))

    def test_ensure_initialized_reports_missing_models(self, tmp_path):
        """Should report which models are missing."""
        engine = OCREngine(models_dir=tmp_path)

        # Create rapidocr dir but only one model
        rapidocr_dir = tmp_path / "rapidocr"
        rapidocr_dir.mkdir()
        (rapidocr_dir / "det.onnx").write_bytes(b"dummy")

        with pytest.raises(FileNotFoundError) as exc_info:
            engine._ensure_initialized()

        assert "rec.onnx" in str(exc_info.value) or "cls.onnx" in str(exc_info.value)
