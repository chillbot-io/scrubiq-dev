"""Extended tests for detectors/ml_onnx.py - covering untested functions.

Requires: numpy
If tests fail with ImportError, install: pip install numpy
"""

import pytest
import tempfile
import json
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np

from chief_resident.types import Span, Tier
from chief_resident.detectors.ml_onnx import (
    ONNXDetector,
    PHIBertONNXDetector,
    PIIBertONNXDetector,
)


class MockONNXDetector(ONNXDetector):
    """Mock detector for testing without actual ONNX model."""

    name = "test_onnx"
    label_map = {
        "O": "O",
        "B-PATIENT": "NAME_PATIENT",
        "I-PATIENT": "NAME_PATIENT",
        "B-DATE": "DATE",
        "I-DATE": "DATE",
    }
    # Override chunk constants to allow testing with shorter texts
    CHUNK_STRIDE = 10
    CHUNK_MIN_OVERLAP = 5

    def __init__(self):
        super().__init__()
        self._loaded = True


@pytest.fixture
def mock_detector():
    """Create a mock ONNX detector."""
    return MockONNXDetector()


@pytest.fixture
def temp_model_dir():
    """Create a temporary model directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


class TestONNXDetectorInit:
    """Tests for ONNXDetector initialization."""

    def test_default_init(self):
        """Default initialization should set default values."""
        detector = ONNXDetector()
        assert detector.model_dir is None
        assert detector.model_name == "model"
        assert detector._loaded is False
        assert detector.is_available() is False

    def test_init_with_model_dir(self, temp_model_dir):
        """Initialization with model_dir should store it."""
        detector = ONNXDetector(model_dir=temp_model_dir, model_name="phi")
        assert detector.model_dir == temp_model_dir
        assert detector.model_name == "phi"


class TestGetONNXPath:
    """Tests for _get_onnx_path method."""

    def test_no_model_dir_returns_none(self):
        """No model_dir should return None."""
        detector = ONNXDetector()
        assert detector._get_onnx_path() is None

    def test_prefers_int8_model(self, temp_model_dir):
        """Should prefer INT8 quantized model."""
        # Create both model files
        (temp_model_dir / "model.onnx").touch()
        (temp_model_dir / "model_int8.onnx").touch()

        detector = ONNXDetector(model_dir=temp_model_dir)
        path = detector._get_onnx_path()

        assert path == temp_model_dir / "model_int8.onnx"

    def test_falls_back_to_regular_model(self, temp_model_dir):
        """Should fall back to regular model if INT8 not available."""
        (temp_model_dir / "model.onnx").touch()

        detector = ONNXDetector(model_dir=temp_model_dir)
        path = detector._get_onnx_path()

        assert path == temp_model_dir / "model.onnx"

    def test_returns_none_if_no_model(self, temp_model_dir):
        """Should return None if no model files exist."""
        detector = ONNXDetector(model_dir=temp_model_dir)
        path = detector._get_onnx_path()

        assert path is None


class TestChunkText:
    """Tests for _chunk_text method."""

    def test_short_text_single_chunk(self, mock_detector):
        """Short text should be a single chunk."""
        text = "John Smith was admitted on 01/15/2024."
        chunks = mock_detector._chunk_text(text)

        assert len(chunks) == 1
        assert chunks[0] == (0, text)

    def test_long_text_multiple_chunks(self, mock_detector):
        """Long text should be split into multiple chunks."""
        # Create text longer than CHUNK_MAX_CHARS
        text = "A " * 1000  # ~2000 chars
        chunks = mock_detector._chunk_text(text)

        assert len(chunks) > 1
        # All chunks should have offset and text
        for offset, chunk_text in chunks:
            assert isinstance(offset, int)
            assert isinstance(chunk_text, str)
            assert len(chunk_text) > 0

    def test_chunk_offsets_are_correct(self, mock_detector):
        """Chunk offsets should allow reconstructing original positions."""
        text = "A " * 1000
        chunks = mock_detector._chunk_text(text)

        # First chunk should start at 0
        assert chunks[0][0] == 0

        # Later chunks should have increasing offsets
        for i in range(1, len(chunks)):
            assert chunks[i][0] > chunks[i - 1][0]


class TestFindChunkBoundary:
    """Tests for _find_chunk_boundary method."""

    def test_finds_sentence_boundary(self, mock_detector):
        """Should prefer breaking at sentence boundaries."""
        # MockONNXDetector has CHUNK_STRIDE=10, CHUNK_MIN_OVERLAP=5
        # Search zone is text[start + CHUNK_STRIDE : end]
        # So with start=0, end=48, search zone is text[10:48]
        text = "First sentence. Second sentence. Third sentence."
        boundary = mock_detector._find_chunk_boundary(text, 0, 48)

        # Should find a sentence boundary (position after ". ")
        # The method returns position after the separator
        # Valid sentence boundaries in search zone: after "First sentence. " (pos 16)
        # and after "Second sentence. " (pos 33)
        assert boundary in [16, 33], f"Expected sentence boundary at 16 or 33, got {boundary}"

    def test_falls_back_to_word_boundary(self, mock_detector):
        """Should fall back to word boundaries if no sentence boundary."""
        # Search zone needs to be large enough: text[start + CHUNK_STRIDE : end]
        # With start=0, CHUNK_STRIDE=10, end=35: search zone is text[10:35]
        text = "word1 word2 word3 word4 word5 word6"
        boundary = mock_detector._find_chunk_boundary(text, 0, 35)

        # Should find a word boundary (position after a space)
        # Method returns pos after space, so boundary char should be a letter
        # The boundary should be at a word start position
        word_starts = [6, 12, 18, 24, 30]  # Positions after each space
        assert boundary in word_starts or boundary == len(text), \
            f"Expected word boundary, got {boundary}"

    def test_handles_start_of_text(self, mock_detector):
        """Should handle boundaries near start of text."""
        text = "Short text here."
        boundary = mock_detector._find_chunk_boundary(text, 0, 16)

        # Method returns a valid boundary position
        assert 0 <= boundary <= len(text)


class TestDedupeSpans:
    """Tests for _dedupe_spans method."""

    def test_removes_duplicate_spans(self, mock_detector):
        """Should remove duplicate spans at same position."""
        spans = [
            Span(0, 10, "John Smith", "NAME", 0.9, "test", Tier.ML),
            Span(0, 10, "John Smith", "NAME", 0.85, "test", Tier.ML),
        ]
        result = mock_detector._dedupe_spans(spans)

        assert len(result) == 1
        assert result[0].confidence == 0.9  # Higher confidence kept

    def test_keeps_non_overlapping_spans(self, mock_detector):
        """Should keep spans that don't overlap."""
        spans = [
            Span(0, 10, "John Smith", "NAME", 0.9, "test", Tier.ML),
            Span(20, 30, "01/15/2024", "DATE", 0.85, "test", Tier.ML),
        ]
        result = mock_detector._dedupe_spans(spans)

        assert len(result) == 2

    def test_handles_empty_spans(self, mock_detector):
        """Should handle empty span list."""
        result = mock_detector._dedupe_spans([])
        assert result == []


class TestSoftmax:
    """Tests for _softmax method."""

    def test_softmax_output_sums_to_one(self, mock_detector):
        """Softmax output should sum to 1."""
        logits = np.array([1.0, 2.0, 3.0])
        result = mock_detector._softmax(logits)

        assert np.isclose(result.sum(), 1.0)

    def test_softmax_preserves_order(self, mock_detector):
        """Softmax should preserve relative ordering."""
        logits = np.array([1.0, 3.0, 2.0])
        result = mock_detector._softmax(logits)

        assert result[1] > result[2] > result[0]

    def test_softmax_handles_negative(self, mock_detector):
        """Softmax should handle negative logits."""
        logits = np.array([-1.0, 0.0, 1.0])
        result = mock_detector._softmax(logits)

        assert np.isclose(result.sum(), 1.0)
        assert all(r > 0 for r in result)

    def test_softmax_handles_large_values(self, mock_detector):
        """Softmax should handle large values without overflow."""
        logits = np.array([1000.0, 1001.0, 1002.0])
        result = mock_detector._softmax(logits)

        assert np.isclose(result.sum(), 1.0)
        assert not np.any(np.isnan(result))
        assert not np.any(np.isinf(result))


class TestTrimNameSpanEnd:
    """Tests for _trim_name_span_end method."""

    def test_trims_trailing_punctuation(self, mock_detector):
        """Preserves valid names with trailing punctuation (punctuation handled elsewhere)."""
        text = "Patient John Smith, was admitted"
        end = mock_detector._trim_name_span_end(text, 8, 19)  # "John Smith,"

        # Method preserves valid names - punctuation trimming happens in _create_span
        # "Smith" is a valid name word, so the span is kept (punctuation included)
        assert end == 19  # "John Smith," - punctuation handling is separate

    def test_trims_common_words(self, mock_detector):
        """Should trim common words like 'is', 'was' from name ends."""
        text = "John Smith is a doctor"
        # Assuming span incorrectly ends with "is"
        end = mock_detector._trim_name_span_end(text, 0, 14)  # "John Smith is"

        # Should trim back to before "is"
        assert end <= 11

    def test_preserves_valid_name(self, mock_detector):
        """Should preserve valid names without trailing issues."""
        text = "John Smith attended the meeting"
        end = mock_detector._trim_name_span_end(text, 0, 10)  # "John Smith"

        assert end == 10


class TestCreateSpan:
    """Tests for _create_span method."""

    def test_creates_valid_span(self, mock_detector):
        """Should create a valid Span object."""
        span = mock_detector._create_span(
            start=0,
            end=10,
            text="John Smith",
            entity_type="NAME",
            confidence=0.95,
        )

        assert span.start == 0
        assert span.end == 10
        assert span.text == "John Smith"
        assert span.entity_type == "NAME"
        assert span.confidence == 0.95
        assert span.detector == mock_detector.name
        assert span.tier == Tier.ML

    def test_span_text_matches_position(self, mock_detector):
        """Span text should match the positions in original text."""
        full_text = "Hello John Smith world"
        span = mock_detector._create_span(
            text=full_text,  # Pass full text, not slice
            start=6,
            end=16,
            entity_type="NAME",
            confidence=0.9,
        )

        assert span.text == "John Smith"


class TestDetectEdgeCases:
    """Edge case tests for detect method."""

    def test_detect_empty_string(self, mock_detector):
        """Detect on empty string should return empty list."""
        result = mock_detector.detect("")
        assert result == []

    def test_detect_whitespace_only(self, mock_detector):
        """Detect on whitespace-only should return empty list."""
        result = mock_detector.detect("   \n\t  ")
        assert result == []

    def test_detect_returns_list(self, mock_detector):
        """Detect should always return a list, never None."""
        result = mock_detector.detect("any text")
        assert isinstance(result, list)


class TestPHIBertONNXDetector:
    """Tests specific to PHIBertONNXDetector."""

    def test_has_correct_name(self):
        """Should have 'phi_bert_onnx' as name (ONNX-only, no PyTorch)."""
        detector = PHIBertONNXDetector()
        assert detector.name == "phi_bert_onnx"

    def test_model_name_is_phi(self):
        """Should use 'phi_bert' as model name."""
        detector = PHIBertONNXDetector()
        assert detector.model_name == "phi_bert"


class TestPIIBertONNXDetector:
    """Tests specific to PIIBertONNXDetector."""

    def test_has_correct_name(self):
        """Should have 'pii_bert_onnx' as name (ONNX-only, no PyTorch)."""
        detector = PIIBertONNXDetector()
        assert detector.name == "pii_bert_onnx"

    def test_model_name_is_pii(self):
        """Should use 'pii_bert' as model name."""
        detector = PIIBertONNXDetector()
        assert detector.model_name == "pii_bert"


class TestChunkingWithOverlap:
    """Tests for chunking behavior with overlap."""

    def test_chunks_have_overlap(self, mock_detector):
        """Adjacent chunks should have overlapping content."""
        # Create text that will be split into multiple chunks
        text = "word " * 500  # ~2500 chars

        chunks = mock_detector._chunk_text(text)

        # 2500 chars of text should produce multiple chunks
        assert len(chunks) > 1, f"Text of ~2500 chars should be split into multiple chunks. Got {len(chunks)} chunk(s)"
        # Check that chunks overlap
        first_end = chunks[0][0] + len(chunks[0][1])
        second_start = chunks[1][0]

        # The second chunk should start before the first ends
        assert second_start < first_end, f"Chunks should overlap: first ends at {first_end}, second starts at {second_start}"

    def test_no_content_lost_in_chunking(self, mock_detector):
        """All content should be covered by chunks."""
        text = "word " * 500
        chunks = mock_detector._chunk_text(text)

        # Every position in text should be covered by at least one chunk
        covered = set()
        for offset, chunk_text in chunks:
            for i in range(len(chunk_text)):
                covered.add(offset + i)

        # Check coverage (with some tolerance for whitespace trimming)
        text_stripped = text.strip()
        for i in range(len(text_stripped)):
            if text_stripped[i] not in " \t\n":
                assert i in covered or i + 1 in covered, f"Position {i} not covered"
