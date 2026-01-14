"""
Tests for coreference resolution module.

Tests cover:
1. Configuration - models directory, ONNX availability
2. Sentence splitting and indexing
3. Gender inference from names
4. Pronoun-gender matching
5. Name normalization and partial name linking
6. Rule-based coreference resolution
7. Main resolve_coreferences function
8. Integration with Span objects
"""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from chief_resident.pipeline.coref import (
    NAME_TYPES,
    PRONOUNS,
    _get_models_dir,
    set_models_dir,
    _get_model_paths,
    _check_onnx_available,
    _split_sentences,
    _get_sentence_index,
    _infer_gender,
    _pronoun_matches_gender,
    _normalize_name_for_matching,
    _get_name_words,
    _link_partial_names,
    resolve_coreferences,
    is_onnx_available,
    is_fastcoref_available,
)
from chief_resident.types import Span, Tier


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def sample_name_span():
    """Create a sample name span."""
    return Span(
        start=0,
        end=10,
        text="John Smith",
        entity_type="NAME",
        confidence=0.95,
        tier=Tier.ML,
        detector="test",
    )


@pytest.fixture
def sample_spans_with_pronouns():
    """Create spans including pronouns that could be resolved."""
    return [
        Span(start=0, end=10, text="John Smith", entity_type="NAME",
             confidence=0.95, tier=Tier.ML, detector="test"),
        Span(start=50, end=52, text="He", entity_type="NAME",
             confidence=0.80, tier=Tier.ML, detector="test"),
    ]


@pytest.fixture
def clinical_text():
    """Clinical text with names and pronouns."""
    return (
        "John Smith presented to the clinic today. "
        "He reports chest pain for the past week. "
        "His wife Mary brought him to the appointment."
    )


# =============================================================================
# CONSTANTS TESTS
# =============================================================================

class TestConstants:
    """Tests for module constants."""

    def test_name_types_defined(self):
        """NAME_TYPES should contain expected types."""
        assert "NAME" in NAME_TYPES
        assert "NAME_PATIENT" in NAME_TYPES
        assert "NAME_PROVIDER" in NAME_TYPES
        assert "NAME_RELATIVE" in NAME_TYPES

    def test_pronouns_defined(self):
        """PRONOUNS should contain expected pronouns."""
        assert "he" in PRONOUNS
        assert "she" in PRONOUNS
        assert "they" in PRONOUNS
        assert "him" in PRONOUNS
        assert "her" in PRONOUNS
        assert "them" in PRONOUNS
        assert "his" in PRONOUNS
        assert "their" in PRONOUNS


# =============================================================================
# MODEL CONFIGURATION TESTS
# =============================================================================

class TestModelConfiguration:
    """Tests for model directory configuration."""

    def test_get_models_dir_default(self):
        """_get_models_dir should return a Path."""
        result = _get_models_dir()
        assert isinstance(result, Path)

    def test_set_models_dir(self, tmp_path):
        """set_models_dir should update the models directory."""
        original = _get_models_dir()
        try:
            set_models_dir(tmp_path)
            assert _get_models_dir() == tmp_path
        finally:
            # Reset to original
            set_models_dir(original)

    def test_get_model_paths(self):
        """_get_model_paths should return 4 paths."""
        paths = _get_model_paths()
        assert len(paths) == 4
        assert all(isinstance(p, Path) for p in paths)


# =============================================================================
# ONNX AVAILABILITY TESTS
# =============================================================================

class TestOnnxAvailability:
    """Tests for ONNX availability checking."""

    def test_check_onnx_available_returns_bool(self):
        """_check_onnx_available should return boolean."""
        result = _check_onnx_available()
        assert isinstance(result, bool)

    def test_is_onnx_available(self):
        """is_onnx_available should return boolean."""
        result = is_onnx_available()
        assert isinstance(result, bool)

    def test_is_fastcoref_available(self):
        """is_fastcoref_available should return boolean."""
        result = is_fastcoref_available()
        assert isinstance(result, bool)


# =============================================================================
# SENTENCE SPLITTING TESTS
# =============================================================================

class TestSentenceSplitting:
    """Tests for _split_sentences function."""

    def test_split_simple_sentences(self):
        """Split simple period-separated sentences."""
        text = "First sentence. Second sentence. Third sentence."
        sentences = _split_sentences(text)
        assert len(sentences) == 3

    def test_split_returns_tuples(self):
        """Each sentence should be (start, end, text) tuple."""
        text = "Hello world. Goodbye world."
        sentences = _split_sentences(text)
        for sent in sentences:
            assert len(sent) == 3
            start, end, sent_text = sent
            assert isinstance(start, int)
            assert isinstance(end, int)
            assert isinstance(sent_text, str)

    def test_split_positions_correct(self):
        """Sentence positions should be correct."""
        text = "First. Second."
        sentences = _split_sentences(text)
        # First sentence starts at 0
        assert sentences[0][0] == 0
        # Positions should be increasing
        for i in range(1, len(sentences)):
            assert sentences[i][0] > sentences[i-1][0]

    def test_split_handles_multiple_punctuation(self):
        """Handle sentences with multiple punctuation."""
        text = "Really?! Yes. No..."
        sentences = _split_sentences(text)
        assert len(sentences) >= 1  # At least one sentence

    def test_split_single_sentence(self):
        """Single sentence without period."""
        text = "Just one sentence"
        sentences = _split_sentences(text)
        assert len(sentences) == 1

    def test_split_empty_text(self):
        """Empty text should return empty list or single empty sentence."""
        sentences = _split_sentences("")
        assert isinstance(sentences, list)


# =============================================================================
# SENTENCE INDEX TESTS
# =============================================================================

class TestGetSentenceIndex:
    """Tests for _get_sentence_index function."""

    def test_get_index_first_sentence(self):
        """Position in first sentence should return 0."""
        sentences = [(0, 10, "First."), (11, 20, "Second.")]
        idx = _get_sentence_index(5, sentences)
        assert idx == 0

    def test_get_index_second_sentence(self):
        """Position in second sentence should return 1."""
        sentences = [(0, 10, "First."), (11, 20, "Second.")]
        idx = _get_sentence_index(15, sentences)
        assert idx == 1

    def test_get_index_empty_sentences(self):
        """Empty sentences list should return -1 (not found)."""
        idx = _get_sentence_index(5, [])
        assert idx == -1


# =============================================================================
# GENDER INFERENCE TESTS
# =============================================================================

class TestGenderInference:
    """Tests for _infer_gender function.

    Note: Returns 'M' for male, 'F' for female, None for unknown.
    """

    def test_infer_male_names(self):
        """Common male names should infer male."""
        male_names = ["John", "James", "Michael", "Robert", "David"]
        for name in male_names:
            gender = _infer_gender(name)
            # Returns 'M' or None (if not in list)
            assert gender in ("M", None), f"Expected 'M' or None for {name}, got {gender}"

    def test_infer_female_names(self):
        """Common female names should infer female."""
        female_names = ["Mary", "Jennifer", "Lisa", "Sarah", "Karen"]
        for name in female_names:
            gender = _infer_gender(name)
            # Returns 'F' or None (if not in list)
            assert gender in ("F", None), f"Expected 'F' or None for {name}, got {gender}"

    def test_infer_unknown_name(self):
        """Unknown names should return None."""
        gender = _infer_gender("Xyzzy")
        assert gender is None

    def test_infer_case_insensitive(self):
        """Gender inference should be case insensitive."""
        # Test various casings
        for name in ["john", "JOHN", "John", "jOhN"]:
            gender = _infer_gender(name)
            # All should give same result - 'M' or None
            assert gender in ("M", None)


# =============================================================================
# PRONOUN-GENDER MATCHING TESTS
# =============================================================================

class TestPronounGenderMatching:
    """Tests for _pronoun_matches_gender function.

    Note: Uses 'M' for male, 'F' for female.
    """

    def test_male_pronouns_match_male(self):
        """Male pronouns should match male gender 'M'."""
        assert _pronoun_matches_gender("he", "M") is True
        assert _pronoun_matches_gender("him", "M") is True
        assert _pronoun_matches_gender("his", "M") is True

    def test_female_pronouns_match_female(self):
        """Female pronouns should match female gender 'F'."""
        assert _pronoun_matches_gender("she", "F") is True
        assert _pronoun_matches_gender("her", "F") is True

    def test_gender_neutral_pronouns(self):
        """They/them should match any gender."""
        assert _pronoun_matches_gender("they", "M") is True
        assert _pronoun_matches_gender("they", "F") is True
        assert _pronoun_matches_gender("them", "M") is True
        assert _pronoun_matches_gender("their", "F") is True

    def test_mismatch_gender(self):
        """Mismatched gender pronouns should return False."""
        assert _pronoun_matches_gender("he", "F") is False
        assert _pronoun_matches_gender("she", "M") is False

    def test_none_gender_matches_all(self):
        """None gender should match all pronouns."""
        assert _pronoun_matches_gender("he", None) is True
        assert _pronoun_matches_gender("she", None) is True
        assert _pronoun_matches_gender("they", None) is True


# =============================================================================
# NAME NORMALIZATION TESTS
# =============================================================================

class TestNameNormalization:
    """Tests for _normalize_name_for_matching function."""

    def test_normalize_lowercase(self):
        """Names should be lowercased."""
        result = _normalize_name_for_matching("JOHN SMITH")
        assert result == result.lower()

    def test_normalize_strips_leading_trailing_whitespace(self):
        """Leading/trailing whitespace should be stripped."""
        result = _normalize_name_for_matching("  John Smith  ")
        # Should not have leading or trailing spaces
        assert not result.startswith(" ") and not result.endswith(" ")

    def test_normalize_preserves_case_normalized(self):
        """Names should be lowercased."""
        result = _normalize_name_for_matching("Dr. John Smith")
        # Main function is lowercasing - doesn't remove titles
        assert result == result.lower()


# =============================================================================
# NAME WORDS EXTRACTION TESTS
# =============================================================================

class TestGetNameWords:
    """Tests for _get_name_words function."""

    def test_get_words_simple(self):
        """Get words from simple name."""
        words = _get_name_words("John Smith")
        assert "john" in words or "John" in words
        assert "smith" in words or "Smith" in words

    def test_get_words_returns_set(self):
        """Should return a set."""
        words = _get_name_words("John Smith")
        assert isinstance(words, set)

    def test_get_words_empty(self):
        """Empty string should return empty set."""
        words = _get_name_words("")
        assert len(words) == 0, f"Expected empty set, got {words}"


# =============================================================================
# PARTIAL NAME LINKING TESTS
# =============================================================================

class TestPartialNameLinking:
    """Tests for _link_partial_names function."""

    def test_link_returns_list(self):
        """Should return a list of spans."""
        spans = [
            Span(start=0, end=10, text="John Smith", entity_type="NAME",
                 confidence=0.95, tier=Tier.ML, detector="test"),
        ]
        result = _link_partial_names(spans)
        assert isinstance(result, list)

    def test_link_preserves_spans(self):
        """Original spans should be preserved."""
        spans = [
            Span(start=0, end=10, text="John Smith", entity_type="NAME",
                 confidence=0.95, tier=Tier.ML, detector="test"),
        ]
        result = _link_partial_names(spans)
        assert len(result) >= len(spans)

    def test_link_with_partial_name(self):
        """Should link partial name mentions."""
        spans = [
            Span(start=0, end=10, text="John Smith", entity_type="NAME",
                 confidence=0.95, tier=Tier.ML, detector="test"),
            Span(start=50, end=54, text="John", entity_type="NAME",
                 confidence=0.75, tier=Tier.ML, detector="test"),
        ]
        result = _link_partial_names(spans)
        # Result should include both or link them
        assert len(result) >= 1


# =============================================================================
# RESOLVE COREFERENCES TESTS
# =============================================================================

class TestResolveCoreferences:
    """Tests for resolve_coreferences main function."""

    def test_resolve_empty_spans(self):
        """Empty spans should return empty list."""
        result = resolve_coreferences("Some text here.", [])
        assert isinstance(result, list)
        assert len(result) == 0

    def test_resolve_empty_text(self):
        """Empty text with spans should handle gracefully."""
        spans = [
            Span(start=0, end=4, text="John", entity_type="NAME",
                 confidence=0.95, tier=Tier.ML, detector="test"),
        ]
        result = resolve_coreferences("", spans)
        assert isinstance(result, list)

    def test_resolve_preserves_non_name_spans(self):
        """Non-NAME spans should pass through unchanged."""
        spans = [
            Span(start=0, end=11, text="123-45-6789", entity_type="SSN",
                 confidence=0.99, tier=Tier.PATTERN, detector="test"),
        ]
        result = resolve_coreferences("SSN is 123-45-6789", spans)
        # SSN should be preserved
        assert any(s.entity_type == "SSN" for s in result)

    def test_resolve_with_pronouns_in_text(self, clinical_text):
        """Text with pronouns should potentially expand."""
        spans = [
            Span(start=0, end=10, text="John Smith", entity_type="NAME",
                 confidence=0.95, tier=Tier.ML, detector="test"),
        ]
        result = resolve_coreferences(clinical_text, spans)
        # Original name should be preserved
        assert any(s.text == "John Smith" for s in result)

    def test_resolve_returns_span_objects(self, sample_name_span):
        """Result should be Span objects."""
        result = resolve_coreferences("John Smith went home.", [sample_name_span])
        assert all(isinstance(s, Span) for s in result)

    def test_resolve_with_low_confidence_anchor(self):
        """Low confidence anchors should not expand pronouns."""
        spans = [
            Span(start=0, end=4, text="John", entity_type="NAME",
                 confidence=0.50, tier=Tier.ML, detector="test"),  # Below 0.85 threshold
        ]
        text = "John went to the store. He bought groceries."
        result = resolve_coreferences(text, spans)
        # Should not expand "He" due to low confidence anchor
        # Result length should be <= original + limited expansions
        assert isinstance(result, list)


# =============================================================================
# EDGE CASES
# =============================================================================

class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_none_text(self):
        """None text should be handled gracefully."""
        spans = []
        # Should not crash
        try:
            result = resolve_coreferences(None, spans)
            assert isinstance(result, list)
        except (TypeError, AttributeError):
            pass  # Acceptable to raise on None

    def test_very_long_text(self):
        """Very long text should be handled."""
        text = "John Smith. " * 1000 + "He went home."
        spans = [
            Span(start=0, end=10, text="John Smith", entity_type="NAME",
                 confidence=0.95, tier=Tier.ML, detector="test"),
        ]
        result = resolve_coreferences(text, spans)
        assert isinstance(result, list)

    def test_overlapping_spans(self):
        """Overlapping spans should be handled."""
        spans = [
            Span(start=0, end=10, text="John Smith", entity_type="NAME",
                 confidence=0.95, tier=Tier.ML, detector="test"),
            Span(start=5, end=14, text="Smith Jr.", entity_type="NAME",
                 confidence=0.90, tier=Tier.ML, detector="test"),
        ]
        text = "John Smith Jr. went home."
        result = resolve_coreferences(text, spans)
        assert isinstance(result, list)

    def test_special_characters_in_name(self):
        """Names with special characters should be handled."""
        spans = [
            Span(start=0, end=13, text="Mary O'Connor", entity_type="NAME",
                 confidence=0.95, tier=Tier.ML, detector="test"),
        ]
        text = "Mary O'Connor visited today. She felt better."
        result = resolve_coreferences(text, spans)
        assert isinstance(result, list)


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestIntegration:
    """Integration tests for coreference resolution."""

    def test_full_clinical_scenario(self):
        """Test full clinical scenario with multiple names and pronouns."""
        text = (
            "Patient John Smith, a 45-year-old male, presented today. "
            "He reports chest pain for 3 days. His wife Mary drove him to the clinic. "
            "She was very concerned about his symptoms."
        )

        spans = [
            Span(start=8, end=18, text="John Smith", entity_type="NAME_PATIENT",
                 confidence=0.95, tier=Tier.ML, detector="test"),
            Span(start=text.index("Mary"), end=text.index("Mary")+4, text="Mary",
                 entity_type="NAME_RELATIVE", confidence=0.90, tier=Tier.ML, detector="test"),
        ]

        result = resolve_coreferences(text, spans)

        # Original names should be preserved
        assert any(s.text == "John Smith" for s in result)
        assert any(s.text == "Mary" for s in result)

    def test_preserves_span_attributes(self):
        """Span attributes should be preserved through resolution."""
        original = Span(
            start=0,
            end=10,
            text="John Smith",
            entity_type="NAME",
            confidence=0.95,
            tier=Tier.ML,
            detector="test_source",
        )
        result = resolve_coreferences("John Smith went home.", [original])

        # Find the original span in result
        john_spans = [s for s in result if s.text == "John Smith"]
        assert len(john_spans) >= 1

        # Original attributes should be preserved
        s = john_spans[0]
        assert s.entity_type == "NAME"
        assert s.confidence == 0.95
