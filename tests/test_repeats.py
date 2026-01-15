"""Tests for pipeline/repeats.py - Repeat finder for PHI propagation.

Tests follow hardcore principle:
- No pytest.skip() - fail if dependencies unavailable
- Real span objects, no mocking
- Meaningful assertions on actual behavior
"""

import pytest

from chief_resident.pipeline.repeats import (
    expand_repeated_values,
    IntervalSet,
    REPEAT_ELIGIBLE_TYPES,
    MAX_EXPANSIONS_PER_VALUE,
    _has_overlap,
    _unify_name_types,
)
from chief_resident.types import Span, Tier


def make_span(
    start: int,
    end: int,
    text: str,
    entity_type: str = "NAME_PATIENT",
    confidence: float = 0.95,
    detector: str = "test",
) -> Span:
    """Helper to create Span objects."""
    return Span(
        start=start,
        end=end,
        text=text,
        entity_type=entity_type,
        confidence=confidence,
        detector=detector,
        tier=Tier.ML,
    )


class TestExpandRepeatedValues:
    """Test main repeat expansion functionality."""

    def test_finds_repeated_name(self):
        """Finds repeated occurrences of detected name."""
        text = "John Smith called. Later, John Smith returned."
        spans = [make_span(0, 10, "John Smith")]

        result = expand_repeated_values(text, spans)

        # Should find the second occurrence
        assert len(result) == 2
        assert result[0].start == 0
        assert result[1].start == 26

    def test_expanded_spans_inherit_entity_type(self):
        """Expanded spans have same entity_type as anchor."""
        text = "Patient Smith arrived. Smith was examined."
        spans = [make_span(8, 13, "Smith", entity_type="NAME_PATIENT")]

        result = expand_repeated_values(text, spans)

        # Second "Smith" should have same type
        assert len(result) == 2
        assert result[1].entity_type == "NAME_PATIENT"

    def test_expanded_spans_marked_as_repeat_finder(self):
        """Expanded spans have detector='repeat_finder'."""
        text = "SSN 123-45-6789. SSN repeated: 123-45-6789"
        spans = [make_span(4, 15, "123-45-6789", entity_type="SSN")]

        result = expand_repeated_values(text, spans)

        # Find the expanded span
        expanded = [s for s in result if s.detector == "repeat_finder"]
        assert len(expanded) == 1

    def test_confidence_decay_applied(self):
        """Expanded spans have decayed confidence."""
        text = "John at 0. John at 20."
        spans = [make_span(0, 4, "John", confidence=0.95)]

        result = expand_repeated_values(text, spans, confidence_decay=0.9)

        original = result[0]
        expanded = result[1]

        assert expanded.confidence < original.confidence
        assert abs(expanded.confidence - (0.95 * 0.9)) < 0.01

    def test_does_not_duplicate_existing_spans(self):
        """Does not create spans for already-detected positions."""
        text = "John called John."
        spans = [
            make_span(0, 4, "John"),
            make_span(12, 16, "John"),  # Already detected
        ]

        result = expand_repeated_values(text, spans)

        # Should not add more
        assert len(result) == 2

    def test_respects_word_boundaries(self):
        """Does not match partial words."""
        text = "Johnson visited. John came later."
        spans = [make_span(17, 21, "John")]

        result = expand_repeated_values(text, spans)

        # "John" in "Johnson" should NOT be matched
        assert len(result) == 1
        assert result[0].start == 17

    def test_empty_text_returns_empty(self):
        """Empty text returns original spans."""
        result = expand_repeated_values("", [])
        assert result == []

    def test_empty_spans_returns_empty(self):
        """No spans returns empty list."""
        result = expand_repeated_values("Some text", [])
        assert result == []

    def test_low_confidence_not_used_as_anchor(self):
        """Spans below min_confidence not used for expansion."""
        text = "Smith visited. Smith returned."
        spans = [make_span(0, 5, "Smith", confidence=0.5)]

        result = expand_repeated_values(text, spans, min_confidence=0.7)

        # Should not expand from low-confidence anchor
        assert len(result) == 1

    def test_ineligible_types_not_expanded(self):
        """Non-eligible entity types are not expanded."""
        text = "diagnosis diabetes. diagnosis again diabetes"
        spans = [make_span(10, 18, "diabetes", entity_type="DIAGNOSIS")]

        result = expand_repeated_values(text, spans)

        # DIAGNOSIS not in REPEAT_ELIGIBLE_TYPES
        assert len(result) == 1

    def test_ssn_is_expanded(self):
        """SSN type is eligible for expansion."""
        text = "SSN: 123-45-6789. Confirmed: 123-45-6789"
        spans = [make_span(5, 16, "123-45-6789", entity_type="SSN")]

        result = expand_repeated_values(text, spans)

        assert len(result) == 2

    def test_phone_is_expanded(self):
        """PHONE type is eligible for expansion."""
        text = "Call 555-1234. Or try 555-1234 again."
        spans = [make_span(5, 13, "555-1234", entity_type="PHONE")]

        result = expand_repeated_values(text, spans)

        assert len(result) == 2

    def test_short_values_not_expanded(self):
        """Values shorter than 3 chars not used as anchors."""
        text = "Dr X visited. Later Dr X returned."
        spans = [make_span(3, 4, "X", entity_type="NAME")]  # 1-char value

        result = expand_repeated_values(text, spans)

        # "X" is too short to expand (< 3 chars)
        assert len(result) == 1


class TestMaxExpansionsLimit:
    """Test expansion cap to prevent O(n^2) on pathological input."""

    def test_caps_expansions_per_value(self):
        """Expansions capped at max_expansions_per_value."""
        # Create text with many repetitions
        name = "John"
        text = " ".join([name] * 100)
        spans = [make_span(0, 4, name)]

        result = expand_repeated_values(
            text, spans,
            max_expansions_per_value=10
        )

        # Original + up to 10 expansions
        assert len(result) <= 11

    def test_pathological_input_handled(self):
        """Pathological input (many repetitions) doesn't explode."""
        # Very repetitive text
        text = "Smith " * 1000
        spans = [make_span(0, 5, "Smith")]

        # Should complete without timeout
        result = expand_repeated_values(text, spans)

        # Should be capped
        assert len(result) <= MAX_EXPANSIONS_PER_VALUE + 1


class TestUnifyNameTypes:
    """Test type unification for same-value names."""

    def test_unifies_to_most_specific_type(self):
        """Same value gets most specific type."""
        spans = [
            make_span(0, 10, "John Smith", entity_type="NAME"),
            make_span(20, 30, "John Smith", entity_type="NAME_PATIENT"),
        ]

        result = _unify_name_types(spans)

        # Both should become NAME_PATIENT (more specific)
        assert result[0].entity_type == "NAME_PATIENT"
        assert result[1].entity_type == "NAME_PATIENT"

    def test_preserves_specific_types(self):
        """Already specific types are preserved."""
        spans = [
            make_span(0, 10, "John Smith", entity_type="NAME_PATIENT"),
            make_span(20, 30, "John Smith", entity_type="NAME_PATIENT"),
        ]

        result = _unify_name_types(spans)

        assert result[0].entity_type == "NAME_PATIENT"
        assert result[1].entity_type == "NAME_PATIENT"

    def test_different_values_not_unified(self):
        """Different values keep their own types."""
        spans = [
            make_span(0, 10, "John Smith", entity_type="NAME"),
            make_span(20, 28, "Jane Doe", entity_type="NAME_PROVIDER"),
        ]

        result = _unify_name_types(spans)

        assert result[0].entity_type == "NAME"
        assert result[1].entity_type == "NAME_PROVIDER"


class TestIntervalSet:
    """Test IntervalSet for overlap detection."""

    def test_add_and_overlaps_exact(self):
        """Exact same interval detected as overlap."""
        iset = IntervalSet()
        iset.add(10, 20)

        assert iset.overlaps(10, 20) is True

    def test_no_overlap_disjoint(self):
        """Disjoint intervals don't overlap."""
        iset = IntervalSet()
        iset.add(10, 20)

        assert iset.overlaps(30, 40) is False

    def test_overlap_partial_start(self):
        """Partial overlap at start detected."""
        iset = IntervalSet()
        iset.add(10, 20)

        assert iset.overlaps(15, 25) is True

    def test_overlap_partial_end(self):
        """Partial overlap at end detected."""
        iset = IntervalSet()
        iset.add(10, 20)

        assert iset.overlaps(5, 15) is True

    def test_overlap_contained(self):
        """Contained interval detected."""
        iset = IntervalSet()
        iset.add(10, 30)

        assert iset.overlaps(15, 25) is True

    def test_overlap_containing(self):
        """Containing interval detected."""
        iset = IntervalSet()
        iset.add(15, 25)

        assert iset.overlaps(10, 30) is True

    def test_adjacent_not_overlapping(self):
        """Adjacent intervals (touching) don't overlap."""
        iset = IntervalSet()
        iset.add(10, 20)

        # [20, 30) is adjacent but not overlapping
        assert iset.overlaps(20, 30) is False

    def test_empty_set_no_overlap(self):
        """Empty interval set has no overlaps."""
        iset = IntervalSet()

        assert iset.overlaps(10, 20) is False


class TestHasOverlap:
    """Test _has_overlap helper function."""

    def test_empty_list_no_overlap(self):
        """Empty list has no overlaps."""
        assert _has_overlap([], 10, 20) is False

    def test_finds_overlap_at_start(self):
        """Finds overlap with first range."""
        ranges = [(0, 10), (20, 30), (40, 50)]
        assert _has_overlap(ranges, 5, 15) is True

    def test_finds_overlap_at_end(self):
        """Finds overlap with last range."""
        ranges = [(0, 10), (20, 30), (40, 50)]
        assert _has_overlap(ranges, 45, 55) is True

    def test_no_overlap_in_gap(self):
        """No overlap in gap between ranges."""
        ranges = [(0, 10), (20, 30), (40, 50)]
        assert _has_overlap(ranges, 12, 18) is False


class TestCorefAnchorValue:
    """Test coref_anchor_value linking."""

    def test_expanded_spans_have_anchor_value(self):
        """Expanded spans link back to anchor via coref_anchor_value."""
        text = "John Smith visited. John Smith returned."
        spans = [make_span(0, 10, "John Smith")]

        result = expand_repeated_values(text, spans)

        expanded = [s for s in result if s.detector == "repeat_finder"]
        assert len(expanded) == 1
        assert expanded[0].coref_anchor_value == "John Smith"


class TestEligibleTypes:
    """Test REPEAT_ELIGIBLE_TYPES configuration."""

    def test_name_types_eligible(self):
        """All NAME* types are eligible."""
        assert "NAME" in REPEAT_ELIGIBLE_TYPES
        assert "NAME_PATIENT" in REPEAT_ELIGIBLE_TYPES
        assert "NAME_PROVIDER" in REPEAT_ELIGIBLE_TYPES
        assert "NAME_RELATIVE" in REPEAT_ELIGIBLE_TYPES

    def test_identifier_types_eligible(self):
        """Identifier types are eligible."""
        assert "SSN" in REPEAT_ELIGIBLE_TYPES
        assert "MRN" in REPEAT_ELIGIBLE_TYPES
        assert "DRIVER_LICENSE" in REPEAT_ELIGIBLE_TYPES

    def test_contact_types_eligible(self):
        """Contact types are eligible."""
        assert "PHONE" in REPEAT_ELIGIBLE_TYPES
        assert "EMAIL" in REPEAT_ELIGIBLE_TYPES
        assert "FAX" in REPEAT_ELIGIBLE_TYPES

    def test_financial_types_eligible(self):
        """Financial types are eligible."""
        assert "CREDIT_CARD" in REPEAT_ELIGIBLE_TYPES
        assert "ACCOUNT_NUMBER" in REPEAT_ELIGIBLE_TYPES


class TestSortedOutput:
    """Test that output is properly sorted."""

    def test_result_sorted_by_position(self):
        """Result spans are sorted by start position."""
        text = "Smith at 0. Jones at 15. Smith at 30."
        spans = [
            make_span(12, 17, "Jones"),
            make_span(0, 5, "Smith"),
        ]

        result = expand_repeated_values(text, spans)

        # Verify sorted order
        for i in range(len(result) - 1):
            assert result[i].start <= result[i + 1].start


class TestLongestMatchFirst:
    """Test that longer matches are found before shorter."""

    def test_longer_match_prevents_shorter_overlap(self):
        """Longer match found first, preventing shorter overlap."""
        text = "John Smith came. John arrived later."
        spans = [
            make_span(0, 10, "John Smith"),
            make_span(0, 4, "John"),  # Also detected
        ]

        result = expand_repeated_values(text, spans)

        # "John" at position 17 should match the standalone "John" span
        # Not create overlap with "John Smith"
        positions = {s.start for s in result}
        assert 0 in positions
        assert 17 in positions
