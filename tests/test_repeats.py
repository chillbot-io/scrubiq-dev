"""
Tests for pipeline/repeats.py - Repeat finder for PHI propagation.

Tests cover:
- IntervalSet class for overlap detection
- expand_repeated_values() for finding repeated PHI
- Name type unification
- Edge cases and performance
"""

import pytest

from chief_resident.pipeline.repeats import (
    IntervalSet,
    expand_repeated_values,
    _unify_name_types,
    REPEAT_ELIGIBLE_TYPES,
)
from chief_resident.types import Span, Tier


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def make_span():
    """Factory for creating test spans."""
    def _make(start, end, text, entity_type, confidence=0.95):
        return Span(
            start=start,
            end=end,
            text=text,
            entity_type=entity_type,
            confidence=confidence,
            detector="test",
            tier=Tier.PATTERN,
        )
    return _make


# =============================================================================
# INTERVALSET TESTS
# =============================================================================

class TestIntervalSet:
    """Tests for IntervalSet class."""

    def test_empty_set_no_overlap(self):
        """Empty set should have no overlaps."""
        iset = IntervalSet()
        assert iset.overlaps(0, 10) is False

    def test_add_and_overlap(self):
        """Added interval should show overlap."""
        iset = IntervalSet()
        iset.add(5, 10)

        assert iset.overlaps(5, 10) is True  # Exact match
        assert iset.overlaps(0, 6) is True   # Overlaps start
        assert iset.overlaps(9, 15) is True  # Overlaps end
        assert iset.overlaps(6, 8) is True   # Inside
        assert iset.overlaps(0, 5) is False  # Adjacent, not overlap
        assert iset.overlaps(10, 15) is False  # Adjacent, not overlap

    def test_multiple_intervals(self):
        """Should handle multiple non-overlapping intervals."""
        iset = IntervalSet()
        iset.add(0, 5)
        iset.add(10, 15)
        iset.add(20, 25)

        assert iset.overlaps(2, 3) is True   # In first
        assert iset.overlaps(12, 13) is True  # In second
        assert iset.overlaps(22, 23) is True  # In third
        assert iset.overlaps(6, 9) is False   # Between first and second
        assert iset.overlaps(16, 19) is False  # Between second and third

    def test_duplicate_add_ignored(self):
        """Adding same interval twice should not cause issues."""
        iset = IntervalSet()
        iset.add(5, 10)
        iset.add(5, 10)

        assert iset.overlaps(5, 10) is True

    def test_overlaps_fast(self):
        """Fast overlap check should give same results."""
        iset = IntervalSet()
        iset.add(0, 10)
        iset.add(20, 30)

        assert iset.overlaps_fast(5, 15) is True
        assert iset.overlaps_fast(25, 35) is True
        assert iset.overlaps_fast(11, 19) is False


# =============================================================================
# EXPAND REPEATED VALUES TESTS
# =============================================================================

class TestExpandRepeatedValues:
    """Tests for expand_repeated_values function."""

    def test_no_repeats_unchanged(self, make_span):
        """Text without repeats should be unchanged."""
        text = "John Smith has SSN 123-45-6789"
        spans = [make_span(0, 10, "John Smith", "NAME")]

        result = expand_repeated_values(text, spans)

        assert len(result) == 1

    def test_finds_repeated_name(self, make_span):
        """Should find repeated occurrences of a name."""
        text = "John Smith came in. John Smith was treated."
        spans = [make_span(0, 10, "John Smith", "NAME")]

        result = expand_repeated_values(text, spans)

        assert len(result) >= 2, f"Expected 2 spans for repeated name: {result}"
        # Both should be "John Smith"
        john_spans = [s for s in result if s.text == "John Smith"]
        assert len(john_spans) == 2

    def test_finds_repeated_ssn(self, make_span):
        """Should find repeated SSN."""
        text = "SSN: 123-45-6789. Confirmed SSN 123-45-6789."
        spans = [make_span(5, 16, "123-45-6789", "SSN")]

        result = expand_repeated_values(text, spans)

        ssn_spans = [s for s in result if s.entity_type == "SSN"]
        assert len(ssn_spans) >= 2, f"Expected 2 SSN spans: {result}"

    def test_case_sensitive_for_names(self, make_span):
        """Names should be case-sensitive (John Smith != john smith)."""
        text = "John Smith came in. john smith was here."
        spans = [make_span(0, 10, "John Smith", "NAME")]

        result = expand_repeated_values(text, spans)

        # Case doesn't match, so shouldn't expand
        assert len(result) == 1

    def test_respects_max_expansions(self, make_span):
        """Should limit expansions to prevent O(n²)."""
        # Create text with many repeats
        text = "SSN " * 100
        spans = [make_span(0, 3, "SSN", "SSN")]

        result = expand_repeated_values(text, spans)

        # Should be limited by MAX_EXPANSIONS_PER_VALUE
        assert len(result) <= 51  # Original + max expansions

    def test_no_overlap_with_existing(self, make_span):
        """Expansions should not overlap existing spans."""
        text = "John Smith and John Smith Jr."
        spans = [
            make_span(0, 10, "John Smith", "NAME"),
            make_span(15, 29, "John Smith Jr.", "NAME"),
        ]

        result = expand_repeated_values(text, spans)

        # Should not add span overlapping "John Smith Jr."
        positions = [(s.start, s.end) for s in result]
        # Check no overlapping positions
        for i, (s1, e1) in enumerate(positions):
            for j, (s2, e2) in enumerate(positions):
                if i != j:
                    assert not (s1 < e2 and s2 < e1), f"Overlap: {positions}"

    def test_empty_text_returns_empty(self, make_span):
        """Empty text should return empty list."""
        result = expand_repeated_values("", [])
        assert result == []

    def test_ineligible_types_not_expanded(self, make_span):
        """Types not in REPEAT_ELIGIBLE_TYPES should not expand."""
        text = "diabetes diabetes diabetes"
        spans = [make_span(0, 8, "diabetes", "DIAGNOSIS")]

        result = expand_repeated_values(text, spans)

        # DIAGNOSIS is context-only, should not expand
        assert len(result) == 1

    def test_expansion_inherits_properties(self, make_span):
        """Expanded spans should inherit entity_type and tier."""
        text = "Phone: 555-1234. Call 555-1234."
        spans = [make_span(7, 15, "555-1234", "PHONE")]

        result = expand_repeated_values(text, spans)

        for span in result:
            if "555-1234" in span.text:
                assert span.entity_type == "PHONE"


# =============================================================================
# NAME TYPE UNIFICATION TESTS
# =============================================================================

class TestUnifyNameTypes:
    """Tests for name type unification."""

    def test_empty_returns_empty(self):
        """Empty list should return empty."""
        assert _unify_name_types([]) == []

    def test_single_span_unchanged(self, make_span):
        """Single span should be unchanged."""
        spans = [make_span(0, 10, "John Smith", "NAME")]
        result = _unify_name_types(spans)
        assert len(result) == 1
        assert result[0].entity_type == "NAME"

    def test_same_value_unified_to_specific(self, make_span):
        """Same value with different types should unify to most specific."""
        spans = [
            make_span(0, 10, "John Smith", "NAME"),
            make_span(50, 60, "John Smith", "NAME_PATIENT"),
        ]

        result = _unify_name_types(spans)

        # Both should now be NAME_PATIENT (more specific)
        for span in result:
            if span.text == "John Smith":
                assert span.entity_type == "NAME_PATIENT"

    def test_non_name_types_unchanged(self, make_span):
        """Non-name types should not be unified."""
        spans = [
            make_span(0, 11, "123-45-6789", "SSN"),
            make_span(50, 61, "123-45-6789", "SSN"),
        ]

        result = _unify_name_types(spans)

        assert len(result) == 2
        # SSN is not a name type, should be unchanged
        for span in result:
            assert span.entity_type == "SSN"


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestRepeatsIntegration:
    """Integration tests for repeat expansion."""

    def test_real_clinical_note(self, make_span):
        """Test with realistic clinical note pattern."""
        text = """
        Patient: John Smith (DOB: 01/15/1980)

        John Smith presents today with complaints of headache.
        Assessment: John Smith has tension headache.
        Plan: Follow up with John Smith in 2 weeks.
        """

        # Initial detection only found first occurrence
        spans = [make_span(18, 28, "John Smith", "NAME_PATIENT")]

        result = expand_repeated_values(text, spans)

        # Should find all 4 occurrences
        john_spans = [s for s in result if "John Smith" in s.text]
        assert len(john_spans) >= 3, f"Should find multiple Johns: {john_spans}"

    def test_mixed_phi_types(self, make_span):
        """Test with multiple PHI types repeated."""
        text = "Call 555-1234 or email test@example.com. Again: 555-1234 or test@example.com"
        spans = [
            make_span(5, 13, "555-1234", "PHONE"),
            make_span(23, 39, "test@example.com", "EMAIL"),
        ]

        result = expand_repeated_values(text, spans)

        phone_spans = [s for s in result if s.entity_type == "PHONE"]
        email_spans = [s for s in result if s.entity_type == "EMAIL"]

        assert len(phone_spans) >= 2, "Should find both phone occurrences"
        assert len(email_spans) >= 2, "Should find both email occurrences"


# =============================================================================
# EDGE CASES
# =============================================================================

class TestEdgeCases:
    """Edge case tests."""

    def test_span_at_text_boundary(self, make_span):
        """Span at start/end of text should work."""
        text = "John Smith"
        spans = [make_span(0, 10, "John Smith", "NAME")]

        result = expand_repeated_values(text, spans)

        assert len(result) == 1

    def test_unicode_text(self, make_span):
        """Should handle unicode text."""
        text = "José García came in. José García was treated."
        spans = [make_span(0, 11, "José García", "NAME")]

        result = expand_repeated_values(text, spans)

        jose_spans = [s for s in result if "José García" in s.text]
        assert len(jose_spans) >= 2

    def test_special_characters_in_value(self, make_span):
        """Should handle special characters."""
        text = "Email: test+tag@example.com. Contact: test+tag@example.com"
        spans = [make_span(7, 27, "test+tag@example.com", "EMAIL")]

        result = expand_repeated_values(text, spans)

        email_spans = [s for s in result if s.entity_type == "EMAIL"]
        assert len(email_spans) >= 2
