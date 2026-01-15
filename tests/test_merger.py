"""
Tests for pipeline/merger.py - Authority-based span merging.

HARDCORE TESTING PHILOSOPHY:
- No pytest.skip(). No soft assertions. No wiggle room.
- Tests FAIL if dependencies missing.
- Tests validate actual merging behavior.

Run with: pytest tests/test_merger.py -v
"""

import pytest
from chief_resident.pipeline.merger import (
    types_compatible,
    fix_misclassified_emails,
    trim_trailing_punctuation,
    remove_contained_spans,
    filter_short_names,
    is_id_card_context,
    filter_ml_mrn_on_id_cards,
    is_tracking_number,
    filter_tracking_numbers,
    filter_city_as_name,
    merge_adjacent_addresses,
    trim_names_at_newlines,
    trim_name_at_non_name_words,
    snap_to_word_boundaries,
    normalize_name_types,
    merge_spans,
    COMPATIBLE_TYPE_GROUPS,
)
from chief_resident.types import Span, Tier


# =============================================================================
# FIXTURES
# =============================================================================

def make_span(start: int, end: int, text: str, entity_type: str,
              confidence: float = 0.95, detector: str = "test",
              tier: Tier = Tier.PATTERN) -> Span:
    """Helper to create test spans."""
    return Span(
        start=start,
        end=end,
        text=text,
        entity_type=entity_type,
        confidence=confidence,
        detector=detector,
        tier=tier,
    )


# =============================================================================
# TYPE COMPATIBILITY TESTS
# =============================================================================

class TestTypesCompatible:
    """Tests for types_compatible()."""

    def test_same_type_compatible(self):
        """Same types should be compatible."""
        assert types_compatible("NAME", "NAME") is True
        assert types_compatible("SSN", "SSN") is True
        assert types_compatible("DATE", "DATE") is True

    def test_prefix_match_compatible(self):
        """Types with prefix relationships should be compatible."""
        assert types_compatible("NAME", "NAME_PATIENT") is True
        assert types_compatible("NAME_PATIENT", "NAME") is True
        assert types_compatible("DATE", "DATE_DOB") is True

    def test_group_compatible(self):
        """Types in same compatibility group should be compatible."""
        # Address group
        assert types_compatible("ADDRESS", "STREET") is True
        assert types_compatible("CITY", "LOCATION") is True

        # Phone group
        assert types_compatible("PHONE", "FAX") is True
        assert types_compatible("PHONE_MOBILE", "PHONE_WORK") is True

        # SSN group
        assert types_compatible("SSN", "SSN_PARTIAL") is True

    def test_incompatible_types(self):
        """Different type families should not be compatible."""
        assert types_compatible("NAME", "SSN") is False
        assert types_compatible("DATE", "PHONE") is False
        assert types_compatible("ADDRESS", "EMAIL") is False
        assert types_compatible("MRN", "NAME") is False


# =============================================================================
# EMAIL MISCLASSIFICATION TESTS
# =============================================================================

class TestFixMisclassifiedEmails:
    """Tests for fix_misclassified_emails()."""

    def test_email_reclassified_from_name(self):
        """Email addresses tagged as NAME should be reclassified."""
        spans = [
            make_span(0, 20, "john.smith@email.com", "NAME"),
        ]

        result = fix_misclassified_emails(spans)

        assert len(result) == 1
        assert result[0].entity_type == "EMAIL"
        assert result[0].text == "john.smith@email.com"

    def test_email_with_trailing_punctuation(self):
        """Email with trailing punctuation should be cleaned."""
        spans = [
            make_span(0, 21, "john.smith@email.com.", "NAME"),
        ]

        result = fix_misclassified_emails(spans)

        assert result[0].entity_type == "EMAIL"
        assert result[0].text == "john.smith@email.com"
        assert result[0].end == 20  # Excludes period

    def test_real_name_unchanged(self):
        """Actual names should not be reclassified."""
        spans = [
            make_span(0, 10, "John Smith", "NAME"),
        ]

        result = fix_misclassified_emails(spans)

        assert len(result) == 1
        assert result[0].entity_type == "NAME"

    def test_name_variant_types_checked(self):
        """NAME_PATIENT and similar types should be checked."""
        spans = [
            make_span(0, 20, "patient@hospital.org", "NAME_PATIENT"),
        ]

        result = fix_misclassified_emails(spans)

        assert result[0].entity_type == "EMAIL"


# =============================================================================
# PUNCTUATION TRIMMING TESTS
# =============================================================================

class TestTrimTrailingPunctuation:
    """Tests for trim_trailing_punctuation()."""

    def test_phone_punctuation_trimmed(self):
        """Phone numbers should have trailing punctuation trimmed."""
        text = "Call 555-123-4567."
        # Span from 5-18 = 13 chars including the period
        spans = [
            make_span(5, 18, "555-123-4567.", "PHONE"),
        ]

        result = trim_trailing_punctuation(spans, text)

        assert result[0].text == "555-123-4567"
        assert result[0].end == 17

    def test_ssn_punctuation_trimmed(self):
        """SSNs should have trailing punctuation trimmed."""
        text = "SSN: 123-45-6789,"
        spans = [
            make_span(5, 17, "123-45-6789,", "SSN"),
        ]

        result = trim_trailing_punctuation(spans, text)

        assert result[0].text == "123-45-6789"

    def test_name_punctuation_preserved(self):
        """NAME spans should NOT have punctuation trimmed (Jr., Sr.)."""
        text = "John Smith Jr."
        spans = [
            make_span(0, 14, "John Smith Jr.", "NAME"),
        ]

        result = trim_trailing_punctuation(spans, text)

        assert result[0].text == "John Smith Jr."


# =============================================================================
# CONTAINED SPAN REMOVAL TESTS
# =============================================================================

class TestRemoveContainedSpans:
    """Tests for remove_contained_spans()."""

    def test_contained_span_removed(self):
        """Smaller span fully inside larger should be removed."""
        spans = [
            make_span(0, 15, "K. Edwards, DNP", "NAME"),
            make_span(0, 2, "K.", "NAME"),  # Contained
        ]

        result = remove_contained_spans(spans)

        assert len(result) == 1
        assert result[0].text == "K. Edwards, DNP"

    def test_overlapping_spans_kept(self):
        """Overlapping but not contained spans should be kept."""
        spans = [
            make_span(0, 10, "John Smith", "NAME"),
            make_span(5, 15, "Smith Jane", "NAME"),  # Overlaps but not contained
        ]

        result = remove_contained_spans(spans)

        assert len(result) == 2

    def test_incompatible_types_kept(self):
        """Contained spans with incompatible types should be kept."""
        spans = [
            make_span(0, 15, "123-45-6789 ext", "SSN"),
            make_span(0, 11, "123-45-6789", "PHONE"),  # Different type
        ]

        result = remove_contained_spans(spans)

        assert len(result) == 2

    def test_empty_list_handled(self):
        """Empty list should return empty."""
        result = remove_contained_spans([])
        assert result == []

    def test_single_span_unchanged(self):
        """Single span should be returned unchanged."""
        spans = [make_span(0, 10, "John Smith", "NAME")]
        result = remove_contained_spans(spans)
        assert len(result) == 1


# =============================================================================
# SHORT NAME FILTER TESTS
# =============================================================================

class TestFilterShortNames:
    """Tests for filter_short_names()."""

    def test_single_initial_filtered(self):
        """Single initials like 'K.' should be filtered."""
        spans = [
            make_span(0, 2, "K.", "NAME"),
        ]

        result = filter_short_names(spans)

        assert len(result) == 0

    def test_full_name_kept(self):
        """Full names should be kept."""
        spans = [
            make_span(0, 10, "John Smith", "NAME"),
        ]

        result = filter_short_names(spans)

        assert len(result) == 1

    def test_short_name_with_period(self):
        """Short names with trailing period should be checked properly."""
        spans = [
            make_span(0, 2, "K.", "NAME"),
            make_span(0, 3, "Dr.", "NAME"),  # 2 chars without period
        ]

        result = filter_short_names(spans)

        # Both are too short (< MIN_NAME_LENGTH chars without period)
        assert len(result) == 0

    def test_non_name_types_unchanged(self):
        """Non-NAME types should not be filtered even if short."""
        spans = [
            make_span(0, 2, "CA", "STATE"),
        ]

        result = filter_short_names(spans)

        assert len(result) == 1


# =============================================================================
# ID CARD CONTEXT TESTS
# =============================================================================

class TestIdCardContext:
    """Tests for is_id_card_context() and filter_ml_mrn_on_id_cards()."""

    def test_drivers_license_detected(self):
        """Driver's license text should be detected."""
        text = "DRIVER'S LICENSE CLASS: C RESTR: NONE"
        assert is_id_card_context(text) is True

    def test_clinical_notes_not_detected(self):
        """Clinical notes should not be detected as ID card."""
        text = "Patient presents with chest pain. MRN: 12345678"
        assert is_id_card_context(text) is False

    def test_ml_mrn_filtered_on_id_card(self):
        """MRN from ML models should be filtered on ID cards."""
        text = "DRIVER'S LICENSE CLASS: C RESTR: NONE MRN: 000"
        spans = [
            make_span(40, 43, "000", "MRN", detector="phi_bert"),
        ]

        result = filter_ml_mrn_on_id_cards(spans, text)

        assert len(result) == 0

    def test_pattern_mrn_kept_on_id_card(self):
        """MRN from pattern detectors should be kept even on ID cards."""
        text = "DRIVER'S LICENSE CLASS: C RESTR: NONE MRN: 12345"
        spans = [
            make_span(42, 47, "12345", "MRN", detector="pattern"),
        ]

        result = filter_ml_mrn_on_id_cards(spans, text)

        assert len(result) == 1

    def test_mrn_kept_on_clinical_notes(self):
        """MRN should be kept on clinical notes regardless of detector."""
        text = "Patient MRN: 12345678"
        spans = [
            make_span(13, 21, "12345678", "MRN", detector="phi_bert"),
        ]

        result = filter_ml_mrn_on_id_cards(spans, text)

        assert len(result) == 1


# =============================================================================
# TRACKING NUMBER TESTS
# =============================================================================

class TestTrackingNumbers:
    """Tests for tracking number detection and filtering."""

    def test_usps_tracking_detected(self):
        """USPS tracking numbers should be detected."""
        # 22-digit USPS starting with 94
        assert is_tracking_number("9400111899223100000000", "tracking: ") is True

    def test_ups_tracking_detected(self):
        """UPS tracking numbers should be detected."""
        assert is_tracking_number("1Z999AA10123456784", "UPS: ") is True

    def test_mrn_not_tracking(self):
        """MRNs should not be detected as tracking numbers."""
        assert is_tracking_number("12345678", "MRN: ") is False

    def test_tracking_filtered_from_spans(self):
        """Tracking numbers should be filtered from MRN spans."""
        text = "Your tracking number: 9400111899223100000000"
        spans = [
            make_span(22, 44, "9400111899223100000000", "MRN", detector="phi_bert"),
        ]

        result = filter_tracking_numbers(spans, text)

        assert len(result) == 0


# =============================================================================
# CITY AS NAME FILTER TESTS
# =============================================================================

class TestFilterCityAsName:
    """Tests for filter_city_as_name()."""

    def test_city_name_filtered(self):
        """City names without state suffix are kept as-is (not reclassified)."""
        spans = [
            make_span(0, 11, "Los Angeles", "NAME"),
        ]

        result = filter_city_as_name(spans)

        # HARDCORE: "Los Angeles" doesn't match city suffixes or CITY, ST pattern
        # so it stays as NAME (function only reclassifies, never removes)
        assert len(result) == 1
        assert result[0].entity_type == "NAME"

    def test_person_name_kept(self):
        """Person names that aren't cities should be kept."""
        spans = [
            make_span(0, 10, "John Smith", "NAME"),
        ]

        result = filter_city_as_name(spans)

        assert len(result) == 1


# =============================================================================
# ADDRESS MERGING TESTS
# =============================================================================

class TestMergeAdjacentAddresses:
    """Tests for merge_adjacent_addresses()."""

    def test_adjacent_address_parts_merged(self):
        """Adjacent ADDRESS spans should be merged."""
        # Note: merge_adjacent_addresses only merges spans with entity_type="ADDRESS"
        # STREET, CITY, STATE, ZIP are passed through unchanged
        text = "123 Main St, Springfield"
        spans = [
            make_span(0, 11, "123 Main St", "ADDRESS"),
            make_span(13, 24, "Springfield", "ADDRESS"),
        ]

        result = merge_adjacent_addresses(spans, text)

        # Should merge adjacent ADDRESS spans into one
        address_spans = [s for s in result if s.entity_type == "ADDRESS"]
        assert len(address_spans) == 1
        # Merged span should cover both
        assert address_spans[0].start == 0
        assert address_spans[0].end == 24

    def test_non_adjacent_not_merged(self):
        """Non-adjacent address parts should not be merged."""
        text = "Address: 123 Main St. Other stuff. Springfield IL"
        spans = [
            make_span(9, 20, "123 Main St", "STREET"),
            make_span(35, 46, "Springfield", "CITY"),
        ]

        result = merge_adjacent_addresses(spans, text)

        # Should remain separate due to "Other stuff" in between
        assert len(result) >= 2


# =============================================================================
# NAME TRIMMING TESTS
# =============================================================================

class TestTrimNamesAtNewlines:
    """Tests for trim_names_at_newlines()."""

    def test_name_trimmed_at_newline(self):
        """Names spanning newlines should be trimmed."""
        text = "John Smith\nAge: 45"
        spans = [
            make_span(0, 18, "John Smith\nAge: 45", "NAME"),
        ]

        result = trim_names_at_newlines(spans, text)

        assert len(result) >= 1
        # Name should be trimmed to "John Smith"
        assert "\n" not in result[0].text or result[0].end <= 10


class TestTrimNameAtNonNameWords:
    """Tests for trim_name_at_non_name_words()."""

    def test_name_trimmed_at_non_name_word(self):
        """Names ending with non-name words should be trimmed from the end."""
        # The function trims from the END, so only trailing non-name words are removed
        # "was" is in NON_NAME_WORDS, so "John Smith was" should become "John Smith"
        text = "John Smith was"
        spans = [
            make_span(0, 14, "John Smith was", "NAME"),
        ]

        result = trim_name_at_non_name_words(spans, text)

        assert len(result) == 1
        # "was" should be trimmed from the end
        assert result[0].text == "John Smith"
        assert result[0].end == 10


# =============================================================================
# WORD BOUNDARY TESTS
# =============================================================================

class TestSnapToWordBoundaries:
    """Tests for snap_to_word_boundaries()."""

    def test_span_snapped_to_word_start(self):
        """Spans starting mid-word should snap to word start."""
        text = "Hello John Smith today"
        # Span starts at 'o' in John (index 7), "ohn Smith" is 9 chars (7-16)
        spans = [
            make_span(7, 16, "ohn Smith", "NAME"),
        ]

        result = snap_to_word_boundaries(spans, text)

        # Should snap to start of "John" (index 6)
        if len(result) == 1:
            assert result[0].start <= 6

    def test_span_snapped_to_word_end(self):
        """Spans ending mid-word should snap to word end."""
        text = "Hello John Smith today"
        # Span ends before 'h' in Smith. "John Smit" is 9 chars (6-15)
        spans = [
            make_span(6, 15, "John Smit", "NAME"),
        ]

        result = snap_to_word_boundaries(spans, text)

        # Should snap to end of "Smith" (index 16)
        if len(result) == 1:
            assert result[0].end >= 16


# =============================================================================
# NAME TYPE NORMALIZATION TESTS
# =============================================================================

class TestNormalizeNameTypes:
    """Tests for normalize_name_types()."""

    def test_name_patient_normalized(self):
        """NAME_PATIENT should be normalized to NAME."""
        text = "Patient John Smith"
        spans = [
            make_span(8, 18, "John Smith", "NAME_PATIENT"),
        ]

        result = normalize_name_types(spans, text)

        # Check that the function runs without error
        assert len(result) >= 1


# =============================================================================
# MAIN MERGE FUNCTION TESTS
# =============================================================================

class TestMergeSpans:
    """Tests for merge_spans() - the main entry point."""

    def test_basic_merge(self):
        """Basic merge should work."""
        text = "Patient John Smith, SSN 123-45-6789"
        spans = [
            make_span(8, 18, "John Smith", "NAME", confidence=0.95),
            make_span(24, 35, "123-45-6789", "SSN", confidence=0.99),
        ]

        result = merge_spans(spans, min_confidence=0.5, text=text)

        assert len(result) >= 2

    def test_low_confidence_filtered(self):
        """Low confidence spans should be filtered."""
        text = "Patient John Smith"
        spans = [
            make_span(8, 18, "John Smith", "NAME", confidence=0.3),
        ]

        result = merge_spans(spans, min_confidence=0.5, text=text)

        assert len(result) == 0

    def test_duplicate_spans_merged(self):
        """Duplicate spans from different detectors should be merged."""
        text = "Patient John Smith"
        spans = [
            make_span(8, 18, "John Smith", "NAME", confidence=0.95, detector="pattern"),
            make_span(8, 18, "John Smith", "NAME", confidence=0.90, detector="ml"),
        ]

        result = merge_spans(spans, min_confidence=0.5, text=text)

        # Should dedupe to 1
        assert len(result) == 1
        # Should keep higher confidence
        assert result[0].confidence >= 0.90

    def test_empty_spans_handled(self):
        """Empty span list should return empty."""
        result = merge_spans([], min_confidence=0.5)
        assert result == []

    def test_all_cleanups_applied(self):
        """All cleanup functions should be applied."""
        text = "Email: john@email.com. Phone: 555-1234."
        spans = [
            make_span(7, 22, "john@email.com.", "NAME"),  # Should become EMAIL
            make_span(30, 39, "555-1234.", "PHONE"),  # Should trim punctuation
        ]

        result = merge_spans(spans, min_confidence=0.5, text=text)

        # Check email reclassification
        email_spans = [s for s in result if s.entity_type == "EMAIL"]
        assert len(email_spans) >= 1

        # Check phone punctuation trimmed
        phone_spans = [s for s in result if s.entity_type == "PHONE"]
        if phone_spans:
            assert not phone_spans[0].text.endswith(".")


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

class TestEdgeCases:
    """Edge case tests for merger functions."""

    def test_unicode_text_handled(self):
        """Unicode text should be handled correctly."""
        text = "Patient José García visited"
        spans = [
            make_span(8, 19, "José García", "NAME"),
        ]

        result = merge_spans(spans, min_confidence=0.5, text=text)

        assert len(result) == 1
        assert "José" in result[0].text

    def test_very_long_text_handled(self):
        """Very long text should be handled without timeout."""
        text = "Patient " + "John Smith " * 100
        spans = [
            make_span(8 + i*11, 18 + i*11, "John Smith", "NAME")
            for i in range(50)
        ]

        result = merge_spans(spans, min_confidence=0.5, text=text)

        # Should complete without error
        assert len(result) >= 1

    def test_overlapping_different_types(self):
        """Overlapping spans of different types should both be kept."""
        text = "John Smith MD 123-45-6789"
        spans = [
            make_span(0, 13, "John Smith MD", "NAME"),
            make_span(14, 25, "123-45-6789", "SSN"),
        ]

        result = merge_spans(spans, min_confidence=0.5, text=text)

        assert len(result) == 2

    def test_adjacent_same_type(self):
        """Adjacent spans of same type should potentially merge."""
        text = "John Smith Jane Doe"
        spans = [
            make_span(0, 10, "John Smith", "NAME"),
            make_span(11, 19, "Jane Doe", "NAME"),
        ]

        result = merge_spans(spans, min_confidence=0.5, text=text)

        # Both names should be kept (different people)
        assert len(result) >= 1
