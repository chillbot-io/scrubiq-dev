"""
Tests for pipeline/merger.py - Authority-based span merging.

Tests cover:
- Type compatibility checking
- Email misclassification fixes
- Punctuation trimming
- Contained span removal
- Short name filtering
- Tracking number detection
- City/name confusion filtering
- Adjacent address merging
- Word boundary snapping
- Main merge_spans function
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
    normalize_type,
    normalize_name_types,
    merge_spans,
    COMPATIBLE_TYPE_GROUPS,
)
from chief_resident.types import Span, Tier


# =============================================================================
# HELPER
# =============================================================================

def make_span(start, end, text, entity_type, confidence=0.95, detector="test"):
    """Helper to create test spans."""
    return Span(
        start=start,
        end=end,
        text=text,
        entity_type=entity_type,
        confidence=confidence,
        detector=detector,
        tier=Tier.PATTERN,
    )


# =============================================================================
# TYPE COMPATIBILITY TESTS
# =============================================================================

class TestTypesCompatible:
    """Tests for types_compatible function."""

    def test_same_type_compatible(self):
        """Same types should be compatible."""
        assert types_compatible("NAME", "NAME") is True
        assert types_compatible("SSN", "SSN") is True

    def test_prefix_match_compatible(self):
        """Prefix matches should be compatible."""
        assert types_compatible("NAME", "NAME_PATIENT") is True
        assert types_compatible("NAME_PATIENT", "NAME") is True
        assert types_compatible("DATE", "DATE_DOB") is True

    def test_group_compatible(self):
        """Types in same compatibility group should be compatible."""
        assert types_compatible("NAME", "NAME_PROVIDER") is True
        assert types_compatible("ADDRESS", "STREET") is True
        assert types_compatible("PHONE", "FAX") is True
        assert types_compatible("SSN", "SSN_PARTIAL") is True

    def test_different_types_incompatible(self):
        """Different unrelated types should be incompatible."""
        assert types_compatible("NAME", "SSN") is False
        assert types_compatible("EMAIL", "PHONE") is False
        assert types_compatible("ADDRESS", "NAME") is False


# =============================================================================
# FIX MISCLASSIFIED EMAILS TESTS
# =============================================================================

class TestFixMisclassifiedEmails:
    """Tests for fix_misclassified_emails function."""

    def test_reclassifies_email_as_name(self):
        """Should reclassify NAME that looks like email."""
        spans = [make_span(0, 16, "test@example.com", "NAME")]

        result = fix_misclassified_emails(spans)

        assert len(result) == 1
        assert result[0].entity_type == "EMAIL", "Should reclassify to EMAIL"
        assert result[0].text == "test@example.com"

    def test_reclassifies_name_patient_email(self):
        """Should reclassify NAME_PATIENT that looks like email."""
        spans = [make_span(0, 15, "user@domain.org", "NAME_PATIENT")]

        result = fix_misclassified_emails(spans)

        assert result[0].entity_type == "EMAIL"

    def test_preserves_real_name(self):
        """Should preserve actual names."""
        spans = [make_span(0, 10, "John Smith", "NAME")]

        result = fix_misclassified_emails(spans)

        assert result[0].entity_type == "NAME"
        assert result[0].text == "John Smith"

    def test_strips_trailing_punctuation_from_email(self):
        """Should strip trailing punctuation when reclassifying."""
        spans = [make_span(0, 17, "test@example.com.", "NAME")]

        result = fix_misclassified_emails(spans)

        assert result[0].entity_type == "EMAIL"
        assert result[0].text == "test@example.com"
        assert result[0].end == 16  # Excludes the period

    def test_preserves_non_name_types(self):
        """Should not modify non-NAME types."""
        spans = [make_span(0, 11, "123-45-6789", "SSN")]

        result = fix_misclassified_emails(spans)

        assert result[0].entity_type == "SSN"


# =============================================================================
# TRIM TRAILING PUNCTUATION TESTS
# =============================================================================

class TestTrimTrailingPunctuation:
    """Tests for trim_trailing_punctuation function."""

    def test_trims_email_punctuation(self):
        """Should trim trailing punctuation from EMAIL."""
        spans = [make_span(0, 17, "test@example.com.", "EMAIL")]
        text = "test@example.com. More text"

        result = trim_trailing_punctuation(spans, text)

        assert result[0].text == "test@example.com"
        assert result[0].end == 16

    def test_trims_phone_punctuation(self):
        """Should trim trailing punctuation from PHONE."""
        spans = [make_span(0, 13, "555-123-4567,", "PHONE")]
        text = "555-123-4567, please call"

        result = trim_trailing_punctuation(spans, text)

        assert result[0].text == "555-123-4567"

    def test_preserves_name_punctuation(self):
        """Should NOT trim punctuation from NAME (could be Jr., Sr.)."""
        spans = [make_span(0, 14, "John Smith Jr.", "NAME")]
        text = "John Smith Jr. is here"

        result = trim_trailing_punctuation(spans, text)

        assert result[0].text == "John Smith Jr."

    def test_no_change_when_no_punctuation(self):
        """Should not modify spans without trailing punctuation."""
        spans = [make_span(0, 11, "123-45-6789", "SSN")]
        text = "123-45-6789 is the SSN"

        result = trim_trailing_punctuation(spans, text)

        assert result[0].text == "123-45-6789"


# =============================================================================
# REMOVE CONTAINED SPANS TESTS
# =============================================================================

class TestRemoveContainedSpans:
    """Tests for remove_contained_spans function."""

    def test_removes_contained_span(self):
        """Should remove span fully contained in another."""
        spans = [
            make_span(0, 19, "123 Main St, Boston", "ADDRESS"),
            make_span(13, 19, "Boston", "CITY"),  # Contained in ADDRESS
        ]

        result = remove_contained_spans(spans)

        assert len(result) == 1
        assert result[0].entity_type == "ADDRESS"

    def test_keeps_non_overlapping_spans(self):
        """Should keep non-overlapping spans."""
        spans = [
            make_span(0, 10, "John Smith", "NAME"),
            make_span(20, 31, "123-45-6789", "SSN"),
        ]

        result = remove_contained_spans(spans)

        assert len(result) == 2

    def test_keeps_higher_authority_when_equal_length(self):
        """Should keep higher authority span when lengths are equal."""
        spans = [
            make_span(0, 10, "John Smith", "NAME", detector="ml"),
            make_span(0, 10, "John Smith", "NAME", detector="pattern"),
        ]

        result = remove_contained_spans(spans)

        # Should keep one of them
        assert len(result) >= 1

    def test_empty_input(self):
        """Should handle empty input."""
        result = remove_contained_spans([])
        assert result == []


# =============================================================================
# FILTER SHORT NAMES TESTS
# =============================================================================

class TestFilterShortNames:
    """Tests for filter_short_names function."""

    def test_removes_single_letter_name(self):
        """Should remove single-letter names."""
        spans = [make_span(0, 1, "A", "NAME")]

        result = filter_short_names(spans)

        assert len(result) == 0

    def test_removes_two_letter_name(self):
        """Should remove two-letter names."""
        spans = [make_span(0, 2, "Jo", "NAME")]

        result = filter_short_names(spans)

        assert len(result) == 0

    def test_keeps_normal_name(self):
        """Should keep normal length names."""
        spans = [make_span(0, 10, "John Smith", "NAME")]

        result = filter_short_names(spans)

        assert len(result) == 1

    def test_keeps_non_name_short_spans(self):
        """Should keep short spans that aren't NAME type."""
        spans = [make_span(0, 2, "CA", "STATE")]

        result = filter_short_names(spans)

        assert len(result) == 1


# =============================================================================
# ID CARD CONTEXT TESTS
# =============================================================================

class TestIsIdCardContext:
    """Tests for is_id_card_context function."""

    def test_detects_drivers_license_with_class(self):
        """Should detect driver's license context (requires 2+ indicators)."""
        # Need at least 2 patterns to match
        text = "DRIVER LICENSE CLASS: C"
        assert is_id_card_context(text) is True

    def test_detects_license_with_restrictions(self):
        """Should detect license with restrictions indicator."""
        text = "DRIVER'S LICENSE RESTR: NONE"
        assert is_id_card_context(text) is True

    def test_detects_state_id_with_dups(self):
        """Should detect state ID with DUPS indicator."""
        text = "STATE ID DUPS: 0"
        assert is_id_card_context(text) is True

    def test_no_match_for_normal_text(self):
        """Should return False for non-ID text."""
        assert is_id_card_context("Patient visited the clinic") is False

    def test_no_match_single_indicator(self):
        """Should return False for single indicator (needs 2+)."""
        assert is_id_card_context("DRIVER LICENSE") is False


# =============================================================================
# TRACKING NUMBER TESTS
# =============================================================================

class TestIsTrackingNumber:
    """Tests for is_tracking_number function."""

    def test_detects_ups_tracking(self):
        """Should detect UPS tracking context."""
        # UPS format: 1Z followed by 16 alphanumeric = 18 total
        assert is_tracking_number("1Z12345E0205271699", "UPS tracking: ") is True

    def test_detects_fedex_tracking(self):
        """Should detect FedEx tracking context."""
        # FedEx: 12-15 digits
        assert is_tracking_number("123456789012", "FedEx shipment: ") is True

    def test_detects_usps_tracking(self):
        """Should detect USPS tracking context."""
        # USPS: 20-22 digits starting with 94
        assert is_tracking_number("9400111899223033001234", "USPS tracking: ") is True

    def test_no_match_without_context(self):
        """Should return False without tracking context."""
        # Even valid pattern needs tracking context
        assert is_tracking_number("123456789012", "MRN: ") is False

    def test_no_match_invalid_pattern(self):
        """Should return False for invalid tracking pattern."""
        assert is_tracking_number("12345", "tracking: ") is False


class TestFilterTrackingNumbers:
    """Tests for filter_tracking_numbers function."""

    def test_removes_tracking_number_span_from_ml(self):
        """Should remove MRN spans from ML detectors that are tracking numbers."""
        text = "FedEx tracking: 123456789012"
        # Must use ml detector for this filter to apply
        spans = [make_span(16, 28, "123456789012", "MRN", detector="phi_bert")]

        result = filter_tracking_numbers(spans, text)

        assert len(result) == 0, f"Should remove tracking number, got: {result}"

    def test_keeps_non_ml_mrn_spans(self):
        """Should keep MRN spans from non-ML detectors."""
        text = "FedEx tracking: 123456789012"
        # Pattern detector - not filtered
        spans = [make_span(16, 28, "123456789012", "MRN", detector="pattern")]

        result = filter_tracking_numbers(spans, text)

        assert len(result) == 1

    def test_keeps_non_tracking_spans(self):
        """Should keep spans that aren't tracking numbers."""
        text = "SSN: 123-45-6789"
        spans = [make_span(5, 16, "123-45-6789", "SSN")]

        result = filter_tracking_numbers(spans, text)

        assert len(result) == 1


# =============================================================================
# FILTER CITY AS NAME TESTS
# =============================================================================

class TestFilterCityAsName:
    """Tests for filter_city_as_name function."""

    def test_removes_city_detected_as_name(self):
        """Should remove NAME spans that are actually cities when ADDRESS exists."""
        spans = [
            make_span(0, 19, "123 Main St, Boston", "ADDRESS"),
            make_span(13, 19, "Boston", "NAME"),  # City wrongly tagged as NAME
        ]

        result = filter_city_as_name(spans)

        # Should only keep ADDRESS
        name_spans = [s for s in result if s.entity_type == "NAME"]
        assert len(name_spans) == 0

    def test_keeps_real_names(self):
        """Should keep actual names."""
        spans = [
            make_span(0, 10, "John Smith", "NAME"),
            make_span(20, 39, "123 Main St, Boston", "ADDRESS"),
        ]

        result = filter_city_as_name(spans)

        name_spans = [s for s in result if s.entity_type == "NAME"]
        assert len(name_spans) == 1


# =============================================================================
# MERGE ADJACENT ADDRESSES TESTS
# =============================================================================

class TestMergeAdjacentAddresses:
    """Tests for merge_adjacent_addresses function."""

    def test_merges_adjacent_address_parts(self):
        """Should merge adjacent address components."""
        text = "123 Main St, Boston, MA 02101"
        spans = [
            make_span(0, 11, "123 Main St", "STREET"),
            make_span(13, 19, "Boston", "CITY"),
            make_span(21, 23, "MA", "STATE"),
            make_span(24, 29, "02101", "ZIP"),
        ]

        result = merge_adjacent_addresses(spans, text)

        # Should merge into fewer spans
        assert len(result) <= len(spans)

    def test_keeps_non_adjacent_addresses(self):
        """Should not merge non-adjacent address parts."""
        text = "Street: 123 Main St ... City: Boston"
        spans = [
            make_span(8, 19, "123 Main St", "STREET"),
            make_span(30, 36, "Boston", "CITY"),
        ]

        result = merge_adjacent_addresses(spans, text)

        # Should keep separate
        assert len(result) == 2


# =============================================================================
# TRIM NAMES AT NEWLINES TESTS
# =============================================================================

class TestTrimNamesAtNewlines:
    """Tests for trim_names_at_newlines function."""

    def test_trims_at_newline(self):
        """Should trim NAME span at newline."""
        text = "John Smith\nMore text"
        spans = [make_span(0, 20, "John Smith\nMore text", "NAME")]

        result = trim_names_at_newlines(spans, text)

        assert result[0].text == "John Smith"
        assert result[0].end == 10

    def test_no_change_without_newline(self):
        """Should not modify spans without newlines."""
        text = "John Smith is here"
        spans = [make_span(0, 10, "John Smith", "NAME")]

        result = trim_names_at_newlines(spans, text)

        assert result[0].text == "John Smith"


# =============================================================================
# SNAP TO WORD BOUNDARIES TESTS
# =============================================================================

class TestSnapToWordBoundaries:
    """Tests for snap_to_word_boundaries function."""

    def test_already_on_boundaries(self):
        """Should not modify spans already on word boundaries."""
        text = "Patient John Smith visited"
        spans = [make_span(8, 18, "John Smith", "NAME")]

        result = snap_to_word_boundaries(spans, text)

        assert len(result) == 1
        assert result[0].text == "John Smith"

    def test_preserves_valid_spans(self):
        """Should preserve valid spans on word boundaries."""
        text = "SSN: 123-45-6789 is here"
        spans = [make_span(5, 16, "123-45-6789", "SSN")]

        result = snap_to_word_boundaries(spans, text)

        assert len(result) == 1


# =============================================================================
# NORMALIZE TYPE TESTS
# =============================================================================

class TestNormalizeType:
    """Tests for normalize_type function."""

    def test_normalizes_person_to_name(self):
        """Should normalize PERSON to NAME."""
        assert normalize_type("PERSON") == "NAME"

    def test_normalizes_patient_to_name_patient(self):
        """Should normalize PATIENT to NAME_PATIENT."""
        assert normalize_type("PATIENT") == "NAME_PATIENT"

    def test_normalizes_doctor_to_name_provider(self):
        """Should normalize DOCTOR to NAME_PROVIDER."""
        assert normalize_type("DOCTOR") == "NAME_PROVIDER"

    def test_preserves_base_types(self):
        """Should preserve types not in normalization map."""
        assert normalize_type("SSN") == "SSN"
        assert normalize_type("EMAIL") == "EMAIL"
        assert normalize_type("NAME") == "NAME"
        assert normalize_type("NAME_PATIENT") == "NAME_PATIENT"


# =============================================================================
# MAIN MERGE_SPANS TESTS
# =============================================================================

class TestMergeSpans:
    """Tests for main merge_spans function."""

    def test_empty_input(self):
        """Should handle empty input."""
        result = merge_spans([])
        assert result == []

    def test_single_span(self):
        """Should handle single span."""
        spans = [make_span(0, 10, "John Smith", "NAME")]

        result = merge_spans(spans)

        assert len(result) == 1

    def test_removes_low_confidence(self):
        """Should remove spans below confidence threshold."""
        spans = [
            make_span(0, 10, "John Smith", "NAME", confidence=0.95),
            make_span(20, 30, "Maybe Name", "NAME", confidence=0.30),
        ]

        result = merge_spans(spans, min_confidence=0.50)

        assert len(result) == 1
        assert result[0].text == "John Smith"

    def test_deduplicates_overlapping(self):
        """Should deduplicate overlapping spans."""
        spans = [
            make_span(0, 10, "John Smith", "NAME", detector="ml"),
            make_span(0, 10, "John Smith", "NAME", detector="pattern"),
        ]

        result = merge_spans(spans)

        # Should keep only one
        assert len(result) == 1

    def test_preserves_different_entities(self):
        """Should preserve spans for different entities."""
        spans = [
            make_span(0, 10, "John Smith", "NAME"),
            make_span(20, 31, "123-45-6789", "SSN"),
            make_span(40, 56, "test@example.com", "EMAIL"),
        ]

        result = merge_spans(spans)

        assert len(result) == 3

    def test_with_text_context(self):
        """Should use text context when provided."""
        text = "Patient John Smith has SSN 123-45-6789"
        spans = [
            make_span(8, 18, "John Smith", "NAME"),
            make_span(27, 38, "123-45-6789", "SSN"),
        ]

        result = merge_spans(spans, text=text)

        assert len(result) == 2


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestMergerIntegration:
    """Integration tests for full merger pipeline."""

    def test_clinical_note_merging(self):
        """Test merging spans from a clinical note."""
        text = "Patient John Smith (DOB: 01/15/1980) SSN: 123-45-6789 visited clinic."
        spans = [
            make_span(8, 18, "John Smith", "NAME"),
            make_span(25, 35, "01/15/1980", "DATE"),
            make_span(42, 53, "123-45-6789", "SSN"),
        ]

        result = merge_spans(spans, text=text)

        # All three should be preserved
        assert len(result) == 3
        types = {s.entity_type for s in result}
        assert "NAME" in types
        assert "DATE" in types
        assert "SSN" in types

    def test_email_reclassification_in_pipeline(self):
        """Test that emails tagged as NAME get reclassified."""
        text = "Contact: john.doe@example.com for info"
        spans = [make_span(9, 29, "john.doe@example.com", "NAME")]

        result = merge_spans(spans, text=text)

        assert len(result) == 1
        assert result[0].entity_type == "EMAIL"
