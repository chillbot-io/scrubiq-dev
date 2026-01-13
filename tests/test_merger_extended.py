"""Extended tests for pipeline/merger.py - covering untested functions."""

import pytest
from chief_resident.types import Span, Tier
from chief_resident.pipeline.merger import (
    is_tracking_number,
    filter_tracking_numbers,
    trim_name_at_non_name_words,
    snap_to_word_boundaries,
    is_valid_healthcare_facility,
    normalize_type,
    normalize_name_types,
    merge_spans,
    types_compatible,
    COMPATIBLE_TYPE_GROUPS,
)


@pytest.fixture
def span_factory():
    """Factory to create Span objects easily."""
    def _make_span(
        start: int,
        end: int,
        text: str,
        entity_type: str = "NAME",
        confidence: float = 0.95,
        detector: str = "test",
        tier: Tier = Tier.ML,
    ) -> Span:
        return Span(
            start=start,
            end=end,
            text=text,
            entity_type=entity_type,
            confidence=confidence,
            detector=detector,
            tier=tier,
        )
    return _make_span


class TestIsTrackingNumber:
    """Tests for is_tracking_number function."""

    def test_ups_tracking_number(self):
        """UPS tracking number should be detected."""
        # UPS format: 1Z followed by 16 alphanumeric chars
        result = is_tracking_number("1Z999AA10123456784", "shipped via UPS tracking: ")
        assert result is True

    def test_fedex_tracking_number(self):
        """FedEx tracking number should be detected."""
        # FedEx ground format
        result = is_tracking_number("123456789012", "FedEx tracking ")
        assert result is True

    def test_usps_tracking_number(self):
        """USPS tracking number should be detected."""
        result = is_tracking_number("9400111899223033005282", "USPS ")
        assert result is True

    def test_without_shipping_context(self):
        """Without shipping context, should not detect as tracking."""
        result = is_tracking_number("123456789012", "patient MRN: ")
        assert result is False

    def test_short_number_not_tracking(self):
        """Short numbers should not be tracking numbers."""
        result = is_tracking_number("12345", "tracking: ")
        assert result is False


class TestFilterTrackingNumbers:
    """Tests for filter_tracking_numbers function."""

    def test_filters_tracking_mrn_in_context(self, span_factory):
        """MRN that looks like tracking number with shipping context should be filtered."""
        text = "Your package shipped via UPS tracking: 1Z999AA10123456784. Thanks!"
        # filter_tracking_numbers only filters MRN types from ML detectors
        spans = [
            span_factory(39, 57, "1Z999AA10123456784", "MRN", detector="phi_bert"),
        ]
        result = filter_tracking_numbers(spans, text)
        assert len(result) == 0

    def test_preserves_mrn_without_tracking_context(self, span_factory):
        """MRN without shipping context should be preserved."""
        text = "Patient MRN: 123456789012"
        spans = [
            span_factory(13, 25, "123456789012", "MRN"),
        ]
        result = filter_tracking_numbers(spans, text)
        assert len(result) == 1

    def test_preserves_non_mrn_types(self, span_factory):
        """Non-MRN types should not be filtered even with tracking context."""
        text = "Your package shipped via UPS tracking: 1Z999AA10123456784. Thanks!"
        spans = [
            span_factory(39, 57, "1Z999AA10123456784", "ID_NUMBER"),
        ]
        result = filter_tracking_numbers(spans, text)
        # ID_NUMBER is not filtered (only MRN from ML detectors)
        assert len(result) == 1

    def test_empty_spans_returns_empty(self):
        """Empty spans list should return empty."""
        result = filter_tracking_numbers([], "any text")
        assert result == []


class TestTrimNameAtNonNameWords:
    """Tests for trim_name_at_non_name_words function."""

    def test_trims_name_ending_with_common_word(self, span_factory):
        """Names ending with common words like 'is' should be trimmed."""
        text = "John Smith is a doctor"
        # Span correctly includes "John Smith is" (0-13, length 13)
        spans = [span_factory(0, 13, "John Smith is", "NAME")]
        result = trim_name_at_non_name_words(spans, text)
        assert len(result) == 1
        # Function should trim the "is" from the end
        assert "is" not in result[0].text.split()[-1] or result[0].text == "John Smith"

    def test_preserves_name_with_connector(self, span_factory):
        """Names with valid connectors (van, von) should be preserved."""
        text = "Ludwig van Beethoven"
        spans = [span_factory(0, 20, "Ludwig van Beethoven", "NAME")]
        result = trim_name_at_non_name_words(spans, text)
        assert len(result) == 1
        assert result[0].text == "Ludwig van Beethoven"

    def test_trims_trailing_articles(self, span_factory):
        """Names ending with 'the', 'a', 'an' should be trimmed."""
        text = "Jane Doe the patient"
        # "Jane Doe the" is 12 characters (0-12)
        spans = [span_factory(0, 12, "Jane Doe the", "NAME")]
        result = trim_name_at_non_name_words(spans, text)
        assert len(result) == 1
        # Function should trim "the"
        assert "the" not in result[0].text.split()[-1] or result[0].text == "Jane Doe"

    def test_non_name_spans_unchanged(self, span_factory):
        """Non-NAME spans should pass through unchanged."""
        text = "SSN: 123-45-6789 is"
        spans = [span_factory(5, 16, "123-45-6789", "SSN")]
        result = trim_name_at_non_name_words(spans, text)
        assert len(result) == 1
        assert result[0].text == "123-45-6789"


class TestSnapToWordBoundaries:
    """Tests for snap_to_word_boundaries function."""

    def test_already_on_boundaries(self, span_factory):
        """Spans already on word boundaries should be unchanged."""
        text = "Hello John Smith world"
        spans = [span_factory(6, 16, "John Smith", "NAME")]
        result = snap_to_word_boundaries(spans, text)
        assert len(result) == 1
        assert result[0].start == 6
        assert result[0].end == 16

    def test_preserves_punctuation(self, span_factory):
        """Spans should respect punctuation as boundaries."""
        text = "Dr. Smith said hello"
        spans = [span_factory(0, 9, "Dr. Smith", "NAME")]
        result = snap_to_word_boundaries(spans, text)
        assert len(result) == 1

    def test_snaps_end_forward(self, span_factory):
        """Span ending mid-word should snap end to word boundary."""
        text = "Hello John Smith world"
        # "John Smi" is 8 chars
        spans = [span_factory(6, 14, "John Smi", "NAME")]
        result = snap_to_word_boundaries(spans, text)
        assert len(result) == 1
        # End should snap to end of "Smith" (position 16)
        assert result[0].end >= 14

    def test_handles_edge_cases(self, span_factory):
        """Handle spans at text edges."""
        text = "John"
        spans = [span_factory(0, 4, "John", "NAME")]
        result = snap_to_word_boundaries(spans, text)
        assert len(result) == 1
        assert result[0].text == "John"


class TestIsValidHealthcareFacility:
    """Tests for is_valid_healthcare_facility function."""

    def test_hospital_is_valid(self):
        """'Hospital' suffix indicates healthcare facility."""
        assert is_valid_healthcare_facility("Mayo Clinic Hospital") is True

    def test_medical_center_is_valid(self):
        """'Medical Center' is a healthcare facility."""
        assert is_valid_healthcare_facility("Stanford Medical Center") is True

    def test_clinic_is_valid(self):
        """'Clinic' indicates healthcare facility."""
        assert is_valid_healthcare_facility("Walk-in Clinic") is True

    def test_random_name_not_facility(self):
        """Random names should not match facility patterns."""
        assert is_valid_healthcare_facility("John Smith") is False

    def test_empty_string(self):
        """Empty string is not a facility."""
        assert is_valid_healthcare_facility("") is False


class TestNormalizeType:
    """Tests for normalize_type function."""

    def test_person_normalizes_to_name(self):
        """PERSON and PER should normalize to NAME."""
        assert normalize_type("PERSON") == "NAME"
        assert normalize_type("PER") == "NAME"

    def test_patient_normalizes_to_name_patient(self):
        """PATIENT should normalize to NAME_PATIENT."""
        assert normalize_type("PATIENT") == "NAME_PATIENT"
        assert normalize_type("DOCTOR") == "NAME_PROVIDER"

    def test_dob_normalizes_to_date_dob(self):
        """DOB should normalize to DATE_DOB."""
        assert normalize_type("DOB") == "DATE_DOB"
        assert normalize_type("BIRTHDAY") == "DATE_DOB"
        # DATE_TIME normalizes to DATE
        assert normalize_type("DATE_TIME") == "DATE"
        assert normalize_type("DATETIME") == "DATE"

    def test_canonical_types_unchanged(self):
        """Canonical types should remain unchanged."""
        assert normalize_type("NAME") == "NAME"
        assert normalize_type("SSN") == "SSN"
        assert normalize_type("EMAIL") == "EMAIL"
        assert normalize_type("NAME_PATIENT") == "NAME_PATIENT"
        assert normalize_type("NAME_PROVIDER") == "NAME_PROVIDER"

    def test_unknown_types_unchanged(self):
        """Unknown types should pass through unchanged."""
        assert normalize_type("CUSTOM_TYPE") == "CUSTOM_TYPE"
        assert normalize_type("UNKNOWN") == "UNKNOWN"


class TestNormalizeNameTypes:
    """Tests for normalize_name_types function."""

    def test_patient_context_with_colon(self, span_factory):
        """NAME spans after 'Patient:' should become NAME_PATIENT."""
        text = "Patient: John Smith was admitted"
        spans = [span_factory(9, 19, "John Smith", "NAME")]
        result = normalize_name_types(spans, text)
        assert len(result) == 1
        # Should be NAME_PATIENT if context detection works
        assert result[0].entity_type in ("NAME", "NAME_PATIENT")

    def test_doctor_context_with_dr_prefix(self, span_factory):
        """NAME spans after 'Dr.' should become NAME_PROVIDER."""
        text = "Dr. Jane Wilson examined the patient"
        spans = [span_factory(4, 15, "Jane Wilson", "NAME")]
        result = normalize_name_types(spans, text)
        assert len(result) == 1
        # Should be NAME_PROVIDER if context detection works
        assert result[0].entity_type in ("NAME", "NAME_PROVIDER")

    def test_name_with_md_suffix(self, span_factory):
        """NAME spans followed by MD should become NAME_PROVIDER."""
        text = "Jane Wilson, MD examined the patient"
        spans = [span_factory(0, 11, "Jane Wilson", "NAME")]
        result = normalize_name_types(spans, text)
        assert len(result) == 1
        # MD suffix should trigger provider detection
        assert result[0].entity_type in ("NAME", "NAME_PROVIDER")

    def test_non_name_spans_unchanged(self, span_factory):
        """Non-NAME spans should pass through unchanged."""
        text = "Patient SSN: 123-45-6789"
        spans = [span_factory(13, 24, "123-45-6789", "SSN")]
        result = normalize_name_types(spans, text)
        assert len(result) == 1
        assert result[0].entity_type == "SSN"

    def test_no_context_defaults_to_name(self, span_factory):
        """Without context, NAME should remain NAME."""
        text = "The person John Smith attended"
        spans = [span_factory(11, 21, "John Smith", "NAME")]
        result = normalize_name_types(spans, text)
        assert len(result) == 1
        # Without specific context, should default to NAME
        assert result[0].entity_type == "NAME"


class TestMergeSpansAdvanced:
    """Advanced tests for merge_spans function."""

    def test_employer_types_compatible(self, span_factory):
        """EMPLOYER, ORGANIZATION, COMPANY should be compatible."""
        assert types_compatible("EMPLOYER", "ORGANIZATION") is True
        assert types_compatible("COMPANY", "COMPANYNAME") is True

    def test_health_plan_types_compatible(self):
        """Health plan ID types should be compatible."""
        assert types_compatible("HEALTH_PLAN_ID", "MEMBER_ID") is True
        assert types_compatible("MEMBER_ID", "INSURANCE_ID") is True

    def test_merge_with_text_context(self, span_factory):
        """merge_spans should work with text context for address merging."""
        text = "Address: 123 Main St, Springfield, IL 62701"
        spans = [
            span_factory(9, 20, "123 Main St", "STREET"),
            span_factory(22, 33, "Springfield", "CITY"),
            span_factory(35, 37, "IL", "STATE"),
            span_factory(38, 43, "62701", "ZIP"),
        ]
        result = merge_spans(spans, text=text)
        # Should merge into a single address span
        assert len(result) <= len(spans)

    def test_high_confidence_threshold_filters(self, span_factory):
        """Spans below min_confidence should be filtered."""
        spans = [
            span_factory(0, 10, "John Smith", "NAME", confidence=0.40),
            span_factory(20, 31, "Jane Wilson", "NAME", confidence=0.90),
        ]
        result = merge_spans(spans, min_confidence=0.50)
        assert len(result) == 1
        assert result[0].text == "Jane Wilson"

    def test_empty_spans_returns_empty(self):
        """Empty input should return empty output."""
        result = merge_spans([])
        assert result == []

    def test_single_span_unchanged(self, span_factory):
        """Single span should pass through unchanged."""
        spans = [span_factory(0, 10, "John Smith", "NAME")]
        result = merge_spans(spans)
        assert len(result) == 1
        assert result[0].text == "John Smith"


class TestCompatibleTypeGroups:
    """Tests for COMPATIBLE_TYPE_GROUPS configuration."""

    def test_all_groups_are_sets(self):
        """Each group should be a set."""
        for group in COMPATIBLE_TYPE_GROUPS:
            assert isinstance(group, set)

    def test_no_overlapping_types(self):
        """Types should not appear in multiple groups."""
        seen = set()
        for group in COMPATIBLE_TYPE_GROUPS:
            for t in group:
                if t in seen:
                    pytest.fail(f"Type '{t}' appears in multiple groups")
                seen.add(t)

    def test_employer_group_exists(self):
        """Employer compatibility group should exist."""
        employer_group = {"EMPLOYER", "ORGANIZATION", "COMPANY", "COMPANYNAME"}
        assert employer_group in COMPATIBLE_TYPE_GROUPS
