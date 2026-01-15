"""
Tests for pipeline/allowlist.py - Context-aware allowlist filtering.

Tests cover:
- Safe allowlist suppression
- Common words filtering
- False positive phrase detection
- Clinical label filtering
- Drug name context detection
- Date and number context handling
"""

import pytest
from chief_resident.pipeline.allowlist import (
    apply_allowlist,
    _has_medication_context,
    _has_date_context,
    _has_number_context,
    COMMON_WORDS,
    SAFE_ALLOWLIST,
    FALSE_POSITIVE_PHRASES,
    CLINICAL_LABELS,
    DRUG_NAMES,
)
from chief_resident.types import Span, Tier


# =============================================================================
# HELPERS
# =============================================================================

def make_span(start, end, text, entity_type, confidence=0.9, detector="test"):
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
# CONSTANT VERIFICATION TESTS
# =============================================================================

class TestAllowlistConstants:
    """Tests for allowlist constants."""

    def test_common_words_not_empty(self):
        """COMMON_WORDS should have many entries."""
        assert len(COMMON_WORDS) > 100

    def test_safe_allowlist_not_empty(self):
        """SAFE_ALLOWLIST should have entries."""
        assert len(SAFE_ALLOWLIST) > 20

    def test_clinical_labels_not_empty(self):
        """CLINICAL_LABELS should have entries."""
        assert len(CLINICAL_LABELS) > 30

    def test_drug_names_not_empty(self):
        """DRUG_NAMES should have many entries."""
        assert len(DRUG_NAMES) > 400

    def test_false_positive_phrases_not_empty(self):
        """FALSE_POSITIVE_PHRASES should have entries."""
        assert len(FALSE_POSITIVE_PHRASES) > 20

    def test_common_words_lowercase(self):
        """All common words should be lowercase."""
        for word in COMMON_WORDS:
            assert word == word.lower(), f"Not lowercase: {word}"

    def test_drug_names_lowercase(self):
        """All drug names should be lowercase."""
        for name in DRUG_NAMES:
            assert name == name.lower(), f"Not lowercase: {name}"


# =============================================================================
# SAFE ALLOWLIST TESTS
# =============================================================================

class TestSafeAllowlist:
    """Tests for safe allowlist suppression."""

    def test_suppresses_relative_dates(self):
        """Should suppress relative date words."""
        text = "Patient seen today"
        spans = [make_span(13, 18, "today", "DATE")]

        result = apply_allowlist(text, spans)

        assert len(result) == 0

    def test_suppresses_template_text(self):
        """Should suppress template/placeholder text."""
        text = "SSN: REDACTED"
        spans = [make_span(5, 13, "REDACTED", "NAME")]

        result = apply_allowlist(text, spans)

        assert len(result) == 0

    def test_suppresses_brand_names(self):
        """Should suppress brand names that look like names."""
        text = "Likes Dr. Pepper"
        spans = [make_span(6, 16, "Dr. Pepper", "NAME")]

        result = apply_allowlist(text, spans)

        assert len(result) == 0

    def test_keeps_real_names(self):
        """Should keep spans that aren't in safe allowlist."""
        text = "Patient John Smith"
        spans = [make_span(8, 18, "John Smith", "NAME")]

        result = apply_allowlist(text, spans)

        assert len(result) == 1
        assert result[0].text == "John Smith"


# =============================================================================
# COMMON WORDS TESTS
# =============================================================================

class TestCommonWords:
    """Tests for common word filtering."""

    def test_suppresses_greetings_as_names(self):
        """Should suppress greetings misclassified as names."""
        text = "Hello there"
        spans = [make_span(0, 5, "Hello", "NAME")]

        result = apply_allowlist(text, spans)

        assert len(result) == 0

    def test_suppresses_pronouns_as_names(self):
        """Should suppress pronouns misclassified as names."""
        text = "He went home"
        spans = [make_span(0, 2, "He", "NAME")]

        result = apply_allowlist(text, spans)

        assert len(result) == 0

    def test_suppresses_verbs_after_provider(self):
        """Should suppress verbs misclassified as names."""
        text = "Provider reports stable condition"
        spans = [make_span(9, 16, "reports", "NAME_PROVIDER")]

        result = apply_allowlist(text, spans)

        assert len(result) == 0

    def test_suppresses_day_names(self):
        """Should suppress day names (some are also first names)."""
        text = "See you Monday"
        spans = [make_span(8, 14, "Monday", "NAME")]

        result = apply_allowlist(text, spans)

        assert len(result) == 0

    def test_keeps_common_word_in_non_name_type(self):
        """Should not suppress common words for non-NAME types."""
        text = "Call Mark at extension"
        spans = [make_span(5, 9, "mark", "MRN")]  # Not a NAME type

        result = apply_allowlist(text, spans)

        assert len(result) == 1

    def test_suppresses_multi_word_all_common(self):
        """Should suppress multi-word NAME spans where all words are common."""
        text = "Provider recommends rest"
        spans = [make_span(9, 24, "recommends rest", "NAME")]

        result = apply_allowlist(text, spans)

        assert len(result) == 0

    def test_keeps_multi_word_with_real_name(self):
        """Should keep multi-word NAME if not all words are common."""
        text = "April Jones"
        spans = [make_span(0, 11, "April Jones", "NAME")]

        result = apply_allowlist(text, spans)

        # Jones is not in COMMON_WORDS, so should be kept
        assert len(result) == 1


# =============================================================================
# FALSE POSITIVE PHRASE TESTS
# =============================================================================

class TestFalsePositivePhrases:
    """Tests for false positive phrase filtering."""

    def test_suppresses_job_titles_with_credentials(self):
        """Should suppress job titles that look like names with credentials."""
        text = "Lab Director, MD signed off"
        spans = [make_span(0, 16, "Lab Director, MD", "NAME_PROVIDER")]

        result = apply_allowlist(text, spans)

        assert len(result) == 0

    def test_suppresses_instructional_phrases(self):
        """Should suppress common instructional phrases."""
        text = "Primary Care: Call to schedule"
        spans = [make_span(14, 30, "Call to schedule", "NAME")]

        result = apply_allowlist(text, spans)

        assert len(result) == 0

    def test_keeps_actual_names_with_credentials(self):
        """Should keep actual names with credentials."""
        text = "John Smith, MD saw the patient"
        spans = [make_span(0, 14, "John Smith, MD", "NAME_PROVIDER")]

        result = apply_allowlist(text, spans)

        assert len(result) == 1


# =============================================================================
# CLINICAL LABEL TESTS
# =============================================================================

class TestClinicalLabels:
    """Tests for clinical label filtering."""

    def test_suppresses_field_labels(self):
        """Should suppress field labels misclassified as names."""
        text = "SSN: 123-45-6789"
        spans = [make_span(0, 3, "SSN", "NAME")]

        result = apply_allowlist(text, spans)

        assert len(result) == 0

    def test_suppresses_role_labels(self):
        """Should suppress role labels misclassified as names."""
        text = "Patient is stable"
        spans = [make_span(0, 7, "patient", "NAME")]

        result = apply_allowlist(text, spans)

        assert len(result) == 0

    def test_suppresses_section_headers(self):
        """Should suppress clinical section headers."""
        text = "HPI: Patient presents with"
        spans = [make_span(0, 3, "HPI", "NAME")]

        result = apply_allowlist(text, spans)

        assert len(result) == 0


# =============================================================================
# DRUG NAME TESTS
# =============================================================================

class TestDrugNames:
    """Tests for drug name filtering."""

    def test_suppresses_drug_with_medication_context(self):
        """Should suppress drug names when medication context present."""
        text = "Taking metformin 500 mg daily"
        spans = [make_span(7, 16, "metformin", "NAME")]

        result = apply_allowlist(text, spans)

        assert len(result) == 0

    def test_keeps_drug_name_without_context(self):
        """Should keep drug names that might be personal names."""
        text = "Met with Allegra today"
        spans = [make_span(9, 16, "Allegra", "NAME")]

        result = apply_allowlist(text, spans)

        # No medication context, could be a person named Allegra
        assert len(result) == 1

    def test_suppresses_drug_with_dosage(self):
        """Should suppress drug names near dosage info."""
        text = "Lisinopril 10 mg prescribed"
        spans = [make_span(0, 10, "Lisinopril", "NAME")]

        result = apply_allowlist(text, spans)

        assert len(result) == 0

    def test_suppresses_drug_with_frequency(self):
        """Should suppress drug names near frequency info."""
        text = "Take aspirin twice daily"
        spans = [make_span(5, 12, "aspirin", "NAME")]

        result = apply_allowlist(text, spans)

        assert len(result) == 0


# =============================================================================
# MEDICATION CONTEXT TESTS
# =============================================================================

class TestMedicationContext:
    """Tests for _has_medication_context function."""

    def test_detects_dosage_mg(self):
        """Should detect mg dosage as medication context."""
        text = "Taking 500 mg daily"
        span = make_span(0, 6, "Taking", "NAME")

        assert _has_medication_context(text, span) is True

    def test_detects_frequency_bid(self):
        """Should detect b.i.d. frequency as medication context."""
        text = "Medication b.i.d."
        span = make_span(0, 10, "Medication", "NAME")

        assert _has_medication_context(text, span) is True

    def test_detects_route_oral(self):
        """Should detect oral route as medication context."""
        text = "Given orally as directed"
        span = make_span(0, 5, "Given", "NAME")

        assert _has_medication_context(text, span) is True

    def test_detects_action_prescribed(self):
        """Should detect 'prescribed' as medication context."""
        text = "Was prescribed for pain"
        span = make_span(0, 3, "Was", "NAME")

        assert _has_medication_context(text, span) is True

    def test_no_medication_context(self):
        """Should return False when no medication context."""
        text = "John went to the store"
        span = make_span(0, 4, "John", "NAME")

        assert _has_medication_context(text, span) is False


# =============================================================================
# DATE CONTEXT TESTS
# =============================================================================

class TestDateContext:
    """Tests for _has_date_context function."""

    def test_detects_published_context(self):
        """Should detect 'published' before date."""
        text = "Guidelines published 2023-01-01"
        span = make_span(21, 31, "2023-01-01", "DATE")

        assert _has_date_context(text, span) is True

    def test_detects_version_context(self):
        """Should detect 'version' before date."""
        text = "Protocol version 2.0, effective 2023"
        span = make_span(32, 36, "2023", "DATE")

        assert _has_date_context(text, span) is True

    def test_no_date_context(self):
        """Should return False when no date context."""
        text = "Patient DOB is 1990-05-15"
        span = make_span(15, 25, "1990-05-15", "DATE")

        assert _has_date_context(text, span) is False

    def test_downgrade_date_confidence(self):
        """Should downgrade date confidence with context."""
        text = "Guidelines published 2023-01-01"
        spans = [make_span(21, 31, "2023-01-01", "DATE", confidence=0.9)]

        result = apply_allowlist(text, spans)

        assert len(result) == 1
        assert result[0].confidence < 0.4  # 0.9 * 0.3 = 0.27


# =============================================================================
# NUMBER CONTEXT TESTS
# =============================================================================

class TestNumberContext:
    """Tests for _has_number_context function."""

    def test_detects_room_context(self):
        """Should detect 'room' before number."""
        text = "Patient in room 123"
        span = make_span(16, 19, "123", "MRN")

        assert _has_number_context(text, span) is True

    def test_detects_reference_context(self):
        """Should detect 'reference' before number."""
        text = "Lab reference 45678"
        span = make_span(14, 19, "45678", "MRN")

        assert _has_number_context(text, span) is True

    def test_no_number_context(self):
        """Should return False when no number context."""
        text = "MRN: 123456789"
        span = make_span(5, 14, "123456789", "MRN")

        assert _has_number_context(text, span) is False

    def test_downgrade_mrn_confidence(self):
        """Should downgrade MRN confidence with context."""
        text = "Patient in room 123456"
        spans = [make_span(16, 22, "123456", "MRN", confidence=0.9)]

        result = apply_allowlist(text, spans)

        assert len(result) == 1
        assert result[0].confidence < 0.4  # 0.9 * 0.3 = 0.27


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestApplyAllowlistIntegration:
    """Integration tests for apply_allowlist."""

    def test_multiple_spans_mixed(self):
        """Should handle multiple spans with different outcomes."""
        text = "Hello John Smith, taking metformin 500 mg for diabetes"
        spans = [
            make_span(0, 5, "Hello", "NAME"),           # Common word - suppress
            make_span(6, 16, "John Smith", "NAME"),     # Real name - keep
            make_span(25, 34, "metformin", "NAME"),     # Drug with context - suppress
        ]

        result = apply_allowlist(text, spans)

        assert len(result) == 1
        assert result[0].text == "John Smith"

    def test_empty_spans_list(self):
        """Should handle empty spans list."""
        result = apply_allowlist("Any text here", [])

        assert result == []

    def test_preserves_span_attributes(self):
        """Should preserve span attributes."""
        text = "Patient John Smith"
        spans = [make_span(8, 18, "John Smith", "NAME_PATIENT", 0.95, "phi_bert")]

        result = apply_allowlist(text, spans)

        assert len(result) == 1
        assert result[0].text == "John Smith"
        assert result[0].entity_type == "NAME_PATIENT"
        assert result[0].detector == "phi_bert"
        assert result[0].confidence == 0.95

    def test_punctuation_stripping(self):
        """Should handle spans with punctuation."""
        text = 'Said "Hello," to patient'
        spans = [make_span(5, 13, '"Hello,"', "NAME")]

        result = apply_allowlist(text, spans)

        # "hello" (stripped) is in COMMON_WORDS
        assert len(result) == 0

    def test_all_filtering_types(self):
        """Test all filtering types in one go."""
        text = "Today SSN: 123-45-6789. Lab Director, MD reports patient John on Lipitor 20 mg"
        spans = [
            make_span(0, 5, "Today", "DATE"),                    # Safe allowlist - suppress
            make_span(6, 9, "SSN", "NAME"),                      # Clinical label - suppress
            make_span(24, 40, "Lab Director, MD", "NAME"),       # False positive - suppress
            make_span(41, 48, "reports", "NAME"),                # Common word - suppress
            make_span(57, 61, "John", "NAME"),                   # Keep (not common as NAME)
            make_span(65, 72, "Lipitor", "NAME"),                # Drug with context - suppress
        ]

        result = apply_allowlist(text, spans)

        # Only John should remain
        assert len(result) == 1
        assert result[0].text == "John"
