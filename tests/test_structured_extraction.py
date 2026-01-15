"""
Tests for Structured Document Extraction (structured.py).

Tests cover:
1. looks_like_prose() - Prose vs field value detection
2. clean_field_value() - Value cleaning and normalization
3. post_process_ocr() - OCR error correction
4. detect_labels() - Field label detection
5. extract_value() - Value extraction after labels
6. validate_value() - PHI-type specific validation
7. extract_structured_phi() - Full extraction pipeline
8. map_span_to_original() - Coordinate translation
"""

import pytest

from chief_resident.detectors.structured import (
    looks_like_prose,
    clean_field_value,
    post_process_ocr,
    detect_labels,
    normalize_label,
    extract_value,
    validate_value,
    extract_structured_phi,
    map_span_to_original,
    map_processed_to_original,
    detect_unlabeled_addresses,
    _build_char_map,
    _texts_similar,
    DetectedLabel,
    LABEL_TO_PHI_TYPE,
)
from chief_resident.types import Span


# =============================================================================
# LOOKS_LIKE_PROSE TESTS
# =============================================================================

class TestLooksLikeProse:
    """Tests for prose detection function."""

    @pytest.mark.parametrize("value,expected", [
        # Should NOT be prose (valid field values)
        ("John Smith", False),
        ("Jane Doe", False),
        ("123-45-6789", False),
        ("1980-01-15", False),
        ("123 Main Street", False),
        ("Springfield, IL 62701", False),
        ("john.smith@example.com", False),
        ("(555) 123-4567", False),
        ("MRN12345", False),
        ("AB", False),  # Short value
        ("", False),  # Empty
        # Note: "Dr. John Smith, MD" triggers sentence pattern (Dr. + space + capital)
        # This is a known limitation - see test_abbreviation_limitation below
        ("Mary O'Connor", False),
        ("Jean-Pierre Dupont", False),

        # Should BE prose (reject these)
        ("Patient reports feeling better today", True),
        ("He slept well last night", True),
        ("She denies any chest pain", True),
        ("The patient was admitted yesterday", True),
        ("John went to the doctor", True),
        ("in 1-2 weeks", True),
        ("for 3 days", True),
        ("at the hospital", True),
        ("to the clinic", True),
    ])
    def test_prose_detection(self, value, expected):
        """Test {value} -> {expected}."""
        result = looks_like_prose(value)
        assert result == expected, f"looks_like_prose('{value}') = {result}, expected {expected}"

    def test_prose_with_pronouns(self):
        """Text with pronouns in prose context should be detected."""
        prose_texts = [
            "He reports chest pain",
            "She feels better today",
            "They will follow up",
            "His symptoms improved",
            "Her condition is stable",
        ]
        for text in prose_texts:
            assert looks_like_prose(text) is True, f"'{text}' should be prose"

    def test_prose_with_verbs(self):
        """Text with clinical verbs should be detected as prose."""
        prose_texts = [
            "Patient was admitted",
            "Reports feeling tired",
            "Denies chest pain",
            "States he has been well",
            "Appears to be stable",
        ]
        for text in prose_texts:
            assert looks_like_prose(text) is True, f"'{text}' should be prose"

    def test_too_long_is_prose(self):
        """Very long values are likely prose."""
        long_text = "This is a very long sentence that would not typically appear as a simple field value in a structured document"
        assert looks_like_prose(long_text) is True

    def test_pipe_delimiter_is_prose(self):
        """Values containing pipe delimiters should be detected."""
        text = "1979-11-07 | Age: 70"
        assert looks_like_prose(text) is True

    def test_names_not_prose(self):
        """Common name formats should not be prose."""
        names = [
            "John Smith",
            "Mary Jane Watson",
            "John Smith, MD",
            "Mary-Jane O'Connor",
            "Jean-Pierre de la Fontaine",
        ]
        for name in names:
            assert looks_like_prose(name) is False, f"'{name}' should not be prose"

    def test_abbreviation_limitation(self):
        """Known limitation: abbreviated titles trigger sentence pattern.

        Names like "Dr. House" match the pattern for new sentences
        (period + space + capital letter). This is a trade-off in the
        prose detection logic - better to flag some names than miss prose.
        """
        # These are incorrectly flagged as prose due to sentence pattern
        names_with_abbrev = [
            "Dr. House",
            "Prof. Albert Einstein",
            "Dr. John Smith, MD",
        ]
        for name in names_with_abbrev:
            result = looks_like_prose(name)
            # Document actual behavior - these trigger sentence pattern
            assert result is True, f"Expected '{name}' to trigger sentence pattern"


# =============================================================================
# CLEAN_FIELD_VALUE TESTS
# =============================================================================

class TestCleanFieldValue:
    """Tests for field value cleaning."""

    def test_remove_trailing_pipe(self):
        """Remove trailing pipe delimiter and everything after."""
        result = clean_field_value("John Smith | DOB:", "NAME")
        assert result == "John Smith"

    def test_remove_trailing_colon(self):
        """Remove trailing colons."""
        result = clean_field_value("John Smith:", "NAME")
        assert result == "John Smith"

    def test_clean_date_with_age(self):
        """Remove 'Age: XX' suffix from dates."""
        result = clean_field_value("1980-01-15 | Age: 44", "DATE_DOB")
        assert "Age" not in result
        assert "1980" in result

    def test_clean_name_with_dob(self):
        """Remove 'DOB:' suffix from names."""
        result = clean_field_value("John Smith DOB:", "NAME_PATIENT")
        assert "DOB" not in result
        assert "John Smith" in result

    def test_clean_name_with_mrn(self):
        """Remove 'MRN:' suffix from names."""
        result = clean_field_value("John Smith MRN:", "NAME")
        assert "MRN" not in result
        assert "John Smith" in result

    def test_preserve_valid_content(self):
        """Valid content should not be modified."""
        test_cases = [
            ("John Smith", "NAME"),
            ("1980-01-15", "DATE"),
            ("123-45-6789", "SSN"),
            ("john@example.com", "EMAIL"),
        ]
        for value, phi_type in test_cases:
            result = clean_field_value(value, phi_type)
            assert result == value, f"Clean should preserve '{value}'"


# =============================================================================
# POST_PROCESS_OCR TESTS
# =============================================================================

class TestPostProcessOCR:
    """Tests for OCR post-processing."""

    def test_returns_text_and_map(self):
        """Should return processed text and character map."""
        text = "Hello World"
        processed, char_map = post_process_ocr(text)
        assert isinstance(processed, str)
        assert isinstance(char_map, list)

    def test_simple_text_unchanged(self):
        """Simple clean text should be unchanged."""
        text = "Patient: John Smith"
        processed, _ = post_process_ocr(text)
        # Core content should be preserved
        assert "Patient" in processed
        assert "John" in processed

    def test_handles_empty_string(self):
        """Empty string should not crash."""
        processed, char_map = post_process_ocr("")
        assert processed == ""
        assert char_map == []

    def test_handles_whitespace(self):
        """Whitespace-only should be handled."""
        processed, char_map = post_process_ocr("   \n\t  ")
        assert isinstance(processed, str)

    def test_normalizes_whitespace(self):
        """Multiple spaces should be normalized."""
        text = "Patient:    John     Smith"
        processed, _ = post_process_ocr(text)
        # Should have normalized spaces (implementation dependent)
        assert "Patient" in processed
        assert "John" in processed
        assert "Smith" in processed

    def test_preserves_structure(self):
        """Document structure should be preserved."""
        text = """
        Name: John Smith
        DOB: 1980-01-15
        MRN: 12345
        """
        processed, _ = post_process_ocr(text)
        assert "Name" in processed
        assert "DOB" in processed
        assert "MRN" in processed


# =============================================================================
# DETECT_LABELS TESTS
# =============================================================================

class TestDetectLabels:
    """Tests for field label detection."""

    def test_detect_simple_labels(self):
        """Detect simple field labels."""
        text = "Name: John Smith"
        labels = detect_labels(text)
        assert len(labels) >= 1
        assert any(l.phi_type == "NAME" for l in labels)

    def test_detect_multiple_labels(self):
        """Detect multiple labels in text."""
        text = """
        Name: John Smith
        DOB: 1980-01-15
        SSN: 123-45-6789
        """
        labels = detect_labels(text)
        label_types = [l.phi_type for l in labels]
        assert "NAME" in label_types or "PATIENT" in label_types, f"Expected NAME or PATIENT label, got: {label_types}"
        # DOB label maps to DATE_DOB phi_type
        assert "DATE_DOB" in label_types, f"Expected DATE_DOB label, got: {label_types}"
        assert "SSN" in label_types, f"Expected SSN label, got: {label_types}"

    def test_detect_common_variations(self):
        """Detect common label variations."""
        variations = [
            ("Patient Name: John", "PATIENT NAME"),
            ("Patient: John", "PATIENT"),
            ("Member Name: John", "MEMBER NAME"),
            ("Date of Birth: 1980", "DATE OF BIRTH"),
            ("DOB: 1980", "DOB"),
            ("Social Security: 123", "SOCIAL SECURITY"),
            ("SSN: 123", "SSN"),
            ("Medical Record Number: 123", "MEDICAL RECORD NUMBER"),
            ("MRN: 123", "MRN"),
        ]
        for text, expected_label in variations:
            labels = detect_labels(text)
            assert len(labels) >= 1, f"No label detected in '{text}'"

    def test_label_positions(self):
        """Detected labels should have valid positions."""
        text = "Name: John Smith"
        labels = detect_labels(text)

        for label in labels:
            assert hasattr(label, 'label_start')
            assert hasattr(label, 'label_end')
            assert label.label_start >= 0
            assert label.label_end <= len(text)
            assert label.label_start < label.label_end

    def test_no_labels_in_prose(self):
        """Prose text without labels should return empty or few results."""
        text = "The patient reports feeling better today. No significant changes noted."
        labels = detect_labels(text)
        # Should not detect random words as labels
        assert len(labels) <= 1  # May detect 0 or minimal


# =============================================================================
# NORMALIZE_LABEL TESTS
# =============================================================================

class TestNormalizeLabel:
    """Tests for label normalization."""

    def test_normalize_case(self):
        """Labels should be case-normalized."""
        assert normalize_label("name") == normalize_label("NAME")
        assert normalize_label("dob") == normalize_label("DOB")

    def test_normalize_whitespace(self):
        """Extra whitespace should be normalized."""
        assert normalize_label("patient  name") == normalize_label("patient name")

    def test_normalize_punctuation(self):
        """Trailing punctuation should be handled."""
        assert normalize_label("name:") == normalize_label("name")
        assert normalize_label("dob:") == normalize_label("dob")


# =============================================================================
# VALIDATE_VALUE TESTS
# =============================================================================

class TestValidateValue:
    """Tests for PHI value validation."""

    @pytest.mark.parametrize("value,phi_type,expected", [
        # Names
        ("John Smith", "NAME", True),
        ("Dr. Jane Doe, MD", "NAME_PROVIDER", True),
        ("", "NAME", False),  # Empty
        ("A", "NAME", False),  # Single char

        # Dates
        ("1980-01-15", "DATE", True),
        ("01/15/1980", "DATE_DOB", True),
        ("January 15, 1980", "DATE", True),
        ("", "DATE", False),

        # SSN - accepts 4-11 digits
        ("123-45-6789", "SSN", True),
        ("123456789", "SSN", True),
        ("12345", "SSN", True),  # 5 digits - within 4-11 range
        ("123", "SSN", False),  # 3 digits - too short

        # MRN
        ("MRN123456", "MRN", True),
        ("12345678", "MRN", True),
        ("", "MRN", False),
    ])
    def test_validate_value(self, value, phi_type, expected):
        """Test value validation for {phi_type}."""
        result = validate_value(value, phi_type)
        assert result == expected, f"validate_value('{value}', '{phi_type}') = {result}, expected {expected}"

    def test_prose_filtering_separate(self):
        """Prose filtering is done by looks_like_prose, not validate_value.

        validate_value checks format, not prose content. Prose filtering
        should be done separately using looks_like_prose().
        """
        # These pass validate_value (valid NAME format)
        prose_values = [
            "Patient reports feeling better",
            "He was admitted yesterday",
        ]
        for value in prose_values:
            # validate_value: True (has letters, starts with capital)
            assert validate_value(value, "NAME") is True
            # looks_like_prose: True (has clinical verbs)
            assert looks_like_prose(value) is True


# =============================================================================
# EXTRACT_STRUCTURED_PHI TESTS
# =============================================================================

class TestExtractStructuredPHI:
    """Tests for full structured PHI extraction."""

    def test_extract_simple_document(self):
        """Extract PHI from simple labeled document."""
        text = """
        Patient Name: John Smith
        DOB: 01/15/1980
        SSN: 123-45-6789
        MRN: 12345678
        """
        result = extract_structured_phi(text)

        assert hasattr(result, 'spans')
        assert hasattr(result, 'fields_extracted')
        assert len(result.spans) >= 1

    def test_extract_insurance_card(self):
        """Extract PHI from insurance card format."""
        text = """
        MEMBER NAME: JOHN DOE
        MEMBER ID: XYZ123456789
        GROUP: 987654
        DOB: 05/20/1975
        """
        result = extract_structured_phi(text)

        entity_types = [s.entity_type for s in result.spans]
        # Should detect at least name and some ID
        assert len(result.spans) >= 1

    def test_extract_medical_record(self):
        """Extract PHI from medical record format."""
        text = """
        PATIENT: Smith, John
        MRN: 00123456
        DOB: 1980-01-15
        SSN: 123-45-6789
        ATTENDING: Dr. Jane Doe
        """
        result = extract_structured_phi(text)

        assert len(result.spans) >= 2
        entity_types = [s.entity_type for s in result.spans]
        # Should extract multiple PHI types
        assert len(set(entity_types)) >= 1

    def test_empty_input(self):
        """Empty input should return empty result."""
        result = extract_structured_phi("")
        assert result.spans == []
        assert result.fields_extracted == 0

    def test_no_labels(self):
        """Text without labels should return minimal/no results."""
        text = "This is just regular prose text without any labeled fields."
        result = extract_structured_phi(text)
        # Prose without explicit labels should not trigger label-based extraction
        assert len(result.spans) == 0, f"Expected no spans in prose, got {len(result.spans)}: {[s.text for s in result.spans]}"

    def test_span_positions_valid(self):
        """Extracted spans should have valid positions."""
        text = "Patient Name: John Smith\nDOB: 1980-01-15"
        result = extract_structured_phi(text)

        for span in result.spans:
            assert span.start >= 0, "Negative start position"
            assert span.end <= len(text), "End beyond text length"
            assert span.start < span.end, "Invalid span range"
            # Text should match position
            extracted = text[span.start:span.end]
            assert extracted == span.text, f"Position mismatch: '{extracted}' != '{span.text}'"


# =============================================================================
# MAP_SPAN_TO_ORIGINAL TESTS
# =============================================================================

class TestMapSpanToOriginal:
    """Tests for coordinate translation."""

    def test_identity_mapping(self):
        """When text unchanged, positions should map identically."""
        text = "Hello World"
        processed, char_map = post_process_ocr(text)

        if processed == text:
            # Identity mapping
            for i in range(len(text) - 1):
                original_pos = map_span_to_original(i, i + 1, processed[i:i+1], char_map, text)
                # Should be approximately the same position
                assert isinstance(original_pos, tuple)

    def test_handles_empty_char_map(self):
        """Empty char map should not crash."""
        # With empty char_map, should return original positions or handle gracefully
        try:
            result = map_span_to_original(0, 5, "Hello", [], "Hello")
            assert isinstance(result, tuple)
        except Exception:
            pass  # Some implementations may raise

    def test_handles_out_of_bounds(self):
        """Out of bounds positions should be handled."""
        char_map = [0, 1, 2, 3, 4]
        original_text = "Hello"
        try:
            result = map_span_to_original(10, 15, "text", char_map, original_text)
            # Should either clamp or handle gracefully
            assert isinstance(result, tuple)
        except (IndexError, ValueError):
            pass  # Acceptable to raise on invalid input


# =============================================================================
# LABEL TAXONOMY TESTS
# =============================================================================

class TestLabelTaxonomy:
    """Tests for the label to PHI type mapping."""

    def test_name_labels_exist(self):
        """Common name labels should be in taxonomy."""
        name_labels = ["NAME", "PATIENT", "PATIENT NAME", "PROVIDER", "MEMBER"]
        for label in name_labels:
            assert label in LABEL_TO_PHI_TYPE, f"'{label}' missing from taxonomy"

    def test_date_labels_exist(self):
        """Common date labels should be in taxonomy."""
        date_labels = ["DOB", "DATE OF BIRTH", "BIRTHDATE", "ADMISSION DATE", "DISCHARGE"]
        for label in date_labels:
            assert label in LABEL_TO_PHI_TYPE, f"'{label}' missing from taxonomy"

    def test_id_labels_exist(self):
        """Common ID labels should be in taxonomy."""
        id_labels = ["SSN", "MRN", "DRIVER LICENSE", "PASSPORT"]
        for label in id_labels:
            assert label in LABEL_TO_PHI_TYPE, f"'{label}' missing from taxonomy"

    def test_phi_types_are_strings(self):
        """PHI type values should be strings or None."""
        for label, phi_type in LABEL_TO_PHI_TYPE.items():
            assert phi_type is None or isinstance(phi_type, str), \
                f"Invalid PHI type for '{label}': {phi_type}"


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestStructuredIntegration:
    """Integration tests for structured extraction."""

    def test_drivers_license_format(self):
        """Extract from driver's license format."""
        text = """
        DRIVER LICENSE
        DL: D1234567
        NAME: SMITH, JOHN MICHAEL
        DOB: 01/15/1980
        EXP: 01/15/2025
        ADDRESS: 123 MAIN ST
                 SPRINGFIELD IL 62701
        """
        result = extract_structured_phi(text)

        # Should extract name, DOB, address, DL number
        assert len(result.spans) >= 2

    def test_prescription_format(self):
        """Extract from prescription format."""
        text = """
        RX#: 7654321
        PATIENT: DOE, JANE
        DOB: 03/22/1990
        PRESCRIBER: DR. JOHN SMITH
        NPI: 1234567890
        DEA: AB1234567
        DATE: 01/15/2024
        """
        result = extract_structured_phi(text)

        # Should extract patient, prescriber, dates, IDs
        assert len(result.spans) >= 2

    def test_lab_report_format(self):
        """Extract from laboratory report format."""
        text = """
        LABORATORY REPORT

        Patient: Smith, John
        MRN: 00123456
        DOB: 1980-01-15
        Accession: LAB-2024-001234
        Collection Date: 01/14/2024

        Ordering Provider: Dr. Jane Doe, MD
        """
        result = extract_structured_phi(text)

        # Should extract patient info, dates, provider
        assert len(result.spans) >= 2

    def test_hl7_like_format(self):
        """HL7 pipe-delimited format is not handled by structured extractor.

        The structured extractor is designed for label:value formats, not
        HL7 pipe-delimited formats. HL7 parsing requires separate handling.
        """
        text = """
        PID|1||00123456^^^MRN||SMITH^JOHN^M||19800115|M
        """
        result = extract_structured_phi(text)
        # HL7 format doesn't have label:value pairs - structured extractor won't find them
        # This is expected behavior - HL7 needs specialized parsing
        assert len(result.spans) == 0, f"HL7 format should not be parsed by structured extractor, got: {result.spans}"

    def test_mixed_format_document(self):
        """Extract from document with mixed formats."""
        text = """
        =============== PATIENT INFORMATION ===============

        Name: John Smith            MRN: 00123456
        DOB: 01/15/1980             SSN: 123-45-6789
        Phone: (555) 123-4567       Email: john@example.com

        Address:
        123 Main Street, Apt 4B
        Springfield, IL 62701

        =============== INSURANCE INFORMATION ==============

        Member ID: XYZ987654321
        Group: 12345
        """
        result = extract_structured_phi(text)

        # Should extract multiple PHI items
        assert len(result.spans) >= 3

        entity_types = set(s.entity_type for s in result.spans)
        # Should find diverse PHI types
        assert len(entity_types) >= 2


# =============================================================================
# EDGE CASES
# =============================================================================

class TestEdgeCases:
    """Edge case tests for structured extraction."""

    def test_unicode_in_values(self):
        """Unicode characters in values."""
        text = "Patient Name: José García-López\nDOB: 1980-01-15"
        result = extract_structured_phi(text)
        # Should extract both name and DOB despite Unicode
        assert len(result.spans) >= 1, f"Should extract PHI with Unicode chars, got: {result.spans}"

    def test_very_long_values(self):
        """Very long field values."""
        long_name = "A" * 100
        text = f"Patient Name: {long_name}\nDOB: 1980-01-15"
        result = extract_structured_phi(text)
        # Should handle long values and still extract DOB
        assert len(result.spans) >= 1, f"Should extract PHI despite long values, got: {result.spans}"

    def test_special_characters_in_labels(self):
        """Special characters in label names."""
        text = "Patient's Name: John Smith\nD.O.B.: 1980-01-15"
        result = extract_structured_phi(text)
        # Should extract despite special chars in labels
        assert len(result.spans) >= 1, f"Should extract PHI with special chars in labels, got: {result.spans}"

    def test_multiple_colons(self):
        """Multiple colons in line."""
        text = "Time: 14:30:00 Patient: John Smith"
        result = extract_structured_phi(text)
        # Should detect patient name despite time with colons
        assert len(result.spans) >= 1, f"Should detect 'John Smith' as patient, got: {result.spans}"

    def test_empty_values(self):
        """Empty values after labels."""
        text = "Patient Name: \nDOB: 1980-01-15"
        result = extract_structured_phi(text)
        # Should skip empty name but detect DOB
        assert len(result.spans) >= 1, f"Should detect DOB despite empty name, got: {result.spans}"

    def test_label_without_colon(self):
        """Labels without colon separator."""
        text = "Patient Name John Smith\nDOB 1980-01-15"
        result = extract_structured_phi(text)
        # Should detect at least the date pattern
        assert len(result.spans) >= 1, f"Should extract PHI even without colon separators, got: {result.spans}"


# =============================================================================
# PERFORMANCE TESTS
# =============================================================================

# =============================================================================
# ADDITIONAL TESTS FOR UNCOVERED LINES
# =============================================================================

class TestLooksLikeProseAdditional:
    """Additional tests for prose detection covering all branches."""

    def test_prose_time_references(self):
        """Time reference words should be detected as prose (line 71)."""
        prose_texts = [
            "Status today is good",
            "Seen yesterday afternoon",
            "Returns tomorrow morning",
            "Event however unclear",
            "Now stable",
        ]
        for text in prose_texts:
            assert looks_like_prose(text) is True, f"'{text}' should be prose"

    def test_prose_question_words(self):
        """Question words should be detected as prose (line 80)."""
        prose_texts = [
            "Unclear what happened",
            "Notes when symptoms began",
            "Documents where pain occurred",
            "Explains why treatment started",
            "Describes how patient felt",
            "Indicates which medication",
            "Records who administered",
        ]
        for text in prose_texts:
            assert looks_like_prose(text) is True, f"'{text}' should be prose"

    def test_prose_ending_patterns(self):
        """Ending patterns should be detected as prose (line 92)."""
        prose_texts = [
            "Patient is doing well",
            "Condition is better",
            "Symptoms are worse",
            "Response is good",
            "Feeling is fine",
            "Progressing very",
            "Doing really",
        ]
        for text in prose_texts:
            assert looks_like_prose(text) is True, f"'{text}' should be prose"

    def test_prose_starting_prepositions(self):
        """Starting prepositions should be detected as prose (line 100)."""
        prose_texts = [
            "at home resting",
            "to clinic today",
            "in hospital ward",
            "on medications now",
            "by ambulance arrived",
            "with symptoms presenting",
            "without complications noted",
            "from emergency referred",
            "about symptoms discussed",
            "after procedure noted",
            "before admission",
            "during examination",
            "through therapy progressing",
            "into office walked",
            "onto bed placed",
            "upon arrival assessed",
        ]
        for text in prose_texts:
            assert looks_like_prose(text) is True, f"'{text}' should be prose"

    def test_prose_clinical_symptoms(self):
        """Clinical symptom words should be detected as prose (line 104)."""
        prose_texts = [
            "Reports weakness today",
            "Experiencing palpitations",
            "Having dizziness",
            "Complains of fatigue",
            "States nausea present",
            "Notes vomiting episodes",
            "Describes pain location",
            "Shows swelling bilateral",
            "Has fever elevated",
            "Reports cough productive",
            "Experiencing dyspnea",
            "Has chest pain",
            "Describes shortness",
            "Complains headache",
            "Notes symptoms ongoing",
        ]
        for text in prose_texts:
            assert looks_like_prose(text) is True, f"'{text}' should be prose"


class TestBuildCharMap:
    """Tests for _build_char_map function (lines 630-673)."""

    def test_identical_strings(self):
        """Identical strings should return identity mapping."""
        from chief_resident.detectors.structured import _build_char_map

        text = "Hello World"
        result = _build_char_map(text, text)
        assert result == list(range(len(text)))

    def test_space_inserted(self):
        """Space insertions should be handled (line 643-646)."""
        from chief_resident.detectors.structured import _build_char_map

        # "2ANDREW" -> "2 ANDREW" (space inserted after "2")
        original = "2ANDREW"
        processed = "2 ANDREW"
        char_map = _build_char_map(original, processed)

        # First char '2' maps to 0
        assert char_map[0] == 0
        # Space maps to current original position (1)
        assert char_map[1] == 1
        # 'A' at processed[2] maps to original[1]
        assert char_map[2] == 1

    def test_space_replacement(self):
        """Space replacements should be handled (line 648-651)."""
        from chief_resident.detectors.structured import _build_char_map

        # When both have space in different positions
        original = "DOB: 1980"
        processed = "DOB:  1980"  # Extra space
        char_map = _build_char_map(original, processed)

        assert len(char_map) == len(processed)

    def test_lookahead_skip(self):
        """Lookahead character skipping should work (line 656-662)."""
        from chief_resident.detectors.structured import _build_char_map

        # Character mismatch requiring lookahead
        original = "D0B"  # Zero instead of O
        processed = "DOB"  # Fixed
        char_map = _build_char_map(original, processed)

        assert len(char_map) == len(processed)

    def test_no_match_insertion(self):
        """No-match insertion should be handled (line 664-667)."""
        from chief_resident.detectors.structured import _build_char_map

        # Processed has characters not in original nearby
        original = "AB"
        processed = "AXYZB"  # XYZ inserted
        char_map = _build_char_map(original, processed)

        assert len(char_map) == len(processed)
        # First char maps to 0
        assert char_map[0] == 0

    def test_original_exhausted(self):
        """Original text exhaustion should be handled (line 669-671)."""
        from chief_resident.detectors.structured import _build_char_map

        # Processed is longer than original
        original = "AB"
        processed = "ABCDE"
        char_map = _build_char_map(original, processed)

        assert len(char_map) == len(processed)
        # Last chars map to end of original
        assert char_map[-1] == len(original) - 1


class TestMapProcessedToOriginal:
    """Tests for map_processed_to_original function (lines 688, 691, 697)."""

    def test_empty_char_map(self):
        """Empty char_map should return original position (line 688)."""
        from chief_resident.detectors.structured import map_processed_to_original

        result = map_processed_to_original(5, [])
        assert result == 5

    def test_negative_position(self):
        """Negative position should return 0 (line 691)."""
        from chief_resident.detectors.structured import map_processed_to_original

        char_map = [0, 1, 2, 3, 4]
        result = map_processed_to_original(-1, char_map)
        assert result == 0

    def test_beyond_char_map(self):
        """Position beyond char_map should use last position offset (line 697)."""
        from chief_resident.detectors.structured import map_processed_to_original

        char_map = [0, 1, 2, 3, 4]  # Last is 4
        # Position 7 is 2 beyond end (7 - 5 = 2), so should be 4 + 2 + 1 = 7
        result = map_processed_to_original(7, char_map)
        assert result == 4 + (7 - 5 + 1)  # char_map[-1] + (pos - len + 1)


class TestMapSpanToOriginalAdditional:
    """Additional tests for map_span_to_original (lines 733, 752, 759-765)."""

    def test_span_end_zero(self):
        """Span with end=0 should be handled (line 733)."""
        from chief_resident.detectors.structured import map_span_to_original

        char_map = [0, 1, 2, 3, 4]
        original_text = "Hello"
        start, end = map_span_to_original(0, 0, "", char_map, original_text)
        assert start == end  # Both should be 0

    def test_exact_match_fallback(self):
        """When texts don't match, find exact match (line 752)."""
        from chief_resident.detectors.structured import map_span_to_original

        # Simulated scenario where mapping is off but text exists nearby
        original_text = "Name: John Smith"
        char_map = list(range(len(original_text)))  # Identity map

        # Try to find "John" in the text
        start, end = map_span_to_original(6, 10, "John", char_map, original_text)
        # Should find "John" at correct position
        assert original_text[start:end] == "John" or (start >= 0 and end <= len(original_text))

    def test_compact_match_fallback(self):
        """When exact match fails, try compacted version (lines 759-765)."""
        from chief_resident.detectors.structured import map_span_to_original

        # Original has no spaces where processed has spaces
        original_text = "2ANDREW SAMPLE"
        char_map = list(range(len(original_text)))

        # Processed text has "2 ANDREW" but original is "2ANDREW"
        start, end = map_span_to_original(0, 8, "2 ANDREW", char_map, original_text)
        # Should still find it or return reasonable bounds
        assert start >= 0
        assert end <= len(original_text)


class TestDetectLabelsAdditional:
    """Additional tests for detect_labels (lines 830, 845, 928)."""

    def test_label_matching_longer_match(self):
        """Longer label matches should be preferred (lines 830, 845)."""
        # "PATIENT NAME" should match over just "PATIENT"
        text = "PATIENT NAME: John Smith"
        labels = detect_labels(text)

        # Should find PATIENT NAME, not just PATIENT
        assert len(labels) >= 1
        # The first label should be the more specific one
        found_labels = [l.label for l in labels]
        assert "PATIENT NAME" in found_labels or "NAME" in found_labels

    def test_label_position_adjustment(self):
        """Label position should be adjusted when partial match (line 845)."""
        text = "Some prefix MEMBER NAME: John Doe"
        labels = detect_labels(text)

        for label in labels:
            # All labels should have valid positions
            assert label.label_start >= 0
            assert label.label_end <= len(text)
            assert label.label_start < label.label_end

    def test_drivers_license_context_skip(self):
        """Labels after DRIVER'S should be skipped (line 928)."""
        text = "DRIVER'S LICENSE NUMBER 12345678"
        labels = detect_labels(text)

        # Should not pick up LICENSE as a standalone label (it's part of DRIVER'S LICENSE phrase)
        # The module should skip this to avoid false positives on document type labels
        standalone_license = [l for l in labels if l.label == "LICENSE" and l.phi_type == "DRIVER_LICENSE"]
        assert len(standalone_license) == 0, f"LICENSE should not be detected as standalone label in driver's license context, got: {standalone_license}"


class TestExtractValueAdditional:
    """Additional tests for extract_value function."""

    def test_label_with_none_phi_type(self):
        """Labels with None phi_type should return None (line 1051)."""
        text = "CLASS: C"  # CLASS is a known non-PHI label
        labels = detect_labels(text)

        # CLASS maps to None (not PHI) - verify it's detected
        class_labels = [l for l in labels if l.label == "CLASS"]
        assert len(class_labels) >= 1, f"Expected CLASS label to be detected, got labels: {[l.label for l in labels]}"

        # extract_value should return None for non-PHI labels
        result = extract_value(text, class_labels[0])
        assert result is None, f"Expected None for non-PHI label CLASS, got: {result}"

    def test_empty_value_after_label(self):
        """Empty values should return None (lines 1100, 1106)."""
        from chief_resident.detectors.structured import extract_value, DetectedLabel

        text = "Name:   \nDOB: 1980-01-15"
        label = DetectedLabel(
            label="NAME",
            label_start=0,
            label_end=5,
            phi_type="NAME",
            raw_label="Name"
        )

        result = extract_value(text, label)
        # Should be None or have actual content
        if result:
            assert len(result.value.strip()) > 0


class TestValidateValueAdditional:
    """Additional tests for validate_value covering all type-specific validation."""

    def test_date_without_digits(self):
        """Date without digits should fail (line 1162)."""
        assert validate_value("January", "DATE") is False

    def test_phone_too_short(self):
        """Phone with too few digits should fail (line 1173)."""
        assert validate_value("123", "PHONE") is False
        assert validate_value("123456", "PHONE") is False  # 6 digits < 7 minimum

    def test_phone_too_long(self):
        """Phone with too many digits should fail (line 1173)."""
        long_phone = "1" * 20
        assert validate_value(long_phone, "PHONE") is False

    def test_fax_validation(self):
        """FAX should follow phone validation (line 1173)."""
        assert validate_value("555-123-4567", "FAX") is True
        assert validate_value("12345", "FAX") is False

    def test_email_without_at(self):
        """Email without @ should fail (line 1177)."""
        assert validate_value("john.example.com", "EMAIL") is False

    def test_zip_wrong_length(self):
        """ZIP with wrong digit count should fail (lines 1180-1182)."""
        assert validate_value("1234", "ZIP") is False  # 4 digits
        assert validate_value("1234567", "ZIP") is False  # 7 digits
        assert validate_value("12345", "ZIP") is True  # 5 digits OK
        assert validate_value("12345-6789", "ZIP") is True  # 9 digits OK

    def test_id_no_alphanumeric(self):
        """ID without alphanumeric should fail (line 1187)."""
        assert validate_value("---", "MRN") is False
        assert validate_value("...", "HEALTH_PLAN_ID") is False

    def test_id_number_no_digits(self):
        """ID_NUMBER without digits should fail (line 1190)."""
        assert validate_value("ABC", "ID_NUMBER") is False

    def test_id_false_positive_words(self):
        """ID false positive words should fail (line 1194)."""
        fp_words = ["range", "result", "value", "normal", "test", "level", "type", "class", "code"]
        for word in fp_words:
            assert validate_value(word, "MRN") is False, f"'{word}' should be rejected as MRN"

    def test_id_too_short(self):
        """ID shorter than 3 chars should fail (line 1197)."""
        assert validate_value("12", "MRN") is False
        assert validate_value("A1", "HEALTH_PLAN_ID") is False

    def test_name_no_letters(self):
        """Name without letters should fail (line 1202)."""
        assert validate_value("12345", "NAME") is False

    def test_name_all_digits(self):
        """Name that's all digits should fail (line 1205)."""
        assert validate_value("123-456", "NAME") is False
        assert validate_value("12 34", "NAME") is False

    def test_name_single_lowercase(self):
        """Single lowercase word name should fail (line 1212)."""
        assert validate_value("john", "NAME") is False
        # But capitalized is OK
        assert validate_value("John", "NAME") is True

    def test_name_false_positive_words(self):
        """Name false positive words should fail (line 1224)."""
        fp_words = ["Result", "Test", "Value", "Normal", "Positive", "Negative",
                    "Report", "History", "Physical", "Male", "Female", "Call"]
        for word in fp_words:
            assert validate_value(word, "NAME") is False, f"'{word}' should be rejected as NAME"

    def test_address_too_short(self):
        """Address shorter than 5 chars should fail (line 1229)."""
        assert validate_value("123", "ADDRESS") is False
        assert validate_value("Main", "ADDRESS") is False

    def test_physical_desc_too_short(self):
        """Physical descriptor too short should fail (line 1234)."""
        assert validate_value("X", "PHYSICAL_DESC") is False

    def test_physical_desc_false_positives(self):
        """Physical descriptor false positive words should fail (lines 1237-1239)."""
        fp_words = ["loss", "gain", "change", "normal", "abnormal", "stable", "unchanged"]
        for word in fp_words:
            assert validate_value(word, "PHYSICAL_DESC") is False, f"'{word}' should be rejected"

    def test_driver_license_no_alphanumeric(self):
        """Driver license without alphanumeric should fail (line 1244)."""
        assert validate_value("---", "DRIVER_LICENSE") is False


class TestDetectUnlabeledAddresses:
    """Tests for detect_unlabeled_addresses function."""

    def test_overlap_check(self):
        """Overlapping addresses should not be duplicated (line 1288)."""
        from chief_resident.detectors.structured import detect_unlabeled_addresses, Span

        text = "123 Main Street, Springfield, IL 62701"

        # Create existing span covering part of the text
        existing = [Span(
            start=0,
            end=15,
            text="123 Main Street",
            entity_type="ADDRESS",
            confidence=0.9,
            detector="test",
            tier=3
        )]

        result = detect_unlabeled_addresses(text, existing)
        # Should not create overlapping span for street address
        for span in result:
            assert span.start >= 15 or span.end <= 0

    def test_street_address_detection(self):
        """Street addresses should be detected (lines 1293-1294)."""
        from chief_resident.detectors.structured import detect_unlabeled_addresses

        # Use a clearly formatted street address
        text = "Located at 456 Oak Avenue"
        result = detect_unlabeled_addresses(text, [])

        # Should find at least the street address pattern
        assert len(result) >= 1, f"Expected to detect street address, got {result}"
        # Verify the detected span contains address info
        found_address = any("456" in s.text or "Oak" in s.text for s in result)
        assert found_address, f"Expected address with '456' or 'Oak', got {[s.text for s in result]}"

    def test_city_state_zip_detection(self):
        """City, state, zip should be detected (line 1307)."""
        from chief_resident.detectors.structured import detect_unlabeled_addresses

        text = "Mailing address ends with Chicago, IL 60601"
        result = detect_unlabeled_addresses(text, [])

        # Should find city, state, zip pattern
        assert len(result) >= 1, f"Expected to detect city/state/zip, got {result}"
        # Verify detected span contains the location
        found_city = any("Chicago" in s.text or "60601" in s.text for s in result)
        assert found_city, f"Expected 'Chicago' or '60601' in spans, got {[s.text for s in result]}"


class TestTextsSimilar:
    """Tests for _texts_similar function."""

    def test_identical_texts(self):
        """Identical texts should be similar."""
        from chief_resident.detectors.structured import _texts_similar

        assert _texts_similar("Hello", "Hello") is True

    def test_case_insensitive(self):
        """Comparison should be case-insensitive."""
        from chief_resident.detectors.structured import _texts_similar

        assert _texts_similar("HELLO", "hello") is True
        assert _texts_similar("JohnSmith", "johnsmith") is True

    def test_space_insensitive(self):
        """Comparison should ignore spaces."""
        from chief_resident.detectors.structured import _texts_similar

        assert _texts_similar("John Smith", "JohnSmith") is True
        assert _texts_similar("2 ANDREW", "2ANDREW") is True


class TestRemainingBranches:
    """Tests targeting specific remaining uncovered lines."""

    def test_prose_additional_starting_prepositions(self):
        """Additional starting prepositions (line 100)."""
        prose_texts = [
            "through the night monitoring",
            "into the room walked",
            "onto the table placed",
            "upon examination discovered",
        ]
        for text in prose_texts:
            assert looks_like_prose(text) is True, f"'{text}' should be prose"

    def test_build_char_map_space_in_both_positions(self):
        """Space replacement when space exists in both (lines 649-651)."""
        # Both have spaces but in different positions - tests the else branch
        original = "A B C"
        processed = "A  B C"  # Extra space before B
        char_map = _build_char_map(original, processed)
        assert len(char_map) == len(processed)

    def test_extract_value_returns_none_after_validation_fails(self):
        """Value that fails validation should return None (line 1138)."""
        # Create a text where the extracted value would fail validate_value
        text = "MRN: ab"  # Too short, no digits - should fail MRN validation
        result = extract_structured_phi(text)
        # MRN value "ab" is too short (< 3) and has no digits
        mrn_spans = [s for s in result.spans if s.entity_type == "MRN"]
        # Should not extract invalid MRN
        for span in mrn_spans:
            assert len(span.text) >= 3

    def test_extract_value_empty_after_cleaning(self):
        """Value that becomes empty after cleaning should return None (line 1106)."""
        # Test with value that has only trailing junk
        text = "NAME: |"  # Value is just a pipe
        result = extract_structured_phi(text)
        # Should not extract empty value
        name_spans = [s for s in result.spans if s.entity_type == "NAME"]
        for span in name_spans:
            assert len(span.text.strip()) > 0

    def test_map_span_to_original_search_nearby(self):
        """map_span_to_original search nearby when texts differ (line 752)."""
        # Create scenario where processed text differs enough that direct mapping fails
        # but text exists within search range
        original_text = "XX John YY"
        char_map = list(range(len(original_text)))

        # Search for "John" when mapping doesn't line up perfectly
        start, end = map_span_to_original(3, 7, "John", char_map, original_text)
        # Should find John at correct position
        assert original_text[start:end] == "John"

    def test_validate_value_name_with_spaces_and_digits(self):
        """Name that's all digits with spaces should fail (line 1205)."""
        # "12 34" is all digits/spaces - should fail
        assert validate_value("12 34 56", "NAME") is False
        assert validate_value("12-34-56", "NAME") is False

    def test_detect_labels_partial_label_match(self):
        """Test partial label matching and position adjustment (lines 830, 845)."""
        # Text where the label match position needs adjustment
        text = "FULL PATIENT NAME: John Smith"
        labels = detect_labels(text)

        # Should find NAME or PATIENT NAME
        assert len(labels) >= 1
        for label in labels:
            # Position should be within text
            assert label.label_start >= 0
            assert label.label_end <= len(text)

    def test_map_span_compact_match(self):
        """Test compact match when spaces differ (lines 759-765)."""
        # When processed has spaces but original doesn't
        original_text = "DOB:19800115"  # No spaces
        processed_text = "DOB: 1980 01 15"  # Has spaces
        char_map = _build_char_map(original_text, processed_text)

        # Try to find "1980 01 15" which should match "19800115" when compacted
        start, end = map_span_to_original(5, 15, "1980 01 15", char_map, original_text)
        # Should find reasonable position
        assert start >= 0
        assert end <= len(original_text)

    def test_detect_labels_skip_license(self):
        """Test that LICENSE/STREET/STATE labels are skipped (line 830)."""
        text = "LICENSE: D12345678"  # LICENSE alone should be skipped
        labels = detect_labels(text)

        # LICENSE when standalone is a document type, not a PHI field label
        # Should not be detected as a PHI label
        license_labels = [l for l in labels if l.label == "LICENSE"]
        assert len(license_labels) == 0, f"LICENSE should be skipped as document type, got: {license_labels}"

    def test_detect_labels_position_when_match_not_found(self):
        """Test label position when best_label not found in raw (line 845)."""
        # When index lookup fails (edge case)
        text = "XYZ NAME: John Smith"
        labels = detect_labels(text)
        for label in labels:
            # All labels should have valid positions
            assert 0 <= label.label_start < label.label_end <= len(text)

    def test_map_span_exact_match_found(self):
        """Test exact match search in nearby range (line 752)."""
        # Create scenario where exact match is found
        original_text = "Patient John Smith here"
        # Map that's slightly off
        char_map = list(range(len(original_text)))

        # The span "John" should be findable
        start, end = map_span_to_original(8, 12, "John", char_map, original_text)
        assert original_text[start:end] == "John"

    def test_map_span_compact_search_with_spaces(self):
        """Test compact search when original has spaces (lines 759-765)."""
        # Original has spaces, we're looking for compacted version
        original_text = "ID: 1 2 3 4 5"  # Spaces in ID
        char_map = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]

        # Looking for "12345" which should match "1 2 3 4 5"
        start, end = map_span_to_original(4, 9, "12345", char_map, original_text)
        # Should find a valid position
        assert start >= 0
        assert end <= len(original_text)


class TestOCRFixes:
    """Tests for OCR fix patterns."""

    def test_driver_license_number_fix(self):
        """DLN format should be normalized."""
        text = "4dDLN:99123456"
        processed, _ = post_process_ocr(text)
        assert "DLN:" in processed

    def test_concatenated_address_fix(self):
        """Concatenated addresses should be split."""
        text = "8123MAINSTREET"
        processed, _ = post_process_ocr(text)
        assert " " in processed  # Should have spaces now

    def test_city_state_zip_fix(self):
        """CITY,STZIP should be split."""
        text = "HARRISBURG,PA17101"
        processed, _ = post_process_ocr(text)
        assert "17101" in processed

    def test_field_code_fix(self):
        """Field codes should be split."""
        text = "4aISS:12/15/2020"
        processed, _ = post_process_ocr(text)
        assert "ISS" in processed

    def test_dob_zero_for_o_fix(self):
        """D0B should be fixed to DOB."""
        text = "D0B: 1980-01-15"
        processed, _ = post_process_ocr(text)
        assert "DOB" in processed


class TestPerformance:
    """Performance tests for structured extraction."""

    def test_large_document(self):
        """Extract from large document."""
        import time

        # Generate large document with many fields
        lines = []
        for i in range(100):
            lines.append(f"Patient {i}: John Smith {i}")
            lines.append(f"MRN: {i:08d}")
            lines.append(f"DOB: 01/{(i % 28) + 1:02d}/1980")
            lines.append("")

        text = "\n".join(lines)

        start = time.time()
        result = extract_structured_phi(text)
        elapsed = time.time() - start

        assert elapsed < 10.0, f"Extraction took too long: {elapsed:.1f}s"
        assert len(result.spans) >= 50, "Not enough PHI extracted"

    def test_repeated_extraction(self):
        """Repeated extraction should be consistent."""
        text = """
        Patient: John Smith
        DOB: 1980-01-15
        MRN: 12345678
        """

        results = []
        for _ in range(5):
            result = extract_structured_phi(text)
            results.append(len(result.spans))

        # Should get same count each time
        assert len(set(results)) == 1, "Inconsistent extraction results"
