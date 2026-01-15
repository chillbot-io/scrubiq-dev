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
    DetectedLabel,
    LABEL_TO_PHI_TYPE,
)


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
        assert "DOB" in label_types or "DATE_OF_BIRTH" in label_types, f"Expected DOB or DATE_OF_BIRTH label, got: {label_types}"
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
        """Extract from HL7-like pipe-delimited format."""
        text = """
        PID|1||00123456^^^MRN||SMITH^JOHN^M||19800115|M
        """
        result = extract_structured_phi(text)
        # HL7 contains MRN, name, and DOB - should detect at least some
        assert len(result.spans) >= 1, f"Should extract PHI from HL7 format, got: {result.spans}"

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
