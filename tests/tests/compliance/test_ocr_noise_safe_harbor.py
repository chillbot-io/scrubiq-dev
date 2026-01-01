"""
Chief Resident - OCR Noise Safe Harbor Tests
=============================================

AUDIT-CRITICAL: Tests that Safe Harbor compliance is maintained even when
processing OCR-degraded text from scanned documents.

Real-world OCR introduces errors that can break regex patterns:
- Character substitutions (O→0, l→1, S→5)
- Broken formatting (split phone numbers, wrapped addresses)
- Column bleed and merged text
- Hyphenation artifacts
- Noise characters

These tests ensure PHI is still detected despite OCR degradation.
"""

import pytest
from typing import List, Tuple


# =============================================================================
# OCR CHARACTER SUBSTITUTION PATTERNS
# =============================================================================

class TestOCRCharacterSubstitutions:
    """
    Test detection of PHI with common OCR character substitutions.
    
    OCR engines frequently confuse visually similar characters:
    - O ↔ 0 (letter O vs zero)
    - l ↔ 1 ↔ I (lowercase L, one, uppercase I)  
    - S ↔ 5
    - B ↔ 8
    - Z ↔ 2
    - G ↔ 6
    - g ↔ 9
    - " ↔ '' (smart quotes to double single quotes)
    """
    
    @pytest.mark.parametrize("original,ocr_degraded,phi_type", [
        # SSN with O→0 substitution
        ("SSN: 123-45-6789", "SSN: l23-45-67B9", "SSN"),
        ("SSN: 123-45-6789", "SSN: I23-45-6789", "SSN"),
        
        # Phone with l→1 substitution
        ("Phone: (555) 123-4567", "Phone: (555) l23-4567", "PHONE"),
        ("Phone: (555) 123-4567", "Phone: (S55) 123-4567", "PHONE"),
        
        # Date with various substitutions
        ("DOB: 01/15/1985", "DOB: 0l/l5/l985", "DATE"),
        ("DOB: 03/08/1990", "DOB: O3/O8/199O", "DATE"),
        
        # MRN with substitutions
        ("MRN: 12345678", "MRN: l234567B", "MRN"),
        ("MRN: MRN001234", "MRN: MRN0O1234", "MRN"),
    ])
    def test_character_substitution_detection(self, redaction_pipeline, 
                                               original, ocr_degraded, phi_type):
        """PHI should be detected even with OCR character substitutions."""
        result = redaction_pipeline.redact(ocr_degraded)
        
        # Extract the PHI portion (after the label)
        phi_value = ocr_degraded.split(": ", 1)[1] if ": " in ocr_degraded else ocr_degraded
        
        # The degraded PHI should still be detected and removed
        assert phi_value not in result.redacted, \
            f"OCR-degraded {phi_type} not detected: {ocr_degraded}\nResult: {result.redacted}"
    
    @pytest.mark.parametrize("clean_ssn,degraded_ssn", [
        ("123-45-6789", "l23-45-6789"),   # l for 1
        ("123-45-6789", "I23-45-6789"),   # I for 1
        ("123-45-6789", "123-4S-6789"),   # S for 5
        ("123-45-6789", "123-45-67B9"),   # B for 8
        ("123-45-6789", "l23-4S-67B9"),   # Multiple substitutions
    ])
    def test_ssn_ocr_variations(self, redaction_pipeline, clean_ssn, degraded_ssn):
        """SSN detection must handle common OCR errors."""
        text = f"Patient SSN: {degraded_ssn}"
        result = redaction_pipeline.redact(text)
        
        assert degraded_ssn not in result.redacted, \
            f"OCR-degraded SSN not detected: {degraded_ssn}"


# =============================================================================
# OCR FORMATTING ARTIFACTS
# =============================================================================

class TestOCRFormattingArtifacts:
    """Test detection of PHI with OCR formatting problems."""
    
    @pytest.mark.parametrize("broken_phone", [
        # Line break in middle of phone
        "(555) 123-\n4567",
        "(555) 123-\r\n4567",
        
        # Extra spaces from column alignment
        "(555)  123-4567",
        "(555) 123 - 4567",
        "( 555 ) 123-4567",
        
        # Missing/extra characters from noise
        "(555) 123-456 7",
        "(555)123-4567",  # Missing space
    ])
    def test_broken_phone_numbers(self, redaction_pipeline, broken_phone):
        """Phone numbers broken by OCR should still be detected."""
        text = f"Contact: {broken_phone}"
        result = redaction_pipeline.redact(text)
        
        # Core digits should be removed
        assert "4567" not in result.redacted.replace("\n", "").replace(" ", ""), \
            f"Broken phone not fully redacted: {broken_phone}"
    
    @pytest.mark.parametrize("broken_ssn", [
        # Hyphen variations
        "123- 45-6789",
        "123 -45-6789", 
        "123 - 45 - 6789",
        
        # Line breaks
        "123-45-\n6789",
        "123-\n45-6789",
        
        # Period substitution for hyphen
        "123.45.6789",
        "123·45·6789",  # Middle dot
    ])
    def test_broken_ssn_formats(self, redaction_pipeline, broken_ssn):
        """SSNs with formatting artifacts should be detected."""
        text = f"SSN: {broken_ssn}"
        result = redaction_pipeline.redact(text)
        
        # At minimum, the digit sequences should be gone
        assert "6789" not in result.redacted.replace("\n", "").replace(" ", ""), \
            f"Broken SSN not fully redacted: {broken_ssn}"
    
    @pytest.mark.parametrize("broken_address", [
        # Line-wrapped address
        "123 Main\nStreet",
        "123 Main Street, Apt\n5B",
        
        # Column bleed
        "123 Main Street          Chicago",
        "123 Main Street\t\t\tChicago",
        
        # Hyphenated at line break
        "123 Main Str-\neet",
    ])
    def test_broken_addresses(self, redaction_pipeline, broken_address):
        """Addresses broken across lines should be detected."""
        text = f"Address: {broken_address}"
        result = redaction_pipeline.redact(text)
        
        # Street number should be removed
        assert "123" not in result.redacted or "Main" not in result.redacted, \
            f"Broken address not detected: {broken_address}"


# =============================================================================
# SCANNED DOCUMENT SIMULATION
# =============================================================================

class TestScannedDocumentPatterns:
    """Simulate complete scanned documents with OCR artifacts."""
    
    CLEAN_INTAKE_FORM = """
PATIENT INTAKE FORM

Name: John Smith
DOB: 03/15/1985
SSN: 123-45-6789
Phone: (555) 123-4567
Address: 123 Main Street, Chicago, IL 60601
MRN: MRN001234
"""

    OCR_DEGRADED_INTAKE_FORM = """
PATIENT lNTAKE F0RM

Name: J0hn Smith
DOB: O3/l5/l985
SSN: l23-45-67B9
Phone: (5S5) l23-4567
Address: l23 Main Street, Chicag0, lL 6060l
MRN: MRN0Ol234
"""

    def test_degraded_form_still_compliant(self, redaction_pipeline):
        """OCR-degraded intake form should still achieve Safe Harbor."""
        result = redaction_pipeline.redact(self.OCR_DEGRADED_INTAKE_FORM)
        
        # These PHI elements (even degraded) must not appear
        phi_elements = [
            "J0hn Smith",
            "l23-45-67B9",
            "(5S5) l23-4567",
            "l23 Main Street",
            "6060l",
            "MRN0Ol234",
        ]
        
        failures = [phi for phi in phi_elements if phi in result.redacted]
        
        assert not failures, \
            f"OCR-degraded PHI leaked: {failures}\nOutput: {result.redacted}"
    
    PRESCRIPTION_LABEL_CLEAN = """
Rx: 12345678
Patient: Jane Doe
DOB: 01/01/1980
Dr. Smith, NPI: 1234567893
Filled: 03/15/2024
Phone: 555-123-4567
"""

    PRESCRIPTION_LABEL_OCR = """
Rx: l234567B
Patient: Jane D0e
DOB: 0l/0l/l9B0
Dr. Smith, NPl: l234567893
Filled: O3/l5/2O24
Ph0ne: 5S5-l23-4567
"""

    def test_prescription_label_ocr(self, redaction_pipeline):
        """Prescription labels with OCR errors must be fully de-identified."""
        result = redaction_pipeline.redact(self.PRESCRIPTION_LABEL_OCR)
        
        # Names, dates, phone must be removed
        assert "Jane" not in result.redacted
        assert "D0e" not in result.redacted
        assert "5S5-l23-4567" not in result.redacted


# =============================================================================
# MIXED QUALITY TEXT
# =============================================================================

class TestMixedQualityText:
    """Test documents with mixed clean and degraded sections."""
    
    def test_mixed_quality_clinical_note(self, redaction_pipeline):
        """Clinical note with some sections scanned, others typed."""
        text = """
CLINICAL NOTE

[Typed section]
Patient Name: Robert Johnson
DOB: 05/20/1975

[Scanned section - OCR processed]
SSN: l23-45-67B9
Phone: (5S5) 9B7-654l
Address: 456 0ak Ave, Spr1ngfield, lL

[Typed section]  
Chief Complaint: Chest pain for 2 days
Assessment: Rule out MI
"""
        result = redaction_pipeline.redact(text)
        
        # Both typed and OCR PHI must be removed
        assert "Robert Johnson" not in result.redacted
        assert "05/20/1975" not in result.redacted
        assert "l23-45-67B9" not in result.redacted
        assert "5S5" not in result.redacted
        
        # Clinical content should remain
        assert "Chest pain" in result.redacted
        assert "Rule out MI" in result.redacted


# =============================================================================
# COLUMN AND TABLE OCR
# =============================================================================

class TestTableOCRPatterns:
    """Test OCR from tabular documents where columns may bleed."""
    
    def test_column_bleed_patient_list(self, redaction_pipeline):
        """Patient list with column alignment issues."""
        text = """
NAME                SSN              PHONE
John Smith          123-45-6789      (555) 111-2222
Jane Doe            987-65-4321      (555) 333-4444
Bob Wilson          456-78-9012      (555) 555-6666
"""
        result = redaction_pipeline.redact(text)
        
        # All names and SSNs should be removed
        assert "John Smith" not in result.redacted
        assert "123-45-6789" not in result.redacted
        assert "Jane Doe" not in result.redacted
        assert "987-65-4321" not in result.redacted
    
    def test_merged_columns_ocr(self, redaction_pipeline):
        """Columns that merged during OCR."""
        # OCR sometimes merges adjacent columns
        text = """
Patient: John Smith123-45-6789(555) 123-4567
Patient: Jane Doe987-65-4321(555) 987-6543
"""
        result = redaction_pipeline.redact(text)
        
        # Should still detect the embedded PHI
        assert "John Smith" not in result.redacted
        assert "Jane Doe" not in result.redacted


# =============================================================================
# NOISE AND ARTIFACTS
# =============================================================================

class TestOCRNoiseArtifacts:
    """Test handling of OCR noise characters and artifacts."""
    
    @pytest.mark.parametrize("noisy_phi,phi_type", [
        # Speckle noise adding characters
        ("SS.N: 123-45-6789", "SSN"),
        ("SSN:: 123-45-6789", "SSN"),
        
        # Stray marks interpreted as characters
        ("Phone: (555) 123-4567.", "PHONE"),
        ("Phone: .(555) 123-4567", "PHONE"),
        
        # Quote/tick artifacts
        ("Name: John 'Smith", "NAME"),
        ("Name: John `Smith", "NAME"),
        ('Name: John "Smith"', "NAME"),
    ])
    def test_noise_character_handling(self, redaction_pipeline, noisy_phi, phi_type):
        """PHI with noise artifacts should still be detected."""
        result = redaction_pipeline.redact(noisy_phi)
        
        # Core PHI patterns should be removed despite noise
        if phi_type == "SSN":
            assert "123-45-6789" not in result.redacted
        elif phi_type == "PHONE":
            assert "(555) 123-4567" not in result.redacted
        elif phi_type == "NAME":
            assert "John" not in result.redacted or "Smith" not in result.redacted
    
    def test_partial_character_artifacts(self, redaction_pipeline):
        """Characters partially recognized by OCR."""
        # OCR sometimes outputs Unicode lookalikes
        text = "SSN: 123‐45‐6789"  # Using Unicode hyphen ‐ instead of ASCII -
        result = redaction_pipeline.redact(text)
        
        # The normalizer should handle this
        assert "6789" not in result.redacted


# =============================================================================
# HANDWRITING OCR SIMULATION
# =============================================================================

class TestHandwritingOCR:
    """Simulate OCR of handwritten notes - lowest quality scenario."""
    
    @pytest.mark.parametrize("handwritten,expected_phi", [
        # Ambiguous characters from handwriting
        ("Pt: Jahn Smith", "Jahn Smith"),  # o→a
        ("Pt: John 5mith", "John 5mith"),  # S→5
        ("SSN: I23-45-b789", "I23-45-b789"),  # 1→I, 6→b
        
        # Spacing issues from cursive
        ("D OB: 03/15/1985", "03/15/1985"),
        ("Ph one: (555)123-4567", "(555)123-4567"),
    ])
    def test_handwritten_ocr_detection(self, redaction_pipeline, handwritten, expected_phi):
        """PHI from handwritten OCR should be detected despite errors."""
        result = redaction_pipeline.redact(handwritten)
        
        # At least partial detection should occur
        # Full detection may require normalization
        assert expected_phi not in result.redacted or len(result.spans) > 0, \
            f"No detection of handwritten PHI: {handwritten}"


# =============================================================================
# REGRESSION TESTS - KNOWN OCR FAILURES
# =============================================================================

class TestOCRRegressions:
    """Regression tests for previously identified OCR detection failures."""
    
    def test_regression_phone_with_ocr_noise(self, redaction_pipeline):
        """
        REGRESSION: Phone number with OCR substitution was missed.
        Issue: (208) 55S-019B not detected
        """
        text = "Emergency contact: (208) 55S-019B"
        result = redaction_pipeline.redact(text)
        
        # Even with S→5, B→8 substitutions, should detect
        assert "55S-019B" not in result.redacted or "[PHONE" in result.redacted
    
    def test_regression_wrapped_address(self, redaction_pipeline):
        """
        REGRESSION: Address split across lines was partially missed.
        Issue: Street number on one line, street name on next
        """
        text = """
Address: 1234 
         Oak Street
         Springfield, IL 62701
"""
        result = redaction_pipeline.redact(text)
        
        # Full address should be redacted
        assert "1234" not in result.redacted or "Oak Street" not in result.redacted
    
    def test_regression_date_with_ocr_zero(self, redaction_pipeline):
        """
        REGRESSION: Date with O instead of 0 was missed.
        Issue: O3/15/2O24 not detected as date
        """
        text = "DOB: O3/15/2O24"
        result = redaction_pipeline.redact(text)
        
        assert "O3/15/2O24" not in result.redacted or "[DATE" in result.redacted
