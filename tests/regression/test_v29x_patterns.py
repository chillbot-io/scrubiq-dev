"""
Regression Tests for v2.9.x Pattern Additions
=============================================

Tests for patterns added in v2.9.0-v2.9.3:
- Insurance ID patterns (BC-993812 format)
- SSN with full label (Social Security Number:)
- Driver's license patterns
- FAX patterns
- RX number patterns
- RX BIN/PCN with spaces

These tests ensure new patterns don't regress.
"""

import pytest


class TestInsuranceIDPatterns:
    """Tests for insurance ID pattern detection."""
    
    @pytest.mark.parametrize("text,expected_type", [
        ("Member ID: BC-993812", "MEMBER_ID"),
        ("Member ID: BVH-882391", "MEMBER_ID"),
        ("BC-993812", "HEALTH_PLAN_ID"),
        ("BVH-882391", "HEALTH_PLAN_ID"),
        ("Group Number: GRP-1029", "HEALTH_PLAN_ID"),
    ])
    def test_insurance_id_formats(self, pattern_detector, text, expected_type):
        """Insurance IDs with letter-hyphen-number format should be detected."""
        spans = pattern_detector.detect(text)
        
        # Find matching spans
        matching = [s for s in spans if expected_type in s.entity_type or 
                   s.entity_type in ["MEMBER_ID", "HEALTH_PLAN_ID"]]
        
        assert len(matching) >= 1, (
            f"Expected {expected_type} in '{text}', got: {[s.entity_type for s in spans]}"
        )
    
    def test_rx_bin_with_space(self, pattern_detector):
        """RX BIN with space should be detected."""
        text = "RX BIN: 610279"
        spans = pattern_detector.detect(text)
        pharmacy_spans = [s for s in spans if "PHARMACY" in s.entity_type]
        
        assert len(pharmacy_spans) >= 1, (
            f"Expected PHARMACY_ID for RX BIN, got: {[s.entity_type for s in spans]}"
        )
    
    def test_rx_pcn_with_space(self, pattern_detector):
        """RX PCN with space should be detected."""
        text = "RX PCN: RXPCN123"
        spans = pattern_detector.detect(text)
        pharmacy_spans = [s for s in spans if "PHARMACY" in s.entity_type]
        
        assert len(pharmacy_spans) >= 1, (
            f"Expected PHARMACY_ID for RX PCN, got: {[s.entity_type for s in spans]}"
        )


class TestSSNPatterns:
    """Tests for SSN pattern detection."""
    
    @pytest.mark.parametrize("text", [
        "SSN: 123-45-6789",
        "Social Security: 123-45-6789",
        "Social Security Number: 123-45-6789",
        "Social Security No: 123-45-6789",
        "SSN# 123-45-6789",
    ])
    def test_ssn_labeled_formats(self, pattern_detector, text):
        """SSN with various label formats should be detected."""
        spans = pattern_detector.detect(text)
        ssn_spans = [s for s in spans if s.entity_type == "SSN"]
        
        assert len(ssn_spans) >= 1, (
            f"Expected SSN in '{text}', got: {[s.entity_type for s in spans]}"
        )
        
        # Verify the actual SSN value was captured
        assert any("123" in s.text for s in ssn_spans), (
            f"SSN value not captured correctly: {[s.text for s in ssn_spans]}"
        )


class TestDriverLicensePatterns:
    """Tests for driver's license pattern detection."""
    
    @pytest.mark.parametrize("text,description", [
        ("DL: 12345678", "8-digit PA format"),
        ("Driver License: A1234567", "CA format letter+7"),
        ("DLN: A123456789012", "FL format letter+12"),
        ("License Number: AB12345", "general letter+digits"),
    ])
    def test_drivers_license_formats(self, pattern_detector, text, description):
        """Driver's license in various formats should be detected."""
        spans = pattern_detector.detect(text)
        dl_spans = [s for s in spans if "LICENSE" in s.entity_type or "DL" in s.entity_type]
        
        assert len(dl_spans) >= 1, (
            f"Expected DRIVER_LICENSE for {description} in '{text}', "
            f"got: {[s.entity_type for s in spans]}"
        )


class TestFAXPatterns:
    """Tests for FAX number pattern detection."""
    
    @pytest.mark.parametrize("text", [
        "Fax: (555) 123-4567",
        "FAX: 555-123-4567",
        "Fax Number: (555) 987-6543",
    ])
    def test_fax_formats(self, pattern_detector, text):
        """FAX numbers should be detected."""
        spans = pattern_detector.detect(text)
        fax_spans = [s for s in spans if "FAX" in s.entity_type or "PHONE" in s.entity_type]
        
        assert len(fax_spans) >= 1, (
            f"Expected FAX/PHONE in '{text}', got: {[s.entity_type for s in spans]}"
        )


class TestRXPatterns:
    """Tests for prescription number pattern detection."""
    
    @pytest.mark.parametrize("text", [
        "Rx: 12345678",
        "Rx# 87654321",
        "Prescription Number: RX123456",
    ])
    def test_rx_number_formats(self, pattern_detector, text):
        """Prescription numbers should be detected."""
        spans = pattern_detector.detect(text)
        
        # RX numbers might be detected as various ID types
        id_spans = [s for s in spans if any(t in s.entity_type for t in 
                   ["RX", "PRESCRIPTION", "ID", "MRN", "IDENTIFIER"])]
        
        assert len(id_spans) >= 1, (
            f"Expected RX/ID detection in '{text}', got: {[s.entity_type for s in spans]}"
        )


class TestIntegrationWithFullPipeline:
    """Integration tests using full redaction pipeline."""
    
    def test_insurance_card_redaction(self, chief_resident_unlocked):
        """Full insurance card content should be properly redacted."""
        text = """
        Blue Valley Health Insurance
        Member: John A. Smith
        Member ID: BC-993812
        Group: GRP-1029
        RX BIN: 610279
        RX PCN: RXPCN
        """
        
        result = chief_resident_unlocked.redact(text)
        
        # Should detect member name
        assert any("NAME" in s.entity_type for s in result.spans), (
            f"Expected NAME detection, got: {[s.entity_type for s in result.spans]}"
        )
        
        # Should detect at least one ID
        id_types = ["MEMBER", "HEALTH_PLAN", "PHARMACY"]
        assert any(any(t in s.entity_type for t in id_types) for s in result.spans), (
            f"Expected ID detection, got: {[s.entity_type for s in result.spans]}"
        )
    
    def test_clinical_note_with_ssn(self, chief_resident_unlocked):
        """Clinical note with SSN should be redacted."""
        text = """
        Patient: Jane Doe
        DOB: 03/15/1985
        Social Security Number: 123-45-6789
        Address: 123 Main St, Springfield, IL 62701
        """
        
        result = chief_resident_unlocked.redact(text)
        
        # Should detect SSN
        ssn_spans = [s for s in result.spans if s.entity_type == "SSN"]
        assert len(ssn_spans) >= 1, (
            f"Expected SSN detection, got: {[s.entity_type for s in result.spans]}"
        )
        
        # SSN should be redacted in output
        assert "123-45-6789" not in result.redacted, (
            "SSN should be redacted from output"
        )
