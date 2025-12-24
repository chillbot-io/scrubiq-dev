#!/usr/bin/env python3
"""
Chief Resident - Unit Test Suite
=================================

Tests pipeline components directly without requiring the HTTP API.
Fast feedback for development iteration.

Run:
    pytest tests/test_unit.py -v
    pytest tests/test_unit.py -v -k "pattern"
    pytest tests/test_unit.py -v -k "checksum"
"""

import pytest
import os
import sys
import re
import tempfile
from pathlib import Path
from typing import List, Tuple, Optional

# Set up environment before imports
os.environ.setdefault("CHIEF_RESIDENT_HOME", os.path.expanduser("~/.chief_resident"))


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture(scope="module")
def pattern_detector():
    """Create pattern detector instance."""
    from chief_resident.detectors.patterns import PatternDetector
    return PatternDetector()


@pytest.fixture(scope="module")
def checksum_detector():
    """Create checksum detector instance."""
    from chief_resident.detectors.checksum import ChecksumDetector
    return ChecksumDetector()


@pytest.fixture(scope="module")
def chief_resident():
    """Create ChiefResident instance with temp directory."""
    test_dir = tempfile.mkdtemp(prefix="cr_test_")
    os.environ["CHIEF_RESIDENT_HOME"] = test_dir
    
    from chief_resident.core import ChiefResident
    cr = ChiefResident(pin="123456")
    
    yield cr
    
    cr.close()
    # Cleanup
    import shutil
    try:
        shutil.rmtree(test_dir)
    except:
        pass


# =============================================================================
# PATTERN DETECTOR TESTS
# =============================================================================

class TestPatternDetector:
    """Test Tier 2 pattern-based detection."""
    
    def detect(self, pd, text: str) -> List[Tuple[str, str]]:
        """Return list of (text, type) tuples."""
        spans = pd.detect(text)
        return [(s.text, s.entity_type) for s in spans]
    
    def has_detection(self, pd, text: str, expected_text: str, expected_type: str) -> bool:
        """Check if expected detection exists."""
        spans = pd.detect(text)
        for s in spans:
            if s.text == expected_text and s.entity_type == expected_type:
                return True
        return False
    
    # --- Provider Names ---
    def test_dr_smith_proper(self, pattern_detector):
        """Should detect 'Dr. Smith' as NAME_PROVIDER."""
        assert self.has_detection(pattern_detector, "Dr. Smith prescribed medication", "Smith", "NAME_PROVIDER")
    
    def test_dr_smith_no_period(self, pattern_detector):
        """Should detect 'Dr Smith' (no period) as NAME_PROVIDER."""
        assert self.has_detection(pattern_detector, "Dr Smith prescribed medication", "Smith", "NAME_PROVIDER")
    
    def test_doctor_johnson(self, pattern_detector):
        """Should detect 'Doctor Johnson' as NAME_PROVIDER."""
        assert self.has_detection(pattern_detector, "Doctor Johnson saw the patient", "Johnson", "NAME_PROVIDER")
    
    # --- Patient Names ---
    def test_mr_jones(self, pattern_detector):
        """Should detect 'Mr. Jones' as NAME_PATIENT."""
        assert self.has_detection(pattern_detector, "Mr. Jones arrived at 9am", "Jones", "NAME_PATIENT")
    
    def test_mrs_williams(self, pattern_detector):
        """Should detect 'Mrs. Williams' as NAME_PATIENT."""
        assert self.has_detection(pattern_detector, "Mrs. Williams reported pain", "Williams", "NAME_PATIENT")
    
    def test_labeled_patient(self, pattern_detector):
        """Should detect 'Patient: John Doe' as NAME_PATIENT."""
        assert self.has_detection(pattern_detector, "Patient: John Doe", "John Doe", "NAME_PATIENT")
    
    # --- Phone Numbers ---
    def test_phone_parentheses(self, pattern_detector):
        """Should detect phone with parentheses format."""
        assert self.has_detection(pattern_detector, "Call (555) 123-4567", "(555) 123-4567", "PHONE")
    
    def test_phone_dashes(self, pattern_detector):
        """Should detect phone with dashes format."""
        assert self.has_detection(pattern_detector, "Call 555-123-4567", "555-123-4567", "PHONE")
    
    def test_phone_labeled(self, pattern_detector):
        """Should detect labeled phone."""
        assert self.has_detection(pattern_detector, "Phone: 5551234567", "5551234567", "PHONE")
    
    # --- Email ---
    def test_email(self, pattern_detector):
        """Should detect email address."""
        assert self.has_detection(pattern_detector, "Contact john.doe@hospital.org", "john.doe@hospital.org", "EMAIL")
    
    # --- SSN ---
    def test_ssn_labeled(self, pattern_detector):
        """Should detect labeled SSN."""
        assert self.has_detection(pattern_detector, "SSN: 123-45-6789", "123-45-6789", "SSN")
    
    def test_ssn_spaced(self, pattern_detector):
        """Should detect SSN with spaces."""
        assert self.has_detection(pattern_detector, "SSN: 123 45 6789", "123 45 6789", "SSN")
    
    # --- Dates ---
    def test_dob(self, pattern_detector):
        """Should detect DOB."""
        assert self.has_detection(pattern_detector, "DOB: 01/15/1985", "01/15/1985", "DATE_DOB")
    
    def test_date_iso(self, pattern_detector):
        """Should detect ISO date format."""
        spans = pattern_detector.detect("Admitted: 2024-03-15")
        date_types = [s.entity_type for s in spans if "DATE" in s.entity_type]
        assert len(date_types) > 0, "Should detect ISO date"
    
    # --- MRN ---
    def test_mrn_labeled(self, pattern_detector):
        """Should detect labeled MRN."""
        spans = pattern_detector.detect("MRN: 12345678")
        mrn_spans = [s for s in spans if "MRN" in s.entity_type]
        assert len(mrn_spans) > 0 or any("12345678" in s.text for s in spans)


# =============================================================================
# CHECKSUM DETECTOR TESTS
# =============================================================================

class TestChecksumDetector:
    """Test Tier 3 checksum-validated detection."""
    
    # --- SSN Area Validation ---
    def test_ssn_valid_area(self, checksum_detector):
        """Valid SSN area codes should be detected."""
        # 078-05-1120 is the famous Woolworth SSN
        spans = checksum_detector.detect("SSN: 078-05-1120")
        ssn_spans = [s for s in spans if "SSN" in s.entity_type]
        assert len(ssn_spans) >= 1, "Valid SSN should be detected"
    
    def test_ssn_invalid_area_000(self, checksum_detector):
        """SSN with 000 area should NOT be valid."""
        spans = checksum_detector.detect("SSN: 000-12-3456")
        # Should not be detected as high-confidence SSN
        high_conf = [s for s in spans if s.confidence >= 0.99]
        assert len(high_conf) == 0, "000 area SSN should not be high confidence"
    
    def test_ssn_invalid_area_666(self, checksum_detector):
        """SSN with 666 area should NOT be valid."""
        spans = checksum_detector.detect("SSN: 666-12-3456")
        high_conf = [s for s in spans if s.confidence >= 0.99]
        assert len(high_conf) == 0, "666 area SSN should not be high confidence"
    
    # --- Credit Card (Luhn) ---
    def test_credit_card_valid_visa(self, checksum_detector):
        """Valid Visa card should be detected."""
        # 4111111111111111 is a standard test Visa number
        spans = checksum_detector.detect("Card: 4111111111111111")
        cc_spans = [s for s in spans if "CREDIT" in s.entity_type]
        assert len(cc_spans) >= 1, "Valid Visa should be detected"
    
    def test_credit_card_valid_mastercard(self, checksum_detector):
        """Valid Mastercard should be detected."""
        # 5500000000000004 is a standard test MC number
        spans = checksum_detector.detect("Card: 5500000000000004")
        cc_spans = [s for s in spans if "CREDIT" in s.entity_type]
        assert len(cc_spans) >= 1, "Valid Mastercard should be detected"
    
    def test_credit_card_invalid_luhn(self, checksum_detector):
        """Invalid Luhn should NOT be high confidence."""
        spans = checksum_detector.detect("Card: 4111111111111112")
        high_conf = [s for s in spans if "CREDIT" in s.entity_type and s.confidence >= 0.99]
        assert len(high_conf) == 0, "Invalid Luhn should not be high confidence"
    
    # --- NPI ---
    def test_npi_valid(self, checksum_detector):
        """Valid NPI should be detected."""
        # 1234567893 is a valid NPI (Luhn with 80840 prefix)
        spans = checksum_detector.detect("NPI: 1234567893")
        npi_spans = [s for s in spans if "NPI" in s.entity_type]
        assert len(npi_spans) >= 1, "Valid NPI should be detected"


# =============================================================================
# PIPELINE INTEGRATION TESTS
# =============================================================================

class TestPipelineIntegration:
    """Test full pipeline with ChiefResident."""
    
    def test_basic_redaction(self, chief_resident):
        """Basic redaction should work."""
        result = chief_resident.redact("Patient John Smith has SSN 123-45-6789.")
        
        assert result.redacted is not None
        assert "John Smith" not in result.redacted
        assert len(result.spans) >= 2  # At least name and SSN
    
    def test_roundtrip_restoration(self, chief_resident):
        """Redact → restore should return original."""
        from chief_resident.types import PrivacyMode
        
        original = "Patient Jane Doe called from (555) 123-4567."
        
        redact_result = chief_resident.redact(original)
        restore_result = chief_resident.restore(redact_result.redacted, mode=PrivacyMode.RESEARCH)
        
        assert restore_result.restored == original, \
            f"Round-trip failed: {original} -> {redact_result.redacted} -> {restore_result.restored}"
    
    def test_same_phi_same_token(self, chief_resident):
        """Same PHI value should get same token."""
        text = "John Smith arrived. John Smith was examined. John Smith left."
        
        result = chief_resident.redact(text)
        
        # Count unique tokens for "John Smith"
        tokens = re.findall(r'\[(PATIENT|NAME)_\d+\]', result.redacted)
        unique_tokens = set(tokens)
        
        assert len(unique_tokens) == 1, f"Same PHI got different tokens: {tokens}"
        assert len(tokens) == 3, f"Expected 3 occurrences, got {len(tokens)}"
    
    def test_empty_input(self, chief_resident):
        """Empty input should return empty without error."""
        result = chief_resident.redact("")
        
        assert result.redacted == ""
        assert result.spans == []
    
    def test_whitespace_preserved(self, chief_resident):
        """Whitespace should be preserved."""
        from chief_resident.types import PrivacyMode
        
        original = "Patient:   John Smith\n\nSSN:\t123-45-6789"
        
        redact_result = chief_resident.redact(original)
        restore_result = chief_resident.restore(redact_result.redacted, mode=PrivacyMode.RESEARCH)
        
        assert restore_result.restored == original, "Whitespace not preserved"


# =============================================================================
# TYPE NORMALIZATION TESTS
# =============================================================================

class TestTypeNormalization:
    """Test entity type normalization."""
    
    def test_normalize_imports(self):
        """Type normalization should be importable."""
        from chief_resident.pipeline.normalizer import TYPE_NORMALIZE
        assert "PERSON" in TYPE_NORMALIZE
        assert TYPE_NORMALIZE["PERSON"] == "NAME"
    
    def test_normalize_person_to_name(self):
        """PERSON should normalize to NAME."""
        from chief_resident.pipeline.normalizer import TYPE_NORMALIZE
        assert TYPE_NORMALIZE.get("PERSON") == "NAME"
    
    def test_normalize_us_ssn(self):
        """US_SSN should normalize to SSN."""
        from chief_resident.pipeline.normalizer import TYPE_NORMALIZE
        assert TYPE_NORMALIZE.get("US_SSN") == "SSN"


# =============================================================================
# SAFE HARBOR TESTS
# =============================================================================

class TestSafeHarbor:
    """Test HIPAA Safe Harbor transformations."""
    
    def test_age_over_89(self):
        """Ages over 89 should become 90+."""
        from chief_resident.pipeline.safe_harbor import apply_safe_harbor_age
        
        assert apply_safe_harbor_age(90) == "90+"
        assert apply_safe_harbor_age(95) == "90+"
        assert apply_safe_harbor_age(100) == "90+"
    
    def test_age_under_90(self):
        """Ages under 90 should pass through."""
        from chief_resident.pipeline.safe_harbor import apply_safe_harbor_age
        
        assert apply_safe_harbor_age(89) == "89"
        assert apply_safe_harbor_age(45) == "45"
        assert apply_safe_harbor_age(1) == "1"
    
    def test_zip_truncation(self):
        """ZIP codes should be truncated to 3 digits."""
        from chief_resident.pipeline.safe_harbor import apply_safe_harbor_zip
        
        result = apply_safe_harbor_zip("83646")
        assert len(result) == 3 or result == "000"
    
    def test_zip_small_population(self):
        """Small population ZIPs should become 000."""
        from chief_resident.pipeline.safe_harbor import apply_safe_harbor_zip
        
        # These are known small-population prefixes per HIPAA
        small_pop_zips = ["036", "059", "063", "102", "203", "556", "692", "790", "821", "823", "830", "831", "878", "879", "884", "890", "893"]
        
        for prefix in small_pop_zips[:3]:  # Test a few
            result = apply_safe_harbor_zip(f"{prefix}00")
            assert result == "000", f"Small population ZIP {prefix} should become 000"


# =============================================================================
# EDGE CASES
# =============================================================================

class TestEdgeCases:
    """Test edge cases and potential crash scenarios."""
    
    def test_unicode_handling(self, chief_resident):
        """Unicode should not crash."""
        test_cases = [
            "Patient: José García",
            "Patient: 日本語",
            "Patient: Müller",
            "Patient: 🏥 emoji",
        ]
        
        for text in test_cases:
            try:
                result = chief_resident.redact(text)
                assert result.redacted is not None
            except Exception as e:
                pytest.fail(f"Unicode crashed: {repr(text)} - {e}")
    
    def test_very_long_input(self, chief_resident):
        """Very long input should complete without timeout."""
        import time
        
        # Generate ~10KB of text
        long_text = "Patient John Smith. " * 500
        
        start = time.time()
        result = chief_resident.redact(long_text)
        elapsed = time.time() - start
        
        assert result.redacted is not None
        assert elapsed < 30, f"Long input took {elapsed:.1f}s (>30s limit)"
    
    def test_special_characters(self, chief_resident):
        """Special characters should not crash."""
        test_cases = [
            "Patient: O'Brien",
            "Patient: Smith-Jones",
            'Patient: "Quoted Name"',
            "SSN: 123-45-6789; Phone: (555) 123-4567",
        ]
        
        for text in test_cases:
            try:
                result = chief_resident.redact(text)
                assert result.redacted is not None
            except Exception as e:
                pytest.fail(f"Special chars crashed: {repr(text)} - {e}")
    
    def test_sql_injection_safe(self, chief_resident):
        """SQL injection attempts should not crash or corrupt."""
        payloads = [
            "Patient: '; DROP TABLE tokens;--",
            "SSN: 123-45-6789'; DELETE FROM messages;--",
            'Patient: " OR 1=1;--',
        ]
        
        for payload in payloads:
            result = chief_resident.redact(payload)
            assert result.redacted is not None, f"SQL injection crashed: {payload}"


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
