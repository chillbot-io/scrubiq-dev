"""
Chief Resident Unit Tests
Run: pytest tests/test_unit.py -v
"""

import pytest
from pathlib import Path


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture(scope="module")
def chief_resident():
    """
    Create and unlock a ChiefResident instance for testing.
    Module-scoped to avoid database locking issues.
    """
    from chief_resident import ChiefResident
    
    cr = ChiefResident()
    result = cr.unlock("642864")  # User's working PIN
    
    if not result:
        pytest.skip("Could not unlock ChiefResident - check PIN or database")
    
    if not cr.is_unlocked:
        pytest.skip("ChiefResident.is_unlocked is False after unlock()")
    
    # Wait for models by joining the thread directly (not polling)
    if cr._detector_thread and cr._detector_thread.is_alive():
        cr._detector_thread.join(timeout=60)
    
    if not cr.is_models_ready():
        pytest.skip("Models did not load within 60 seconds")
    
    yield cr
    
    try:
        cr.lock()
    except Exception:
        pass  # Ignore lock errors during cleanup


@pytest.fixture
def pattern_detector():
    """Pattern detector instance."""
    from chief_resident.detectors.patterns import PatternDetector
    return PatternDetector()


@pytest.fixture
def checksum_detector():
    """Checksum detector instance."""
    from chief_resident.detectors.checksum import ChecksumDetector
    return ChecksumDetector()


# =============================================================================
# PATTERN DETECTOR TESTS (15 tests)
# =============================================================================

class TestPatternDetector:

    def test_ssn_dashed(self, pattern_detector):
        spans = pattern_detector.detect("SSN: 123-45-6789")
        assert any(s.entity_type == "SSN" for s in spans)

    def test_ssn_spaced(self, pattern_detector):
        spans = pattern_detector.detect("SSN 123 45 6789")
        assert any(s.entity_type == "SSN" for s in spans)

    def test_ssn_plain(self, pattern_detector):
        spans = pattern_detector.detect("SSN: 123456789")
        assert any(s.entity_type == "SSN" for s in spans)

    def test_phone_parens(self, pattern_detector):
        spans = pattern_detector.detect("Call (555) 123-4567")
        assert any(s.entity_type == "PHONE" for s in spans)

    def test_phone_dashed(self, pattern_detector):
        spans = pattern_detector.detect("Phone: 555-123-4567")
        assert any(s.entity_type == "PHONE" for s in spans)

    def test_phone_dots(self, pattern_detector):
        spans = pattern_detector.detect("555.123.4567")
        assert any(s.entity_type == "PHONE" for s in spans)

    def test_email(self, pattern_detector):
        spans = pattern_detector.detect("Email: john.doe@hospital.org")
        assert any(s.entity_type == "EMAIL" for s in spans)

    def test_date_mdy(self, pattern_detector):
        spans = pattern_detector.detect("DOB: 01/15/1985")
        assert any("DATE" in s.entity_type for s in spans)

    def test_date_iso(self, pattern_detector):
        spans = pattern_detector.detect("Date: 1985-01-15")
        assert any("DATE" in s.entity_type for s in spans)

    def test_mrn(self, pattern_detector):
        spans = pattern_detector.detect("MRN: 12345678")
        assert any(s.entity_type == "MRN" for s in spans)

    def test_ip_address(self, pattern_detector):
        spans = pattern_detector.detect("IP: 192.168.1.100")
        assert any(s.entity_type == "IP_ADDRESS" for s in spans)

    def test_patient_name_labeled(self, pattern_detector):
        spans = pattern_detector.detect("Patient: John Smith")
        assert any("NAME" in s.entity_type for s in spans)

    def test_dob_labeled(self, pattern_detector):
        spans = pattern_detector.detect("Date of Birth: 03/15/1990")
        assert any("DATE" in s.entity_type or "DOB" in s.entity_type for s in spans)

    def test_no_false_positive_random_numbers(self, pattern_detector):
        spans = pattern_detector.detect("The count is 42")
        ssn_spans = [s for s in spans if s.entity_type == "SSN"]
        assert len(ssn_spans) == 0

    def test_multiple_entities(self, pattern_detector):
        text = "Patient John Doe, SSN 123-45-6789, Phone (555) 123-4567"
        spans = pattern_detector.detect(text)
        types = {s.entity_type for s in spans}
        assert "SSN" in types
        assert "PHONE" in types


# =============================================================================
# CHECKSUM DETECTOR TESTS (7 tests)
# =============================================================================

class TestChecksumDetector:

    def test_credit_card_visa(self, checksum_detector):
        # Valid Luhn: 4111111111111111
        spans = checksum_detector.detect("Card: 4111111111111111")
        assert any(s.entity_type == "CREDIT_CARD" for s in spans)

    def test_credit_card_mastercard(self, checksum_detector):
        # Valid Luhn: 5500000000000004
        spans = checksum_detector.detect("MC: 5500000000000004")
        assert any(s.entity_type == "CREDIT_CARD" for s in spans)

    def test_credit_card_amex(self, checksum_detector):
        # Valid Luhn: 340000000000009
        spans = checksum_detector.detect("Amex: 340000000000009")
        assert any(s.entity_type == "CREDIT_CARD" for s in spans)

    def test_invalid_luhn_rejected(self, checksum_detector):
        # Invalid Luhn
        spans = checksum_detector.detect("Card: 4111111111111112")
        cc_spans = [s for s in spans if s.entity_type == "CREDIT_CARD"]
        assert len(cc_spans) == 0

    def test_npi_valid(self, checksum_detector):
        # Valid NPI: 1234567893
        spans = checksum_detector.detect("NPI: 1234567893")
        assert any(s.entity_type == "NPI" for s in spans)

    def test_npi_invalid_rejected(self, checksum_detector):
        # Invalid NPI checksum
        spans = checksum_detector.detect("NPI: 1234567890")
        npi_spans = [s for s in spans if s.entity_type == "NPI"]
        assert len(npi_spans) == 0

    def test_dea_valid(self, checksum_detector):
        # Valid DEA: AB1234563
        spans = checksum_detector.detect("DEA: AB1234563")
        assert any(s.entity_type == "DEA" for s in spans)


# =============================================================================
# PIPELINE INTEGRATION TESTS (5 tests)
# =============================================================================

class TestPipelineIntegration:

    def test_basic_redaction(self, chief_resident):
        result = chief_resident.redact("Patient John Smith, SSN 123-45-6789")
        assert "[PATIENT_" in result.redacted or "[NAME_" in result.redacted or "[SSN_" in result.redacted
        assert "123-45-6789" not in result.redacted

    def test_roundtrip_restoration(self, chief_resident):
        from chief_resident.types import PrivacyMode
        original = "Call Dr. Jane Doe at (555) 123-4567"
        redacted = chief_resident.redact(original)
        # Must use RESEARCH mode to actually restore tokens
        restored = chief_resident.restore(redacted.redacted, mode=PrivacyMode.RESEARCH)
        assert "Jane Doe" in restored.restored or "(555) 123-4567" in restored.restored

    def test_same_phi_same_token(self, chief_resident):
        # Use labeled context so pattern detector finds first occurrence
        # Repeat finder should find subsequent unlabeled occurrences
        text = "Patient John Smith arrived. John Smith was examined. John Smith left."
        result = chief_resident.redact(text)
        redacted = result.redacted
        
        # Find all tokens
        import re
        tokens = re.findall(r'\[[A-Z_]+_\d+\]', redacted)
        # Should have 3 tokens (same token three times for "John Smith")
        assert len(tokens) >= 3, f"Expected 3+ tokens, got {len(tokens)}: {redacted}"
        
        # All occurrences of "John Smith" should use the same token
        name_tokens = [t for t in tokens if "NAME" in t or "PATIENT" in t]
        assert len(name_tokens) >= 3, f"Expected 3 name tokens, got {name_tokens}"
        assert len(set(name_tokens)) == 1, f"Same name got different tokens: {name_tokens}"

    def test_empty_input(self, chief_resident):
        result = chief_resident.redact("")
        assert result.redacted == ""

    def test_whitespace_preserved(self, chief_resident):
        text = "Name:   John Smith\n\nSSN: 123-45-6789"
        result = chief_resident.redact(text)
        assert "\n\n" in result.redacted  # Double newline preserved


# =============================================================================
# EDGE CASES (4 tests)
# =============================================================================

class TestEdgeCases:

    def test_unicode_handling(self, chief_resident):
        text = "Patient José García, SSN 123-45-6789"
        result = chief_resident.redact(text)
        assert "123-45-6789" not in result.redacted

    def test_very_long_input(self, chief_resident):
        text = "Patient John Smith. " * 100 + "SSN: 123-45-6789"
        result = chief_resident.redact(text)
        assert "123-45-6789" not in result.redacted

    def test_special_characters(self, chief_resident):
        text = "Email: test+filter@example.com"
        result = chief_resident.redact(text)
        assert "[EMAIL_" in result.redacted

    def test_sql_injection_safe(self, chief_resident):
        text = "Name: Robert'); DROP TABLE patients;--"
        result = chief_resident.redact(text)
        # Should not crash, should handle gracefully
        assert isinstance(result.redacted, str)


# =============================================================================
# REGRESSION TESTS - Known bugs that were fixed
# =============================================================================

class TestRegressionBugs:
    """Regression tests for bugs that were fixed. These should never fail."""
    
    def test_mg_stat_not_address(self, pattern_detector):
        """
        Bug: '325 mg stat' was matching as ADDRESS because 'st' matched Street.
        Fix: Added word boundary \\b after street suffix in patterns.py
        """
        spans = pattern_detector.detect("Give 325 mg stat")
        address_spans = [s for s in spans if s.entity_type == "ADDRESS"]
        assert len(address_spans) == 0, f"'325 mg stat' should not match ADDRESS, got: {address_spans}"
    
    def test_drinks_not_address(self, pattern_detector):
        """
        Bug: '2-3 drinks' could match as ADDRESS.
        Fix: Word boundary ensures partial matches don't trigger.
        """
        spans = pattern_detector.detect("Patient reports 2-3 drinks per day")
        address_spans = [s for s in spans if s.entity_type == "ADDRESS"]
        assert len(address_spans) == 0, f"'2-3 drinks' should not match ADDRESS, got: {address_spans}"
    
    def test_dosage_with_street_suffix(self, pattern_detector):
        """Various medical dosages should not match as addresses."""
        test_cases = [
            "Take 100 mg daily",
            "Prescribed 50 mg bid",
            "Give 250 mg stat",
            "Dose: 500 mg po",
        ]
        for text in test_cases:
            spans = pattern_detector.detect(text)
            address_spans = [s for s in spans if s.entity_type == "ADDRESS"]
            assert len(address_spans) == 0, f"'{text}' should not match ADDRESS"
    
    def test_valid_address_still_detected(self, pattern_detector):
        """Ensure we still detect real addresses after the fix."""
        spans = pattern_detector.detect("Lives at 123 Main Street")
        address_spans = [s for s in spans if s.entity_type == "ADDRESS"]
        assert len(address_spans) >= 1, "Valid address '123 Main Street' should be detected"


# =============================================================================
# RUN COMMANDS
# =============================================================================
# pytest tests/test_unit.py -v                       # All tests
# pytest tests/test_unit.py -v -k "Pattern"          # Just pattern tests
# pytest tests/test_unit.py -v -k "Checksum"         # Just checksum tests
# pytest tests/test_unit.py -v -k "Pipeline"         # Just pipeline tests
# pytest tests/test_unit.py -v -k "Regression"       # Just regression tests
# pytest tests/test_unit.py -v -x                    # Stop on first failure
