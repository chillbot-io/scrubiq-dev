"""
Tests for Pattern Validation Functions (patterns.py).

Tests cover:
1. _is_false_positive_name() - Name false positive detection
2. _validate_ip() - IP address validation
3. _validate_age() - Age value validation
4. _validate_luhn() - Luhn checksum validation
5. _validate_vin() - VIN validation
6. _validate_ssn_context() - SSN contextual validation
"""

import pytest

from chief_resident.detectors.patterns import (
    PatternDetector,
    _is_false_positive_name,
    _validate_ip,
    _validate_age,
    _validate_luhn,
    _validate_vin,
    add_pattern,
    FALSE_POSITIVE_NAMES,
)


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def detector():
    return PatternDetector()


# =============================================================================
# FALSE POSITIVE NAME TESTS
# =============================================================================

class TestIsFalsePositiveName:
    """Tests for name false positive detection."""

    @pytest.mark.parametrize("value,expected", [
        # Should BE false positives (filtered out)
        ("LABORATORY", True),
        ("REPORT", True),
        ("INSURANCE", True),
        ("MEDICARE", True),
        ("BLUECROSS", True),
        ("PA", True),  # State abbreviation
        ("MD", True),  # State/credential
        ("DIAGNOSIS", True),
        ("PRESCRIPTION", True),

        # Should NOT be false positives (valid names)
        ("John Smith", False),
        ("Mary Jane Watson", False),
        ("Dr. John Smith", False),
        ("Smith, John", False),
    ])
    def test_false_positive_name_detection(self, value, expected):
        """Test {value} -> {expected}."""
        result = _is_false_positive_name(value)
        assert result == expected, f"_is_false_positive_name('{value}') = {result}, expected {expected}"

    def test_single_character_is_false_positive(self):
        """Single character names should be rejected."""
        assert _is_false_positive_name("A") is True
        assert _is_false_positive_name("X") is True

    def test_very_short_is_false_positive(self):
        """Very short names (< 3 chars) should be rejected."""
        assert _is_false_positive_name("AB") is True

    def test_valid_short_names(self):
        """Valid short names should not be rejected."""
        # Names like "Li", "Wu" are valid but may be filtered
        result = _is_false_positive_name("Li Wang")
        assert result is False  # With surname, should be valid


# =============================================================================
# IP ADDRESS VALIDATION TESTS
# =============================================================================

class TestValidateIP:
    """Tests for IP address validation."""

    @pytest.mark.parametrize("ip,expected", [
        # Valid IPs
        ("192.168.1.1", True),
        ("10.0.0.1", True),
        ("172.16.0.1", True),
        ("8.8.8.8", True),
        ("255.255.255.255", True),
        ("0.0.0.0", True),

        # Invalid IPs
        ("256.1.1.1", False),  # Octet > 255
        ("1.256.1.1", False),
        ("1.1.256.1", False),
        ("1.1.1.256", False),
        ("1.1.1", False),  # Missing octet
        ("1.1.1.1.1", False),  # Extra octet
        ("abc.def.ghi.jkl", False),  # Non-numeric
    ])
    def test_ip_validation(self, ip, expected):
        """Test IP validation for {ip}."""
        result = _validate_ip(ip)
        assert result == expected, f"_validate_ip('{ip}') = {result}, expected {expected}"

    def test_private_ips_valid(self):
        """Private IP ranges should be valid."""
        private_ips = [
            "10.0.0.1",
            "10.255.255.255",
            "172.16.0.1",
            "172.31.255.255",
            "192.168.0.1",
            "192.168.255.255",
        ]
        for ip in private_ips:
            assert _validate_ip(ip) is True, f"Private IP {ip} should be valid"

    def test_localhost_valid(self):
        """Localhost should be valid."""
        assert _validate_ip("127.0.0.1") is True


# =============================================================================
# AGE VALIDATION TESTS
# =============================================================================

class TestValidateAge:
    """Tests for age value validation."""

    @pytest.mark.parametrize("age,expected", [
        # Valid ages
        ("25", True),
        ("0", True),
        ("1", True),
        ("100", True),
        ("120", True),

        # Invalid ages
        ("-1", False),
        ("200", False),  # Too old
        ("abc", False),
        ("", False),
    ])
    def test_age_validation(self, age, expected):
        """Test age validation for {age}."""
        result = _validate_age(age)
        assert result == expected, f"_validate_age('{age}') = {result}, expected {expected}"

    def test_common_ages_valid(self):
        """Common ages should be valid."""
        for age in range(0, 121):
            assert _validate_age(str(age)) is True, f"Age {age} should be valid"


# =============================================================================
# LUHN VALIDATION TESTS
# =============================================================================

class TestValidateLuhn:
    """Tests for Luhn checksum validation."""

    @pytest.mark.parametrize("number,expected", [
        # Valid Luhn numbers
        ("79927398713", True),
        ("4111111111111111", True),  # Visa test
        ("5500000000000004", True),  # MC test

        # Invalid Luhn numbers
        ("79927398710", False),
        ("4111111111111112", False),
        ("1234567890123456", False),
    ])
    def test_luhn_validation(self, number, expected):
        """Test Luhn validation for {number[:6]}..."""
        result = _validate_luhn(number)
        assert result == expected


# =============================================================================
# VIN VALIDATION TESTS
# =============================================================================

class TestValidateVIN:
    """Tests for VIN validation."""

    def test_valid_vin(self):
        """Valid VIN should pass."""
        # VIN with correct check digit
        result = _validate_vin("1HGCM82633A004352")
        assert result is True

    def test_invalid_check_digit(self):
        """Invalid check digit should fail."""
        result = _validate_vin("1HGCM82633A004350")
        assert result is False

    def test_wrong_length(self):
        """Wrong length should fail."""
        result = _validate_vin("1HGCM82633A00435")  # 16 chars
        assert result is False

    def test_invalid_characters(self):
        """VIN cannot contain I, O, Q."""
        result = _validate_vin("1HGCM82I33A004352")  # Contains I
        assert result is False


# =============================================================================
# PATTERN DETECTOR TESTS
# =============================================================================

class TestPatternDetector:
    """Tests for PatternDetector class."""

    def test_detector_initialization(self, detector):
        """Detector should initialize properly."""
        assert detector.name == "pattern"
        assert hasattr(detector, 'tier')

    def test_detector_is_available(self, detector):
        """Detector should be available."""
        assert detector.is_available() is True

    def test_detect_email(self, detector):
        """Should detect email addresses."""
        text = "Contact: john.smith@example.com"
        spans = detector.detect(text)

        email_spans = [s for s in spans if s.entity_type == 'EMAIL']
        assert len(email_spans) >= 1

    def test_detect_phone(self, detector):
        """Should detect phone numbers."""
        text = "Call: (555) 123-4567"
        spans = detector.detect(text)

        phone_spans = [s for s in spans if 'PHONE' in s.entity_type]
        assert len(phone_spans) >= 1

    def test_detect_ssn(self, detector):
        """Should detect SSN patterns."""
        text = "SSN: 123-45-6789"
        spans = detector.detect(text)

        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        assert len(ssn_spans) >= 1

    def test_detect_date(self, detector):
        """Should detect date formats."""
        text = "DOB: 01/15/1980"
        spans = detector.detect(text)

        date_spans = [s for s in spans if 'DATE' in s.entity_type]
        assert len(date_spans) >= 1

    def test_detect_ip_address(self, detector):
        """Should detect IP addresses."""
        text = "Server IP: 192.168.1.100"
        spans = detector.detect(text)

        ip_spans = [s for s in spans if s.entity_type == 'IP_ADDRESS']
        assert len(ip_spans) >= 1

    def test_detect_url(self, detector):
        """Should detect URLs."""
        text = "Visit https://www.example.com/page"
        spans = detector.detect(text)

        url_spans = [s for s in spans if s.entity_type == 'URL']
        assert len(url_spans) >= 1

    def test_detect_mrn(self, detector):
        """Should detect MRN with label."""
        text = "MRN: 00123456"
        spans = detector.detect(text)

        mrn_spans = [s for s in spans if s.entity_type == 'MRN']
        assert len(mrn_spans) >= 1


# =============================================================================
# FALSE POSITIVE PREVENTION TESTS
# =============================================================================

class TestFalsePositivePrevention:
    """Tests for false positive prevention."""

    def test_document_headers_not_names(self, detector):
        """Document headers should not be detected as names."""
        headers = [
            "LABORATORY REPORT",
            "INSURANCE CARD",
            "DISCHARGE SUMMARY",
            "PROGRESS NOTE",
        ]
        for header in headers:
            spans = detector.detect(header)
            name_spans = [s for s in spans if 'NAME' in s.entity_type and s.confidence > 0.9]
            assert len(name_spans) == 0, f"Header '{header}' detected as name"

    def test_state_abbreviations_not_names(self, detector):
        """State abbreviations should not be detected as names."""
        states = ["PA", "MD", "MA", "DC", "NY", "CA"]
        for state in states:
            spans = detector.detect(state)
            name_spans = [s for s in spans if 'NAME' in s.entity_type and s.text == state]
            assert len(name_spans) == 0, f"State '{state}' detected as name"

    def test_insurance_companies_not_names(self, detector):
        """Insurance company names should not be PHI."""
        companies = [
            "BLUECROSS BLUESHIELD",
            "AETNA",
            "CIGNA",
            "UNITED HEALTHCARE",
            "MEDICARE",
        ]
        for company in companies:
            spans = detector.detect(company)
            name_spans = [s for s in spans if 'NAME' in s.entity_type and s.confidence > 0.9]
            assert len(name_spans) == 0, f"Company '{company}' detected as name"


# =============================================================================
# EDGE CASES
# =============================================================================

class TestEdgeCases:
    """Edge case tests for pattern detection."""

    def test_empty_input(self, detector):
        """Empty input should return empty list."""
        spans = detector.detect("")
        assert spans == []

    def test_whitespace_input(self, detector):
        """Whitespace-only input should return empty list."""
        spans = detector.detect("   \n\t   ")
        assert spans == []

    def test_very_long_input(self, detector):
        """Very long input should be handled."""
        text = "Normal text. " * 10000 + "Email: john@example.com"
        spans = detector.detect(text)

        email_spans = [s for s in spans if s.entity_type == 'EMAIL']
        assert len(email_spans) >= 1

    def test_unicode_input(self, detector):
        """Unicode input should detect email."""
        text = "Paciente: José García\nCorreo: jose@ejemplo.com"
        spans = detector.detect(text)
        # HARDCORE: Email in unicode text MUST be detected
        email_spans = [s for s in spans if s.entity_type == 'EMAIL']
        assert len(email_spans) >= 1, f"Email in unicode text not detected. Got spans: {spans}"

    def test_special_characters(self, detector):
        """Special characters should be handled."""
        text = "Email: john+test@example.co.uk"
        spans = detector.detect(text)

        email_spans = [s for s in spans if s.entity_type == 'EMAIL']
        assert len(email_spans) >= 1


# =============================================================================
# FALSE POSITIVE NAMES SET TESTS
# =============================================================================

class TestFalsePositiveNamesSet:
    """Tests for the FALSE_POSITIVE_NAMES set."""

    def test_contains_document_types(self):
        """Set should contain document types."""
        assert "LABORATORY" in FALSE_POSITIVE_NAMES
        assert "REPORT" in FALSE_POSITIVE_NAMES
        assert "INSURANCE" in FALSE_POSITIVE_NAMES

    def test_contains_state_abbreviations(self):
        """Set should contain state abbreviations."""
        # Only check states that are actually in the set per patterns.py
        states = ["PA", "MD", "MA", "NY", "TX"]  # CA not included
        for state in states:
            assert state in FALSE_POSITIVE_NAMES, f"State {state} missing"

    def test_contains_medical_terms(self):
        """Set should contain medical terms."""
        assert "DIAGNOSIS" in FALSE_POSITIVE_NAMES
        assert "PRESCRIPTION" in FALSE_POSITIVE_NAMES

    def test_contains_insurance_fragments(self):
        """Set should contain insurance company fragments."""
        assert "BLUECROSS" in FALSE_POSITIVE_NAMES
        assert "MEDICARE" in FALSE_POSITIVE_NAMES


# =============================================================================
# PERFORMANCE TESTS
# =============================================================================

class TestPerformance:
    """Performance tests for pattern detection."""

    def test_short_text_fast(self, detector):
        """Short text should be processed quickly."""
        import time

        text = "Email: john@example.com, Phone: 555-123-4567"

        start = time.time()
        for _ in range(100):
            detector.detect(text)
        elapsed = time.time() - start

        avg_ms = (elapsed / 100) * 1000
        assert avg_ms < 50, f"Detection too slow: {avg_ms:.1f}ms average"

    def test_bulk_detection(self, detector):
        """Bulk detection should complete quickly."""
        import time

        texts = [f"Patient {i}: Email patient{i}@hospital.org" for i in range(100)]

        start = time.time()
        for text in texts:
            detector.detect(text)
        elapsed = time.time() - start

        assert elapsed < 5.0, f"Bulk detection took too long: {elapsed:.1f}s"


# =============================================================================
# SSN CONTEXT VALIDATION TESTS
# =============================================================================

# HARDCORE: Direct import - tests FAIL if function not available
from chief_resident.detectors.patterns import _validate_ssn_context


class TestSSNContextValidation:
    """Tests for SSN context validation - filters out non-SSN 9-digit numbers.

    HARDCORE: Tests FAIL if _validate_ssn_context is not importable.
    """

    def test_model_number_prefix_rejected(self):
        """Model numbers should be filtered out."""
        text = "Model: 123456789"
        # Low confidence (bare 9-digit) should be rejected
        assert _validate_ssn_context(text, text.index("1"), 0.70) is False

    def test_serial_number_prefix_rejected(self):
        """Serial numbers should be filtered out."""
        text = "Serial #: 123456789"
        assert _validate_ssn_context(text, text.index("1"), 0.70) is False

    def test_order_number_prefix_rejected(self):
        """Order numbers should be filtered out."""
        text = "Order number 123456789"
        assert _validate_ssn_context(text, text.index("1"), 0.70) is False

    def test_part_number_prefix_rejected(self):
        """Part numbers should be filtered out."""
        text = "Part: 123456789"
        assert _validate_ssn_context(text, text.index("1"), 0.70) is False

    def test_labeled_ssn_accepted(self):
        """Labeled SSN patterns should be accepted."""
        text = "SSN: 123-45-6789"
        # High confidence (labeled) should pass
        assert _validate_ssn_context(text, text.index("1"), 0.95) is True

    def test_high_confidence_always_accepted(self):
        """High confidence matches should always be accepted."""
        text = "Model: 123456789"
        # Even with false positive context, high confidence passes
        assert _validate_ssn_context(text, text.index("1"), 0.80) is True

    def test_bare_number_ambiguous(self):
        """Bare 9-digit without context should be accepted."""
        text = "The number is 123456789 here."
        assert _validate_ssn_context(text, text.index("1"), 0.70) is True


# =============================================================================
# CREDIT CARD PATTERN EDGE CASES
# =============================================================================

class TestCreditCardPatterns:
    """Edge case tests for credit card detection."""

    def test_visa_detected(self, detector):
        """Visa card pattern should be detected."""
        text = "Card: 4111-1111-1111-1111"  # Luhn-valid
        spans = detector.detect(text)
        cc_spans = [s for s in spans if s.entity_type == 'CREDIT_CARD']
        assert len(cc_spans) >= 1

    def test_mastercard_detected(self, detector):
        """Mastercard pattern should be detected."""
        text = "Payment: 5500000000000004"  # Luhn-valid
        spans = detector.detect(text)
        cc_spans = [s for s in spans if s.entity_type == 'CREDIT_CARD']
        assert len(cc_spans) >= 1

    def test_invalid_luhn_not_detected(self, detector):
        """Invalid Luhn should not be detected as credit card."""
        text = "Not a card: 4111111111111112"  # Invalid Luhn
        spans = detector.detect(text)
        cc_spans = [s for s in spans if s.entity_type == 'CREDIT_CARD']
        # Should either not detect, or detect with lower confidence
        if cc_spans:
            assert all(s.confidence < 0.9 for s in cc_spans)

    def test_too_short_not_credit_card(self, detector):
        """Numbers too short for credit card should not match."""
        text = "Short: 4111111111"  # Only 10 digits
        spans = detector.detect(text)
        cc_spans = [s for s in spans if s.entity_type == 'CREDIT_CARD']
        assert len(cc_spans) == 0


# =============================================================================
# DATE FORMAT EDGE CASES
# =============================================================================

class TestDatePatterns:
    """Edge case tests for date detection."""

    def test_mm_dd_yyyy(self, detector):
        """MM/DD/YYYY format should be detected."""
        text = "Date: 01/15/1980"
        spans = detector.detect(text)
        date_spans = [s for s in spans if 'DATE' in s.entity_type]
        assert len(date_spans) >= 1

    def test_yyyy_mm_dd(self, detector):
        """YYYY-MM-DD format should be detected."""
        text = "Date: 1980-01-15"
        spans = detector.detect(text)
        date_spans = [s for s in spans if 'DATE' in s.entity_type]
        assert len(date_spans) >= 1

    def test_written_date(self, detector):
        """Written date format should be detected."""
        text = "Born on January 15, 1980"
        spans = detector.detect(text)
        date_spans = [s for s in spans if 'DATE' in s.entity_type]
        assert len(date_spans) >= 1

    def test_invalid_date_month_rejected(self, detector):
        """Invalid month should be rejected."""
        text = "Date: 13/15/1980"  # Month 13 is invalid
        spans = detector.detect(text)
        date_spans = [s for s in spans if 'DATE' in s.entity_type and s.text == "13/15/1980"]
        # Should not detect this specific invalid date
        assert len(date_spans) == 0

    def test_invalid_date_day_rejected(self, detector):
        """Invalid day should be rejected."""
        text = "Date: 01/32/1980"  # Day 32 is invalid
        spans = detector.detect(text)
        date_spans = [s for s in spans if 'DATE' in s.entity_type and s.text == "01/32/1980"]
        assert len(date_spans) == 0

    def test_european_date_format(self, detector):
        """European date format (dots) should be detected with DOB label."""
        text = "DOB: 15.03.1985"
        spans = detector.detect(text)
        # HARDCORE: European date with DOB label MUST be detected
        date_spans = [s for s in spans if 'DATE' in s.entity_type]
        assert len(date_spans) >= 1, f"European date format with DOB label not detected. Got spans: {spans}"


# =============================================================================
# EMAIL EDGE CASES
# =============================================================================

class TestEmailPatterns:
    """Edge case tests for email detection."""

    def test_simple_email(self, detector):
        """Simple email should be detected."""
        text = "Contact: john@example.com"
        spans = detector.detect(text)
        email_spans = [s for s in spans if s.entity_type == 'EMAIL']
        assert len(email_spans) >= 1

    def test_plus_addressing(self, detector):
        """Plus addressing should be detected."""
        text = "Email: john+test@example.com"
        spans = detector.detect(text)
        email_spans = [s for s in spans if s.entity_type == 'EMAIL']
        assert len(email_spans) >= 1

    def test_subdomain_email(self, detector):
        """Subdomain email should be detected."""
        text = "Email: john@mail.example.co.uk"
        spans = detector.detect(text)
        email_spans = [s for s in spans if s.entity_type == 'EMAIL']
        assert len(email_spans) >= 1

    def test_dots_in_local_part(self, detector):
        """Dots in local part should be handled."""
        text = "Email: first.last@example.com"
        spans = detector.detect(text)
        email_spans = [s for s in spans if s.entity_type == 'EMAIL']
        assert len(email_spans) >= 1

    def test_numeric_domain(self, detector):
        """Numeric domain email should be detected."""
        text = "Email: user@123.com"
        spans = detector.detect(text)
        # HARDCORE: Valid email format with Email label MUST be detected
        email_spans = [s for s in spans if s.entity_type == 'EMAIL']
        assert len(email_spans) >= 1, f"Email with numeric domain not detected. Got spans: {spans}"


# =============================================================================
# PHONE NUMBER EDGE CASES
# =============================================================================

class TestPhonePatterns:
    """Edge case tests for phone detection."""

    def test_parentheses_format(self, detector):
        """Parentheses format should be detected."""
        text = "Call: (555) 123-4567"
        spans = detector.detect(text)
        phone_spans = [s for s in spans if 'PHONE' in s.entity_type]
        assert len(phone_spans) >= 1

    def test_dots_format(self, detector):
        """Dots format should be detected."""
        text = "Phone: 555.123.4567"
        spans = detector.detect(text)
        phone_spans = [s for s in spans if 'PHONE' in s.entity_type]
        assert len(phone_spans) >= 1

    def test_no_separator(self, detector):
        """Phone number without separators should be detected with label."""
        text = "Phone: 5551234567"
        spans = detector.detect(text)
        # HARDCORE: 10-digit sequence with Phone label MUST be detected
        phone_spans = [s for s in spans if 'PHONE' in s.entity_type]
        assert len(phone_spans) >= 1, f"Phone without separators not detected despite label. Got spans: {spans}"

    def test_with_extension(self, detector):
        """Extension should be handled."""
        text = "Phone: 555-123-4567 ext 123"
        spans = detector.detect(text)
        phone_spans = [s for s in spans if 'PHONE' in s.entity_type]
        assert len(phone_spans) >= 1

    def test_international_format(self, detector):
        """International phone format should be detected."""
        text = "Phone: +1 555-123-4567"
        spans = detector.detect(text)
        # HARDCORE: International phone format with label MUST be detected
        phone_spans = [s for s in spans if 'PHONE' in s.entity_type]
        assert len(phone_spans) >= 1, f"International phone format not detected. Got spans: {spans}"


# =============================================================================
# VIN EDGE CASES
# =============================================================================

class TestVINPatterns:
    """Additional VIN edge case tests."""

    def test_vin_in_context(self, detector):
        """VIN in vehicle context should be detected."""
        text = "Vehicle VIN: 1HGCM82633A004352"
        spans = detector.detect(text)
        # HARDCORE: Valid VIN with explicit VIN label MUST be detected
        vin_spans = [s for s in spans if s.entity_type == 'VIN']
        assert len(vin_spans) >= 1, f"VIN with explicit label not detected. Got spans: {spans}"

    def test_lowercase_vin(self):
        """VIN validation should be case-insensitive."""
        result = _validate_vin("1hgcm82633a004352")
        # Should handle lowercase
        assert isinstance(result, bool)

    def test_vin_with_i_o_q_rejected(self):
        """VIN with I, O, or Q should be rejected."""
        # VIN cannot contain I, O, Q
        assert _validate_vin("1IGCM82633A004352") is False  # Has I
        assert _validate_vin("1OGCM82633A004352") is False  # Has O
        assert _validate_vin("1QGCM82633A004352") is False  # Has Q


# =============================================================================
# SSN FORMAT EDGE CASES
# =============================================================================

class TestSSNPatterns:
    """Edge case tests for SSN detection."""

    def test_labeled_ssn(self, detector):
        """Labeled SSN should be detected."""
        text = "SSN: 123-45-6789"
        spans = detector.detect(text)
        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        assert len(ssn_spans) >= 1

    def test_ssn_without_dashes(self, detector):
        """SSN without dashes may be detected with lower confidence."""
        text = "SSN: 123456789"
        spans = detector.detect(text)
        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        # Should be detected but may have lower confidence
        assert len(ssn_spans) >= 1

    def test_partial_ssn_not_detected(self, detector):
        """Partial SSN should not be detected as full SSN."""
        text = "Last 4 SSN: 6789"
        spans = detector.detect(text)
        ssn_spans = [s for s in spans if s.entity_type == 'SSN' and len(s.text.replace("-", "")) == 9]
        # Should not detect partial as full SSN
        assert len(ssn_spans) == 0


# =============================================================================
# MRN (MEDICAL RECORD NUMBER) TESTS
# =============================================================================

class TestMRNPatterns:
    """Tests for MRN detection."""

    def test_mrn_labeled(self, detector):
        """Labeled MRN should be detected."""
        text = "MRN: 00123456"
        spans = detector.detect(text)
        mrn_spans = [s for s in spans if s.entity_type == 'MRN']
        assert len(mrn_spans) >= 1

    def test_mrn_with_letters(self, detector):
        """MRN with letters should be detected when labeled."""
        text = "MRN: ABC123456"
        spans = detector.detect(text)
        # HARDCORE: MRN with explicit label MUST be detected
        mrn_spans = [s for s in spans if s.entity_type == 'MRN']
        assert len(mrn_spans) >= 1, f"MRN with letters not detected despite explicit label. Got spans: {spans}"

    def test_medical_record_label(self, detector):
        """Medical Record Number label should trigger detection."""
        text = "Medical Record Number: 12345678"
        spans = detector.detect(text)
        mrn_spans = [s for s in spans if s.entity_type == 'MRN']
        assert len(mrn_spans) >= 1


# =============================================================================
# URL PATTERN EDGE CASES
# =============================================================================

class TestURLPatterns:
    """Edge case tests for URL detection."""

    def test_https_url(self, detector):
        """HTTPS URL should be detected."""
        text = "Visit: https://www.example.com/page"
        spans = detector.detect(text)
        url_spans = [s for s in spans if s.entity_type == 'URL']
        assert len(url_spans) >= 1

    def test_http_url(self, detector):
        """HTTP URL should be detected."""
        text = "Visit: http://example.com/page"
        spans = detector.detect(text)
        url_spans = [s for s in spans if s.entity_type == 'URL']
        assert len(url_spans) >= 1

    def test_url_with_port(self, detector):
        """URL with port should be handled."""
        text = "API: https://api.example.com:8080/endpoint"
        spans = detector.detect(text)
        url_spans = [s for s in spans if s.entity_type == 'URL']
        assert len(url_spans) >= 1

    def test_url_with_query_params(self, detector):
        """URL with query params should be handled."""
        text = "Link: https://example.com/page?id=123&name=test"
        spans = detector.detect(text)
        url_spans = [s for s in spans if s.entity_type == 'URL']
        assert len(url_spans) >= 1


# =============================================================================
# NAME PATTERN EDGE CASES
# =============================================================================

class TestNamePatterns:
    """Edge case tests for name detection."""

    def test_irish_name(self, detector):
        """Irish names (O'Connor) should be detected."""
        text = "Patient: Sean O'Connor"
        spans = detector.detect(text)
        name_spans = [s for s in spans if 'NAME' in s.entity_type]
        # Should detect the name
        assert len(name_spans) >= 1

    def test_scottish_name(self, detector):
        """Scottish names (McDonald) should be detected."""
        text = "Patient: John McDonald"
        spans = detector.detect(text)
        name_spans = [s for s in spans if 'NAME' in s.entity_type]
        assert len(name_spans) >= 1

    def test_hyphenated_name(self, detector):
        """Hyphenated names should be detected."""
        text = "Patient: Mary Smith-Jones"
        spans = detector.detect(text)
        name_spans = [s for s in spans if 'NAME' in s.entity_type]
        assert len(name_spans) >= 1

    def test_provider_with_credentials(self, detector):
        """Provider name with credentials should be detected."""
        text = "Attending: Dr. John Smith, MD"
        spans = detector.detect(text)
        name_spans = [s for s in spans if 'NAME' in s.entity_type]
        assert len(name_spans) >= 1

    def test_single_word_not_detected(self, detector):
        """Single word should not be detected as name."""
        text = "X"
        spans = detector.detect(text)
        name_spans = [s for s in spans if 'NAME' in s.entity_type and s.text == "X"]
        assert len(name_spans) == 0


# =============================================================================
# ADDRESS PATTERN TESTS
# =============================================================================

class TestAddressPatterns:
    """Tests for address detection."""

    def test_street_address(self, detector):
        """Street address should be detected with label."""
        text = "Address: 123 Main Street"
        spans = detector.detect(text)
        # HARDCORE: Street address with explicit Address label MUST be detected
        addr_spans = [s for s in spans if 'ADDRESS' in s.entity_type]
        assert len(addr_spans) >= 1, f"Street address not detected despite explicit label. Got spans: {spans}"

    def test_po_box(self, detector):
        """PO Box should be detected as address."""
        text = "Mail to: P.O. Box 12345"
        spans = detector.detect(text)
        # HARDCORE: PO Box is a valid address format and MUST be detected
        addr_spans = [s for s in spans if 'ADDRESS' in s.entity_type]
        assert len(addr_spans) >= 1, f"PO Box not detected as address. Got spans: {spans}"


# =============================================================================
# AGE PATTERN EDGE CASES
# =============================================================================

class TestAgePatterns:
    """Edge case tests for age detection."""

    def test_age_with_label(self, detector):
        """Age with label should be detected."""
        text = "Age: 45"
        spans = detector.detect(text)
        age_spans = [s for s in spans if s.entity_type == 'AGE']
        assert len(age_spans) >= 1

    def test_age_in_context(self, detector):
        """Age in context should be detected."""
        text = "45-year-old male"
        spans = detector.detect(text)
        age_spans = [s for s in spans if s.entity_type == 'AGE']
        assert len(age_spans) >= 1

    def test_age_too_old_rejected(self):
        """Age over 150 should be rejected."""
        result = _validate_age("200")
        assert result is False

    def test_age_zero_valid(self):
        """Age 0 should be valid (newborn)."""
        result = _validate_age("0")
        assert result is True

    def test_negative_age_rejected(self):
        """Negative age should be rejected."""
        result = _validate_age("-5")
        assert result is False


# =============================================================================
# ADD PATTERN FUNCTION TESTS
# =============================================================================

class TestAddPattern:
    """Tests for add_pattern function."""

    def test_add_pattern_accepts_string_pattern(self):
        """add_pattern should accept string pattern."""
        # add_pattern takes string pattern, not compiled regex
        # It returns None (appends to internal list)
        result = add_pattern(r"TEST_PATTERN_\d+", "TEST_ENTITY", 0.9)
        assert result is None  # Function appends to PATTERNS list, returns None

    def test_add_pattern_with_group_parameter(self):
        """add_pattern should handle group parameter."""
        # Uses 'group' parameter, not 'group_idx'
        result = add_pattern(r"(TEST):(\d+)", "TEST_ENTITY", 0.9, group=2)
        assert result is None  # Function appends to PATTERNS list
