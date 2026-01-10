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
        """Unicode input should be handled."""
        text = "Paciente: José García\nCorreo: jose@ejemplo.com"
        spans = detector.detect(text)
        assert isinstance(spans, list)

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
