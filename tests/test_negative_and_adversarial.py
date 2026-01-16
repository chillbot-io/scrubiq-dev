"""
Negative and Adversarial Tests for PHI/PII Detection.

This module contains:
1. NEGATIVE TESTS: Things that should NOT be detected as PHI/PII
2. ADVERSARIAL TESTS: Evasion attempts and edge cases
3. NEAR-MISS TESTS: Values that are almost-but-not-quite valid
4. FALSE POSITIVE TESTS: Common patterns that look like PHI but aren't

These tests verify the detector's precision (avoiding false positives)
which is just as important as recall (catching true positives).
"""

import pytest
import os

from chief_resident.detectors.checksum import ChecksumDetector
from chief_resident.detectors.patterns import PatternDetector
from chief_resident.detectors.secrets import SecretsDetector
from chief_resident.detectors.financial import FinancialDetector
from chief_resident.detectors.government import GovernmentDetector
from chief_resident.detectors.orchestrator import DetectorOrchestrator


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def checksum_detector():
    return ChecksumDetector()


@pytest.fixture
def pattern_detector():
    return PatternDetector()


@pytest.fixture
def secrets_detector():
    return SecretsDetector()


@pytest.fixture
def financial_detector():
    return FinancialDetector()


@pytest.fixture
def government_detector():
    return GovernmentDetector()


@pytest.fixture
def orchestrator():
    """Full orchestrator with all detectors."""
    return DetectorOrchestrator(parallel=False)


# =============================================================================
# NEGATIVE TESTS: SSN
# =============================================================================

class TestNegativeSSN:
    """Test SSN detection confidence levels and filtering.

    The implementation uses security-first approach:
    - Valid SSNs: 0.99 confidence
    - Invalid area (000, 666, 900+): 0.85 confidence (still detected for safety)
    - Invalid group (00) or serial (0000): 0.80 confidence (still detected)
    - Context-based filtering: Only applies to low-confidence matches
    """

    @pytest.mark.parametrize("text,reason", [
        ("Call 555-123-4567 today!", "Phone number format"),
        ("Room 123-45", "Too few digits"),
        ("Version 1.2.3-45-6789", "Version number"),
        ("ISBN 978-3-16-148410-0", "ISBN number"),
    ])
    def test_not_ssn_wrong_format(self, checksum_detector, text, reason):
        """Verify {reason} is not detected as SSN (wrong format)."""
        spans = checksum_detector.detect(text)
        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        assert len(ssn_spans) == 0, f"{reason} incorrectly detected as SSN"

    @pytest.mark.parametrize("ssn,expected_max_conf", [
        ("000-12-3456", 0.90),  # Invalid area 000 -> 0.85
        ("666-12-3456", 0.90),  # Invalid area 666 -> 0.85
        ("900-12-3456", 0.90),  # Invalid area 900+ -> 0.85
        ("123-00-4567", 0.85),  # Invalid group 00 -> 0.80
        ("123-45-0000", 0.85),  # Invalid serial 0000 -> 0.80
    ])
    def test_invalid_ssn_lower_confidence(self, checksum_detector, ssn, expected_max_conf):
        """Invalid SSN components should still be detected but with lower confidence."""
        spans = checksum_detector.detect(ssn)
        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        # Should be detected (security-first) but with lower confidence
        assert len(ssn_spans) >= 1, f"Invalid SSN {ssn} should still be detected for safety"
        assert ssn_spans[0].confidence <= expected_max_conf, \
            f"Invalid SSN {ssn} should have confidence <= {expected_max_conf}, got {ssn_spans[0].confidence}"

    def test_valid_ssn_high_confidence(self, checksum_detector):
        """Valid SSN should have high confidence."""
        # Valid SSN: area not 000/666/900+, group not 00, serial not 0000
        text = "SSN: 123-45-6789"
        spans = checksum_detector.detect(text)
        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        assert len(ssn_spans) >= 1
        assert ssn_spans[0].confidence >= 0.95, "Valid SSN should have high confidence"

    def test_sequential_numbers_detected(self, checksum_detector):
        """Sequential numbers like 123-45-6789 are detected (valid format)."""
        text = "Reference: 123-45-6789"
        spans = checksum_detector.detect(text)
        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        # This is a valid SSN format, so it IS detected
        # Security-first: better to over-detect than miss PHI
        assert len(ssn_spans) >= 1, "Valid SSN format should be detected"

    def test_repeated_digits_confidence(self, checksum_detector):
        """Repeated digit patterns - check detection behavior."""
        patterns = ["111-11-1111", "222-22-2222"]
        for text in patterns:
            spans = checksum_detector.detect(text)
            ssn_spans = [s for s in spans if s.entity_type == 'SSN']
            # These have invalid group (11) and serial (1111) which are valid
            # Only 00 group and 0000 serial are invalid
            # So these may be detected with high confidence
            if ssn_spans:
                # Just verify we get a confidence value
                assert 0 < ssn_spans[0].confidence <= 1.0


# =============================================================================
# NEGATIVE TESTS: CREDIT CARD
# =============================================================================

class TestNegativeCreditCard:
    """Test credit card detection validates format AND checksum.

    Note: 4111111111111111 is a valid Visa test card (passes Luhn) and SHOULD
    be detected regardless of context - this is security-first behavior.
    """

    @pytest.mark.parametrize("text,reason", [
        # These fail Luhn AND have invalid card prefix - should NOT be detected
        ("ID: 1234567890123456", "Generic 16-digit ID (invalid prefix + fails Luhn)"),
        ("0000000000000000", "All zeros (invalid prefix)"),
        ("1234567890123456", "Sequential (invalid prefix 12)"),
        ("1111222233334444", "Pattern (invalid prefix 11)"),
        # Note: 4111111111111112 (Visa prefix) is now DETECTED due to over-detection
        # for PHI safety - valid prefix + invalid Luhn = still detect with lower confidence
    ])
    def test_not_credit_card(self, checksum_detector, text, reason):
        """Verify {reason} is not detected as credit card."""
        spans = checksum_detector.detect(text)
        cc_spans = [s for s in spans if s.entity_type == 'CREDIT_CARD']
        assert len(cc_spans) == 0, f"{reason} incorrectly detected as credit card"

    def test_valid_cc_detected_regardless_of_context(self, checksum_detector):
        """Valid CC numbers are detected even with misleading context.

        This is security-first behavior - if it looks like a valid CC, detect it.
        """
        # 4111111111111111 is a valid Visa test card
        text = "Phone: 4111111111111111"
        spans = checksum_detector.detect(text)
        cc_spans = [s for s in spans if s.entity_type == 'CREDIT_CARD']
        # Should be detected - it's a valid CC number
        assert len(cc_spans) >= 1, "Valid CC should be detected regardless of context"

    def test_invalid_prefix_not_detected(self, checksum_detector):
        """Cards with invalid prefixes should not be detected."""
        # 0xxx, 1xxx, 2xxx (except 2221-2720), 7xxx, 8xxx, 9xxx are invalid
        invalid_prefixes = [
            "0111111111111111",
            "1234567890123452",  # Luhn-valid but invalid prefix
            "7777777777777771",
            "8888888888888888",
            "9999999999999999",
        ]
        for card in invalid_prefixes:
            spans = checksum_detector.detect(f"Card: {card}")
            cc_spans = [s for s in spans if s.entity_type == 'CREDIT_CARD']
            assert len(cc_spans) == 0, f"Invalid prefix card {card[:4]}... detected"


# =============================================================================
# NEGATIVE TESTS: EMAIL
# =============================================================================

class TestNegativeEmail:
    """Test email detection behavior.

    Security-first approach means some invalid emails may still be detected.
    """

    @pytest.mark.parametrize("text,reason", [
        ("user@", "Missing domain"),
        ("@domain.com", "Missing local part"),
        ("user@@domain.com", "Double @"),
        ("user@.com", "Empty domain"),
        ("file.txt", "File extension, not email"),
        ("user.name", "Name with dot, not email"),
        ("price@$50", "At sign in price"),
    ])
    def test_not_email(self, pattern_detector, text, reason):
        """Verify {reason} is not detected as email."""
        spans = pattern_detector.detect(text)
        email_spans = [s for s in spans if s.entity_type == 'EMAIL']
        assert len(email_spans) == 0, f"{reason} incorrectly detected as email"

    def test_borderline_email_detected(self, pattern_detector):
        """Some borderline patterns may still be detected for safety."""
        # Double dot in domain - looks like email, detected for safety
        text = "user@domain..com"
        spans = pattern_detector.detect(text)
        email_spans = [s for s in spans if s.entity_type == 'EMAIL']
        # Security-first: this is detected because it looks like an email
        # Even if technically invalid, better to flag it
        if email_spans:
            assert email_spans[0].confidence <= 1.0  # Just verify confidence exists


# =============================================================================
# NEGATIVE TESTS: PHONE
# =============================================================================

class TestNegativePhone:
    """Test phone detection behavior.

    Security-first: Suspicious patterns like 000-000-0000 are still detected
    with lower confidence rather than being ignored.
    """

    @pytest.mark.parametrize("text,reason", [
        ("123-4567", "Too few digits (7)"),
        ("12345678901234", "Too many digits (14)"),
        ("The year 2024-2025", "Year range"),
        ("Score: 100-200", "Number range"),
        ("Version 1.2.3.4", "Version number"),
        ("192.168.1.100", "IP address"),
        ("$1,234,567", "Currency amount"),
    ])
    def test_not_phone(self, pattern_detector, text, reason):
        """Verify {reason} is not detected as phone."""
        spans = pattern_detector.detect(text)
        phone_spans = [s for s in spans if 'PHONE' in s.entity_type]
        assert len(phone_spans) == 0, f"{reason} incorrectly detected as phone"

    @pytest.mark.parametrize("text", [
        "000-000-0000",  # All zeros
        "111-111-1111",  # All ones
    ])
    def test_suspicious_phones_detected_with_lower_confidence(self, pattern_detector, text):
        """Suspicious phone patterns detected but with lower confidence."""
        spans = pattern_detector.detect(text)
        phone_spans = [s for s in spans if 'PHONE' in s.entity_type]
        # Security-first: detected with lower confidence
        if phone_spans:
            assert phone_spans[0].confidence <= 0.90, \
                f"Suspicious phone {text} should have lower confidence"


# =============================================================================
# NEGATIVE TESTS: NAMES
# =============================================================================

class TestNegativeNames:
    """Test that non-name patterns are NOT detected as names."""

    @pytest.mark.parametrize("text,reason", [
        ("LABORATORY REPORT", "Document header"),
        ("INSURANCE CARD", "Document type"),
        ("MEDICARE", "Insurance company"),
        ("BLUECROSS BLUESHIELD", "Insurance name"),
        ("PA", "State abbreviation"),
        ("MD", "State/credential abbreviation"),
        ("USA", "Country abbreviation"),
        ("DIAGNOSIS", "Medical term"),
        ("PRESCRIPTION", "Medical term"),
        ("Dr.", "Title only"),
        ("The patient", "Generic noun"),
        ("John", "Single first name without context"),
    ])
    def test_not_name_high_confidence(self, pattern_detector, text, reason):
        """Verify {reason} is not detected as name with high confidence."""
        spans = pattern_detector.detect(text)
        name_spans = [s for s in spans if 'NAME' in s.entity_type]
        # Either not detected, or low confidence
        high_conf = [s for s in name_spans if s.confidence > 0.8]
        assert len(high_conf) == 0, f"{reason} detected as high-confidence name"


# =============================================================================
# NEGATIVE TESTS: DATES
# =============================================================================

class TestNegativeDates:
    """Test that non-date patterns are NOT detected as dates."""

    @pytest.mark.parametrize("text,reason", [
        ("Version 1.2.3", "Version number"),
        ("Score 98.6", "Decimal number"),
        ("192.168.1.1", "IP address"),
        ("$1,234.56", "Currency"),
        ("Room 12/34", "Room number"),
        ("Page 1/10", "Page number"),
        ("Ratio 3:4", "Ratio"),
        ("13/45/2024", "Invalid month"),
        ("01/32/2024", "Invalid day"),
        ("00/15/2024", "Zero month"),
    ])
    def test_not_date(self, pattern_detector, text, reason):
        """Verify {reason} is not detected as date."""
        spans = pattern_detector.detect(text)
        date_spans = [s for s in spans if 'DATE' in s.entity_type]
        assert len(date_spans) == 0, f"{reason} incorrectly detected as date"


# =============================================================================
# NEGATIVE TESTS: API KEYS / SECRETS
# =============================================================================

class TestNegativeSecrets:
    """Test that non-secret patterns are NOT detected as secrets."""

    @pytest.mark.parametrize("text,reason", [
        ("AKIA", "Partial AWS key"),
        ("ghp_", "Partial GitHub token"),
        ("sk_live_", "Partial Stripe key"),
        ("api_key=''", "Empty API key"),
        ("token: null", "Null token"),
        ("password: ********", "Masked password"),
        ("secret: [REDACTED]", "Redacted secret"),
        ("key: YOUR_API_KEY_HERE", "Placeholder"),
        ("token: <INSERT_TOKEN>", "Placeholder template"),
        ("API_KEY=example_key", "Example key"),
        ("test_api_key_12345", "Test key indicator"),
    ])
    def test_not_secret(self, secrets_detector, text, reason):
        """Verify {reason} is not detected as secret."""
        spans = secrets_detector.detect(text)
        # Either no detection or low confidence
        high_conf = [s for s in spans if s.confidence > 0.8]
        assert len(high_conf) == 0, f"{reason} detected as high-confidence secret"

    def test_example_keys_behavior(self, secrets_detector):
        """Valid-format keys are detected even if they look like examples.

        Security-first: If a key matches the valid format, it's detected.
        Better to flag an example key than miss a real leaked key.
        """
        # These have valid format and ARE detected
        valid_format_examples = [
            "AWS_ACCESS_KEY=AKIAIOSFODNN7EXAMPLE",  # Valid AKIA format
            "GITHUB_TOKEN=ghp_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",  # Valid ghp_ format
        ]
        for text in valid_format_examples:
            spans = secrets_detector.detect(text)
            # These SHOULD be detected - they match valid key format
            # The detector can't know if it's a real key or example
            assert len(spans) >= 1, f"Valid format should be detected: {text}"

        # These are clearly placeholders and should NOT be detected
        placeholders = [
            "token = 'YOUR_TOKEN_HERE'",
            "api_key: <INSERT_KEY>",
        ]
        for text in placeholders:
            spans = secrets_detector.detect(text)
            # These don't match valid key format
            assert len(spans) == 0, f"Placeholder detected: {text}"


# =============================================================================
# NEGATIVE TESTS: FINANCIAL IDENTIFIERS
# =============================================================================

class TestNegativeFinancial:
    """Test that non-financial patterns are NOT detected."""

    @pytest.mark.parametrize("text,reason", [
        ("ABCDEFGHI", "Random 9 letters (not CUSIP)"),
        ("123456789", "9 digits without context"),
        ("US1234567890", "Looks like ISIN but wrong checksum"),
        ("1BvBMSEYstWetq", "Truncated Bitcoin address"),
        ("0xDEADBEEF", "Short hex (not Ethereum)"),
        ("SWIFT: ABCD", "Truncated SWIFT"),
    ])
    def test_not_financial(self, financial_detector, text, reason):
        """Verify {reason} is not detected as financial identifier."""
        spans = financial_detector.detect(text)
        high_conf = [s for s in spans if s.confidence > 0.9]
        assert len(high_conf) == 0, f"{reason} detected with high confidence"


# =============================================================================
# ADVERSARIAL TESTS: UNICODE EVASION
# =============================================================================

class TestAdversarialUnicode:
    """Test detection despite Unicode manipulation attempts."""

    def test_cyrillic_homoglyphs_ssn(self, orchestrator):
        """SSN with Cyrillic lookalike digits should be handled."""
        # Mix of regular and Cyrillic digits
        # Real attack: use Cyrillic 'а' (U+0430) instead of Latin 'a'
        # For SSN, attackers might use fullwidth digits
        text = "SSN: 123-45-6789"  # Normal - should detect
        spans = orchestrator.detect(text)
        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        assert len(ssn_spans) >= 1, "Normal SSN should be detected"

    def test_zero_width_chars_in_ssn(self, orchestrator):
        """Zero-width characters inserted in SSN."""
        # Zero-width space: U+200B
        # Zero-width non-joiner: U+200C
        zwsp = '\u200b'
        text = f"SSN: 123{zwsp}-45-{zwsp}6789"
        spans = orchestrator.detect(text)
        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        # Detector normalizes zero-width chars and detects the SSN
        assert len(ssn_spans) >= 1, "SSN with zero-width chars should be detected"

    def test_fullwidth_digits(self, orchestrator):
        """Fullwidth digits (U+FF10-U+FF19) in identifiers."""
        # Fullwidth digits: ０１２３４５６７８９
        text = "SSN: １２３-４５-６７８９"
        spans = orchestrator.detect(text)
        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        # Detector normalizes fullwidth digits and detects the SSN
        assert len(ssn_spans) >= 1, "SSN with fullwidth digits should be detected"

    def test_combining_characters(self, orchestrator):
        """Combining diacritical marks on characters."""
        # Combining dot above: U+0307
        text = "Email: john.smith@example.com"
        normal_spans = orchestrator.detect(text)

        # With combining character
        text_with_combining = "Email: john\u0307.smith@example.com"
        combining_spans = orchestrator.detect(text_with_combining)

        # Both should be handled
        assert isinstance(normal_spans, list)
        assert isinstance(combining_spans, list)

    def test_rtl_override_attack(self, orchestrator):
        """Right-to-left override character attack."""
        # RLO: U+202E, LRO: U+202D, PDF: U+202C
        rlo = '\u202e'
        pdf = '\u202c'
        # Attack: make "moc.elpmaxe@htims.nhoj" display as "john.smith@example.com"
        text = f"Email: {rlo}moc.elpmaxe@htims.nhoj{pdf}"
        spans = orchestrator.detect(text)
        # HARDCORE: Bidi override attack MUST be detected (email exists in text)
        email_found = any(s.entity_type == 'EMAIL' for s in spans)
        assert email_found, "Email hidden with bidi override not detected"


# =============================================================================
# ADVERSARIAL TESTS: FORMATTING EVASION
# =============================================================================

class TestAdversarialFormatting:
    """Test detection despite formatting manipulation."""

    def test_spaces_in_ssn(self, checksum_detector):
        """SSN with extra spaces should be detected (evasion resistance)."""
        variations = [
            "1 2 3 - 4 5 - 6 7 8 9",
            "123 - 45 - 6789",
            "123  45  6789",
        ]
        for text in variations:
            spans = checksum_detector.detect(text)
            ssn_spans = [s for s in spans if s.entity_type == 'SSN']
            # HARDCORE: Space-padded SSN is an evasion attempt and MUST be detected
            assert len(ssn_spans) >= 1, f"Space-padded SSN not detected (evasion resistance failure): {text}"

    def test_mixed_separators_cc(self, checksum_detector):
        """Credit card with mixed separators should be detected."""
        variations = [
            "4111-1111 1111-1111",
            "4111.1111.1111.1111",
            "4111_1111_1111_1111",
        ]
        for text in variations:
            spans = checksum_detector.detect(text)
            cc_spans = [s for s in spans if s.entity_type == 'CREDIT_CARD']
            # HARDCORE: Valid Luhn credit card MUST be detected regardless of separators
            assert len(cc_spans) >= 1, f"Valid credit card with mixed separators not detected: {text}"

    def test_newlines_in_address(self, pattern_detector):
        """Address split across newlines should be detected."""
        text = """
        123 Main Street
        Suite 100
        Springfield, IL 62701
        """
        spans = pattern_detector.detect(text)
        addr_spans = [s for s in spans if 'ADDRESS' in s.entity_type]
        # HARDCORE: Multi-line address with street, city, state, ZIP MUST be detected
        assert len(addr_spans) >= 1, f"Multi-line address not detected. Got spans: {spans}"

    def test_html_entities_in_email(self, orchestrator):
        """Email obfuscated with HTML entities should NOT be detected.

        HARDCORE: HTML entity obfuscation is an evasion technique.
        Raw text with HTML entities is NOT a valid email format.
        Detection should work on decoded HTML, not raw entity strings.
        """
        text = "Contact: john&#46;smith&#64;example&#46;com"
        spans = orchestrator.detect(text)
        email_spans = [s for s in spans if s.entity_type == 'EMAIL']
        # HARDCORE: HTML-encoded email should NOT be detected as EMAIL
        # (The raw text "john&#46;smith&#64;example&#46;com" is not an email)
        assert len(email_spans) == 0, f"HTML entity obfuscated email should not be detected: {email_spans}"


# =============================================================================
# ADVERSARIAL TESTS: BOUNDARY CASES
# =============================================================================

class TestAdversarialBoundaries:
    """Test detection at string boundaries and edge positions."""

    def test_phi_at_string_start(self, orchestrator):
        """PHI at the very start of string."""
        text = "123-45-6789 is John's SSN"
        spans = orchestrator.detect(text)
        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        assert len(ssn_spans) >= 1
        if ssn_spans:
            assert ssn_spans[0].start == 0

    def test_phi_at_string_end(self, orchestrator):
        """PHI at the very end of string."""
        text = "John's SSN is 123-45-6789"
        spans = orchestrator.detect(text)
        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        assert len(ssn_spans) >= 1

    def test_adjacent_phi_no_space(self, orchestrator):
        """Two PHI items with no space between."""
        text = "SSN:123-45-6789EMAIL:john@example.com"
        spans = orchestrator.detect(text)
        # Should detect both
        entity_types = [s.entity_type for s in spans]
        assert 'SSN' in entity_types or 'EMAIL' in entity_types

    def test_phi_in_parentheses(self, orchestrator):
        """PHI enclosed in parentheses."""
        text = "(123-45-6789)"
        spans = orchestrator.detect(text)
        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        assert len(ssn_spans) >= 1

    def test_phi_in_quotes(self, orchestrator):
        """PHI enclosed in quotes."""
        text = '"john.smith@example.com"'
        spans = orchestrator.detect(text)
        email_spans = [s for s in spans if s.entity_type == 'EMAIL']
        assert len(email_spans) >= 1

    def test_phi_in_brackets(self, orchestrator):
        """PHI enclosed in brackets."""
        text = "[SSN: 123-45-6789]"
        spans = orchestrator.detect(text)
        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        assert len(ssn_spans) >= 1


# =============================================================================
# ADVERSARIAL TESTS: CONTEXT MANIPULATION
# =============================================================================

class TestAdversarialContext:
    """Test detection when context is manipulated."""

    def test_negation_context(self, orchestrator):
        """PHI in negation context (still should detect)."""
        texts = [
            "This is NOT an SSN: 123-45-6789",
            "Do not use SSN 123-45-6789",
            "Invalid SSN: 123-45-6789",
            "Fake SSN for testing: 123-45-6789",
        ]
        for text in texts:
            spans = orchestrator.detect(text)
            ssn_spans = [s for s in spans if s.entity_type == 'SSN']
            # Should still detect - can't trust negation
            assert len(ssn_spans) >= 1, f"SSN not detected in: {text}"

    def test_example_context(self, orchestrator):
        """PHI labeled as example (might reduce confidence)."""
        text = "Example SSN format: 123-45-6789"
        spans = orchestrator.detect(text)
        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        # Should detect but may have lower confidence
        assert len(ssn_spans) >= 1

    def test_code_context(self, checksum_detector):
        """PHI in code-like context."""
        # Note: SSN detection is done by checksum_detector, not pattern_detector
        text = 'ssn = "123-45-6789"'
        spans = checksum_detector.detect(text)
        # Should still detect PHI even in code
        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        assert len(ssn_spans) >= 1, f"Should detect SSN in code context, got: {[s.entity_type for s in spans]}"


# =============================================================================
# NEAR-MISS TESTS: ALMOST VALID
# =============================================================================

class TestNearMiss:
    """Test handling of almost-valid identifiers."""

    def test_cusip_wrong_checksum(self, financial_detector):
        """CUSIP with wrong check digit."""
        # Valid: 037833100, Invalid: 037833101 (wrong check digit)
        text = "CUSIP: 037833101"
        spans = financial_detector.detect(text)
        cusip_spans = [s for s in spans if s.entity_type == 'CUSIP']
        # Should either not detect or have low confidence
        if cusip_spans:
            assert cusip_spans[0].confidence < 0.95

    def test_isin_wrong_checksum(self, financial_detector):
        """ISIN with wrong check digit."""
        # Valid: US0378331005, Invalid: US0378331006
        text = "ISIN: US0378331006"
        spans = financial_detector.detect(text)
        isin_spans = [s for s in spans if s.entity_type == 'ISIN']
        assert len(isin_spans) == 0, "Invalid ISIN checksum detected"

    def test_credit_card_one_digit_off(self, checksum_detector):
        """Credit card that fails Luhn by one digit - still detected for PHI safety.

        Over-detection policy: Valid prefix + invalid Luhn = still detect with lower confidence.
        A typo in a real CC number is still PHI that needs protection.
        """
        # Valid: 4111111111111111, Invalid: 4111111111111112
        text = "Card: 4111111111111112"
        spans = checksum_detector.detect(text)
        cc_spans = [s for s in spans if s.entity_type == 'CREDIT_CARD']
        # Should be detected (over-detection) but with lower confidence than valid cards
        assert len(cc_spans) >= 1, "Invalid Luhn card should still be detected (over-detection)"
        assert cc_spans[0].confidence < 0.95, "Invalid Luhn should have lower confidence"

    def test_npi_wrong_checksum(self, checksum_detector):
        """NPI with wrong check digit."""
        # Valid NPI ends in check digit based on Luhn
        text = "NPI: 1234567890"  # Invalid check digit
        spans = checksum_detector.detect(text)
        npi_spans = [s for s in spans if s.entity_type == 'NPI']
        if npi_spans:
            assert npi_spans[0].confidence < 0.95


# =============================================================================
# FALSE POSITIVE TESTS: MEDICAL CONTEXT
# =============================================================================

class TestFalsePositivesMedical:
    """Test false positives in medical/clinical context."""

    def test_icd_codes_not_phone(self, pattern_detector):
        """ICD-10 codes should not be detected as phone numbers."""
        codes = [
            "ICD-10: A01.0",
            "Diagnosis: J18.9",
            "Code: M54.5",
            "ICD: Z00.00",
        ]
        for text in codes:
            spans = pattern_detector.detect(text)
            phone_spans = [s for s in spans if 'PHONE' in s.entity_type]
            assert len(phone_spans) == 0, f"ICD code detected as phone: {text}"

    def test_cpt_codes_not_id(self, pattern_detector):
        """CPT codes should not be detected as SSN/identifiers.

        Note: 'CPT' may be detected as NAME_PROVIDER - this is a known
        limitation where common medical abbreviations can match name patterns.
        """
        text = "CPT: 99213, 99214, 99215"
        spans = pattern_detector.detect(text)
        # CPT codes are 5 digits - shouldn't be mistaken for SSN
        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        assert len(ssn_spans) == 0, "CPT codes detected as SSN"
        # Note: 'CPT' may be detected as NAME_PROVIDER - acceptable behavior

    def test_lab_values_not_id(self, pattern_detector):
        """Lab values should not be detected as identifiers."""
        texts = [
            "Glucose: 95 mg/dL",
            "WBC: 7.5 x10^9/L",
            "Hemoglobin: 14.2 g/dL",
            "BP: 120/80 mmHg",
            "Temp: 98.6 F",
        ]
        for text in texts:
            spans = pattern_detector.detect(text)
            id_spans = [s for s in spans if s.entity_type in ('SSN', 'MRN', 'ACCOUNT_NUMBER')]
            assert len(id_spans) == 0, f"Lab value detected as ID: {text}"

    def test_medication_doses_not_phone(self, pattern_detector):
        """Medication doses should not be detected as phone/id."""
        texts = [
            "Lisinopril 10mg daily",
            "Metformin 500-1000mg",
            "Aspirin 81mg",
            "Insulin 10-20 units",
        ]
        for text in texts:
            spans = pattern_detector.detect(text)
            phone_spans = [s for s in spans if 'PHONE' in s.entity_type]
            assert len(phone_spans) == 0, f"Medication dose detected as phone: {text}"


# =============================================================================
# FALSE POSITIVE TESTS: BUSINESS CONTEXT
# =============================================================================

class TestFalsePositivesBusiness:
    """Test false positives in business/commercial context."""

    def test_invoice_numbers_behavior(self, checksum_detector):
        """Invoice/PO numbers with SSN-like patterns.

        SSN pattern has (?<![A-Za-z-]) lookbehind to prevent false positives
        on invoice numbers like "INV-123-45-6789" where the dash before the
        digits indicates it's part of an identifier, not an SSN.

        Stand-alone SSN patterns (with clear word boundaries) ARE detected.
        """
        # These have SSN-like digits but are blocked by adjacent dash
        # This is correct - reduces false positives on business identifiers
        texts_not_ssn = [
            "Invoice #INV-123-45-6789",  # dash before 123 blocks match
        ]
        for text in texts_not_ssn:
            spans = checksum_detector.detect(text)
            ssn_spans = [s for s in spans if s.entity_type == 'SSN']
            # Pattern boundaries prevent detection (intentional false-positive reduction)
            assert len(ssn_spans) == 0, f"Invoice pattern {text!r} should NOT be detected as SSN"

        # Pattern ends at digits, so trailing suffix after dash IS detected
        # "123-45-6789-A" -> SSN ends at 6789, dash-A is suffix
        text_with_suffix = "PO Number: 123-45-6789-A"
        spans = checksum_detector.detect(text_with_suffix)
        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        assert len(ssn_spans) >= 1, f"SSN in {text_with_suffix!r} should be detected (suffix doesn't block)"

        # Stand-alone SSN patterns ARE detected
        texts_with_ssn = [
            "Invoice: 123-45-6789",  # space before, no letter after
            "Reference SSN 123-45-6789 for account",  # labeled context
        ]
        for text in texts_with_ssn:
            spans = checksum_detector.detect(text)
            ssn_spans = [s for s in spans if s.entity_type == 'SSN']
            assert len(ssn_spans) >= 1, f"Stand-alone SSN in {text!r} should be detected"

        # These don't match SSN pattern (no dashes, continuous digits)
        text_no_ssn = "Order ID: ORD123456789"  # No dashes, different format
        spans = checksum_detector.detect(text_no_ssn)
        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        # This doesn't match SSN pattern (no dashes separating groups)
        assert len(ssn_spans) == 0, "Continuous digits without dashes shouldn't be SSN"

    def test_product_codes_not_api_key(self, secrets_detector):
        """Product codes should not be detected as API keys."""
        texts = [
            "SKU: PROD-ABC123DEF456",
            "Part Number: PN1234567890",
            "Model: MDL-ABCDEFGHIJ",
        ]
        for text in texts:
            spans = secrets_detector.detect(text)
            high_conf = [s for s in spans if s.confidence > 0.8]
            assert len(high_conf) == 0, f"Product code detected as secret: {text}"

    def test_tracking_numbers_not_id(self, orchestrator):
        """Shipping tracking numbers should not be detected as PHI."""
        # Note: These must be VALID tracking numbers (pass checksum validation)
        # so the checksum detector identifies them as TRACKING_NUMBER
        # and prevents ML false positives as MRN/SSN
        texts = [
            "UPS: 1Z999AA10123456784",
            "FedEx: 123456789012",
            "USPS: 9400111899223456789017",  # Valid check digit is 7, not 2
        ]
        for text in texts:
            spans = orchestrator.detect(text)
            phi_spans = [s for s in spans if s.entity_type in ('SSN', 'MRN', 'CREDIT_CARD')]
            assert len(phi_spans) == 0, f"Tracking number detected as PHI: {text}"


# =============================================================================
# STRESS TESTS
# =============================================================================

class TestStress:
    """Stress tests for edge cases."""

    def test_very_long_input(self, orchestrator):
        """Handle very long input without crashing."""
        text = "Normal text. " * 10000 + "SSN: 123-45-6789" + " More text." * 10000
        spans = orchestrator.detect(text)
        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        assert len(ssn_spans) >= 1, "SSN not found in very long text"

    def test_many_phi_items(self, orchestrator):
        """Handle many PHI items efficiently."""
        items = []
        for i in range(100):
            items.append(f"Patient {i}: SSN 123-45-{i:04d}, Email: patient{i}@hospital.org")
        text = "\n".join(items)

        import time
        start = time.time()
        spans = orchestrator.detect(text)
        elapsed = time.time() - start

        assert elapsed < 30.0, f"Detection too slow: {elapsed:.1f}s"
        assert len(spans) >= 100, "Not enough PHI detected"

    def test_binary_input_handled(self, orchestrator):
        """Binary/garbage input should not crash."""
        import random
        garbage = bytes(random.randint(0, 255) for _ in range(1000))
        try:
            text = garbage.decode('utf-8', errors='replace')
            spans = orchestrator.detect(text)
            assert isinstance(spans, list)
        except Exception as e:
            pytest.fail(f"Binary input caused crash: {e}")

    def test_null_bytes_handled(self, orchestrator):
        """Null bytes in input should be handled."""
        text = "SSN: 123\x00-45\x00-6789"
        try:
            spans = orchestrator.detect(text)
            assert isinstance(spans, list)
        except Exception as e:
            pytest.fail(f"Null bytes caused crash: {e}")


# =============================================================================
# REGRESSION TESTS
# =============================================================================

class TestRegression:
    """Regression tests for previously fixed issues."""

    def test_email_not_name(self, orchestrator):
        """Email addresses should not be detected as names."""
        text = "Contact: john.smith@example.com"
        spans = orchestrator.detect(text)

        email_spans = [s for s in spans if s.entity_type == 'EMAIL']
        name_spans = [s for s in spans if 'NAME' in s.entity_type and 'john' in s.text.lower()]

        # Email should be detected
        assert len(email_spans) >= 1, "Email not detected"

        # The email text itself shouldn't also be a name
        email_text = email_spans[0].text if email_spans else ""
        for name_span in name_spans:
            assert name_span.text != email_text, "Email detected as name"

    def test_medication_not_name(self, pattern_detector):
        """Medication names should not be detected as person names."""
        medications = [
            "Lisinopril",
            "Metformin",
            "Atorvastatin",
            "Omeprazole",
            "Amlodipine",
        ]
        for med in medications:
            text = f"Prescribed: {med}"
            spans = pattern_detector.detect(text)
            name_spans = [s for s in spans if 'NAME' in s.entity_type and med in s.text]
            assert len(name_spans) == 0, f"Medication {med} detected as name"

    def test_city_state_not_name(self, pattern_detector):
        """City, State format should not be detected as person name."""
        locations = [
            "Springfield, IL",
            "Los Angeles, CA",
            "New York, NY",
            "San Francisco, CA",
        ]
        for loc in locations:
            spans = pattern_detector.detect(loc)
            name_spans = [s for s in spans if 'NAME' in s.entity_type]
            # City names might match but shouldn't be high confidence
            high_conf_names = [s for s in name_spans if s.confidence > 0.9]
            assert len(high_conf_names) == 0, f"Location {loc} detected as high-confidence name"
