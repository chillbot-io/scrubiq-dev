"""
Tests for Checksum Validation Functions (checksum.py).

Tests cover:
1. luhn_check() - Luhn algorithm for credit cards/NPI
2. validate_ssn() - SSN validation with confidence scoring
3. validate_credit_card() - CC validation with prefix check
4. validate_npi() - NPI validation
5. validate_dea() - DEA number validation
6. validate_iban() - IBAN validation
7. validate_vin() - VIN validation
8. validate_aba_routing() - ABA routing number validation
"""

import pytest

from chief_resident.detectors.checksum import (
    luhn_check,
    validate_ssn,
    validate_credit_card,
    validate_npi,
    validate_dea,
    validate_iban,
    validate_vin,
    validate_aba_routing,
)


# =============================================================================
# LUHN ALGORITHM TESTS
# =============================================================================

class TestLuhnCheck:
    """Tests for Luhn checksum algorithm."""

    @pytest.mark.parametrize("number,expected", [
        # Valid Luhn numbers
        ("79927398713", True),  # Classic test
        ("4111111111111111", True),  # Visa test card
        ("5500000000000004", True),  # Mastercard test
        ("340000000000009", True),  # Amex test
        ("6011000000000004", True),  # Discover test

        # Invalid Luhn numbers
        ("79927398710", False),
        ("4111111111111112", False),
        ("1234567890123456", False),
        ("0000000000000000", True),  # All zeros pass Luhn

        # Edge cases
        ("1", False),  # Single digit
        ("", False),  # Empty - should return False
    ])
    def test_luhn_check(self, number, expected):
        """Test Luhn checksum for {number}."""
        result = luhn_check(number)
        assert result == expected, f"luhn_check('{number}') = {result}, expected {expected}"

    def test_luhn_ignores_non_digits(self):
        """Luhn should work with formatted numbers."""
        # Same number, different formats
        assert luhn_check("4111-1111-1111-1111") == luhn_check("4111111111111111")
        assert luhn_check("4111 1111 1111 1111") == luhn_check("4111111111111111")


# =============================================================================
# SSN VALIDATION TESTS
# =============================================================================

class TestValidateSSN:
    """Tests for SSN validation."""

    def test_valid_ssn_high_confidence(self):
        """Valid SSN format with valid area/group/serial."""
        is_valid, confidence = validate_ssn("078-05-1120")
        assert is_valid is True
        assert confidence >= 0.95

    def test_valid_ssn_without_dashes(self):
        """Valid SSN without separators."""
        is_valid, confidence = validate_ssn("078051120")
        assert is_valid is True
        assert confidence >= 0.95

    def test_invalid_area_000(self):
        """Area 000 is invalid - detect with lower confidence for review."""
        is_valid, confidence = validate_ssn("000-12-3456")
        # Should still detect (looks like SSN, could be PHI) but lower confidence
        assert is_valid is True
        assert confidence < 0.90, f"Invalid area 000 should have lower confidence, got {confidence}"

    def test_invalid_area_666(self):
        """Area 666 is invalid - detect with lower confidence for review."""
        is_valid, confidence = validate_ssn("666-12-3456")
        assert is_valid is True
        assert confidence < 0.90, f"Invalid area 666 should have lower confidence, got {confidence}"

    def test_invalid_area_900_plus(self):
        """Areas 900-999 are invalid - detect with lower confidence."""
        is_valid, confidence = validate_ssn("900-12-3456")
        assert is_valid is True
        assert confidence < 0.90, f"Invalid area 900+ should have lower confidence, got {confidence}"

    def test_invalid_group_00(self):
        """Group 00 is invalid - detect with lower confidence."""
        is_valid, confidence = validate_ssn("123-00-4567")
        assert is_valid is True
        assert confidence < 0.90, f"Invalid group 00 should have lower confidence, got {confidence}"

    def test_invalid_serial_0000(self):
        """Serial 0000 is invalid - detect with lower confidence."""
        is_valid, confidence = validate_ssn("123-45-0000")
        assert is_valid is True
        assert confidence < 0.90, f"Invalid serial 0000 should have lower confidence, got {confidence}"

    def test_wrong_length(self):
        """Wrong length should not validate."""
        is_valid, _ = validate_ssn("12345678")  # 8 digits
        assert is_valid is False

        is_valid, _ = validate_ssn("1234567890")  # 10 digits
        assert is_valid is False

    def test_non_numeric(self):
        """Non-numeric input should not validate."""
        is_valid, _ = validate_ssn("ABC-DE-FGHI")
        assert is_valid is False


# =============================================================================
# CREDIT CARD VALIDATION TESTS
# =============================================================================

class TestValidateCreditCard:
    """Tests for credit card validation."""

    @pytest.mark.parametrize("card,expected", [
        # Valid cards (Luhn-valid test numbers)
        ("4111111111111111", True),  # Visa
        ("5500000000000004", True),  # Mastercard
        ("340000000000009", True),  # Amex
        ("6011000000000004", True),  # Discover
        ("3530111333300000", True),  # JCB

        # Invalid Luhn
        ("4111111111111112", False),
        ("1234567890123456", False),

        # Invalid prefix
        ("0111111111111111", False),
        ("9999999999999999", False),
    ])
    def test_credit_card_validation(self, card, expected):
        """Test credit card validation for {card[:4]}..."""
        is_valid, confidence = validate_credit_card(card)
        assert is_valid == expected, f"validate_credit_card('{card}') = {is_valid}, expected {expected}"

    def test_visa_valid(self):
        """Visa cards start with 4."""
        is_valid, confidence = validate_credit_card("4111111111111111")
        assert is_valid is True
        assert confidence >= 0.95

    def test_mastercard_valid(self):
        """Mastercard starts with 51-55 or 2221-2720."""
        # Classic range
        is_valid, _ = validate_credit_card("5500000000000004")
        assert is_valid is True

    def test_amex_valid(self):
        """Amex starts with 34 or 37."""
        is_valid, _ = validate_credit_card("340000000000009")
        assert is_valid is True

    def test_wrong_length(self):
        """Cards must be 13-19 digits."""
        is_valid, _ = validate_credit_card("411111111111")  # 12 digits
        assert is_valid is False

        is_valid, _ = validate_credit_card("41111111111111111111")  # 20 digits
        assert is_valid is False

    def test_with_formatting(self):
        """Formatted cards should validate."""
        is_valid, _ = validate_credit_card("4111-1111-1111-1111")
        assert is_valid is True

        is_valid, _ = validate_credit_card("4111 1111 1111 1111")
        assert is_valid is True


# =============================================================================
# NPI VALIDATION TESTS
# =============================================================================

class TestValidateNPI:
    """Tests for NPI (National Provider Identifier) validation."""

    def test_valid_npi(self):
        """Valid NPI with correct check digit."""
        # NPI uses Luhn with prefix 80840
        is_valid, confidence = validate_npi("1234567893")
        assert is_valid is True
        assert confidence >= 0.95

    def test_invalid_check_digit(self):
        """Invalid check digit should fail."""
        is_valid, _ = validate_npi("1234567890")
        assert is_valid is False

    def test_wrong_length(self):
        """NPI must be exactly 10 digits."""
        is_valid, _ = validate_npi("123456789")  # 9 digits
        assert is_valid is False

        is_valid, _ = validate_npi("12345678901")  # 11 digits
        assert is_valid is False

    def test_non_numeric(self):
        """Non-numeric should fail."""
        is_valid, _ = validate_npi("123456789A")
        assert is_valid is False


# =============================================================================
# DEA VALIDATION TESTS
# =============================================================================

class TestValidateDEA:
    """Tests for DEA number validation."""

    def test_valid_dea_format(self):
        """Valid DEA number format."""
        # DEA format: 2 letters + 7 digits, with checksum
        # First letter is registrant type (A, B, C, D, E, F, G, H, J, K, L, M, P, R, S, T, U, X)
        # Second letter starts practitioner's last name
        is_valid, confidence = validate_dea("AB1234563")
        assert is_valid is True

    def test_first_letter_validation(self):
        """DEA validation checks format and checksum, not specific letter codes.

        The implementation accepts any alphabetic first letter if the
        checksum is valid. Strict registrant code validation (A,B,C,D,E,F,G,H,
        J,K,L,M,N,P,R,S,T,U,X) is not enforced - this is a lenient check.
        """
        # Z is technically not a standard DEA registrant code, but the
        # implementation accepts it if format and checksum are valid
        is_valid, _ = validate_dea("ZB1234563")  # Z + valid checksum
        # Implementation accepts any alpha first char with valid checksum
        assert is_valid is True

    def test_non_alpha_first_char_fails(self):
        """Non-alphabetic first character should fail."""
        is_valid, _ = validate_dea("1B1234563")  # Digit as first char
        assert is_valid is False

    def test_invalid_checksum(self):
        """Invalid checksum should fail."""
        is_valid, _ = validate_dea("AB1234560")
        assert is_valid is False

    def test_wrong_length(self):
        """DEA must be exactly 9 characters."""
        is_valid, _ = validate_dea("AB123456")  # 8 chars
        assert is_valid is False


# =============================================================================
# IBAN VALIDATION TESTS
# =============================================================================

class TestValidateIBAN:
    """Tests for IBAN validation."""

    @pytest.mark.parametrize("iban,expected", [
        # Valid IBANs (mod-97 checksum)
        ("DE89370400440532013000", True),  # Germany
        ("GB82WEST12345698765432", True),  # UK
        ("FR7630006000011234567890189", True),  # France

        # Invalid checksum
        ("DE89370400440532013001", False),
        ("GB82WEST12345698765433", False),
    ])
    def test_iban_validation(self, iban, expected):
        """Test IBAN validation for {iban[:4]}..."""
        is_valid, _ = validate_iban(iban)
        assert is_valid == expected

    def test_iban_with_spaces(self):
        """IBAN with spaces should still validate."""
        is_valid, _ = validate_iban("DE89 3704 0044 0532 0130 00")
        assert is_valid is True

    def test_too_short(self):
        """Too short IBAN should fail."""
        is_valid, _ = validate_iban("DE893704")
        assert is_valid is False


# =============================================================================
# VIN VALIDATION TESTS
# =============================================================================

class TestValidateVIN:
    """Tests for VIN (Vehicle Identification Number) validation."""

    def test_valid_vin(self):
        """Valid VIN with correct check digit."""
        # VIN is 17 chars with position 9 as check digit
        is_valid, confidence = validate_vin("1HGCM82633A004352")
        assert is_valid is True

    def test_invalid_check_digit(self):
        """Invalid check digit should fail."""
        is_valid, _ = validate_vin("1HGCM82633A004350")  # Changed check digit
        assert is_valid is False

    def test_wrong_length(self):
        """VIN must be exactly 17 characters."""
        is_valid, _ = validate_vin("1HGCM82633A00435")  # 16 chars
        assert is_valid is False

        is_valid, _ = validate_vin("1HGCM82633A0043522")  # 18 chars
        assert is_valid is False

    def test_invalid_characters(self):
        """VIN cannot contain I, O, Q."""
        is_valid, _ = validate_vin("1HGCM82I33A004352")  # Has I
        assert is_valid is False

        is_valid, _ = validate_vin("1HGCM82O33A004352")  # Has O
        assert is_valid is False

        is_valid, _ = validate_vin("1HGCM82Q33A004352")  # Has Q
        assert is_valid is False


# =============================================================================
# ABA ROUTING NUMBER TESTS
# =============================================================================

class TestValidateABARouting:
    """Tests for ABA routing number validation."""

    @pytest.mark.parametrize("aba,expected", [
        # Valid routing numbers
        ("021000021", True),  # Chase
        ("011401533", True),  # Bank of America
        ("091000019", True),  # Wells Fargo

        # Invalid checksum
        ("021000020", False),
        ("123456789", False),
    ])
    def test_aba_validation(self, aba, expected):
        """Test ABA routing number validation."""
        is_valid, _ = validate_aba_routing(aba)
        assert is_valid == expected

    def test_wrong_length(self):
        """ABA must be exactly 9 digits."""
        is_valid, _ = validate_aba_routing("02100002")  # 8 digits
        assert is_valid is False

        is_valid, _ = validate_aba_routing("0210000210")  # 10 digits
        assert is_valid is False


# =============================================================================
# EDGE CASES
# =============================================================================

class TestEdgeCases:
    """Edge case tests for checksum validation."""

    def test_empty_string_handling(self):
        """Empty strings should not validate."""
        assert luhn_check("") is False
        assert validate_ssn("")[0] is False
        assert validate_credit_card("")[0] is False
        assert validate_npi("")[0] is False

    def test_whitespace_handling(self):
        """Whitespace should be stripped before validation."""
        # Valid SSN with leading/trailing whitespace should still validate
        is_valid, confidence = validate_ssn("  078-05-1120  ")
        assert is_valid is True, "Should strip whitespace and validate"

    def test_special_characters_rejected(self):
        """Special characters should cause rejection (not valid SSN format)."""
        is_valid, _ = validate_ssn("123@45#6789")
        assert is_valid is False, "SSN with special characters should be rejected"

    def test_unicode_digits_rejected(self):
        """Unicode/fullwidth digits should be rejected (security: no normalization)."""
        # Fullwidth digits: １２３４５６７８９
        is_valid, _ = validate_ssn("１２３-４５-６７８９")
        assert is_valid is False, "Unicode digits should be rejected to prevent evasion"

    def test_very_long_input(self):
        """Very long input strings."""
        long_input = "1" * 1000
        is_valid, _ = validate_credit_card(long_input)
        assert is_valid is False  # Too long


# =============================================================================
# CONFIDENCE SCORING TESTS
# =============================================================================

class TestConfidenceScoring:
    """Tests for confidence score calculation."""

    def test_ssn_confidence_tiers(self):
        """SSN confidence should vary by validity."""
        # Fully valid
        is_valid, conf_valid = validate_ssn("078-05-1120")

        # Invalid area (000)
        is_valid, conf_000 = validate_ssn("000-05-1120")

        # Invalid area (666)
        is_valid, conf_666 = validate_ssn("666-05-1120")

        # Valid should have highest confidence
        if conf_valid > 0 and conf_000 > 0:
            assert conf_valid >= conf_000

    def test_credit_card_high_confidence(self):
        """Valid credit cards should have high confidence."""
        is_valid, confidence = validate_credit_card("4111111111111111")
        assert is_valid is True
        assert confidence >= 0.95

    def test_npi_high_confidence(self):
        """Valid NPI should have high confidence."""
        is_valid, confidence = validate_npi("1234567893")
        assert is_valid is True
        assert confidence >= 0.95


# =============================================================================
# PERFORMANCE TESTS
# =============================================================================

class TestPerformance:
    """Performance tests for validation functions."""

    def test_bulk_luhn_validation(self):
        """Bulk Luhn validation should be fast."""
        import time

        numbers = [f"411111111111111{i % 10}" for i in range(1000)]

        start = time.time()
        for num in numbers:
            luhn_check(num)
        elapsed = time.time() - start

        assert elapsed < 1.0, f"Bulk Luhn took too long: {elapsed:.2f}s"

    def test_bulk_ssn_validation(self):
        """Bulk SSN validation should be fast."""
        import time

        ssns = [f"{i:03d}-{(i*2) % 100:02d}-{(i*3) % 10000:04d}" for i in range(1, 1000)]

        start = time.time()
        for ssn in ssns:
            validate_ssn(ssn)
        elapsed = time.time() - start

        assert elapsed < 1.0, f"Bulk SSN validation took too long: {elapsed:.2f}s"
