"""
Property-Based Tests for ScrubIQ using Hypothesis.

HARDCORE TESTING PHILOSOPHY:
- If hypothesis is not installed, tests FAIL (not skip)
- Properties must ALWAYS hold - no flaky exceptions
- Every invariant violation is a real bug

These property tests verify:
1. Validators produce consistent results for same input
2. Token generation maintains security invariants
3. Redaction never leaks PHI (the most critical property)
4. Pipeline handles arbitrary Unicode without crashing
5. Luhn, MBI, SSN, NPI, DEA checksums have mathematical properties
"""

import re
import string
from typing import Optional

import pytest

# HARDCORE: If hypothesis not installed, tests FAIL
from hypothesis import given, strategies as st, assume, settings, HealthCheck

from scrubiq.files.document_templates import (
    validate_luhn,
    validate_medicare_mbi,
    validate_ssn,
    validate_npi,
    validate_dea,
    validate_date,
)


# =============================================================================
# CUSTOM STRATEGIES
# =============================================================================

# Strategy for generating valid credit card numbers (Luhn-valid)
def luhn_checksum(card_number: str) -> int:
    """Calculate Luhn checksum digit."""
    digits = [int(d) for d in card_number]
    odd_digits = digits[-1::-2]
    even_digits = digits[-2::-2]
    total = sum(odd_digits)
    for d in even_digits:
        doubled = d * 2
        total += doubled if doubled < 10 else doubled - 9
    return (10 - (total % 10)) % 10


@st.composite
def valid_luhn_numbers(draw, length=16):
    """Generate valid Luhn numbers of specified length."""
    # Generate n-1 random digits
    prefix = draw(st.text(alphabet="0123456789", min_size=length-1, max_size=length-1))
    # Calculate check digit
    check = luhn_checksum(prefix + "0")
    return prefix + str(check)


@st.composite
def valid_ssn(draw):
    """Generate valid SSN format (may not pass area rules)."""
    # Area: 001-665, 667-899 (excluding 666, 900-999)
    area = draw(st.integers(min_value=1, max_value=899).filter(lambda x: x != 666 and x < 900))
    group = draw(st.integers(min_value=1, max_value=99))
    serial = draw(st.integers(min_value=1, max_value=9999))
    return f"{area:03d}-{group:02d}-{serial:04d}"


@st.composite
def valid_mbi(draw):
    """Generate structurally valid MBI (Medicare Beneficiary Identifier).

    MBI Format: C-A-AN-N-A-AN-N-A-A-NN
    Position 1: 1-9 (numeric, not 0)
    Position 2: A-Z excluding S,L,O,I,B,Z (alpha)
    Position 3: 0-9 or A-Z excluding S,L,O,I,B,Z (alphanumeric)
    Position 4: 0-9 (numeric)
    Position 5: A-Z excluding S,L,O,I,B,Z (alpha)
    Position 6: 0-9 or A-Z excluding S,L,O,I,B,Z (alphanumeric)
    Position 7: 0-9 (numeric)
    Position 8: A-Z excluding S,L,O,I,B,Z (alpha)
    Position 9: A-Z excluding S,L,O,I,B,Z (alpha)
    Position 10-11: 0-9 (numeric)
    """
    valid_alpha = "ACDEFGHJKMNPQRTUVWXY"  # Excludes S,L,O,I,B,Z
    valid_alnum = valid_alpha + "0123456789"

    pos1 = draw(st.sampled_from("123456789"))  # 1-9
    pos2 = draw(st.sampled_from(valid_alpha))   # Alpha
    pos3 = draw(st.sampled_from(valid_alnum))   # Alphanumeric
    pos4 = draw(st.sampled_from("0123456789"))  # Numeric
    pos5 = draw(st.sampled_from(valid_alpha))   # Alpha
    pos6 = draw(st.sampled_from(valid_alnum))   # Alphanumeric
    pos7 = draw(st.sampled_from("0123456789"))  # Numeric
    pos8 = draw(st.sampled_from(valid_alpha))   # Alpha
    pos9 = draw(st.sampled_from(valid_alpha))   # Alpha
    pos10 = draw(st.sampled_from("0123456789")) # Numeric
    pos11 = draw(st.sampled_from("0123456789")) # Numeric

    return f"{pos1}{pos2}{pos3}{pos4}{pos5}{pos6}{pos7}{pos8}{pos9}{pos10}{pos11}"


@st.composite
def valid_npi(draw):
    """Generate valid NPI (10 digits with Luhn-80840 check)."""
    # NPI uses Luhn with 80840 prefix for check calculation
    prefix = "80840"
    # Generate 9 random digits (NPI is 10 digits, first 9 + check)
    digits = draw(st.text(alphabet="0123456789", min_size=9, max_size=9))
    # Calculate check digit using full 80840 + 9 digits + check
    full_for_check = prefix + digits
    check = luhn_checksum(full_for_check + "0")
    return digits + str(check)


@st.composite
def valid_dea(draw):
    """Generate valid DEA registration number."""
    # First letter: registrant type (A,B,C,D,E,F,G,H,J,K,L,M,P,R,S,T,U,X)
    first = draw(st.sampled_from("ABCDEFGHJKLMPRSTUX"))
    # Second letter: first letter of registrant's last name
    second = draw(st.sampled_from(string.ascii_uppercase))
    # 6 digits
    digits = [draw(st.integers(min_value=0, max_value=9)) for _ in range(6)]
    # Check digit: (sum of 1st, 3rd, 5th + 2*(sum of 2nd, 4th, 6th)) mod 10
    check = (digits[0] + digits[2] + digits[4] + 2 * (digits[1] + digits[3] + digits[5])) % 10
    return f"{first}{second}{''.join(str(d) for d in digits)}{check}"


# Strategy for PHI-like text
phi_names = st.sampled_from([
    "John Smith", "Jane Doe", "Robert Johnson", "Mary Williams",
    "James Brown", "Patricia Davis", "Michael Miller", "Linda Wilson",
])

phi_dates = st.sampled_from([
    "01/15/1980", "12/31/1990", "06/20/1975", "03/10/2000",
    "1980-01-15", "January 15, 1980", "15-Jan-1980",
])

phi_phones = st.sampled_from([
    "555-123-4567", "(555) 123-4567", "555.123.4567", "5551234567",
])


# =============================================================================
# LUHN VALIDATION PROPERTIES
# =============================================================================

class TestLuhnProperties:
    """Property-based tests for Luhn algorithm."""

    @given(valid_luhn_numbers())
    def test_valid_luhn_always_validates(self, number: str):
        """Property: Generated valid Luhn numbers always validate."""
        assert validate_luhn(number) is True

    @given(st.text(alphabet="0123456789", min_size=16, max_size=16))
    def test_luhn_is_deterministic(self, number: str):
        """Property: Same input always produces same result."""
        result1 = validate_luhn(number)
        result2 = validate_luhn(number)
        assert result1 == result2

    @given(valid_luhn_numbers())
    def test_changing_one_digit_invalidates(self, number: str):
        """Property: Changing any single digit invalidates Luhn check."""
        # Pick a random position and change that digit
        for pos in range(len(number)):
            original_digit = int(number[pos])
            # Change to different digit
            new_digit = (original_digit + 1) % 10
            corrupted = number[:pos] + str(new_digit) + number[pos+1:]
            # Changed number should be invalid (Luhn detects single-digit errors)
            assert validate_luhn(corrupted) is False, \
                f"Corrupted {corrupted} (from {number}) should be invalid"

    @given(st.text(alphabet="0123456789", min_size=2, max_size=30))
    def test_luhn_handles_any_digit_string(self, number: str):
        """Property: Luhn never crashes on digit strings."""
        # Should return True or False, never crash
        result = validate_luhn(number)
        assert isinstance(result, bool)

    @given(st.text(min_size=0, max_size=50))
    def test_luhn_handles_arbitrary_text(self, text: str):
        """Property: Luhn handles arbitrary text (strips non-digits)."""
        # Should not crash
        result = validate_luhn(text)
        assert isinstance(result, bool)

    @given(valid_luhn_numbers())
    def test_transposing_adjacent_digits_invalidates(self, number: str):
        """Property: Transposing adjacent digits invalidates Luhn check.

        Luhn is specifically designed to catch transposition errors,
        which are the most common human data entry errors.
        """
        # Try all adjacent transpositions
        for pos in range(len(number) - 1):
            if number[pos] != number[pos + 1]:  # Only different digits
                # Swap adjacent digits
                transposed = (
                    number[:pos] +
                    number[pos + 1] +
                    number[pos] +
                    number[pos + 2:]
                )
                assert validate_luhn(transposed) is False, \
                    f"Luhn should detect transposition: {number} -> {transposed}"


# =============================================================================
# MBI VALIDATION PROPERTIES
# =============================================================================

class TestMBIProperties:
    """Property-based tests for Medicare MBI validation."""

    @given(valid_mbi())
    def test_valid_mbi_always_validates(self, mbi: str):
        """Property: Generated valid MBIs always validate."""
        assert validate_medicare_mbi(mbi) is True, f"Valid MBI {mbi} should validate"

    @given(valid_mbi())
    def test_mbi_with_dashes_validates(self, mbi: str):
        """Property: MBI with dashes at standard positions validates."""
        # Standard format: NAAN-AAN-AANN -> positions 4 and 8
        formatted = f"{mbi[:4]}-{mbi[4:7]}-{mbi[7:]}"
        assert validate_medicare_mbi(formatted) is True

    @given(valid_mbi())
    def test_mbi_is_case_insensitive(self, mbi: str):
        """Property: MBI validation is case insensitive."""
        assert validate_medicare_mbi(mbi.lower()) is True
        assert validate_medicare_mbi(mbi.upper()) is True

    @given(st.text(min_size=0, max_size=20))
    def test_mbi_handles_arbitrary_text(self, text: str):
        """Property: MBI validation never crashes."""
        result = validate_medicare_mbi(text)
        assert isinstance(result, bool)


# =============================================================================
# SSN VALIDATION PROPERTIES
# =============================================================================

class TestSSNProperties:
    """Property-based tests for SSN validation."""

    @given(valid_ssn())
    def test_valid_ssn_always_validates(self, ssn: str):
        """Property: Generated valid SSNs always validate."""
        assert validate_ssn(ssn) is True

    @given(valid_ssn())
    def test_ssn_formats_are_equivalent(self, ssn: str):
        """Property: Different SSN formats (dashes, spaces, none) are equivalent."""
        # Remove dashes
        plain = ssn.replace("-", "")
        # With spaces
        spaced = f"{plain[:3]} {plain[3:5]} {plain[5:]}"

        assert validate_ssn(ssn) == validate_ssn(plain) == validate_ssn(spaced)

    @given(st.integers(min_value=0, max_value=99), st.integers(min_value=1, max_value=99), st.integers(min_value=1, max_value=9999))
    def test_ssn_area_000_is_invalid(self, area: int, group: int, serial: int):
        """Property: SSN with area 000 is always invalid."""
        assume(area == 0)
        ssn = f"000-{group:02d}-{serial:04d}"
        assert validate_ssn(ssn) is False

    @given(st.integers(min_value=900, max_value=999), st.integers(min_value=1, max_value=99), st.integers(min_value=1, max_value=9999))
    def test_ssn_area_900_plus_is_invalid(self, area: int, group: int, serial: int):
        """Property: SSN with area 900-999 is always invalid."""
        ssn = f"{area:03d}-{group:02d}-{serial:04d}"
        assert validate_ssn(ssn) is False


# =============================================================================
# NPI VALIDATION PROPERTIES
# =============================================================================

class TestNPIProperties:
    """Property-based tests for NPI validation."""

    @given(valid_npi())
    def test_valid_npi_always_validates(self, npi: str):
        """Property: Generated valid NPIs always validate."""
        assert validate_npi(npi) is True, f"Valid NPI {npi} should validate"

    @given(st.text(alphabet="0123456789", min_size=10, max_size=10))
    def test_npi_is_deterministic(self, npi: str):
        """Property: Same NPI always produces same result."""
        result1 = validate_npi(npi)
        result2 = validate_npi(npi)
        assert result1 == result2

    @given(st.text(alphabet="0123456789", min_size=1, max_size=9))
    def test_short_npi_is_invalid(self, npi: str):
        """Property: NPI with less than 10 digits is invalid."""
        assert validate_npi(npi) is False

    @given(st.text(alphabet="0123456789", min_size=11, max_size=20))
    def test_long_npi_is_invalid(self, npi: str):
        """Property: NPI with more than 10 digits is invalid."""
        assert validate_npi(npi) is False


# =============================================================================
# DEA VALIDATION PROPERTIES
# =============================================================================

class TestDEAProperties:
    """Property-based tests for DEA validation."""

    @given(valid_dea())
    def test_valid_dea_always_validates(self, dea: str):
        """Property: Generated valid DEA numbers always validate."""
        assert validate_dea(dea) is True, f"Valid DEA {dea} should validate"

    @given(valid_dea())
    def test_dea_is_case_insensitive(self, dea: str):
        """Property: DEA validation is case insensitive."""
        assert validate_dea(dea.lower()) is True
        assert validate_dea(dea.upper()) is True

    @given(st.text(min_size=1, max_size=8))
    def test_short_dea_is_invalid(self, dea: str):
        """Property: DEA with less than 9 characters is invalid."""
        assert validate_dea(dea) is False

    @given(st.text(min_size=10, max_size=20))
    def test_long_dea_is_invalid(self, dea: str):
        """Property: DEA with more than 9 characters is invalid."""
        assert validate_dea(dea) is False

    @given(valid_dea())
    def test_changing_any_digit_invalidates_dea(self, dea: str):
        """Property: Changing any single digit invalidates DEA check.

        DEA checksum should detect single-digit errors in the numeric portion.
        """
        # DEA format: 2 letters + 7 digits (6 + check)
        # Change digits at positions 2-8 (the numeric part)
        for pos in range(2, 9):
            original_char = dea[pos]
            if original_char.isdigit():
                # Change to different digit
                new_digit = str((int(original_char) + 1) % 10)
                corrupted = dea[:pos] + new_digit + dea[pos+1:]
                assert validate_dea(corrupted) is False, \
                    f"DEA should detect single-digit error: {dea} -> {corrupted}"


# =============================================================================
# PIPELINE ROBUSTNESS PROPERTIES
# =============================================================================

class TestPipelineRobustness:
    """Property-based tests for pipeline robustness."""

    @pytest.fixture
    def pipeline_runner(self):
        """Create a pipeline runner for property tests."""
        from scrubiq.pipeline.runner import run_detection, run_post_processing, PipelineConfig
        from scrubiq.detectors import DetectorOrchestrator

        class Runner:
            def __init__(self):
                self.detectors = DetectorOrchestrator()
                self.config = PipelineConfig()

            def process(self, text: str):
                if not text.strip():
                    return {"redacted": text, "spans": []}

                normalized, spans = run_detection(text, self.detectors, self.config)
                spans = run_post_processing(normalized, spans, self.config)

                redacted = normalized
                sorted_spans = sorted(spans, key=lambda s: s.start, reverse=True)
                for i, span in enumerate(sorted_spans):
                    token = f"[{span.entity_type.upper()}_{i+1}]"
                    redacted = redacted[:span.start] + token + redacted[span.end:]

                return {"redacted": redacted, "spans": spans}

        return Runner()

    @given(st.text(min_size=0, max_size=1000))
    @settings(max_examples=50, suppress_health_check=[HealthCheck.too_slow])
    def test_pipeline_never_crashes_on_arbitrary_text(self, pipeline_runner, text: str):
        """Property: Pipeline handles arbitrary text without crashing."""
        result = pipeline_runner.process(text)
        assert result is not None
        assert "redacted" in result
        assert "spans" in result

    @given(st.text(alphabet=string.printable, min_size=0, max_size=500))
    @settings(max_examples=50, suppress_health_check=[HealthCheck.too_slow])
    def test_pipeline_handles_printable_chars(self, pipeline_runner, text: str):
        """Property: Pipeline handles all printable ASCII."""
        result = pipeline_runner.process(text)
        assert result["redacted"] is not None

    @given(st.lists(phi_names, min_size=1, max_size=5))
    @settings(max_examples=30, suppress_health_check=[HealthCheck.too_slow])
    def test_names_are_detected(self, pipeline_runner, names: list):
        """Property: Known PHI names are detected."""
        # Construct text with "Patient <name>" context (triggers pattern detector)
        text = " ".join([f"Patient {name} visited." for name in names])
        result = pipeline_runner.process(text)

        # At least some names should be detected
        name_spans = [s for s in result["spans"]
                     if 'NAME' in s.entity_type.upper() or 'PERSON' in s.entity_type.upper()]
        assert len(name_spans) >= 1, f"No names detected in: {text}"


# =============================================================================
# TOKEN SECURITY PROPERTIES
# =============================================================================

class TestTokenSecurityProperties:
    """Property-based tests for token security invariants."""

    @given(st.text(min_size=1, max_size=100))
    @settings(max_examples=50)
    def test_token_format_is_consistent(self, phi_value: str):
        """Property: Tokens always follow bracketed format."""
        from scrubiq.tokens.store import TokenStore

        store = TokenStore()
        token = store.get_or_create(phi_value, "TEST_TYPE")

        # Token must be bracketed
        assert token.startswith("["), f"Token should start with [: {token}"
        assert token.endswith("]"), f"Token should end with ]: {token}"

        # Token should contain type
        assert "TEST_TYPE" in token or "test_type" in token.lower()

    @given(st.text(min_size=1, max_size=100))
    @settings(max_examples=50)
    def test_same_phi_gets_same_token(self, phi_value: str):
        """Property: Same PHI value always gets same token (deterministic)."""
        assume(phi_value.strip())  # Non-empty after strip

        from scrubiq.tokens.store import TokenStore

        store = TokenStore()
        token1 = store.get_or_create(phi_value, "NAME")
        token2 = store.get_or_create(phi_value, "NAME")

        assert token1 == token2, f"Same PHI should get same token: {token1} vs {token2}"

    @given(st.text(min_size=1, max_size=50), st.text(min_size=1, max_size=50))
    @settings(max_examples=50)
    def test_different_phi_gets_different_tokens(self, phi1: str, phi2: str):
        """Property: Different PHI values get different tokens."""
        assume(phi1.strip() and phi2.strip())
        assume(phi1.strip() != phi2.strip())  # Must be different

        from scrubiq.tokens.store import TokenStore

        store = TokenStore()
        token1 = store.get_or_create(phi1, "NAME")
        token2 = store.get_or_create(phi2, "NAME")

        assert token1 != token2, f"Different PHI should get different tokens"

    @given(st.text(min_size=1, max_size=100))
    @settings(max_examples=50)
    def test_token_never_contains_original_phi(self, phi_value: str):
        """CRITICAL Property: Token NEVER contains original PHI value.

        This is the most important security property. If this fails,
        we have a data leak vulnerability.
        """
        assume(phi_value.strip())
        assume(len(phi_value.strip()) >= 3)  # Meaningful PHI

        from scrubiq.tokens.store import TokenStore

        store = TokenStore()
        token = store.get_or_create(phi_value, "NAME")

        # CRITICAL: Token must not contain the original PHI
        assert phi_value not in token, \
            f"SECURITY VIOLATION: Token contains original PHI! Token: {token}, PHI: {phi_value}"

    @pytest.mark.parametrize("adversarial_phi", [
        # PHI that looks like tokens
        "[NAME_1]",
        "[SSN_123]",
        "[PATIENT_42]",
        "[REDACTED]",
        # PHI with special characters
        "John]; DROP TABLE tokens;--",  # SQL injection attempt
        "John<script>alert(1)</script>",  # XSS attempt
        "${PHI}",  # Template injection
        "{{patient.ssn}}",  # Template injection
        "John\x00Smith",  # Null byte injection
        # PHI that could confuse parsing
        "NAME: John Smith",
        "token=[PATIENT_1]",
        # Empty-ish values
        "   ",  # Whitespace only
        "\t\n",  # Tab/newline
    ])
    def test_adversarial_phi_handled_safely(self, adversarial_phi: str):
        """SECURITY: Adversarial PHI inputs must be handled safely."""
        from scrubiq.tokens.store import TokenStore

        store = TokenStore()

        # Should not crash
        token = store.get_or_create(adversarial_phi, "NAME")

        # Token must be valid format
        assert token.startswith("["), f"Token malformed: {token}"
        assert token.endswith("]"), f"Token malformed: {token}"

        # Token must not contain the adversarial input verbatim
        if adversarial_phi.strip():
            assert adversarial_phi not in token, \
                f"SECURITY: Adversarial PHI leaked into token: {token}"

    def test_token_collision_resistance(self):
        """SECURITY: Different PHI values must not produce same token."""
        from scrubiq.tokens.store import TokenStore

        store = TokenStore()

        # Generate many unique PHI values
        phi_values = [
            f"Patient{i} Name{i}" for i in range(100)
        ] + [
            f"123-45-{i:04d}" for i in range(100)  # SSN-like
        ] + [
            f"john.smith{i}@example.com" for i in range(50)  # Email-like
        ]

        tokens = set()
        for phi in phi_values:
            token = store.get_or_create(phi, "TEST")
            assert token not in tokens, \
                f"SECURITY VIOLATION: Token collision detected! Token {token} already exists"
            tokens.add(token)


# =============================================================================
# UNICODE HANDLING PROPERTIES
# =============================================================================

class TestUnicodeProperties:
    """Property-based tests for Unicode handling."""

    @given(st.text(alphabet=st.characters(categories=["L", "N", "P", "S", "Z"]), min_size=0, max_size=200))
    @settings(max_examples=50)
    def test_unicode_text_never_crashes_validators(self, text: str):
        """Property: Unicode text never crashes validators."""
        # None of these should crash
        validate_luhn(text)
        validate_medicare_mbi(text)
        validate_ssn(text)
        validate_npi(text)
        validate_dea(text)
        validate_date(text)

    @given(st.text(alphabet=st.characters(
        blacklist_categories=["Cc", "Cs"],  # No control chars or surrogates
        blacklist_characters="\x00"
    ), min_size=0, max_size=100))
    @settings(max_examples=30, suppress_health_check=[HealthCheck.too_slow])
    def test_token_store_handles_unicode(self, text: str):
        """Property: Token store handles Unicode PHI."""
        assume(text.strip())

        from scrubiq.tokens.store import TokenStore

        store = TokenStore()
        # Should not crash
        token = store.get_or_create(text, "UNICODE_TEST")
        assert token is not None
        assert "[" in token and "]" in token


# =============================================================================
# IDEMPOTENCY PROPERTIES
# =============================================================================

class TestIdempotencyProperties:
    """Property-based tests for idempotent operations."""

    @given(st.text(alphabet="0123456789-", min_size=5, max_size=20))
    def test_validation_is_idempotent(self, text: str):
        """Property: Validation produces same result on repeated calls."""
        results_luhn = [validate_luhn(text) for _ in range(5)]
        results_ssn = [validate_ssn(text) for _ in range(5)]

        assert len(set(results_luhn)) == 1, "Luhn should be idempotent"
        assert len(set(results_ssn)) == 1, "SSN should be idempotent"


# =============================================================================
# BOUNDARY CONDITION PROPERTIES
# =============================================================================

class TestBoundaryProperties:
    """Property-based tests for boundary conditions."""

    @given(st.integers(min_value=0, max_value=100))
    def test_empty_and_short_strings_handled(self, length: int):
        """Property: Strings of any length are handled gracefully."""
        text = "x" * length

        # Should not crash on any length
        assert isinstance(validate_luhn(text), bool)
        assert isinstance(validate_ssn(text), bool)
        assert isinstance(validate_npi(text), bool)
        assert isinstance(validate_dea(text), bool)
        assert isinstance(validate_medicare_mbi(text), bool)

    @given(st.binary(min_size=0, max_size=100))
    def test_binary_data_as_string_handled(self, data: bytes):
        """Property: Attempting to validate decoded binary doesn't crash."""
        # Decode with errors='ignore' always produces valid text
        text = data.decode('utf-8', errors='ignore')
        # These must return bool, never crash
        result_luhn = validate_luhn(text)
        result_ssn = validate_ssn(text)
        assert isinstance(result_luhn, bool), "validate_luhn must return bool"
        assert isinstance(result_ssn, bool), "validate_ssn must return bool"
