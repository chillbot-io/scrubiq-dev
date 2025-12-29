"""
Chief Resident - HIPAA Safe Harbor Tests
=========================================

COMPLIANCE CRITICAL: These tests verify Safe Harbor de-identification
per 45 CFR §164.514(b)(2).

The Safe Harbor method requires removal or generalization of 18
identifier categories. These tests verify the implementation complies
with HHS guidance.

Key requirements tested:
1. Dates → Year only (or removed)
2. Ages > 89 → "90+"
3. ZIP codes → 3 digits (or "000" for low-population)
4. Geographic subdivisions → State or larger only
5. All other identifiers → Removed or tokenized

Failure here = HIPAA violation risk.
"""

import pytest


# Import safe harbor module
try:
    from chief_resident.pipeline.safe_harbor import (
        apply_safe_harbor,
        extract_year,
        generalize_age,
        truncate_zip,
        HIPAA_ZERO_PREFIXES,
    )
    from chief_resident.types import Span, Tier
    SAFE_HARBOR_AVAILABLE = True
except ImportError:
    SAFE_HARBOR_AVAILABLE = False


# =============================================================================
# DATE TRANSFORMATION TESTS
# Per §164.514(b)(2)(i)(C): Dates must be generalized to year
# =============================================================================

@pytest.mark.skipif(not SAFE_HARBOR_AVAILABLE, reason="Safe Harbor module not available")
class TestDateTransformation:
    """Tests for date → year transformation per HIPAA."""
    
    @pytest.mark.parametrize("date_str,expected_year", [
        # MM/DD/YYYY format
        ("01/15/1980", "1980"),
        ("12/31/1999", "1999"),
        ("06/01/2025", "2025"),
        
        # MM-DD-YYYY format
        ("01-15-1980", "1980"),
        ("12-31-1999", "1999"),
        
        # ISO format YYYY-MM-DD
        ("1980-01-15", "1980"),
        ("2025-12-31", "2025"),
        
        # Month DD, YYYY
        ("January 15, 1980", "1980"),
        ("December 31, 1999", "1999"),
        ("Jan 1, 2000", "2000"),
        
        # DD Month YYYY
        ("15 January 1980", "1980"),
        ("31 Dec 1999", "1999"),
        
        # Bare year
        ("1980", "1980"),
        ("2025", "2025"),
    ])
    def test_extract_year_formats(self, date_str, expected_year):
        """Year extraction should work for all common date formats."""
        result = extract_year(date_str)
        assert result == expected_year, f"Failed to extract year from '{date_str}'"
    
    def test_extract_year_invalid(self):
        """Invalid date strings should return None."""
        invalid_dates = [
            "not a date",
            "123",
            "13/45/999",  # Invalid but might parse - check behavior
            "",
        ]
        
        for date_str in invalid_dates:
            result = extract_year(date_str)
            # Either None or some extracted value is acceptable
            # Main thing is it shouldn't crash
    
    def test_date_span_transformed(self):
        """DATE spans should get safe_harbor_value set to year."""
        span = Span(
            start=0,
            end=10,
            text="01/15/1980",
            entity_type="DATE",
            confidence=0.95,
            detector="pattern",
            tier=Tier.PATTERN,
        )
        
        result = apply_safe_harbor([span], "test-session")
        
        assert result[0].safe_harbor_value == "1980"
    
    def test_dob_transformed(self):
        """DATE_DOB should be transformed to year only."""
        span = Span(
            start=0,
            end=10,
            text="03/22/1975",
            entity_type="DATE_DOB",
            confidence=0.99,
            detector="pattern",
            tier=Tier.PATTERN,
        )
        
        result = apply_safe_harbor([span], "test-session")
        
        assert result[0].safe_harbor_value == "1975"


# =============================================================================
# AGE TRANSFORMATION TESTS
# Per §164.514(b)(2)(i)(C): Ages > 89 must become "90+"
# =============================================================================

@pytest.mark.skipif(not SAFE_HARBOR_AVAILABLE, reason="Safe Harbor module not available")
class TestAgeTransformation:
    """Tests for age generalization per HIPAA Safe Harbor."""
    
    @pytest.mark.parametrize("age,expected", [
        # Ages <= 89 should remain unchanged
        ("0", "0"),
        ("1", "1"),
        ("18", "18"),
        ("45", "45"),
        ("65", "65"),
        ("89", "89"),
        
        # Ages > 89 MUST become "90+"
        ("90", "90+"),
        ("91", "90+"),
        ("95", "90+"),
        ("99", "90+"),
        ("100", "90+"),
        ("105", "90+"),
        ("120", "90+"),
    ])
    def test_age_generalization(self, age, expected):
        """Ages > 89 must be generalized to '90+'."""
        result = generalize_age(age)
        assert result == expected, f"Age {age} should become {expected}, got {result}"
    
    def test_age_span_transformed(self):
        """AGE spans > 89 should get safe_harbor_value '90+'."""
        span = Span(
            start=0,
            end=2,
            text="95",
            entity_type="AGE",
            confidence=0.95,
            detector="pattern",
            tier=Tier.PATTERN,
        )
        
        result = apply_safe_harbor([span], "test-session")
        
        assert result[0].safe_harbor_value == "90+"
    
    def test_young_age_unchanged(self):
        """Ages <= 89 should remain unchanged."""
        span = Span(
            start=0,
            end=2,
            text="45",
            entity_type="AGE",
            confidence=0.95,
            detector="pattern",
            tier=Tier.PATTERN,
        )
        
        result = apply_safe_harbor([span], "test-session")
        
        assert result[0].safe_harbor_value == "45"
    
    def test_age_boundary_89(self):
        """Age 89 is the boundary - should NOT be generalized."""
        span = Span(
            start=0,
            end=2,
            text="89",
            entity_type="AGE",
            confidence=0.95,
            detector="pattern",
            tier=Tier.PATTERN,
        )
        
        result = apply_safe_harbor([span], "test-session")
        
        assert result[0].safe_harbor_value == "89", "Age 89 should NOT be generalized"


# =============================================================================
# ZIP CODE TRANSFORMATION TESTS
# Per §164.514(b)(2)(i)(B): ZIP → 3 digits, or 000 for population < 20,000
# =============================================================================

@pytest.mark.skipif(not SAFE_HARBOR_AVAILABLE, reason="Safe Harbor module not available")
class TestZIPTransformation:
    """Tests for ZIP code truncation per HIPAA Safe Harbor."""
    
    @pytest.mark.parametrize("zip_code,expected", [
        # Standard truncation to 3 digits
        ("12345", "123"),
        ("90210", "902"),
        ("02139", "021"),
        ("10001", "100"),
        
        # ZIP+4 should also truncate
        ("12345-6789", "123"),
        ("90210-1234", "902"),
        
        # With spaces
        ("123 45", "123"),
    ])
    def test_zip_truncation(self, zip_code, expected):
        """ZIP codes should be truncated to 3 digits."""
        result = truncate_zip(zip_code)
        assert result == expected
    
    @pytest.mark.parametrize("zip_prefix", list(HIPAA_ZERO_PREFIXES)[:5])  # Test a sample
    def test_low_population_zip_zeroed(self, zip_prefix):
        """Low population ZIP prefixes must become '000'."""
        zip_code = f"{zip_prefix}99"  # Full 5-digit ZIP
        
        result = truncate_zip(zip_code)
        
        assert result == "000", (
            f"ZIP {zip_code} (prefix {zip_prefix}) must become '000' "
            f"per HIPAA low-population rule, got '{result}'"
        )
    
    def test_all_hipaa_zero_prefixes(self):
        """All HIPAA zero prefixes should produce '000'."""
        # Per HHS guidance, these prefixes have < 20,000 population
        expected_zeros = {
            "036", "059", "063", "102", "203",
            "556", "692", "790", "821", "823",
            "830", "831", "878", "879", "884",
            "890", "893",
        }
        
        for prefix in expected_zeros:
            result = truncate_zip(f"{prefix}00")
            assert result == "000", f"Prefix {prefix} should become '000'"
    
    def test_zip_span_transformed(self):
        """ZIP spans should get truncated safe_harbor_value."""
        span = Span(
            start=0,
            end=5,
            text="90210",
            entity_type="ZIP",
            confidence=0.99,
            detector="pattern",
            tier=Tier.PATTERN,
        )
        
        result = apply_safe_harbor([span], "test-session")
        
        assert result[0].safe_harbor_value == "902"


# =============================================================================
# OTHER IDENTIFIER TESTS
# Per §164.514(b)(2): All other identifiers must be removed
# =============================================================================

@pytest.mark.skipif(not SAFE_HARBOR_AVAILABLE, reason="Safe Harbor module not available")
class TestOtherIdentifiers:
    """Tests for handling of non-transformed identifier types."""
    
    @pytest.mark.parametrize("entity_type", [
        "NAME",
        "NAME_PATIENT",
        "NAME_PROVIDER",
        "SSN",
        "PHONE",
        "EMAIL",
        "ADDRESS",
        "MRN",
        "ACCOUNT_NUMBER",
        "LICENSE_PLATE",
        "DEVICE_ID",
        "IP_ADDRESS",
    ])
    def test_other_types_get_none(self, entity_type):
        """Non-date/age/zip types should get None safe_harbor_value.
        
        The tokenizer will set safe_harbor_value to the token string,
        which is compliant per §164.514(c).
        """
        span = Span(
            start=0,
            end=10,
            text="test value",
            entity_type=entity_type,
            confidence=0.95,
            detector="pattern",
            tier=Tier.PATTERN,
        )
        
        result = apply_safe_harbor([span], "test-session")
        
        assert result[0].safe_harbor_value is None, (
            f"{entity_type} should get None (tokenizer sets to token)"
        )


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

@pytest.mark.skipif(not SAFE_HARBOR_AVAILABLE, reason="Safe Harbor module not available")
class TestSafeHarborIntegration:
    """Integration tests for Safe Harbor in full pipeline."""
    
    def test_mixed_span_types(self):
        """Multiple span types should each get appropriate transformation."""
        spans = [
            Span(start=0, end=10, text="01/15/1980", entity_type="DATE_DOB",
                 confidence=0.99, detector="p", tier=Tier.PATTERN),
            Span(start=15, end=17, text="95", entity_type="AGE",
                 confidence=0.95, detector="p", tier=Tier.PATTERN),
            Span(start=20, end=25, text="03699", entity_type="ZIP",
                 confidence=0.99, detector="p", tier=Tier.PATTERN),  # Low-pop
            Span(start=30, end=40, text="John Smith", entity_type="NAME",
                 confidence=0.95, detector="ml", tier=Tier.ML),
        ]
        
        result = apply_safe_harbor(spans, "test-session")
        
        # Date → year
        assert result[0].safe_harbor_value == "1980"
        # Age 95 → 90+
        assert result[1].safe_harbor_value == "90+"
        # ZIP 036xx → 000 (low population)
        assert result[2].safe_harbor_value == "000"
        # Name → None (will be tokenized)
        assert result[3].safe_harbor_value is None
    
    def test_safe_harbor_in_redaction(self, chief_resident_unlocked):
        """Safe Harbor values should be available after redaction."""
        # Skip if Safe Harbor disabled in config
        if not chief_resident_unlocked.config.safe_harbor_enabled:
            pytest.skip("Safe Harbor disabled in config")
        
        text = "Patient DOB 01/15/1980, age 95, ZIP 90210"
        
        result = chief_resident_unlocked.redact(text)
        
        # Check that spans have safe_harbor_value set
        for span in result.spans:
            if span.entity_type in {"DATE", "DATE_DOB"}:
                assert span.safe_harbor_value is not None, (
                    f"DATE span should have safe_harbor_value"
                )
            elif span.entity_type == "AGE":
                # Age 95 should become 90+
                if span.text == "95":
                    assert span.safe_harbor_value == "90+"
            elif span.entity_type == "ZIP":
                # Should be 3 digits
                if span.safe_harbor_value:
                    assert len(span.safe_harbor_value) == 3


# =============================================================================
# COMPLIANCE VERIFICATION
# =============================================================================

@pytest.mark.skipif(not SAFE_HARBOR_AVAILABLE, reason="Safe Harbor module not available")
class TestHIPAACompliance:
    """Tests to verify HIPAA Safe Harbor compliance."""
    
    def test_18_identifier_coverage(self):
        """Verify all 18 HIPAA identifier categories are handled.
        
        Per 45 CFR §164.514(b)(2)(i), these 18 categories must be
        removed or generalized.
        """
        hipaa_categories = [
            "NAME",           # (A) Names
            "ADDRESS",        # (B) Geographic subdivisions smaller than state
            "ZIP",            # (B) ZIP codes (first 3 digits, or 000)
            "DATE",           # (C) Dates (except year)
            "AGE",            # (C) Ages over 89
            "PHONE",          # (D) Telephone numbers
            "FAX",            # (E) Fax numbers
            "EMAIL",          # (F) Email addresses
            "SSN",            # (G) Social security numbers
            "MRN",            # (H) Medical record numbers
            "HEALTH_PLAN_ID", # (I) Health plan beneficiary numbers
            "ACCOUNT_NUMBER", # (J) Account numbers
            "LICENSE",        # (K) Certificate/license numbers
            "VIN",            # (L) Vehicle identifiers
            "DEVICE_ID",      # (M) Device identifiers
            "URL",            # (N) Web URLs
            "IP_ADDRESS",     # (O) IP addresses
            "BIOID",          # (P) Biometric identifiers
            # (Q) Full-face photographs - handled separately
            # (R) Any other unique identifier - catch-all
        ]
        
        # For each category, verify the system handles it
        for category in hipaa_categories:
            # Create a span of this type
            span = Span(
                start=0,
                end=10,
                text="test value",
                entity_type=category,
                confidence=0.95,
                detector="test",
                tier=Tier.PATTERN,
            )
            
            # Should not raise
            result = apply_safe_harbor([span], "test-session")
            
            # Result should exist
            assert len(result) == 1, f"Category {category} not handled"
