"""
Tests for pipeline/tokenizer.py - PHI tokenization.

Focuses on helper functions that don't require TokenStore Rust backend.

Tests cover:
- Name normalization
- Partial name matching
- Token lookup with partial matching
- Token assignment logic
"""

import pytest
from unittest.mock import MagicMock

from chief_resident.pipeline.tokenizer import (
    _normalize_name,
    _is_partial_name_match,
    _find_matching_token,
    NAME_TYPES,
)


# =============================================================================
# NAME NORMALIZATION TESTS
# =============================================================================

class TestNormalizeName:
    """Tests for _normalize_name function."""

    def test_lowercase(self):
        """Should convert to lowercase."""
        assert _normalize_name("John Smith") == "john smith"

    def test_strip_whitespace(self):
        """Should strip leading/trailing whitespace."""
        assert _normalize_name("  John Smith  ") == "john smith"

    def test_empty_string(self):
        """Should handle empty string."""
        assert _normalize_name("") == ""

    def test_already_lowercase(self):
        """Should handle already lowercase."""
        assert _normalize_name("john smith") == "john smith"


# =============================================================================
# PARTIAL NAME MATCHING TESTS
# =============================================================================

class TestIsPartialNameMatch:
    """Tests for _is_partial_name_match function."""

    def test_exact_match(self):
        """Exact matches should return True."""
        assert _is_partial_name_match("John Smith", "John Smith") is True

    def test_case_insensitive_exact(self):
        """Case-insensitive exact match should return True."""
        assert _is_partial_name_match("John Smith", "john smith") is True

    def test_first_name_matches(self):
        """First name should match full name."""
        assert _is_partial_name_match("John", "John Smith") is True

    def test_last_name_matches(self):
        """Last name should match full name."""
        assert _is_partial_name_match("Smith", "John Smith") is True

    def test_full_name_matches_partial(self):
        """Full name should match partial."""
        assert _is_partial_name_match("John Smith", "Smith") is True

    def test_no_word_overlap_returns_false(self):
        """No word overlap should return False."""
        assert _is_partial_name_match("Johnson", "John Smith") is False

    def test_completely_different_names(self):
        """Completely different names should return False."""
        assert _is_partial_name_match("Alice Brown", "John Smith") is False

    def test_partial_word_no_match(self):
        """Partial word overlap (not full words) should return False."""
        assert _is_partial_name_match("Jo", "John Smith") is False

    def test_middle_name_matches(self):
        """Middle name should match."""
        assert _is_partial_name_match("Michael", "John Michael Smith") is True

    def test_multiple_word_match(self):
        """Multiple words should match if any overlap."""
        assert _is_partial_name_match("John Michael", "John Smith") is True


# =============================================================================
# FIND MATCHING TOKEN TESTS
# =============================================================================

class TestFindMatchingToken:
    """Tests for _find_matching_token function."""

    def test_exact_match_found(self):
        """Should find exact match."""
        existing = {("john smith", "NAME"): "[NAME_1]"}
        value_for_token = {"[NAME_1]": "John Smith"}

        result = _find_matching_token("John Smith", "NAME", existing, value_for_token)

        assert result == "[NAME_1]", "Should find exact token match"

    def test_partial_match_for_name_type(self):
        """Should find partial match for NAME types."""
        existing = {("john smith", "NAME"): "[NAME_1]"}
        value_for_token = {"[NAME_1]": "John Smith"}

        result = _find_matching_token("Smith", "NAME", existing, value_for_token)

        assert result == "[NAME_1]", "Last name should match full name token"

    def test_partial_match_first_name(self):
        """Should match first name to full name."""
        existing = {("john smith", "NAME_PATIENT"): "[NAME_PATIENT_1]"}
        value_for_token = {"[NAME_PATIENT_1]": "John Smith"}

        result = _find_matching_token("John", "NAME_PATIENT", existing, value_for_token)

        assert result == "[NAME_PATIENT_1]", "First name should match full name token"

    def test_no_partial_match_for_non_name_type(self):
        """Should not do partial matching for non-NAME types."""
        existing = {("123-45-6789", "SSN"): "[SSN_1]"}
        value_for_token = {"[SSN_1]": "123-45-6789"}

        result = _find_matching_token("123-45", "SSN", existing, value_for_token)

        assert result is None, "Non-NAME types should not partial match"

    def test_no_match_returns_none(self):
        """Should return None when no match found."""
        existing = {("john smith", "NAME"): "[NAME_1]"}
        value_for_token = {"[NAME_1]": "John Smith"}

        result = _find_matching_token("Alice Brown", "NAME", existing, value_for_token)

        assert result is None, "No matching names should return None"

    def test_empty_mappings(self):
        """Should return None for empty mappings."""
        result = _find_matching_token("John Smith", "NAME", {}, {})

        assert result is None, "Empty mappings should return None"

    def test_cross_type_no_match(self):
        """NAME and NAME_PATIENT should match due to NAME_TYPES check."""
        existing = {("john smith", "NAME_PATIENT"): "[NAME_PATIENT_1]"}
        value_for_token = {"[NAME_PATIENT_1]": "John Smith"}

        # Same value but different NAME type - partial matching should still work
        result = _find_matching_token("Smith", "NAME", existing, value_for_token)

        # This tests the cross-type partial matching behavior
        assert result == "[NAME_PATIENT_1]", "Partial name should match across NAME types"


# =============================================================================
# NAME TYPES CONSTANT TESTS
# =============================================================================

class TestNameTypes:
    """Tests for NAME_TYPES constant."""

    def test_contains_expected_types(self):
        """Should contain expected name types."""
        expected = {"NAME", "NAME_PATIENT", "NAME_PROVIDER", "NAME_RELATIVE"}
        assert expected <= NAME_TYPES, f"Missing types: {expected - NAME_TYPES}"

    def test_is_frozenset(self):
        """Should be a frozenset (immutable)."""
        assert isinstance(NAME_TYPES, frozenset), "NAME_TYPES should be frozenset"

    def test_ssn_not_in_name_types(self):
        """SSN should not be in NAME_TYPES."""
        assert "SSN" not in NAME_TYPES

    def test_email_not_in_name_types(self):
        """EMAIL should not be in NAME_TYPES."""
        assert "EMAIL" not in NAME_TYPES
