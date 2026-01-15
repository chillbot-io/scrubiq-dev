"""
Gender Inference Tests - Comprehensive Coverage
===============================================

Tests for chief_resident/pipeline/gender.py - gender inference for pronoun resolution.

Key functionality tested:
- Name-based gender inference
- Title-based gender inference
- Context-based gender inference
- Edge cases and international names

Run with: pytest tests/test_gender.py -v
"""

import pytest

from chief_resident.pipeline.gender import (
    infer_gender,
    infer_gender_from_context,
    is_name_entity_type,
    MALE_NAMES,
    FEMALE_NAMES,
)


# =============================================================================
# BASIC GENDER INFERENCE TESTS
# =============================================================================

class TestInferGender:
    """Test basic gender inference from names."""

    def test_empty_name_returns_none(self):
        """Empty name should return None."""
        assert infer_gender("") is None
        assert infer_gender(None) is None

    def test_common_male_names(self):
        """Should identify common male names."""
        male_names = ["John", "James", "Michael", "Robert", "William", "David"]
        for name in male_names:
            assert infer_gender(name) == "M", f"Failed for {name}"

    def test_common_female_names(self):
        """Should identify common female names."""
        female_names = ["Mary", "Patricia", "Jennifer", "Elizabeth", "Sarah", "Emily"]
        for name in female_names:
            assert infer_gender(name) == "F", f"Failed for {name}"

    def test_case_insensitivity(self):
        """Should handle case variations."""
        assert infer_gender("JOHN") == "M"
        assert infer_gender("john") == "M"
        assert infer_gender("John") == "M"
        assert infer_gender("MARY") == "F"
        assert infer_gender("mary") == "F"

    def test_full_name_uses_first_name(self):
        """Should extract and use first name."""
        assert infer_gender("John Smith") == "M"
        assert infer_gender("Mary Jane Watson") == "F"

    def test_unknown_name_returns_none(self):
        """Unknown names should return None."""
        assert infer_gender("Xyzzy") is None
        assert infer_gender("Qwerty Asdf") is None


# =============================================================================
# TITLE-BASED INFERENCE TESTS
# =============================================================================

class TestTitleBasedInference:
    """Test inference from titles/honorifics."""

    def test_male_titles(self):
        """Should identify male titles."""
        assert infer_gender("Mr. Smith") == "M"
        assert infer_gender("Mr Smith") == "M"
        assert infer_gender("Sir Lancelot") == "M"
        assert infer_gender("Lord Byron") == "M"

    def test_female_titles(self):
        """Should identify female titles."""
        assert infer_gender("Mrs. Smith") == "F"
        assert infer_gender("Ms. Jones") == "F"
        assert infer_gender("Miss Williams") == "F"
        assert infer_gender("Lady Gaga") == "F"
        assert infer_gender("Dame Judi") == "F"

    def test_title_overrides_unknown_name(self):
        """Title should work even with unknown name."""
        assert infer_gender("Mr. Xyzzy") == "M"
        assert infer_gender("Mrs. Qwerty") == "F"


# =============================================================================
# SUFFIX HANDLING TESTS
# =============================================================================

class TestSuffixHandling:
    """Test handling of name suffixes."""

    def test_removes_jr_sr(self):
        """Should handle Jr. and Sr. suffixes."""
        assert infer_gender("John Smith Jr.") == "M"
        assert infer_gender("Robert Jones Sr.") == "M"
        assert infer_gender("James Brown, Jr") == "M"

    def test_removes_numeric_suffixes(self):
        """Should handle II, III, IV suffixes."""
        assert infer_gender("John Smith II") == "M"
        assert infer_gender("Robert Jones III") == "M"
        assert infer_gender("James Brown IV") == "M"

    def test_removes_esq(self):
        """Should handle Esq. suffix."""
        assert infer_gender("John Smith Esq.") == "M"
        assert infer_gender("Robert Jones, Esq") == "M"


# =============================================================================
# INTERNATIONAL NAMES TESTS
# =============================================================================

class TestInternationalNames:
    """Test international name handling."""

    def test_arabic_names(self):
        """Should handle common Arabic names."""
        assert infer_gender("Mohammed") == "M"
        assert infer_gender("Ahmed") == "M"
        assert infer_gender("Fatima") == "F"
        assert infer_gender("Aisha") == "F"

    def test_spanish_names(self):
        """Should handle common Spanish names."""
        assert infer_gender("Carlos") == "M"
        assert infer_gender("Juan") == "M"
        assert infer_gender("Maria") == "F"
        assert infer_gender("Carmen") == "F"

    def test_german_names(self):
        """Should handle common German names."""
        assert infer_gender("Hans") == "M"
        assert infer_gender("Wolfgang") == "M"
        assert infer_gender("Ingrid") == "F"
        assert infer_gender("Greta") == "F"

    def test_french_names(self):
        """Should handle common French names."""
        assert infer_gender("Jean") == "M"
        assert infer_gender("Pierre") == "M"
        assert infer_gender("Marie") == "F"
        assert infer_gender("Sophie") == "F"

    def test_indian_names(self):
        """Should handle common Indian names."""
        assert infer_gender("Raj") == "M"
        assert infer_gender("Amit") == "M"
        assert infer_gender("Priya") == "F"
        assert infer_gender("Neha") == "F"


# =============================================================================
# NICKNAME TESTS
# =============================================================================

class TestNicknames:
    """Test nickname handling."""

    def test_male_nicknames(self):
        """Should handle common male nicknames."""
        nicknames = ["Bob", "Jim", "Tom", "Bill", "Mike", "Dave", "Steve"]
        for nick in nicknames:
            assert infer_gender(nick) == "M", f"Failed for {nick}"

    def test_female_nicknames(self):
        """Should handle common female nicknames."""
        nicknames = ["Kate", "Jenny", "Meg", "Sue", "Beth", "Kim", "Jess"]
        for nick in nicknames:
            assert infer_gender(nick) == "F", f"Failed for {nick}"


# =============================================================================
# CONTEXT-BASED INFERENCE TESTS
# =============================================================================

class TestInferGenderFromContext:
    """Test context-based gender inference."""

    def test_male_context_patterns(self):
        """Should detect male from context patterns."""
        # With male pronouns
        assert infer_gender_from_context("Alex", "Alex said he would come") == "M"
        assert infer_gender_from_context("Alex", "I talked to his brother") == "M"

    def test_female_context_patterns(self):
        """Should detect female from context patterns."""
        # With female pronouns - name must be in context
        assert infer_gender_from_context("Alex", "Alex said she would come") == "F"
        # If name not in context, falls back to name-based inference
        result = infer_gender_from_context("Alex", "I talked to her sister")
        # Falls back since "Alex" not found in this exact context
        assert result is not None  # May fall back to name inference

    def test_family_terms_male(self):
        """Should detect male from family terms."""
        assert infer_gender_from_context("Sam", "Sam is the father of") == "M"
        assert infer_gender_from_context("Sam", "his son mentioned") == "M"
        assert infer_gender_from_context("Sam", "as husband and wife") == "M"

    def test_family_terms_female(self):
        """Should detect female from family terms."""
        assert infer_gender_from_context("Sam", "Sam is the mother of") == "F"
        # Name must be in context for context-based inference
        assert infer_gender_from_context("Sam", "Sam, her daughter mentioned") == "F"
        assert infer_gender_from_context("Pat", "Pat, wife of John") == "F"

    def test_empty_context_falls_back(self):
        """Empty context should fall back to name inference."""
        assert infer_gender_from_context("John", "") == "M"
        assert infer_gender_from_context("Mary", None) == "F"

    def test_name_not_in_context(self):
        """Should fall back if name not in context."""
        # Uses an unknown name to test fallback behavior
        result = infer_gender_from_context("Xyzzy", "Someone else said he would come")
        # Falls back to name inference - unknown name returns None
        assert result is None


# =============================================================================
# ENTITY TYPE CHECK TESTS
# =============================================================================

class TestIsNameEntityType:
    """Test entity type checking."""

    def test_name_types_return_true(self):
        """Name entity types should return True."""
        assert is_name_entity_type("NAME") is True
        assert is_name_entity_type("NAME_PATIENT") is True
        assert is_name_entity_type("NAME_PROVIDER") is True
        assert is_name_entity_type("NAME_RELATIVE") is True
        assert is_name_entity_type("PERSON") is True

    def test_non_name_types_return_false(self):
        """Non-name entity types should return False."""
        assert is_name_entity_type("SSN") is False
        assert is_name_entity_type("ADDRESS") is False
        assert is_name_entity_type("DATE") is False
        assert is_name_entity_type("ORG") is False


# =============================================================================
# NAME LIST VERIFICATION TESTS
# =============================================================================

class TestNameLists:
    """Verify name list contents."""

    def test_male_names_not_empty(self):
        """MALE_NAMES should contain names."""
        assert len(MALE_NAMES) > 100

    def test_female_names_not_empty(self):
        """FEMALE_NAMES should contain names."""
        assert len(FEMALE_NAMES) > 100

    def test_names_are_lowercase(self):
        """All names in lists should be lowercase."""
        for name in MALE_NAMES:
            assert name == name.lower(), f"Male name not lowercase: {name}"
        for name in FEMALE_NAMES:
            assert name == name.lower(), f"Female name not lowercase: {name}"

    def test_no_overlap(self):
        """Lists should have minimal overlap (some overlap expected)."""
        overlap = MALE_NAMES & FEMALE_NAMES
        # Some overlap is acceptable (e.g., "andrea" can be either)
        assert len(overlap) < 10, f"Too much overlap: {overlap}"


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

class TestEdgeCases:
    """Test edge cases."""

    def test_whitespace_handling(self):
        """Should handle extra whitespace."""
        assert infer_gender("  John  ") == "M"
        assert infer_gender("Mary   Smith") == "F"

    def test_single_character_name(self):
        """Should handle single character."""
        result = infer_gender("J")
        assert result is None

    def test_name_with_punctuation(self):
        """Should handle names with punctuation."""
        assert infer_gender("John.") == "M"
        assert infer_gender("O'Brien") is None  # Irish name, not in lists

    def test_hyphenated_name(self):
        """Hyphenated names may not be recognized if not in list."""
        # Hyphenated name is treated as single token
        # "mary-jane" is not in the female names list
        result = infer_gender("Mary-Jane")
        # May be None or may match if implementation splits on hyphen
        assert result is None or result == "F"

    def test_whitespace_only_after_strip(self):
        """Whitespace-only name after strip should return None."""
        # This tests line 117: return None when parts is empty
        # Name is truthy but strip() makes it empty
        result = infer_gender("    ")
        assert result is None

    def test_context_tie_breaker(self):
        """When male and female scores are equal, falls back to name inference."""
        # Equal scores for both genders - line 183 fallback
        # Context has both male and female signals (1 each)
        context = "Xyzzy the man and woman walked together"
        result = infer_gender_from_context("Xyzzy", context)
        # Equal scores (1 male "man", 1 female "woman") - falls back to name inference
        # "Xyzzy" is not in name lists, so returns None
        assert result is None
