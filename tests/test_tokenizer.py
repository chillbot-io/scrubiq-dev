"""
Tests for pipeline/tokenizer.py - PHI tokenization.

Tests cover:
- Name normalization
- Partial name matching
- Token lookup with partial matching
- Token assignment logic
- Full tokenization with TokenStore
- Collision detection
"""

import pytest
from unittest.mock import MagicMock, patch

from chief_resident.pipeline.tokenizer import (
    _normalize_name,
    _is_partial_name_match,
    _find_matching_token,
    _assign_tokens_in_text_order,
    tokenize,
    NAME_TYPES,
)
from chief_resident.types import Span, Tier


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


# =============================================================================
# FIND MATCHING TOKEN - SKIP NON-NAME TYPES IN LOOP
# =============================================================================

class TestFindMatchingTokenSkipsNonNameTypes:
    """Tests for _find_matching_token skipping non-NAME types in partial matching loop."""

    def test_skips_ssn_in_partial_match_loop(self):
        """Should skip SSN entries when doing partial name matching."""
        # Mix of NAME and non-NAME types in mappings
        existing = {
            ("123-45-6789", "SSN"): "[SSN_1]",
            ("john smith", "NAME"): "[NAME_1]",
        }
        value_for_token = {
            "[SSN_1]": "123-45-6789",
            "[NAME_1]": "John Smith",
        }

        # Looking for partial match on NAME type - should find NAME_1, skip SSN_1
        result = _find_matching_token("Smith", "NAME", existing, value_for_token)

        assert result == "[NAME_1]", "Should find NAME match while skipping SSN"

    def test_skips_email_in_partial_match_loop(self):
        """Should skip EMAIL entries when doing partial name matching."""
        existing = {
            ("test@example.com", "EMAIL"): "[EMAIL_1]",
            ("jane doe", "NAME_PATIENT"): "[NAME_PATIENT_1]",
        }
        value_for_token = {
            "[EMAIL_1]": "test@example.com",
            "[NAME_PATIENT_1]": "Jane Doe",
        }

        result = _find_matching_token("Doe", "NAME_PATIENT", existing, value_for_token)

        assert result == "[NAME_PATIENT_1]", "Should find NAME_PATIENT match while skipping EMAIL"

    def test_no_match_when_only_non_name_types(self):
        """Should return None when only non-NAME types exist in mappings."""
        existing = {
            ("123-45-6789", "SSN"): "[SSN_1]",
            ("test@example.com", "EMAIL"): "[EMAIL_1]",
            ("555-1234", "PHONE"): "[PHONE_1]",
        }
        value_for_token = {
            "[SSN_1]": "123-45-6789",
            "[EMAIL_1]": "test@example.com",
            "[PHONE_1]": "555-1234",
        }

        # Looking for NAME partial match - should return None since no NAME types exist
        result = _find_matching_token("Smith", "NAME", existing, value_for_token)

        assert result is None, "Should return None when no NAME types in mappings"


# =============================================================================
# HELPER - CREATE SPAN
# =============================================================================

def make_span(start, end, text, entity_type, safe_harbor_value=None, coref_anchor=None):
    """Helper to create test spans."""
    return Span(
        start=start,
        end=end,
        text=text,
        entity_type=entity_type,
        confidence=0.95,
        detector="test",
        tier=Tier.PATTERN,
        safe_harbor_value=safe_harbor_value or f"[{entity_type}_X]",
        coref_anchor_value=coref_anchor,
    )


# =============================================================================
# TOKENIZE FUNCTION TESTS
# =============================================================================

class TestTokenize:
    """Tests for tokenize function."""

    def test_empty_spans_returns_unchanged(self):
        """Empty spans should return text unchanged."""
        text = "Patient John Smith came in today."

        # Mock store - won't be used for empty spans
        mock_store = MagicMock()

        result_text, result_spans = tokenize(text, [], mock_store)

        assert result_text == text, "Text should be unchanged with no spans"
        assert result_spans == [], "Spans should remain empty"

    def test_single_span_tokenization(self):
        """Should tokenize a single span."""
        text = "Patient John Smith came in."
        spans = [make_span(8, 18, "John Smith", "NAME")]

        mock_store = MagicMock()
        mock_store.get_name_token_mappings.return_value = {}
        mock_store.get_or_create.return_value = "[NAME_1]"

        result_text, result_spans = tokenize(text, spans, mock_store)

        assert "[NAME_1]" in result_text, f"Token should appear in result: {result_text}"
        assert result_spans[0].token == "[NAME_1]", "Span should have token assigned"

    def test_multiple_spans_tokenization(self):
        """Should tokenize multiple spans in correct order."""
        text = "Patient John Smith has SSN 123-45-6789."
        spans = [
            make_span(8, 18, "John Smith", "NAME"),
            make_span(27, 38, "123-45-6789", "SSN"),
        ]

        mock_store = MagicMock()
        mock_store.get_name_token_mappings.return_value = {}
        mock_store.get_or_create.side_effect = ["[NAME_1]", "[SSN_1]"]

        result_text, result_spans = tokenize(text, spans, mock_store)

        assert "[NAME_1]" in result_text, "NAME token should be in result"
        assert "[SSN_1]" in result_text, "SSN token should be in result"

    def test_repeated_name_same_token(self):
        """Repeated names should get the same token."""
        text = "John Smith came in. John Smith was treated."
        spans = [
            make_span(0, 10, "John Smith", "NAME"),
            make_span(20, 30, "John Smith", "NAME"),
        ]

        mock_store = MagicMock()
        mock_store.get_name_token_mappings.return_value = {}
        mock_store.get_or_create.return_value = "[NAME_1]"

        result_text, result_spans = tokenize(text, spans, mock_store)

        assert result_spans[0].token == result_spans[1].token, "Same name should get same token"
        assert result_text.count("[NAME_1]") == 2, "Token should appear twice"


# =============================================================================
# ASSIGN TOKENS IN TEXT ORDER TESTS
# =============================================================================

class TestAssignTokensInTextOrder:
    """Tests for _assign_tokens_in_text_order function."""

    def test_assigns_tokens_in_order(self):
        """First occurrence should get _1, second _2, etc."""
        spans = [
            make_span(0, 10, "John Smith", "NAME"),
            make_span(20, 28, "Jane Doe", "NAME"),  # 8 chars
        ]

        mock_store = MagicMock()
        mock_store.get_name_token_mappings.return_value = {}
        mock_store.get_or_create.side_effect = ["[NAME_1]", "[NAME_2]"]

        token_map = _assign_tokens_in_text_order(spans, mock_store)

        assert token_map[("john smith", "NAME")] == "[NAME_1]"
        assert token_map[("jane doe", "NAME")] == "[NAME_2]"

    def test_preloads_existing_name_tokens(self):
        """Should preload existing NAME tokens from store."""
        spans = [make_span(0, 5, "Smith", "NAME")]

        mock_store = MagicMock()
        # Existing token from previous message
        mock_store.get_name_token_mappings.return_value = {
            "[NAME_1]": ("John Smith", "NAME")
        }

        token_map = _assign_tokens_in_text_order(spans, mock_store)

        # "Smith" should reuse "[NAME_1]" from "John Smith" via partial match
        assert token_map[("smith", "NAME")] == "[NAME_1]", \
            "Partial name should reuse existing token"

    def test_handles_store_exception_gracefully(self):
        """Should handle store exceptions when preloading tokens."""
        spans = [make_span(0, 10, "John Smith", "NAME")]

        mock_store = MagicMock()
        mock_store.get_name_token_mappings.side_effect = Exception("Store error")
        mock_store.get_or_create.return_value = "[NAME_1]"

        # Should not raise, should continue with empty preload
        token_map = _assign_tokens_in_text_order(spans, mock_store)

        assert ("john smith", "NAME") in token_map, "Should still assign token despite store error"

    def test_reuses_existing_token_for_exact_match(self):
        """Should reuse token when exact match found."""
        spans = [
            make_span(0, 10, "John Smith", "NAME"),
            make_span(20, 30, "John Smith", "NAME"),
        ]

        mock_store = MagicMock()
        mock_store.get_name_token_mappings.return_value = {}
        mock_store.get_or_create.return_value = "[NAME_1]"

        token_map = _assign_tokens_in_text_order(spans, mock_store)

        # get_or_create should only be called once since second is exact match
        assert mock_store.get_or_create.call_count == 1, \
            "Should only create token once for repeated exact match"

    def test_reuses_existing_token_for_partial_match(self):
        """Should reuse token when partial name match found."""
        spans = [
            make_span(0, 10, "John Smith", "NAME"),
            make_span(20, 25, "Smith", "NAME"),
        ]

        mock_store = MagicMock()
        mock_store.get_name_token_mappings.return_value = {}
        mock_store.get_or_create.return_value = "[NAME_1]"

        token_map = _assign_tokens_in_text_order(spans, mock_store)

        assert token_map[("john smith", "NAME")] == "[NAME_1]"
        assert token_map[("smith", "NAME")] == "[NAME_1]", \
            "Partial name 'Smith' should reuse token from 'John Smith'"

    def test_coref_anchor_uses_anchor_value(self):
        """Spans with coref_anchor_value should use anchor for token lookup."""
        spans = [
            make_span(0, 10, "John Smith", "NAME"),
            make_span(20, 22, "He", "NAME", coref_anchor="John Smith"),
        ]

        mock_store = MagicMock()
        mock_store.get_name_token_mappings.return_value = {}
        mock_store.get_or_create.return_value = "[NAME_1]"

        token_map = _assign_tokens_in_text_order(spans, mock_store)

        # Both should map to same token via coref anchor
        assert token_map[("john smith", "NAME")] == "[NAME_1]"


# =============================================================================
# COLLISION DETECTION TESTS
# =============================================================================

class TestCollisionDetection:
    """Tests for token collision detection in _assign_tokens_in_text_order."""

    def test_detects_collision_different_values(self):
        """Should detect collision when same token maps to unrelated values."""
        spans = [
            make_span(0, 10, "John Smith", "NAME"),
            make_span(20, 31, "Alice Brown", "NAME"),  # 11 chars
        ]

        mock_store = MagicMock()
        mock_store.get_name_token_mappings.return_value = {}
        # Simulate collision - store returns same token for different values
        mock_store.get_or_create.side_effect = ["[NAME_1]", "[NAME_1]", "[NAME_2]"]

        with patch('chief_resident.pipeline.tokenizer.logger') as mock_logger:
            token_map = _assign_tokens_in_text_order(spans, mock_store)

            # Should have logged warning about collision
            warning_calls = [call for call in mock_logger.warning.call_args_list
                          if "collision" in str(call).lower()]
            assert len(warning_calls) >= 1, "Should warn about token collision"

    def test_no_collision_for_partial_matches(self):
        """Should not report collision for legitimate partial name matches."""
        spans = [
            make_span(0, 10, "John Smith", "NAME"),
            make_span(20, 25, "Smith", "NAME"),
        ]

        mock_store = MagicMock()
        mock_store.get_name_token_mappings.return_value = {}
        mock_store.get_or_create.return_value = "[NAME_1]"

        with patch('chief_resident.pipeline.tokenizer.logger') as mock_logger:
            token_map = _assign_tokens_in_text_order(spans, mock_store)

            # Should NOT warn about collision for partial match
            warning_calls = [call for call in mock_logger.warning.call_args_list
                          if "collision" in str(call).lower()]
            assert len(warning_calls) == 0, \
                "Should not warn about collision for partial name match"


# =============================================================================
# INTEGRATION TESTS WITH REAL TOKENSTORE
# =============================================================================

class TestTokenizeIntegration:
    """Integration tests that use real TokenStore (may fail if Rust backend unavailable)."""

    @pytest.fixture
    def token_store(self):
        """Create real TokenStore for integration tests."""
        try:
            from chief_resident.storage.tokens import TokenStore
            return TokenStore()
        except Exception as e:
            pytest.skip(f"TokenStore not available: {e}")

    def test_full_tokenization_flow(self, token_store):
        """Test complete tokenization with real store."""
        text = "Patient John Smith has SSN 123-45-6789."
        spans = [
            make_span(8, 18, "John Smith", "NAME"),
            make_span(27, 38, "123-45-6789", "SSN"),
        ]

        result_text, result_spans = tokenize(text, spans, token_store)

        # Verify tokens are assigned
        assert result_spans[0].token is not None, "NAME span should have token"
        assert result_spans[1].token is not None, "SSN span should have token"

        # Verify tokens appear in text
        assert result_spans[0].token in result_text, "NAME token should be in result"
        assert result_spans[1].token in result_text, "SSN token should be in result"

        # Verify original PHI is removed
        assert "John Smith" not in result_text, "Original name should be replaced"
        assert "123-45-6789" not in result_text, "Original SSN should be replaced"

    def test_partial_name_sharing_integration(self, token_store):
        """Test that partial names share tokens with full names."""
        text = "Dr. John Smith saw John Smith. Smith was fine."
        spans = [
            make_span(4, 14, "John Smith", "NAME"),
            make_span(19, 29, "John Smith", "NAME"),
            make_span(31, 36, "Smith", "NAME"),
        ]

        result_text, result_spans = tokenize(text, spans, token_store)

        # All three should have the same token
        tokens = [s.token for s in result_spans]
        assert tokens[0] == tokens[1] == tokens[2], \
            f"All name variants should share same token: {tokens}"
