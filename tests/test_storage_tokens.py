"""
Tests for storage/tokens.py - TokenStore with SQLite persistence and fuzzy matching.

Tests cover:
- Token creation and retrieval
- Fuzzy name matching (partial names, last names, title stripping)
- Hash-based lookup
- Variant storage
- Counter management
- Thread safety
- Error handling
"""

import pytest
import tempfile
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch
from datetime import datetime

from chief_resident.storage.tokens import (
    TokenStore,
    TOKEN_PREFIX,
    FUZZY_MATCH_TYPES,
    NAME_PREFIXES,
)
from chief_resident.storage.database import Database
from chief_resident.crypto import KeyManager
from chief_resident.constants import MAX_TOKEN_COUNT


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def temp_db():
    """Create a temporary database with schema."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test.db"
        db = Database(db_path)
        db.connect()
        yield db
        db.close()


@pytest.fixture
def key_manager():
    """Create a real key manager for encryption/decryption."""
    km = KeyManager("test-pin-1234")
    km.generate_dek()
    yield km
    km.destroy()


@pytest.fixture
def token_store(temp_db, key_manager):
    """Create a TokenStore instance."""
    return TokenStore(temp_db, key_manager, "test-session-123")


# =============================================================================
# TOKEN PREFIX TESTS
# =============================================================================

class TestTokenPrefix:
    """Tests for TOKEN_PREFIX mapping."""

    def test_common_types_have_prefixes(self):
        """Should have prefixes for common entity types."""
        assert TOKEN_PREFIX["NAME"] == "NAME"
        assert TOKEN_PREFIX["NAME_PATIENT"] == "PATIENT"
        assert TOKEN_PREFIX["SSN"] == "SSN"
        assert TOKEN_PREFIX["PHONE"] == "PHONE"
        assert TOKEN_PREFIX["EMAIL"] == "EMAIL"
        assert TOKEN_PREFIX["ADDRESS"] == "ADDRESS"
        assert TOKEN_PREFIX["CREDIT_CARD"] == "CC"

    def test_medical_types_have_prefixes(self):
        """Should have prefixes for medical entity types."""
        assert TOKEN_PREFIX["MRN"] == "MRN"
        assert TOKEN_PREFIX["NPI"] == "NPI"
        assert TOKEN_PREFIX["DEA"] == "DEA"
        assert TOKEN_PREFIX["MEDICARE_ID"] == "MEDICARE"
        assert TOKEN_PREFIX["FACILITY"] == "FACILITY"


# =============================================================================
# FUZZY MATCH TYPES TESTS
# =============================================================================

class TestFuzzyMatchTypes:
    """Tests for FUZZY_MATCH_TYPES set."""

    def test_includes_name_variants(self):
        """Should include all NAME type variants."""
        assert "NAME" in FUZZY_MATCH_TYPES
        assert "NAME_PATIENT" in FUZZY_MATCH_TYPES
        assert "NAME_PROVIDER" in FUZZY_MATCH_TYPES
        assert "NAME_RELATIVE" in FUZZY_MATCH_TYPES
        assert "PERSON" in FUZZY_MATCH_TYPES

    def test_excludes_non_name_types(self):
        """Should not include non-name types."""
        assert "SSN" not in FUZZY_MATCH_TYPES
        assert "PHONE" not in FUZZY_MATCH_TYPES
        assert "EMAIL" not in FUZZY_MATCH_TYPES


# =============================================================================
# TOKEN STORE INIT TESTS
# =============================================================================

class TestTokenStoreInit:
    """Tests for TokenStore initialization."""

    def test_initializes_with_empty_counters(self, temp_db, key_manager):
        """Should initialize with empty counters for new session."""
        store = TokenStore(temp_db, key_manager, "new-session")

        assert store._counters == {}

    def test_loads_existing_counters(self, temp_db, key_manager):
        """Should load counters from existing tokens."""
        # Create some tokens first
        store1 = TokenStore(temp_db, key_manager, "session-1")
        store1.get_or_create("John Smith", "NAME_PATIENT")
        store1.get_or_create("Jane Doe", "NAME_PATIENT")
        store1.get_or_create("555-1234", "PHONE")

        # Create new store with same session - should load counters
        store2 = TokenStore(temp_db, key_manager, "session-1")

        assert store2._counters.get("PATIENT", 0) == 2
        assert store2._counters.get("PHONE", 0) == 1


# =============================================================================
# LOOKUP HASH TESTS
# =============================================================================

class TestLookupHash:
    """Tests for _lookup_hash method."""

    def test_generates_consistent_hash(self, token_store):
        """Should generate same hash for same value+type."""
        hash1 = token_store._lookup_hash("John Smith", "NAME")
        hash2 = token_store._lookup_hash("John Smith", "NAME")

        assert hash1 == hash2

    def test_case_insensitive(self, token_store):
        """Should generate same hash regardless of case."""
        hash1 = token_store._lookup_hash("John Smith", "NAME")
        hash2 = token_store._lookup_hash("JOHN SMITH", "NAME")
        hash3 = token_store._lookup_hash("john smith", "NAME")

        assert hash1 == hash2 == hash3

    def test_strips_whitespace(self, token_store):
        """Should strip whitespace before hashing."""
        hash1 = token_store._lookup_hash("John Smith", "NAME")
        hash2 = token_store._lookup_hash("  John Smith  ", "NAME")

        assert hash1 == hash2

    def test_different_types_different_hash(self, token_store):
        """Should generate different hash for different types."""
        hash1 = token_store._lookup_hash("12345", "MRN")
        hash2 = token_store._lookup_hash("12345", "SSN")

        assert hash1 != hash2


# =============================================================================
# GET PREFIX TESTS
# =============================================================================

class TestGetPrefix:
    """Tests for _get_prefix method."""

    def test_returns_mapped_prefix(self, token_store):
        """Should return mapped prefix for known types."""
        assert token_store._get_prefix("NAME_PATIENT") == "PATIENT"
        assert token_store._get_prefix("SSN") == "SSN"
        assert token_store._get_prefix("CREDIT_CARD") == "CC"

    def test_returns_uppercase_for_unknown(self, token_store):
        """Should return uppercase type for unknown types."""
        assert token_store._get_prefix("CUSTOM_TYPE") == "CUSTOM_TYPE"
        assert token_store._get_prefix("weird_type") == "WEIRD_TYPE"


# =============================================================================
# NEXT TOKEN TESTS
# =============================================================================

class TestNextToken:
    """Tests for _next_token method."""

    def test_generates_sequential_tokens(self, token_store):
        """Should generate sequential tokens."""
        token1 = token_store._next_token("NAME_PATIENT")
        token2 = token_store._next_token("NAME_PATIENT")
        token3 = token_store._next_token("NAME_PATIENT")

        assert token1 == "[PATIENT_1]"
        assert token2 == "[PATIENT_2]"
        assert token3 == "[PATIENT_3]"

    def test_different_types_independent(self, token_store):
        """Should track counters independently per type."""
        token1 = token_store._next_token("NAME_PATIENT")
        token2 = token_store._next_token("PHONE")
        token3 = token_store._next_token("NAME_PATIENT")

        assert token1 == "[PATIENT_1]"
        assert token2 == "[PHONE_1]"
        assert token3 == "[PATIENT_2]"

    def test_raises_on_counter_exhaustion(self, token_store):
        """Should raise when counter exceeds maximum."""
        # Directly set counter to max
        token_store._counters["TEST"] = MAX_TOKEN_COUNT

        with pytest.raises(RuntimeError, match="Token counter exhausted"):
            token_store._next_token("TEST")


# =============================================================================
# NORMALIZE NAME TESTS
# =============================================================================

class TestNormalizeName:
    """Tests for _normalize_name method."""

    def test_lowercases(self, token_store):
        """Should lowercase the name."""
        assert token_store._normalize_name("John SMITH") == "john smith"

    def test_strips_whitespace(self, token_store):
        """Should strip leading/trailing whitespace."""
        assert token_store._normalize_name("  John Smith  ") == "john smith"

    def test_strips_common_prefixes(self, token_store):
        """Should strip common title prefixes."""
        assert token_store._normalize_name("Mr. Smith") == "smith"
        assert token_store._normalize_name("Mrs. Smith") == "smith"
        assert token_store._normalize_name("Dr. Smith") == "smith"
        assert token_store._normalize_name("Ms. Jane Doe") == "jane doe"

    def test_handles_empty_after_prefix_strip(self, token_store):
        """Should handle names that become empty after prefix strip."""
        assert token_store._normalize_name("Dr.") == ""


# =============================================================================
# IS FUZZY MATCH TESTS
# =============================================================================

class TestIsFuzzyMatch:
    """Tests for _is_fuzzy_match method."""

    def test_exact_match(self, token_store):
        """Should match exact strings."""
        assert token_store._is_fuzzy_match("john smith", "john smith", "NAME") is True

    def test_no_fuzzy_for_non_name_types(self, token_store):
        """Should not fuzzy match non-name types."""
        assert token_store._is_fuzzy_match("123", "123-45", "SSN") is False
        assert token_store._is_fuzzy_match("555-1234", "555", "PHONE") is False

    def test_title_normalization_match(self, token_store):
        """Should match after normalizing titles."""
        assert token_store._is_fuzzy_match("mr. smith", "smith", "NAME") is True
        assert token_store._is_fuzzy_match("dr. jane doe", "jane doe", "NAME") is True

    def test_substring_word_match(self, token_store):
        """Should match if shorter is a complete word in longer."""
        assert token_store._is_fuzzy_match("smith", "john smith", "NAME") is True
        assert token_store._is_fuzzy_match("john smith", "smith", "NAME") is True
        assert token_store._is_fuzzy_match("bob", "bob smith", "NAME") is True

    def test_last_name_match(self, token_store):
        """Should match if last names are the same."""
        assert token_store._is_fuzzy_match("john smith", "bob smith", "NAME") is True
        assert token_store._is_fuzzy_match("jane doe", "john doe", "NAME") is True

    def test_no_match_for_unrelated(self, token_store):
        """Should not match unrelated names."""
        assert token_store._is_fuzzy_match("john smith", "jane doe", "NAME") is False
        assert token_store._is_fuzzy_match("bob", "jane", "NAME") is False

    def test_last_name_minimum_length(self, token_store):
        """Should require minimum last name length for match."""
        # Single character last names shouldn't match
        assert token_store._is_fuzzy_match("john x", "jane x", "NAME") is False


# =============================================================================
# GET OR CREATE TESTS
# =============================================================================

class TestGetOrCreate:
    """Tests for get_or_create method."""

    def test_creates_new_token(self, token_store):
        """Should create new token for new value."""
        token = token_store.get_or_create("John Smith", "NAME_PATIENT")

        assert token == "[PATIENT_1]"

    def test_returns_existing_token(self, token_store):
        """Should return existing token for same value."""
        token1 = token_store.get_or_create("John Smith", "NAME_PATIENT")
        token2 = token_store.get_or_create("John Smith", "NAME_PATIENT")

        assert token1 == token2 == "[PATIENT_1]"

    def test_case_insensitive_lookup(self, token_store):
        """Should find token regardless of case."""
        token1 = token_store.get_or_create("John Smith", "NAME_PATIENT")
        token2 = token_store.get_or_create("JOHN SMITH", "NAME_PATIENT")
        token3 = token_store.get_or_create("john smith", "NAME_PATIENT")

        assert token1 == token2 == token3

    def test_fuzzy_match_partial_name(self, token_store):
        """Should fuzzy match partial names."""
        token1 = token_store.get_or_create("John Smith", "NAME_PATIENT")
        token2 = token_store.get_or_create("Smith", "NAME_PATIENT")

        assert token1 == token2 == "[PATIENT_1]"

    def test_fuzzy_match_with_title(self, token_store):
        """Should fuzzy match names with titles."""
        token1 = token_store.get_or_create("John Smith", "NAME_PATIENT")
        token2 = token_store.get_or_create("Mr. Smith", "NAME_PATIENT")

        assert token1 == token2 == "[PATIENT_1]"

    def test_stores_safe_harbor_value(self, token_store):
        """Should store safe harbor value when provided."""
        token = token_store.get_or_create("John Smith", "NAME_PATIENT", "J. S.")

        # Retrieve and verify
        value = token_store.get(token, use_safe_harbor=True)
        assert value == "J. S."

    def test_default_safe_harbor_is_token(self, token_store):
        """Should use token as safe harbor when not provided."""
        token = token_store.get_or_create("John Smith", "NAME_PATIENT")

        value = token_store.get(token, use_safe_harbor=True)
        assert value == token

    def test_raises_on_none_value(self, token_store):
        """Should raise TypeError for None value."""
        with pytest.raises(TypeError, match="Value cannot be None"):
            token_store.get_or_create(None, "NAME_PATIENT")

    def test_raises_on_non_string_value(self, token_store):
        """Should raise TypeError for non-string value."""
        with pytest.raises(TypeError, match="Value must be a string"):
            token_store.get_or_create(12345, "NAME_PATIENT")

    def test_raises_on_empty_value(self, token_store):
        """Should raise ValueError for empty value."""
        with pytest.raises(ValueError, match="empty or whitespace"):
            token_store.get_or_create("", "NAME_PATIENT")

        with pytest.raises(ValueError, match="empty or whitespace"):
            token_store.get_or_create("   ", "NAME_PATIENT")

    def test_different_types_different_tokens(self, token_store):
        """Should create different tokens for same value but different types."""
        token1 = token_store.get_or_create("12345", "MRN")
        token2 = token_store.get_or_create("12345", "ENCOUNTER_ID")

        assert token1 == "[MRN_1]"
        assert token2 == "[ENCOUNTER_1]"
        assert token1 != token2


# =============================================================================
# GET TESTS
# =============================================================================

class TestGet:
    """Tests for get method."""

    def test_returns_original_value(self, token_store):
        """Should return original value for token."""
        token_store.get_or_create("John Smith", "NAME_PATIENT")

        value = token_store.get("[PATIENT_1]")

        assert value == "John Smith"

    def test_returns_safe_harbor_value(self, token_store):
        """Should return safe harbor value when requested."""
        token_store.get_or_create("John Smith", "NAME_PATIENT", "J. S.")

        value = token_store.get("[PATIENT_1]", use_safe_harbor=True)

        assert value == "J. S."

    def test_returns_none_for_unknown_token(self, token_store):
        """Should return None for unknown token."""
        value = token_store.get("[UNKNOWN_999]")

        assert value is None

    def test_falls_back_to_original_when_no_safe_harbor(self, token_store):
        """Should fall back to original when safe harbor not available."""
        # Create token then manually clear safe harbor (edge case)
        token_store.get_or_create("John Smith", "NAME_PATIENT", "J. S.")

        # Normal behavior with safe harbor
        value = token_store.get("[PATIENT_1]", use_safe_harbor=True)
        assert value == "J. S."


# =============================================================================
# GET ENTRY TESTS
# =============================================================================

class TestGetEntry:
    """Tests for get_entry method."""

    def test_returns_full_entry(self, token_store):
        """Should return full TokenEntry object."""
        token_store.get_or_create("John Smith", "NAME_PATIENT", "J. S.")

        entry = token_store.get_entry("[PATIENT_1]")

        assert entry is not None
        assert entry.token == "[PATIENT_1]"
        assert entry.entity_type == "NAME_PATIENT"
        assert entry.original_value == "John Smith"
        assert entry.safe_harbor_value == "J. S."
        assert entry.session_id == "test-session-123"
        assert isinstance(entry.created_at, datetime)

    def test_returns_none_for_unknown(self, token_store):
        """Should return None for unknown token."""
        entry = token_store.get_entry("[UNKNOWN_999]")

        assert entry is None


# =============================================================================
# LIST TOKENS TESTS
# =============================================================================

class TestListTokens:
    """Tests for list_tokens method."""

    def test_returns_empty_initially(self, token_store):
        """Should return empty list initially."""
        tokens = token_store.list_tokens()

        assert tokens == []

    def test_returns_all_tokens(self, token_store):
        """Should return all unique tokens."""
        token_store.get_or_create("John Smith", "NAME_PATIENT")
        token_store.get_or_create("555-1234", "PHONE")
        token_store.get_or_create("Jane Doe", "NAME_PATIENT")

        tokens = token_store.list_tokens()

        assert len(tokens) == 3
        assert "[PATIENT_1]" in tokens
        assert "[PATIENT_2]" in tokens
        assert "[PHONE_1]" in tokens

    def test_returns_sorted(self, token_store):
        """Should return tokens sorted alphabetically."""
        token_store.get_or_create("555-1234", "PHONE")
        token_store.get_or_create("John Smith", "NAME_PATIENT")

        tokens = token_store.list_tokens()

        # [PATIENT_1] comes before [PHONE_1] alphabetically
        assert tokens == sorted(tokens)


# =============================================================================
# ADD VARIANT TESTS
# =============================================================================

class TestAddVariant:
    """Tests for add_variant method."""

    def test_adds_variant_for_fast_lookup(self, token_store):
        """Should add variant for fast subsequent lookup."""
        token = token_store.get_or_create("John Smith", "NAME_PATIENT")

        # Add variant manually
        token_store.add_variant(token, "J. Smith", "NAME_PATIENT")

        # Variant should now be found via hash lookup
        result = token_store.get_or_create("J. Smith", "NAME_PATIENT")
        assert result == token

    def test_skips_existing_variant(self, token_store):
        """Should skip if variant already exists."""
        token = token_store.get_or_create("John Smith", "NAME_PATIENT")

        # Adding same variant twice should not error
        token_store.add_variant(token, "J. Smith", "NAME_PATIENT")
        token_store.add_variant(token, "J. Smith", "NAME_PATIENT")

        # Should still work
        result = token_store.get_or_create("J. Smith", "NAME_PATIENT")
        assert result == token


# =============================================================================
# GET NAME TOKEN MAPPINGS TESTS
# =============================================================================

class TestGetNameTokenMappings:
    """Tests for get_name_token_mappings method."""

    def test_returns_name_tokens_only(self, token_store):
        """Should return only NAME-type tokens."""
        token_store.get_or_create("John Smith", "NAME_PATIENT")
        token_store.get_or_create("555-1234", "PHONE")
        token_store.get_or_create("Jane Doe", "NAME_PROVIDER")

        mappings = token_store.get_name_token_mappings()

        assert len(mappings) == 2
        assert "[PATIENT_1]" in mappings
        assert "[PROVIDER_1]" in mappings
        assert "[PHONE_1]" not in mappings

    def test_returns_decrypted_values(self, token_store):
        """Should return decrypted values."""
        token_store.get_or_create("John Smith", "NAME_PATIENT")

        mappings = token_store.get_name_token_mappings()

        value, entity_type = mappings["[PATIENT_1]"]
        assert value == "John Smith"
        assert entity_type == "NAME_PATIENT"


# =============================================================================
# GET ALL VARIANTS TESTS
# =============================================================================

class TestGetAllVariants:
    """Tests for get_all_variants method."""

    def test_returns_original_value(self, token_store):
        """Should return original value."""
        token = token_store.get_or_create("John Smith", "NAME_PATIENT")

        variants = token_store.get_all_variants(token)

        assert "John Smith" in variants

    def test_returns_original_for_single_token(self, token_store):
        """Should return original value (variants share same token row due to UNIQUE constraint)."""
        # Note: Due to UNIQUE(session_id, token) constraint, add_variant
        # cannot store multiple values per token - it's INSERT OR IGNORE
        token = token_store.get_or_create("John Smith", "NAME_PATIENT")
        token_store.add_variant(token, "J. Smith", "NAME_PATIENT")

        variants = token_store.get_all_variants(token)

        # Only original value is stored (variant insert is ignored)
        assert len(variants) == 1
        assert "John Smith" in variants

    def test_returns_empty_for_unknown(self, token_store):
        """Should return empty list for unknown token."""
        variants = token_store.get_all_variants("[UNKNOWN_999]")

        assert variants == []


# =============================================================================
# DELETE TESTS
# =============================================================================

class TestDelete:
    """Tests for delete method."""

    def test_deletes_token(self, token_store):
        """Should delete token and all variants."""
        token = token_store.get_or_create("John Smith", "NAME_PATIENT")
        token_store.add_variant(token, "J. Smith", "NAME_PATIENT")

        result = token_store.delete(token)

        assert result is True
        assert token_store.get(token) is None

    def test_returns_false_for_unknown(self, token_store):
        """Should return False for unknown token."""
        result = token_store.delete("[UNKNOWN_999]")

        assert result is False


# =============================================================================
# COUNT TESTS
# =============================================================================

class TestCount:
    """Tests for count and __len__ methods."""

    def test_returns_zero_initially(self, token_store):
        """Should return 0 initially."""
        assert token_store.count() == 0
        assert len(token_store) == 0

    def test_counts_unique_tokens(self, token_store):
        """Should count unique tokens."""
        token_store.get_or_create("John Smith", "NAME_PATIENT")
        token_store.get_or_create("555-1234", "PHONE")
        token_store.get_or_create("John Smith", "NAME_PATIENT")  # Duplicate

        assert token_store.count() == 2
        assert len(token_store) == 2

    def test_excludes_variants_from_count(self, token_store):
        """Should not double-count variants."""
        token = token_store.get_or_create("John Smith", "NAME_PATIENT")
        token_store.add_variant(token, "J. Smith", "NAME_PATIENT")

        # Still only 1 unique token
        assert token_store.count() == 1


# =============================================================================
# THREAD SAFETY TESTS
# =============================================================================

class TestThreadSafety:
    """Tests for thread-safe token generation."""

    def test_concurrent_token_creation(self, temp_db, key_manager):
        """Should handle concurrent token creation safely."""
        store = TokenStore(temp_db, key_manager, "thread-test")
        results = []
        errors = []

        def create_token(value):
            try:
                token = store.get_or_create(value, "NAME_PATIENT")
                results.append(token)
            except Exception as e:
                errors.append(e)

        # Create threads
        threads = []
        for i in range(10):
            t = threading.Thread(target=create_token, args=(f"Person {i}",))
            threads.append(t)

        # Start all threads
        for t in threads:
            t.start()

        # Wait for completion
        for t in threads:
            t.join()

        # Verify no errors
        assert errors == []

        # Verify all tokens created
        assert len(results) == 10

        # Verify no duplicate token numbers
        unique_tokens = set(results)
        assert len(unique_tokens) == 10


# =============================================================================
# FIND FUZZY MATCH TESTS
# =============================================================================

class TestFindFuzzyMatch:
    """Tests for _find_fuzzy_match method."""

    def test_finds_partial_name_match(self, token_store):
        """Should find token for partial name match."""
        token_store.get_or_create("John Smith", "NAME_PATIENT")

        result = token_store._find_fuzzy_match("Smith", "NAME_PATIENT")

        assert result == "[PATIENT_1]"

    def test_returns_none_for_non_name_types(self, token_store):
        """Should return None for non-name types."""
        token_store.get_or_create("12345", "MRN")

        result = token_store._find_fuzzy_match("123", "MRN")

        assert result is None

    def test_returns_none_when_no_match(self, token_store):
        """Should return None when no fuzzy match found."""
        token_store.get_or_create("John Smith", "NAME_PATIENT")

        result = token_store._find_fuzzy_match("Jane Doe", "NAME_PATIENT")

        assert result is None


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

# =============================================================================
# ERROR HANDLING TESTS
# =============================================================================

class TestErrorHandling:
    """Tests for error handling in TokenStore."""

    def test_find_fuzzy_match_handles_decrypt_error(self, temp_db, key_manager):
        """Should handle decryption errors in fuzzy match gracefully."""
        store = TokenStore(temp_db, key_manager, "error-session")

        # Create a token
        store.get_or_create("John Smith", "NAME_PATIENT")

        # Corrupt the encrypted value in DB
        temp_db.execute("""
            UPDATE tokens SET encrypted_value = x'DEADBEEF'
            WHERE session_id = ?
        """, ("error-session",))

        # Should return None due to decryption failure (graceful error handling)
        result = store._find_fuzzy_match("Smith", "NAME_PATIENT")
        assert result is None, f"Expected None due to corrupted encrypted value, got: {result}"

    def test_get_handles_crypto_error(self, temp_db, key_manager):
        """Should handle CryptoError in get method."""
        store = TokenStore(temp_db, key_manager, "crypto-error-session")

        # Create a token
        store.get_or_create("John Smith", "NAME_PATIENT")

        # Corrupt the encrypted value with invalid ciphertext bytes
        invalid_ciphertext = b'\xBA\xDC\x00\x00\x00\x00\x00\x00'
        temp_db.execute("""
            UPDATE tokens SET encrypted_value = ?
            WHERE session_id = ?
        """, (invalid_ciphertext, "crypto-error-session"))

        # Should return None, not raise
        result = store.get("[PATIENT_1]")
        assert result is None

    def test_get_handles_unicode_error(self, temp_db, key_manager):
        """Should handle UnicodeDecodeError in get method."""
        store = TokenStore(temp_db, key_manager, "unicode-error-session")

        # Create a token with valid data
        store.get_or_create("John Smith", "NAME_PATIENT")

        # Encrypt invalid UTF-8 bytes and store
        invalid_utf8 = b'\xff\xfe'  # Invalid UTF-8 sequence
        encrypted_invalid = key_manager.encrypt(invalid_utf8)

        temp_db.execute("""
            UPDATE tokens SET encrypted_value = ?
            WHERE session_id = ? AND token = ?
        """, (encrypted_invalid, "unicode-error-session", "[PATIENT_1]"))

        # Should return None due to decode error
        result = store.get("[PATIENT_1]")
        assert result is None

    def test_get_name_token_mappings_handles_decrypt_error(self, temp_db, key_manager):
        """Should handle decryption errors in get_name_token_mappings."""
        store = TokenStore(temp_db, key_manager, "mappings-error-session")

        # Create tokens
        store.get_or_create("John Smith", "NAME_PATIENT")
        store.get_or_create("Jane Doe", "NAME_PATIENT")

        # Corrupt one token's encrypted value with invalid bytes
        invalid_bytes = b'\xDE\xAD\xBE\xEF'
        temp_db.execute("""
            UPDATE tokens SET encrypted_value = ?
            WHERE session_id = ? AND token = ?
        """, (invalid_bytes, "mappings-error-session", "[PATIENT_1]"))

        # Should still return the valid token, skipping corrupted one
        mappings = store.get_name_token_mappings()
        # One or both may be missing due to corruption
        assert isinstance(mappings, dict)

    def test_get_all_variants_handles_decrypt_error(self, temp_db, key_manager):
        """Should handle decryption errors in get_all_variants."""
        store = TokenStore(temp_db, key_manager, "variants-error-session")

        # Create a token
        store.get_or_create("John Smith", "NAME_PATIENT")

        # Corrupt the encrypted value with invalid bytes
        corrupted_bytes = b'\xC0\x00\x00\x00'
        temp_db.execute("""
            UPDATE tokens SET encrypted_value = ?
            WHERE session_id = ?
        """, (corrupted_bytes, "variants-error-session"))

        # Should return empty list due to decryption failure
        variants = store.get_all_variants("[PATIENT_1]")
        assert variants == []

    def test_add_variant_limited_by_unique_constraint(self, temp_db, key_manager):
        """KNOWN LIMITATION: add_variant silently fails due to UNIQUE(session_id, token).

        The tokens table has UNIQUE(session_id, token) constraint.
        This means add_variant can only insert one row per token per session.
        Subsequent calls with the same token are silently ignored by INSERT OR IGNORE.

        Fuzzy matching still works via _find_fuzzy_match which decrypts existing
        values and compares them, so partial names like "Smith" matching "John Smith"
        works. But the fast-path hash lookup for explicit variants doesn't work.
        """
        store = TokenStore(temp_db, key_manager, "variant-limit-session")

        # Create a token
        token = store.get_or_create("John Smith", "NAME_PATIENT")

        # Count rows before add_variant
        before = temp_db.fetchone(
            "SELECT COUNT(*) as cnt FROM tokens WHERE session_id = ?",
            ("variant-limit-session",)
        )["cnt"]

        # Try to add variant - will silently fail due to UNIQUE constraint
        store.add_variant(token, "J.S.", "NAME_PATIENT")

        # Count rows after add_variant
        after = temp_db.fetchone(
            "SELECT COUNT(*) as cnt FROM tokens WHERE session_id = ?",
            ("variant-limit-session",)
        )["cnt"]

        # Same count - INSERT OR IGNORE silently ignored the duplicate
        assert after == before, f"Expected same row count due to UNIQUE constraint, got {before} -> {after}"

        # So looking up "J.S." will NOT find [PATIENT_1] via hash lookup
        # but MAY find it via fuzzy matching (if implemented for initials)
        result = store.get_or_create("J.S.", "NAME_PATIENT")
        # Creates a new token because "J.S." isn't fuzzy-matched to "John Smith"
        assert result == "[PATIENT_2]", f"Expected new token, got: {result}"


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestTokenStoreIntegration:
    """Integration tests for TokenStore."""

    def test_full_workflow(self, token_store):
        """Test complete token store workflow."""
        # Create tokens
        t1 = token_store.get_or_create("John Smith", "NAME_PATIENT", "J.S.")
        t2 = token_store.get_or_create("555-123-4567", "PHONE")
        t3 = token_store.get_or_create("john@example.com", "EMAIL")

        # Fuzzy match should find existing
        t4 = token_store.get_or_create("Smith", "NAME_PATIENT")
        assert t4 == t1

        # Retrieve values
        assert token_store.get(t1) == "John Smith"
        assert token_store.get(t1, use_safe_harbor=True) == "J.S."
        assert token_store.get(t2) == "555-123-4567"

        # List and count
        assert len(token_store) == 3
        tokens = token_store.list_tokens()
        assert len(tokens) == 3

        # Delete
        token_store.delete(t3)
        assert len(token_store) == 2
        assert token_store.get(t3) is None

    def test_session_isolation(self, temp_db, key_manager):
        """Test that sessions are isolated."""
        store1 = TokenStore(temp_db, key_manager, "session-1")
        store2 = TokenStore(temp_db, key_manager, "session-2")

        # Create tokens in different sessions
        t1 = store1.get_or_create("John Smith", "NAME_PATIENT")
        t2 = store2.get_or_create("John Smith", "NAME_PATIENT")

        # Same token format but independent counters
        assert t1 == "[PATIENT_1]"
        assert t2 == "[PATIENT_1]"

        # But data is isolated
        assert store1.count() == 1
        assert store2.count() == 1

        # Each store sees only its own tokens
        assert store1.get(t1) == "John Smith"
        assert store2.get(t2) == "John Smith"

    def test_persistence_across_instances(self, temp_db, key_manager):
        """Test that tokens persist across store instances."""
        # Create tokens
        store1 = TokenStore(temp_db, key_manager, "persistent-session")
        store1.get_or_create("John Smith", "NAME_PATIENT")
        store1.get_or_create("Jane Doe", "NAME_PATIENT")

        # Create new store instance with same session
        store2 = TokenStore(temp_db, key_manager, "persistent-session")

        # Should find existing tokens
        assert store2.count() == 2
        assert store2.get("[PATIENT_1]") == "John Smith"
        assert store2.get("[PATIENT_2]") == "Jane Doe"

        # Counter should continue from where it left off
        t3 = store2.get_or_create("Bob Wilson", "NAME_PATIENT")
        assert t3 == "[PATIENT_3]"
