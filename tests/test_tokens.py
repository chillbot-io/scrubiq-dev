"""Tests for storage/tokens.py - TokenStore with fuzzy matching.

Tests follow hardcore principle:
- No pytest.skip() - fail if dependencies unavailable
- Real database and encryption, no mocking
- Meaningful assertions on actual behavior
"""

import tempfile
from pathlib import Path

import pytest

from chief_resident.storage.tokens import TokenStore, FUZZY_MATCH_TYPES, TOKEN_PREFIX
from chief_resident.storage.database import Database
from chief_resident.crypto.keys import KeyManager


@pytest.fixture
def temp_dir():
    """Create temporary directory."""
    with tempfile.TemporaryDirectory() as td:
        yield Path(td)


@pytest.fixture
def database(temp_dir):
    """Create test database with tokens table."""
    db_path = temp_dir / "test.db"
    db = Database(db_path)

    # Create tokens table (simplified schema for testing)
    db.execute("""
        CREATE TABLE IF NOT EXISTS tokens (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            token TEXT NOT NULL,
            entity_type TEXT NOT NULL,
            lookup_hash TEXT NOT NULL,
            encrypted_value BLOB NOT NULL,
            encrypted_safe_harbor BLOB,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(session_id, lookup_hash)
        )
    """)
    db.execute("CREATE INDEX IF NOT EXISTS idx_tokens_session ON tokens(session_id)")
    db.execute("CREATE INDEX IF NOT EXISTS idx_tokens_token ON tokens(session_id, token)")

    yield db
    db.close()


@pytest.fixture
def key_manager():
    """Create KeyManager for encryption."""
    km = KeyManager("test_pin_123456")
    km.generate_dek()
    yield km
    km.destroy()


@pytest.fixture
def token_store(database, key_manager):
    """Create TokenStore instance."""
    return TokenStore(
        db=database,
        keys=key_manager,
        session_id="test_session",
    )


class TestGetOrCreate:
    """Test token creation and retrieval."""

    def test_creates_new_token_for_new_value(self, token_store):
        """get_or_create creates new token for unseen value."""
        token = token_store.get_or_create("John Smith", "NAME_PATIENT")

        assert token is not None
        assert token.startswith("[")
        assert token.endswith("]")
        assert "PATIENT" in token

    def test_returns_same_token_for_same_value(self, token_store):
        """get_or_create returns existing token for same value."""
        token1 = token_store.get_or_create("John Smith", "NAME_PATIENT")
        token2 = token_store.get_or_create("John Smith", "NAME_PATIENT")

        assert token1 == token2

    def test_case_insensitive_matching(self, token_store):
        """Same value with different case gets same token."""
        token1 = token_store.get_or_create("JOHN SMITH", "NAME_PATIENT")
        token2 = token_store.get_or_create("john smith", "NAME_PATIENT")

        assert token1 == token2

    def test_different_values_get_different_tokens(self, token_store):
        """Different values get different tokens."""
        token1 = token_store.get_or_create("John Smith", "NAME_PATIENT")
        token2 = token_store.get_or_create("Jane Doe", "NAME_PATIENT")

        assert token1 != token2

    def test_same_value_different_type_different_token(self, token_store):
        """Same value with different type gets different token."""
        # "12345" as MRN vs ZIP
        token1 = token_store.get_or_create("12345", "MRN")
        token2 = token_store.get_or_create("12345", "ZIP")

        assert token1 != token2

    def test_increments_counter_correctly(self, token_store):
        """Tokens are numbered incrementally."""
        token1 = token_store.get_or_create("Value 1", "NAME_PATIENT")
        token2 = token_store.get_or_create("Value 2", "NAME_PATIENT")
        token3 = token_store.get_or_create("Value 3", "NAME_PATIENT")

        # Extract numbers
        num1 = int(token1.split("_")[-1].rstrip("]"))
        num2 = int(token2.split("_")[-1].rstrip("]"))
        num3 = int(token3.split("_")[-1].rstrip("]"))

        assert num2 == num1 + 1
        assert num3 == num2 + 1

    def test_rejects_none_value(self, token_store):
        """get_or_create raises TypeError for None value."""
        with pytest.raises(TypeError, match="None"):
            token_store.get_or_create(None, "NAME")

    def test_rejects_empty_value(self, token_store):
        """get_or_create raises ValueError for empty value."""
        with pytest.raises(ValueError, match="empty"):
            token_store.get_or_create("", "NAME")

    def test_rejects_whitespace_only_value(self, token_store):
        """get_or_create raises ValueError for whitespace-only value."""
        with pytest.raises(ValueError, match="empty"):
            token_store.get_or_create("   ", "NAME")


class TestFuzzyMatching:
    """Test fuzzy name matching functionality."""

    def test_last_name_matches_full_name(self, token_store):
        """Last name alone matches full name."""
        token1 = token_store.get_or_create("John Smith", "NAME_PATIENT")
        token2 = token_store.get_or_create("Smith", "NAME_PATIENT")

        assert token1 == token2

    def test_first_name_matches_full_name(self, token_store):
        """First name alone matches full name."""
        token1 = token_store.get_or_create("John Smith", "NAME_PATIENT")
        token2 = token_store.get_or_create("John", "NAME_PATIENT")

        assert token1 == token2

    def test_mr_prefix_stripped_for_matching(self, token_store):
        """Title prefixes are stripped for matching."""
        token1 = token_store.get_or_create("John Smith", "NAME_PATIENT")
        token2 = token_store.get_or_create("Mr. John Smith", "NAME_PATIENT")

        assert token1 == token2

    def test_dr_prefix_stripped_for_matching(self, token_store):
        """Dr. prefix is stripped for matching."""
        token1 = token_store.get_or_create("Jane Doe", "NAME_PROVIDER")
        token2 = token_store.get_or_create("Dr. Jane Doe", "NAME_PROVIDER")

        assert token1 == token2

    def test_fuzzy_only_for_name_types(self, token_store):
        """Fuzzy matching only applies to NAME types."""
        # SSN should NOT fuzzy match
        token1 = token_store.get_or_create("123-45-6789", "SSN")
        token2 = token_store.get_or_create("123", "SSN")  # Partial

        assert token1 != token2

    def test_different_last_names_no_match(self, token_store):
        """Different last names don't match."""
        token1 = token_store.get_or_create("John Smith", "NAME_PATIENT")
        token2 = token_store.get_or_create("John Doe", "NAME_PATIENT")

        assert token1 != token2

    def test_variant_stored_for_fast_future_lookup(self, token_store):
        """Fuzzy match variant is stored for fast hash lookup."""
        token1 = token_store.get_or_create("John Smith", "NAME_PATIENT")

        # First "Smith" triggers fuzzy match and stores variant
        token2 = token_store.get_or_create("Smith", "NAME_PATIENT")
        assert token1 == token2

        # Second "Smith" should be fast hash lookup (variant stored)
        token3 = token_store.get_or_create("Smith", "NAME_PATIENT")
        assert token1 == token3


class TestGet:
    """Test token value retrieval."""

    def test_get_returns_original_value(self, token_store):
        """get() returns original value for token."""
        original = "John Smith"
        token = token_store.get_or_create(original, "NAME_PATIENT")

        retrieved = token_store.get(token)
        assert retrieved == original

    def test_get_nonexistent_token_returns_none(self, token_store):
        """get() returns None for unknown token."""
        result = token_store.get("[NONEXISTENT_99]")
        assert result is None

    def test_get_with_safe_harbor_returns_safe_value(self, token_store):
        """get() with use_safe_harbor returns safe harbor value."""
        token = token_store.get_or_create(
            "John Smith",
            "NAME_PATIENT",
            safe_harbor_value="J. S."
        )

        # Without safe harbor
        original = token_store.get(token, use_safe_harbor=False)
        assert original == "John Smith"

        # With safe harbor
        safe = token_store.get(token, use_safe_harbor=True)
        assert safe == "J. S."

    def test_get_decrypts_stored_value(self, token_store, database, key_manager):
        """get() decrypts encrypted value from database."""
        token = token_store.get_or_create("Sensitive Data", "NAME")

        # Verify it's encrypted in database
        row = database.fetchone(
            "SELECT encrypted_value FROM tokens WHERE token = ?",
            (token,)
        )
        # Encrypted bytes should not contain plaintext
        assert b"Sensitive Data" not in row["encrypted_value"]

        # But get() should return decrypted value
        assert token_store.get(token) == "Sensitive Data"


class TestGetEntry:
    """Test full entry retrieval."""

    def test_get_entry_returns_token_entry(self, token_store):
        """get_entry returns TokenEntry with all fields."""
        token = token_store.get_or_create("Jane Doe", "NAME_PATIENT")

        entry = token_store.get_entry(token)

        assert entry is not None
        assert entry.token == token
        assert entry.entity_type == "NAME_PATIENT"
        assert entry.original_value == "Jane Doe"
        assert entry.session_id == "test_session"
        assert entry.created_at is not None

    def test_get_entry_nonexistent_returns_none(self, token_store):
        """get_entry returns None for unknown token."""
        result = token_store.get_entry("[UNKNOWN_1]")
        assert result is None


class TestListTokens:
    """Test token listing."""

    def test_list_tokens_returns_all(self, token_store):
        """list_tokens returns all unique tokens."""
        token_store.get_or_create("Value 1", "NAME")
        token_store.get_or_create("Value 2", "SSN")
        token_store.get_or_create("Value 3", "EMAIL")

        tokens = token_store.list_tokens()

        assert len(tokens) == 3

    def test_list_tokens_sorted(self, token_store):
        """list_tokens returns tokens in sorted order."""
        # Create in random order
        token_store.get_or_create("Z value", "NAME")
        token_store.get_or_create("A value", "NAME")

        tokens = token_store.list_tokens()

        # Should be sorted
        assert tokens == sorted(tokens)

    def test_list_tokens_unique(self, token_store):
        """list_tokens returns unique tokens (no duplicates from variants)."""
        # Create token with variants
        token_store.get_or_create("John Smith", "NAME_PATIENT")
        token_store.get_or_create("Smith", "NAME_PATIENT")  # Variant

        tokens = token_store.list_tokens()

        # Should only have one unique token
        assert len(tokens) == 1


class TestDelete:
    """Test token deletion."""

    def test_delete_removes_token(self, token_store):
        """delete() removes token from store."""
        token = token_store.get_or_create("Test Value", "NAME")

        result = token_store.delete(token)

        assert result is True
        assert token_store.get(token) is None

    def test_delete_nonexistent_returns_false(self, token_store):
        """delete() returns False for unknown token."""
        result = token_store.delete("[UNKNOWN_99]")
        assert result is False

    def test_delete_removes_all_variants(self, token_store):
        """delete() removes all variants of a token."""
        # Create token with variants
        token = token_store.get_or_create("John Smith", "NAME_PATIENT")
        token_store.get_or_create("Smith", "NAME_PATIENT")  # Adds variant

        result = token_store.delete(token)

        assert result is True
        # All variants should be gone
        assert token_store.get(token) is None


class TestCount:
    """Test token counting."""

    def test_count_returns_unique_tokens(self, token_store):
        """count() returns number of unique tokens."""
        token_store.get_or_create("Value 1", "NAME")
        token_store.get_or_create("Value 2", "NAME")
        token_store.get_or_create("Value 3", "SSN")

        assert token_store.count() == 3

    def test_count_ignores_variants(self, token_store):
        """count() doesn't double-count variants."""
        token_store.get_or_create("John Smith", "NAME_PATIENT")
        token_store.get_or_create("Smith", "NAME_PATIENT")

        assert token_store.count() == 1

    def test_len_equals_count(self, token_store):
        """len() returns same as count()."""
        token_store.get_or_create("Value 1", "NAME")
        token_store.get_or_create("Value 2", "NAME")

        assert len(token_store) == token_store.count()


class TestGetAllVariants:
    """Test variant retrieval."""

    def test_get_all_variants_returns_all(self, token_store):
        """get_all_variants returns all values for token."""
        token = token_store.get_or_create("John Smith", "NAME_PATIENT")
        token_store.get_or_create("Smith", "NAME_PATIENT")
        token_store.get_or_create("John", "NAME_PATIENT")

        variants = token_store.get_all_variants(token)

        assert "John Smith" in variants
        assert "Smith" in variants
        assert "John" in variants

    def test_get_all_variants_empty_for_unknown(self, token_store):
        """get_all_variants returns empty list for unknown token."""
        variants = token_store.get_all_variants("[UNKNOWN_99]")
        assert variants == []


class TestTokenPrefixes:
    """Test token prefix mapping."""

    def test_patient_name_uses_patient_prefix(self, token_store):
        """NAME_PATIENT uses PATIENT prefix."""
        token = token_store.get_or_create("John", "NAME_PATIENT")
        assert "[PATIENT_" in token

    def test_provider_name_uses_provider_prefix(self, token_store):
        """NAME_PROVIDER uses PROVIDER prefix."""
        token = token_store.get_or_create("Dr. Smith", "NAME_PROVIDER")
        assert "[PROVIDER_" in token

    def test_ssn_uses_ssn_prefix(self, token_store):
        """SSN uses SSN prefix."""
        token = token_store.get_or_create("123-45-6789", "SSN")
        assert "[SSN_" in token

    def test_unknown_type_uses_type_as_prefix(self, token_store):
        """Unknown entity type uses type itself as prefix."""
        token = token_store.get_or_create("value", "CUSTOM_TYPE")
        assert "[CUSTOM_TYPE_" in token


class TestSessionIsolation:
    """Test that tokens are isolated by session."""

    def test_different_sessions_independent(self, database, key_manager):
        """Tokens in different sessions are independent."""
        store1 = TokenStore(database, key_manager, "session_1")
        store2 = TokenStore(database, key_manager, "session_2")

        token1 = store1.get_or_create("John Smith", "NAME")
        token2 = store2.get_or_create("John Smith", "NAME")

        # Same value, but different sessions = different tokens
        # (tokens start at 1 for each session's namespace)
        assert store1.get(token1) == "John Smith"
        assert store2.get(token2) == "John Smith"

        # Each session only sees its own tokens
        assert len(store1.list_tokens()) == 1
        assert len(store2.list_tokens()) == 1


class TestNameTokenMappings:
    """Test get_name_token_mappings for partial name matching."""

    def test_returns_name_type_tokens_only(self, token_store):
        """get_name_token_mappings only returns NAME* types."""
        token_store.get_or_create("John Smith", "NAME_PATIENT")
        token_store.get_or_create("123-45-6789", "SSN")
        token_store.get_or_create("test@example.com", "EMAIL")

        mappings = token_store.get_name_token_mappings()

        # Should only have the name token
        assert len(mappings) == 1
        token = list(mappings.keys())[0]
        value, entity_type = mappings[token]
        assert value == "John Smith"
        assert "NAME" in entity_type


class TestAddVariant:
    """Test explicit variant addition."""

    def test_add_variant_enables_fast_lookup(self, token_store):
        """add_variant enables hash-based lookup for new variant."""
        token = token_store.get_or_create("John Smith", "NAME_PATIENT")

        # Manually add variant
        token_store.add_variant(token, "Johnny", "NAME_PATIENT")

        # Now "Johnny" should resolve to same token
        token2 = token_store.get_or_create("Johnny", "NAME_PATIENT")
        assert token == token2

    def test_add_variant_idempotent(self, token_store):
        """Adding same variant twice is safe."""
        token = token_store.get_or_create("John Smith", "NAME_PATIENT")

        token_store.add_variant(token, "Johnny", "NAME_PATIENT")
        token_store.add_variant(token, "Johnny", "NAME_PATIENT")

        # Should still work
        assert token_store.get(token) == "John Smith"


class TestEncryptionIntegrity:
    """Test that values are properly encrypted at rest."""

    def test_original_value_not_in_database_plaintext(self, token_store, database):
        """Original value should not appear in database as plaintext."""
        sensitive = "Super Secret Patient Name"
        token = token_store.get_or_create(sensitive, "NAME_PATIENT")

        # Check all columns in database
        row = database.fetchone(
            "SELECT * FROM tokens WHERE token = ?",
            (token,)
        )

        # The sensitive value should not appear anywhere in plaintext
        for col, val in dict(row).items():
            if isinstance(val, bytes):
                assert sensitive.encode() not in val
            elif isinstance(val, str):
                assert sensitive not in val

    def test_decryption_with_wrong_key_fails(self, database, temp_dir):
        """Tokens encrypted with one key can't be read with another."""
        # Create with first key
        km1 = KeyManager("pin_1_123456")
        km1.generate_dek()
        store1 = TokenStore(database, km1, "session")
        token = store1.get_or_create("Secret", "NAME")
        km1.destroy()

        # Try to read with different key
        km2 = KeyManager("pin_2_654321")
        km2.generate_dek()
        store2 = TokenStore(database, km2, "session")

        # Should fail to decrypt
        result = store2.get(token)
        assert result is None  # Returns None on decryption failure

        km2.destroy()
