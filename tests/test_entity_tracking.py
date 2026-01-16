"""
Pytest tests for entity tracking - fuzzy matching and cross-message persistence.

These tests verify unique functionality NOT covered by test_entity_graph.py or test_storage.py:
1. TokenStore fuzzy matching (partial names, title prefixes)
2. Cross-message persistence (verifies the bug fix for entity resolution across requests)
3. Full conversation flow integration

Run: pytest tests/test_entity_tracking.py -v

NOTE: These tests require the cryptography library to be functional.
"""

import pytest
import tempfile
import os
from pathlib import Path

from chief_resident.storage.database import Database
from chief_resident.storage.tokens import TokenStore
from chief_resident.pipeline.entity_graph import EntityGraph
from chief_resident.crypto.keys import KeyManager


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def temp_db_path():
    """Create a temporary database path."""
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
        db_path = Path(f.name)
    yield db_path
    if db_path.exists():
        os.unlink(db_path)


@pytest.fixture
def db(temp_db_path):
    """Create a real database connection."""
    db = Database(temp_db_path)
    db.connect()
    yield db
    db.close()


@pytest.fixture
def keys():
    """Create a real KeyManager."""
    km = KeyManager(pin="642864")
    km.generate_dek()
    yield km
    km.destroy()


@pytest.fixture
def store(db, keys):
    """TokenStore instance with real database and encryption."""
    return TokenStore(db, keys, "test_session")


@pytest.fixture
def graph_fixtures(db, keys):
    """Fresh graph with real store."""
    store = TokenStore(db, keys, "graph_session")
    graph = EntityGraph(session_id="graph_session", token_store=store)
    return graph, store, db


# =============================================================================
# TOKEN STORE FUZZY MATCHING TESTS
# =============================================================================

class TestTokenStoreFuzzyMatching:
    """Fuzzy matching for NAME types - unique tests not in test_storage.py."""

    def test_partial_name_last_name_only(self, store):
        """'Smith' should match 'John Smith'."""
        t1 = store.get_or_create("John Smith", "NAME")
        t2 = store.get_or_create("Smith", "NAME")
        assert t1 == t2

    def test_partial_name_first_name_only(self, store):
        """'John' should match 'John Smith'."""
        t1 = store.get_or_create("John Smith", "NAME")
        t2 = store.get_or_create("John", "NAME")
        assert t1 == t2

    def test_title_prefix_mr(self, store):
        """'Mr. Smith' should match 'John Smith'."""
        t1 = store.get_or_create("John Smith", "NAME")
        t2 = store.get_or_create("Mr. Smith", "NAME")
        assert t1 == t2

    def test_title_prefix_dr(self, store):
        """'Dr. John Smith' should match 'John Smith'."""
        t1 = store.get_or_create("John Smith", "NAME")
        t2 = store.get_or_create("Dr. John Smith", "NAME")
        assert t1 == t2

    def test_title_prefix_mrs(self, store):
        """'Mrs. Smith' should match 'Jane Smith'."""
        t1 = store.get_or_create("Jane Smith", "NAME")
        t2 = store.get_or_create("Mrs. Smith", "NAME")
        assert t1 == t2

    def test_title_prefix_ms(self, store):
        """'Ms. Johnson' should match 'Sarah Johnson'."""
        t1 = store.get_or_create("Sarah Johnson", "NAME")
        t2 = store.get_or_create("Ms. Johnson", "NAME")
        assert t1 == t2

    def test_non_name_types_no_fuzzy_match(self, store):
        """SSN should NOT fuzzy match."""
        t1 = store.get_or_create("123-45-6789", "SSN")
        t2 = store.get_or_create("123-45", "SSN")
        assert t1 != t2

    def test_org_no_fuzzy_match(self, store):
        """ORG type should NOT fuzzy match."""
        t1 = store.get_or_create("Acme Corporation", "ORG")
        t2 = store.get_or_create("Acme", "ORG")
        assert t1 != t2

    def test_case_insensitive_fuzzy_match(self, store):
        """Fuzzy matching should be case-insensitive."""
        t1 = store.get_or_create("John Smith", "NAME")
        t2 = store.get_or_create("SMITH", "NAME")
        assert t1 == t2


# =============================================================================
# CROSS-MESSAGE PERSISTENCE TESTS (BUG FIX VERIFICATION)
# =============================================================================

class TestTokenStoreCrossMessage:
    """Cross-message persistence - the main bug fix.

    This tests the scenario where TokenStore is reinstantiated between
    API requests but should still resolve partial names to existing tokens.
    """

    def test_cross_message_persistence(self, temp_db_path):
        """New store instance should find existing tokens via fuzzy match."""
        session_id = "cross_message_test"

        # Message 1: Create "John Smith" with first store instance
        db1 = Database(temp_db_path)
        db1.connect()
        keys1 = KeyManager(pin="642864")
        keys1.generate_dek()
        store1 = TokenStore(db1, keys1, session_id)
        t1 = store1.get_or_create("John Smith", "NAME")
        # Export keys for next instance (simulates storing in database)
        stored_keys = keys1.export_keys()
        keys1.destroy()
        db1.close()

        # Message 2: New store instance (simulates new API request)
        # Load same DEK from stored keys (like real app does via database)
        db2 = Database(temp_db_path)
        db2.connect()
        keys2 = KeyManager.from_stored(pin="642864", stored=stored_keys)
        store2 = TokenStore(db2, keys2, session_id)
        t2 = store2.get_or_create("Smith", "NAME")
        keys2.destroy()
        db2.close()

        # Should match via fuzzy matching!
        assert t1 == t2, f"Cross-message failed: {t1} != {t2}"

    def test_cross_message_with_title(self, temp_db_path):
        """'Mr. Smith' in message 2 should match 'John Smith' from message 1."""
        session_id = "cross_message_title"

        # Message 1
        db1 = Database(temp_db_path)
        db1.connect()
        keys1 = KeyManager(pin="642864")
        keys1.generate_dek()
        store1 = TokenStore(db1, keys1, session_id)
        t1 = store1.get_or_create("John Smith", "NAME")
        stored_keys = keys1.export_keys()
        keys1.destroy()
        db1.close()

        # Message 2: Load same DEK from stored keys
        db2 = Database(temp_db_path)
        db2.connect()
        keys2 = KeyManager.from_stored(pin="642864", stored=stored_keys)
        store2 = TokenStore(db2, keys2, session_id)
        t2 = store2.get_or_create("Mr. Smith", "NAME")
        keys2.destroy()
        db2.close()

        assert t1 == t2

    def test_cross_message_counter_continuity(self, temp_db_path):
        """Token counters should persist across store instances."""
        session_id = "counter_test"

        # Message 1: Create some tokens
        db1 = Database(temp_db_path)
        db1.connect()
        keys1 = KeyManager(pin="642864")
        keys1.generate_dek()
        store1 = TokenStore(db1, keys1, session_id)
        store1.get_or_create("Alice", "NAME")
        store1.get_or_create("Bob", "NAME")
        stored_keys = keys1.export_keys()
        keys1.destroy()
        db1.close()

        # Message 2: New instance, create new token (load same DEK)
        db2 = Database(temp_db_path)
        db2.connect()
        keys2 = KeyManager.from_stored(pin="642864", stored=stored_keys)
        store2 = TokenStore(db2, keys2, session_id)
        t3 = store2.get_or_create("Charlie", "NAME")
        keys2.destroy()
        db2.close()

        # Counter should have continued from 2
        assert t3 == "[NAME_3]", f"Expected [NAME_3], got {t3}"


# =============================================================================
# ENTITY GRAPH INTEGRATION TESTS
# =============================================================================

class TestEntityGraphIntegration:
    """Integration: fuzzy matching through graph - uses real implementations."""

    def test_partial_name_through_graph(self, graph_fixtures):
        """Partial name via graph uses store's fuzzy matching."""
        graph, store, db = graph_fixtures
        t1 = graph.register("Bob Smith", "NAME", {"gender": "M"})
        t2 = graph.register("Smith", "NAME")

        assert t1 == t2, "Partial 'Smith' should match 'Bob Smith'"

    def test_full_conversation_flow(self, graph_fixtures):
        """Simulate a multi-turn conversation with real implementations."""
        graph, store, db = graph_fixtures

        # Turn 1: "Bob Smith from Acme Corp earns $200k"
        bob = graph.register("Bob Smith", "NAME", {"gender": "M"})
        acme = graph.register("Acme Corp", "ORG")
        salary = graph.register("$200k", "SALARY")

        graph.link(bob, acme, "works_at")
        graph.link(bob, salary, "earns")

        graph.advance_turn()

        # Turn 2: "He mentioned a raise"
        who = graph.resolve_pronoun("he")
        assert who == bob

        # Turn 3: "Smith said the company is growing"
        graph.advance_turn()
        smith_token = graph.register("Smith", "NAME")
        assert smith_token == bob, "Smith should resolve to Bob Smith via fuzzy match"

        company = graph.resolve_pronoun("it")
        assert company == acme

        # Verify relationships intact
        assert graph.traverse(bob, "works_at") == acme
        assert graph.traverse(bob, "earns") == salary

    def test_multi_person_conversation(self, graph_fixtures):
        """Multiple people with fuzzy matching."""
        graph, store, db = graph_fixtures

        # Register full names
        john = graph.register("John Williams", "NAME", {"gender": "M"})
        mary = graph.register("Mary Johnson", "NAME", {"gender": "F"})

        graph.advance_turn()

        # Reference by last name only
        williams_ref = graph.register("Williams", "NAME")
        johnson_ref = graph.register("Johnson", "NAME")

        assert williams_ref == john, "Williams should match John Williams"
        assert johnson_ref == mary, "Johnson should match Mary Johnson"

        # Pronoun resolution
        assert graph.resolve_pronoun("he") == john
        assert graph.resolve_pronoun("she") == mary

    def test_serialization_no_phi(self, graph_fixtures):
        """Serialized graph from real implementation contains no PHI."""
        graph, store, db = graph_fixtures
        graph.register("Bob Smith", "NAME", {"gender": "M"})
        graph.register("Alice Johnson", "NAME", {"gender": "F"})
        graph.register("Acme Corp", "ORG")

        serialized = graph.to_dict()
        serialized_str = str(serialized)

        # These PHI values should NOT appear
        assert "Bob" not in serialized_str
        assert "Smith" not in serialized_str
        assert "Alice" not in serialized_str
        assert "Johnson" not in serialized_str
        assert "Acme" not in serialized_str

        # But tokens should be present
        assert "[NAME_1]" in serialized_str or "NAME_1" in serialized_str
