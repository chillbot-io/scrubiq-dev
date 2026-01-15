"""
Entity Graph Tests - Comprehensive Coverage
============================================

Tests for chief_resident/pipeline/entity_graph.py - zero-PHI entity tracking.

Key functionality tested:
- Entity registration and token management
- Focus slots and pronoun resolution
- Edge/relationship management
- Turn tracking
- Serialization/deserialization

Run with: pytest tests/test_entity_graph.py -v
"""

import pytest
from unittest.mock import MagicMock

from chief_resident.pipeline.entity_graph import EntityGraph


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def mock_token_store():
    """Create a mock TokenStore."""
    store = MagicMock()
    counter = {"count": 0}

    def get_or_create(value, entity_type):
        counter["count"] += 1
        return f"[{entity_type}_{counter['count']}]"

    store.get_or_create = MagicMock(side_effect=get_or_create)
    return store


@pytest.fixture
def graph(mock_token_store):
    """Create an EntityGraph with mock token store."""
    return EntityGraph(session_id="test-session", token_store=mock_token_store)


# =============================================================================
# INITIALIZATION TESTS
# =============================================================================

class TestEntityGraphInit:
    """Test EntityGraph initialization."""

    def test_basic_initialization(self, mock_token_store):
        """Should initialize with session_id and token_store."""
        graph = EntityGraph(session_id="session-123", token_store=mock_token_store)

        assert graph.session_id == "session-123"
        assert graph.token_store == mock_token_store

    def test_initial_state(self, graph):
        """Should start with empty state."""
        assert len(graph.tokens) == 0
        assert len(graph.edges) == 0
        assert graph.current_turn == 0

    def test_initial_focus_slots(self, graph):
        """Should have default focus slots."""
        assert "PERSON" in graph.focus
        assert "ORG" in graph.focus
        assert "AMOUNT" in graph.focus
        assert "LOCATION" in graph.focus
        assert all(v is None for v in graph.focus.values())


# =============================================================================
# REGISTRATION TESTS
# =============================================================================

class TestRegister:
    """Test entity registration."""

    def test_register_returns_token(self, graph):
        """register should return a token string."""
        token = graph.register("John Smith", "NAME")

        assert token is not None
        assert token.startswith("[")
        assert token.endswith("]")

    def test_register_adds_to_tokens(self, graph):
        """register should add token to tokens set."""
        token = graph.register("John Smith", "NAME")

        assert token in graph.tokens
        assert len(graph) == 1

    def test_register_stores_metadata(self, graph):
        """register should store entity metadata."""
        token = graph.register("John Smith", "NAME", {"gender": "M"})

        meta = graph.get_metadata(token)
        assert meta is not None
        assert meta["type"] == "NAME"
        assert meta["gender"] == "M"

    def test_register_updates_focus(self, graph):
        """register should update relevant focus slot."""
        token = graph.register("John Smith", "NAME")

        assert graph.focus["PERSON"] == token

    def test_register_multiple_entities(self, graph):
        """Should track multiple entities."""
        t1 = graph.register("John Smith", "NAME")
        t2 = graph.register("Acme Corp", "ORG")
        t3 = graph.register("$100k", "SALARY")

        assert len(graph) == 3
        assert t1 in graph
        assert t2 in graph
        assert t3 in graph

    def test_register_filters_unsafe_metadata(self, graph):
        """Should only store safe metadata keys."""
        token = graph.register("John", "NAME", {
            "gender": "M",
            "confidence": 0.9,
            "unsafe_key": "should_be_filtered",
            "text": "John",  # Should be filtered (PHI)
        })

        meta = graph.get_metadata(token)
        assert "gender" in meta
        assert "confidence" in meta
        assert "unsafe_key" not in meta
        assert "text" not in meta


# =============================================================================
# FOCUS AND PRONOUN RESOLUTION TESTS
# =============================================================================

class TestFocusSlots:
    """Test focus slot management."""

    def test_type_to_slot_mapping(self, graph):
        """Entity types should map to correct slots."""
        # Register entities of different types
        name_token = graph.register("John", "NAME")
        org_token = graph.register("Acme", "ORG")
        addr_token = graph.register("123 Main St", "ADDRESS")

        assert graph.focus["PERSON"] == name_token
        assert graph.focus["ORG"] == org_token
        assert graph.focus["LOCATION"] == addr_token

    def test_set_focus_manually(self, graph):
        """Should allow manual focus setting."""
        token = graph.register("Jane", "NAME")
        token2 = graph.register("John", "NAME")

        # Jane should be focused after registration
        assert graph.focus["PERSON"] == token2

        # Manually set focus back to Jane
        graph.set_focus("PERSON", token)
        assert graph.focus["PERSON"] == token

    def test_set_focus_ignores_unknown_tokens(self, graph):
        """set_focus should ignore tokens not in graph."""
        graph.set_focus("PERSON", "[UNKNOWN_1]")

        assert graph.focus["PERSON"] is None

    def test_get_focus(self, graph):
        """get_focus should return current focus."""
        token = graph.register("John", "NAME")

        assert graph.get_focus("PERSON") == token
        assert graph.get_focus("ORG") is None


class TestPronounResolution:
    """Test pronoun resolution."""

    def test_resolve_male_pronouns(self, graph):
        """Should resolve male pronouns to male entity."""
        token = graph.register("John Smith", "NAME", {"gender": "M"})

        for pronoun in ["he", "him", "his", "himself"]:
            result = graph.resolve_pronoun(pronoun)
            assert result == token, f"Failed for pronoun: {pronoun}"

    def test_resolve_female_pronouns(self, graph):
        """Should resolve female pronouns to female entity."""
        token = graph.register("Jane Smith", "NAME", {"gender": "F"})

        for pronoun in ["she", "her", "hers", "herself"]:
            result = graph.resolve_pronoun(pronoun)
            assert result == token, f"Failed for pronoun: {pronoun}"

    def test_resolve_they_to_org(self, graph):
        """'they' should resolve to org if recent."""
        graph.register("John", "NAME", {"gender": "M"})
        org_token = graph.register("Acme Corp", "ORG")

        result = graph.resolve_pronoun("they")

        assert result == org_token

    def test_resolve_it_to_org(self, graph):
        """'it' should resolve to org or amount."""
        org_token = graph.register("Acme Corp", "ORG")

        result = graph.resolve_pronoun("it")

        assert result == org_token

    def test_resolve_there_to_location(self, graph):
        """'there' should resolve to location."""
        loc_token = graph.register("123 Main St", "ADDRESS")

        result = graph.resolve_pronoun("there")

        assert result == loc_token

    def test_resolve_unknown_pronoun(self, graph):
        """Unknown pronouns should return None."""
        result = graph.resolve_pronoun("foobar")

        assert result is None

    def test_resolve_with_case_insensitivity(self, graph):
        """Pronoun resolution should be case-insensitive."""
        token = graph.register("John", "NAME", {"gender": "M"})

        assert graph.resolve_pronoun("HE") == token
        assert graph.resolve_pronoun("He") == token
        assert graph.resolve_pronoun("he") == token

    def test_resolve_they_falls_back_to_person_when_org_not_recent(self, graph):
        """'they' should fall back to person when org is not recent."""
        # Register org first (turn 0)
        graph.register("Acme Corp", "ORG")
        # Advance turns to make org "not recent"
        graph.advance_turn()
        graph.advance_turn()
        graph.advance_turn()  # Now turn 3, org was turn 0 - not recent
        # Register person (turn 3)
        person_token = graph.register("John", "NAME", {"gender": "M"})

        result = graph.resolve_pronoun("they")

        # Should get person since org is not recent
        assert result == person_token

    def test_resolve_they_falls_back_to_org_when_no_person(self, graph):
        """'they' should fall back to org when no person and org not recent."""
        # Register org only (turn 0)
        org_token = graph.register("Acme Corp", "ORG")
        # Advance turns to make org "not recent"
        graph.advance_turn()
        graph.advance_turn()
        graph.advance_turn()  # Now turn 3

        result = graph.resolve_pronoun("they")

        # Should get org (fallback since no person)
        assert result == org_token

    def test_resolve_gender_searches_all_tokens(self, graph):
        """Should search all tokens when focused person has wrong gender."""
        # Register male person first (will NOT be in focus after second registration)
        male_token = graph.register("John", "NAME_PATIENT", {"gender": "M"})
        # Register female person second (becomes focus, has wrong gender for "he")
        graph.register("Jane", "NAME", {"gender": "F"})

        result = graph.resolve_pronoun("he")

        # Should find John by searching all tokens even though Jane is in focus
        assert result == male_token

    def test_resolve_gender_fallback_to_focus(self, graph):
        """Should fall back to focused person if no gender match found."""
        # Register person with unknown gender (no match will be found)
        token = graph.register("Alex", "NAME")  # No gender specified

        result = graph.resolve_pronoun("he")

        # Should fall back to focused person (Alex)
        assert result == token


# =============================================================================
# EDGE / RELATIONSHIP TESTS
# =============================================================================

class TestEdges:
    """Test edge/relationship management."""

    def test_link_creates_edge(self, graph):
        """link should create directed edge."""
        t1 = graph.register("John", "NAME")
        t2 = graph.register("Acme", "ORG")

        graph.link(t1, t2, "works_at")

        assert t1 in graph.edges
        assert ("works_at", t2) in graph.edges[t1]

    def test_link_ignores_unknown_tokens(self, graph):
        """link should ignore unknown tokens."""
        t1 = graph.register("John", "NAME")

        graph.link(t1, "[UNKNOWN_1]", "knows")
        graph.link("[UNKNOWN_2]", t1, "knows")

        assert t1 not in graph.edges or len(graph.edges[t1]) == 0

    def test_link_prevents_duplicates(self, graph):
        """link should not create duplicate edges."""
        t1 = graph.register("John", "NAME")
        t2 = graph.register("Acme", "ORG")

        graph.link(t1, t2, "works_at")
        graph.link(t1, t2, "works_at")  # Duplicate

        assert len(graph.edges[t1]) == 1

    def test_unlink_removes_edge(self, graph):
        """unlink should remove specific edge."""
        t1 = graph.register("John", "NAME")
        t2 = graph.register("Acme", "ORG")
        graph.link(t1, t2, "works_at")

        result = graph.unlink(t1, t2, "works_at")

        assert result is True
        assert ("works_at", t2) not in graph.edges.get(t1, [])

    def test_unlink_returns_false_if_not_found(self, graph):
        """unlink should return False if edge doesn't exist."""
        t1 = graph.register("John", "NAME")
        t2 = graph.register("Acme", "ORG")

        result = graph.unlink(t1, t2, "works_at")

        assert result is False

    def test_unlink_returns_false_if_wrong_edge(self, graph):
        """unlink should return False if source has edges but not the specified one."""
        t1 = graph.register("John", "NAME")
        t2 = graph.register("Acme", "ORG")
        t3 = graph.register("BigCo", "ORG")
        graph.link(t1, t2, "works_at")  # Create an edge

        # Try to unlink a different edge (wrong target)
        result = graph.unlink(t1, t3, "works_at")

        assert result is False
        # Original edge should still exist
        assert ("works_at", t2) in graph.edges[t1]

    def test_traverse_finds_target(self, graph):
        """traverse should find target of relationship."""
        t1 = graph.register("John", "NAME")
        t2 = graph.register("Acme", "ORG")
        graph.link(t1, t2, "works_at")

        result = graph.traverse(t1, "works_at")

        assert result == t2

    def test_traverse_returns_none_if_not_found(self, graph):
        """traverse should return None if no edge."""
        t1 = graph.register("John", "NAME")

        result = graph.traverse(t1, "works_at")

        assert result is None

    def test_traverse_all_finds_multiple(self, graph):
        """traverse_all should find all targets."""
        t1 = graph.register("John", "NAME")
        t2 = graph.register("Acme", "ORG")
        t3 = graph.register("Globex", "ORG")
        graph.link(t1, t2, "works_at")
        graph.link(t1, t3, "works_at")

        results = graph.traverse_all(t1, "works_at")

        assert len(results) == 2
        assert t2 in results
        assert t3 in results

    def test_related_returns_all_edges(self, graph):
        """related should return all edges for token."""
        t1 = graph.register("John", "NAME")
        t2 = graph.register("Acme", "ORG")
        t3 = graph.register("$100k", "SALARY")
        graph.link(t1, t2, "works_at")
        graph.link(t1, t3, "earns")

        edges = graph.related(t1)

        assert len(edges) == 2

    def test_find_by_relation(self, graph):
        """find_by_relation should find sources with relation to target."""
        t1 = graph.register("John", "NAME")
        t2 = graph.register("Jane", "NAME")
        t3 = graph.register("Acme", "ORG")
        graph.link(t1, t3, "works_at")
        graph.link(t2, t3, "works_at")

        results = graph.find_by_relation("works_at", t3)

        assert len(results) == 2
        assert t1 in results
        assert t2 in results


# =============================================================================
# TURN MANAGEMENT TESTS
# =============================================================================

class TestTurnManagement:
    """Test turn tracking."""

    def test_advance_turn(self, graph):
        """advance_turn should increment counter."""
        assert graph.current_turn == 0

        graph.advance_turn()
        assert graph.current_turn == 1

        graph.advance_turn()
        assert graph.current_turn == 2

    def test_turn_registered_in_metadata(self, graph):
        """Registered entities should have turn number."""
        graph.advance_turn()
        token = graph.register("John", "NAME")

        meta = graph.get_metadata(token)
        assert meta["turn_registered"] == 1


# =============================================================================
# QUERY TESTS
# =============================================================================

class TestQueries:
    """Test query methods."""

    def test_get_metadata_returns_dict(self, graph):
        """get_metadata should return metadata dict."""
        token = graph.register("John", "NAME", {"gender": "M"})

        meta = graph.get_metadata(token)

        assert isinstance(meta, dict)
        assert "type" in meta
        assert "gender" in meta

    def test_get_metadata_unknown_token(self, graph):
        """get_metadata should return None for unknown token."""
        result = graph.get_metadata("[UNKNOWN_1]")

        assert result is None

    def test_get_type(self, graph):
        """get_type should return entity type."""
        token = graph.register("John", "NAME")

        assert graph.get_type(token) == "NAME"

    def test_get_tokens_by_type(self, graph):
        """get_tokens_by_type should filter by type."""
        t1 = graph.register("John", "NAME")
        t2 = graph.register("Jane", "NAME")
        t3 = graph.register("Acme", "ORG")

        names = graph.get_tokens_by_type("NAME")

        assert len(names) == 2
        assert t1 in names
        assert t2 in names
        assert t3 not in names

    def test_get_all_people(self, graph):
        """get_all_people should return person tokens."""
        t1 = graph.register("John", "NAME")
        t2 = graph.register("Jane", "NAME_PATIENT")
        t3 = graph.register("Dr. Smith", "NAME_PROVIDER")
        t4 = graph.register("Acme", "ORG")

        people = graph.get_all_people()

        assert len(people) == 3
        assert t1 in people
        assert t2 in people
        assert t3 in people
        assert t4 not in people


# =============================================================================
# SERIALIZATION TESTS
# =============================================================================

class TestSerialization:
    """Test serialization/deserialization."""

    def test_to_dict_structure(self, graph):
        """to_dict should return expected structure."""
        token = graph.register("John", "NAME")
        graph.advance_turn()

        data = graph.to_dict()

        assert "session_id" in data
        assert "tokens" in data
        assert "edges" in data
        assert "focus" in data
        assert "token_metadata" in data
        assert "current_turn" in data

    def test_to_dict_contains_no_phi(self, graph):
        """Serialized data should contain no PHI."""
        graph.register("John Smith", "NAME")
        graph.register("123-45-6789", "SSN")

        data = graph.to_dict()

        # Convert to string and check for PHI
        data_str = str(data)
        assert "John Smith" not in data_str
        assert "123-45-6789" not in data_str

    def test_from_dict_restores_state(self, mock_token_store):
        """from_dict should restore graph state."""
        original = EntityGraph(session_id="test", token_store=mock_token_store)
        t1 = original.register("John", "NAME")
        t2 = original.register("Acme", "ORG")
        original.link(t1, t2, "works_at")
        original.advance_turn()

        data = original.to_dict()
        restored = EntityGraph.from_dict(data, mock_token_store)

        assert restored.session_id == original.session_id
        assert restored.current_turn == original.current_turn
        assert t1 in restored.tokens
        assert t2 in restored.tokens

    def test_round_trip_preserves_edges(self, mock_token_store):
        """Serialization round-trip should preserve edges."""
        original = EntityGraph(session_id="test", token_store=mock_token_store)
        t1 = original.register("John", "NAME")
        t2 = original.register("Acme", "ORG")
        original.link(t1, t2, "works_at")

        data = original.to_dict()
        restored = EntityGraph.from_dict(data, mock_token_store)

        assert restored.traverse(t1, "works_at") == t2


# =============================================================================
# UTILITY TESTS
# =============================================================================

class TestUtilities:
    """Test utility methods."""

    def test_len(self, graph):
        """len should return entity count."""
        assert len(graph) == 0

        graph.register("John", "NAME")
        assert len(graph) == 1

        graph.register("Jane", "NAME")
        assert len(graph) == 2

    def test_contains(self, graph):
        """in operator should check token presence."""
        token = graph.register("John", "NAME")

        assert token in graph
        assert "[UNKNOWN_1]" not in graph

    def test_clear(self, graph):
        """clear should reset all state."""
        graph.register("John", "NAME")
        graph.advance_turn()

        graph.clear()

        assert len(graph) == 0
        assert graph.current_turn == 0
        assert all(v is None for v in graph.focus.values())
