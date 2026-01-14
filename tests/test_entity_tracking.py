"""
Pytest tests for entity tracking fixes.

Tests:
1. TokenStore fuzzy matching (cross-message entity persistence)
2. EntityGraph focus/edges/pronoun resolution
3. Integration of both components

Run: pytest tests/test_entity_tracking.py -v

TODO: This test file uses INLINE implementations of TokenStore and EntityGraph
      rather than importing from chief_resident.storage.tokens and
      chief_resident.pipeline.entity_graph. This means tests could pass here
      but fail with the real implementations if they diverge.
      Consider refactoring to import real classes and mock only external
      dependencies (Database, KeyManager).
"""

import pytest
import hashlib
import sqlite3
from typing import Dict, Optional, List, Tuple, Set
from dataclasses import dataclass, field
from contextlib import contextmanager


# =============================================================================
# MOCK DEPENDENCIES
# =============================================================================

class MockKeyManager:
    """Mock encryption - just base64 encode/decode for testing."""
    
    def encrypt(self, data: bytes) -> bytes:
        import base64
        return base64.b64encode(data)
    
    def decrypt(self, data: bytes) -> bytes:
        import base64
        return base64.b64decode(data)


class MockDatabase:
    """Mock database using in-memory SQLite."""
    
    def __init__(self):
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self._create_tables()
    
    def _create_tables(self):
        self.conn.execute("""
            CREATE TABLE tokens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                token TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                lookup_hash TEXT NOT NULL,
                encrypted_value BLOB NOT NULL,
                encrypted_safe_harbor BLOB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(session_id, lookup_hash)
            )
        """)
        self.conn.execute("CREATE INDEX idx_tokens_session ON tokens(session_id)")
        self.conn.execute("CREATE INDEX idx_tokens_lookup ON tokens(session_id, lookup_hash)")
        self.conn.commit()
    
    def fetchall(self, query: str, params: tuple = ()) -> List[sqlite3.Row]:
        return self.conn.execute(query, params).fetchall()
    
    def fetchone(self, query: str, params: tuple = ()) -> Optional[sqlite3.Row]:
        return self.conn.execute(query, params).fetchone()
    
    def execute(self, query: str, params: tuple = ()):
        return self.conn.execute(query, params)
    
    @contextmanager
    def transaction(self):
        try:
            yield
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise


# =============================================================================
# INLINE TOKEN STORE (test version)
# =============================================================================

MAX_TOKEN_COUNT = 9999

TOKEN_PREFIX = {
    "NAME": "NAME",
    "NAME_PATIENT": "PATIENT",
    "NAME_PROVIDER": "PROVIDER",
    "NAME_RELATIVE": "RELATIVE",
    "SSN": "SSN",
    "ORG": "ORG",
    "EMPLOYER": "EMPLOYER",
    "SALARY": "SALARY",
    "ADDRESS": "ADDRESS",
}

FUZZY_MATCH_TYPES: Set[str] = {
    "NAME", "NAME_PATIENT", "NAME_PROVIDER", "NAME_RELATIVE", "PERSON",
}

NAME_PREFIXES = {"mr", "mrs", "ms", "miss", "dr", "prof", "sr", "jr"}


class TokenStore:
    """TokenStore with fuzzy matching (standalone test version)."""

    def __init__(self, db: MockDatabase, keys: MockKeyManager, session_id: str):
        self._db = db
        self._keys = keys
        self._session_id = session_id
        self._counters: Dict[str, int] = {}
        self._load_counters()

    def _load_counters(self) -> None:
        rows = self._db.fetchall(
            "SELECT token FROM tokens WHERE session_id = ?",
            (self._session_id,)
        )
        for row in rows:
            token = row["token"]
            if token.startswith("[") and token.endswith("]"):
                inner = token[1:-1]
                parts = inner.rsplit("_", 1)
                if len(parts) == 2 and parts[1].isdigit():
                    prefix = parts[0]
                    num = int(parts[1])
                    self._counters[prefix] = max(self._counters.get(prefix, 0), num)

    def _lookup_hash(self, value: str, entity_type: str) -> str:
        normalized = f"{entity_type}:{value.lower().strip()}"
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]

    def _get_prefix(self, entity_type: str) -> str:
        return TOKEN_PREFIX.get(entity_type, entity_type.upper())

    def _next_token(self, entity_type: str) -> str:
        prefix = self._get_prefix(entity_type)
        current = self._counters.get(prefix, 0)
        if current >= MAX_TOKEN_COUNT:
            raise RuntimeError(f"Token counter exhausted for {prefix}")
        self._counters[prefix] = current + 1
        return f"[{prefix}_{self._counters[prefix]}]"

    def _normalize_name(self, name: str) -> str:
        name = name.lower().strip()
        parts = name.split()
        if parts and parts[0].rstrip('.') in NAME_PREFIXES:
            parts = parts[1:]
        return " ".join(parts)

    def _is_fuzzy_match(self, a: str, b: str, entity_type: str) -> bool:
        if a == b:
            return True
        if entity_type not in FUZZY_MATCH_TYPES:
            return False
        
        a_norm = self._normalize_name(a)
        b_norm = self._normalize_name(b)
        
        if a_norm == b_norm:
            return True
        
        if len(a_norm) < len(b_norm):
            shorter, longer = a_norm, b_norm
        else:
            shorter, longer = b_norm, a_norm
        
        longer_parts = set(longer.split())
        shorter_parts = set(shorter.split())
        if shorter_parts and shorter_parts.issubset(longer_parts):
            return True
        
        a_parts = a_norm.split()
        b_parts = b_norm.split()
        if a_parts and b_parts:
            if a_parts[-1] == b_parts[-1] and len(a_parts[-1]) >= 2:
                return True
        
        return False

    def _find_fuzzy_match(self, value: str, entity_type: str) -> Optional[str]:
        if entity_type not in FUZZY_MATCH_TYPES:
            return None
        
        value_norm = value.lower().strip()
        name_types = tuple(FUZZY_MATCH_TYPES)
        placeholders = ",".join("?" * len(name_types))
        
        rows = self._db.fetchall(f"""
            SELECT DISTINCT token, entity_type, encrypted_value 
            FROM tokens 
            WHERE session_id = ? AND entity_type IN ({placeholders})
        """, (self._session_id,) + name_types)
        
        for row in rows:
            try:
                existing_value = self._keys.decrypt(row["encrypted_value"]).decode("utf-8")
                existing_norm = existing_value.lower().strip()
                
                if self._is_fuzzy_match(value_norm, existing_norm, entity_type):
                    return row["token"]
            except Exception:
                continue
        
        return None

    def add_variant(self, token: str, value: str, entity_type: str) -> None:
        lookup = self._lookup_hash(value, entity_type)
        
        existing = self._db.fetchone(
            "SELECT token FROM tokens WHERE session_id = ? AND lookup_hash = ?",
            (self._session_id, lookup)
        )
        if existing:
            return
        
        encrypted_value = self._keys.encrypt(value.encode("utf-8"))
        encrypted_sh = self._keys.encrypt(token.encode("utf-8"))
        
        self._db.execute("""
            INSERT OR IGNORE INTO tokens
            (session_id, token, entity_type, lookup_hash, encrypted_value, encrypted_safe_harbor)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (self._session_id, token, entity_type, lookup, encrypted_value, encrypted_sh))
        self._db.conn.commit()

    def get_or_create(self, value: str, entity_type: str, safe_harbor_value: str = None) -> str:
        if not value or not value.strip():
            raise ValueError("Value cannot be empty")
        
        lookup = self._lookup_hash(value, entity_type)

        with self._db.transaction():
            row = self._db.conn.execute(
                "SELECT token FROM tokens WHERE session_id = ? AND lookup_hash = ?",
                (self._session_id, lookup)
            ).fetchone()

            if row:
                return row["token"]

            fuzzy_token = self._find_fuzzy_match(value, entity_type)
            if fuzzy_token:
                self.add_variant(fuzzy_token, value, entity_type)
                return fuzzy_token

            token = self._next_token(entity_type)
            
            if safe_harbor_value is None:
                safe_harbor_value = token

            encrypted_value = self._keys.encrypt(value.encode("utf-8"))
            encrypted_sh = self._keys.encrypt(safe_harbor_value.encode("utf-8"))

            self._db.conn.execute("""
                INSERT OR IGNORE INTO tokens
                (session_id, token, entity_type, lookup_hash, encrypted_value, encrypted_safe_harbor)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (self._session_id, token, entity_type, lookup, encrypted_value, encrypted_sh))

            return token

    def get(self, token: str) -> Optional[str]:
        row = self._db.fetchone(
            "SELECT encrypted_value FROM tokens WHERE session_id = ? AND token = ? LIMIT 1",
            (self._session_id, token)
        )
        if not row:
            return None
        return self._keys.decrypt(row["encrypted_value"]).decode("utf-8")


# =============================================================================
# INLINE ENTITY GRAPH (test version)
# =============================================================================

@dataclass
class EntityGraph:
    session_id: str
    token_store: TokenStore
    
    tokens: Set[str] = field(default_factory=set)
    edges: Dict[str, List[Tuple[str, str]]] = field(default_factory=dict)
    focus: Dict[str, Optional[str]] = field(default_factory=lambda: {
        "PERSON": None, "ORG": None, "AMOUNT": None, "LOCATION": None,
    })
    token_metadata: Dict[str, dict] = field(default_factory=dict)
    current_turn: int = 0
    
    def register(self, text: str, entity_type: str, metadata: Optional[dict] = None) -> str:
        token = self.token_store.get_or_create(value=text, entity_type=entity_type)
        
        if token not in self.tokens:
            self.tokens.add(token)
            safe_meta = {}
            if metadata:
                for k in ("gender", "is_org", "detector", "confidence"):
                    if k in metadata:
                        safe_meta[k] = metadata[k]
            self.token_metadata[token] = {"type": entity_type, "turn": self.current_turn, **safe_meta}
        
        self._update_focus(token, entity_type)
        return token
    
    def _update_focus(self, token: str, entity_type: str):
        slot_map = {
            "NAME": "PERSON", "NAME_PATIENT": "PERSON", "NAME_PROVIDER": "PERSON",
            "ORG": "ORG", "EMPLOYER": "ORG", "FACILITY": "ORG",
            "SALARY": "AMOUNT", "ADDRESS": "LOCATION",
        }
        slot = slot_map.get(entity_type)
        if slot:
            self.focus[slot] = token
    
    def resolve_pronoun(self, pronoun: str) -> Optional[str]:
        p = pronoun.lower().strip()
        
        if p in ("he", "him", "his"):
            return self._find_by_gender("M")
        if p in ("she", "her", "hers"):
            return self._find_by_gender("F")
        if p in ("they", "them", "their"):
            return self.focus.get("ORG") or self.focus.get("PERSON")
        if p in ("it", "its"):
            return self.focus.get("ORG")
        return None
    
    def _find_by_gender(self, gender: str) -> Optional[str]:
        person = self.focus.get("PERSON")
        if person and self.token_metadata.get(person, {}).get("gender") == gender:
            return person
        for token, meta in self.token_metadata.items():
            if meta.get("type", "").startswith("NAME") and meta.get("gender") == gender:
                return token
        return person
    
    def link(self, source: str, target: str, relation: str):
        if source not in self.edges:
            self.edges[source] = []
        edge = (relation, target)
        if edge not in self.edges[source]:
            self.edges[source].append(edge)
    
    def traverse(self, token: str, relation: str) -> Optional[str]:
        for rel, target in self.edges.get(token, []):
            if rel == relation:
                return target
        return None
    
    def advance_turn(self):
        self.current_turn += 1
    
    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "tokens": list(self.tokens),
            "edges": self.edges,
            "focus": self.focus,
            "token_metadata": self.token_metadata,
            "current_turn": self.current_turn,
        }


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def db():
    """Fresh in-memory database."""
    return MockDatabase()


@pytest.fixture
def keys():
    """Mock key manager."""
    return MockKeyManager()


@pytest.fixture
def store(db, keys):
    """TokenStore instance."""
    return TokenStore(db, keys, "test_session")


@pytest.fixture
def graph_fixtures(keys):
    """Fresh graph with its own db and store."""
    db = MockDatabase()
    store = TokenStore(db, keys, "graph_session")
    graph = EntityGraph(session_id="graph_session", token_store=store)
    return graph, store, db


# =============================================================================
# TOKEN STORE TESTS
# =============================================================================

class TestTokenStoreBasics:
    """Basic token store operations."""
    
    def test_basic_token_creation(self, store):
        """First token should be [NAME_1]."""
        token = store.get_or_create("John Smith", "NAME")
        assert token == "[NAME_1]"
    
    def test_exact_match_same_token(self, store):
        """Same value returns same token."""
        t1 = store.get_or_create("John Smith", "NAME")
        t2 = store.get_or_create("John Smith", "NAME")
        assert t1 == t2
    
    def test_case_insensitive_match(self, store):
        """Case differences should match."""
        t1 = store.get_or_create("John Smith", "NAME")
        t2 = store.get_or_create("JOHN SMITH", "NAME")
        t3 = store.get_or_create("john smith", "NAME")
        assert t1 == t2 == t3
    
    def test_different_person_different_token(self, store):
        """Different names get different tokens."""
        t1 = store.get_or_create("John Smith", "NAME")
        t2 = store.get_or_create("Jane Doe", "NAME")
        assert t1 != t2
        assert t2 == "[NAME_2]"


class TestTokenStoreFuzzyMatching:
    """Fuzzy matching for NAME types."""
    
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
    
    def test_non_name_types_no_fuzzy_match(self, store):
        """SSN should NOT fuzzy match."""
        t1 = store.get_or_create("123-45-6789", "SSN")
        t2 = store.get_or_create("123-45", "SSN")
        assert t1 != t2


class TestTokenStoreCrossMessage:
    """Cross-message persistence (the main bug fix)."""
    
    def test_cross_message_persistence(self, db, keys):
        """New store instance should find existing tokens via fuzzy match."""
        session_id = "cross_message_test"
        
        # Message 1: Create "John Smith"
        store1 = TokenStore(db, keys, session_id)
        t1 = store1.get_or_create("John Smith", "NAME")
        
        # Message 2: New store instance (simulates new request)
        store2 = TokenStore(db, keys, session_id)
        t2 = store2.get_or_create("Smith", "NAME")
        
        # Should match!
        assert t1 == t2, f"Cross-message failed: {t1} != {t2}"
    
    def test_cross_message_with_title(self, db, keys):
        """'Mr. Smith' in message 2 should match 'John Smith' from message 1."""
        session_id = "cross_message_title"
        
        store1 = TokenStore(db, keys, session_id)
        t1 = store1.get_or_create("John Smith", "NAME")
        
        store2 = TokenStore(db, keys, session_id)
        t2 = store2.get_or_create("Mr. Smith", "NAME")
        
        assert t1 == t2


class TestTokenStoreRestore:
    """Value restoration from tokens."""
    
    def test_restore_value(self, store):
        """Can restore original value from token."""
        token = store.get_or_create("John Smith", "NAME")
        restored = store.get(token)
        assert restored == "John Smith"


# =============================================================================
# ENTITY GRAPH TESTS
# =============================================================================

class TestEntityGraphBasics:
    """Basic graph operations."""
    
    def test_register_creates_token(self, graph_fixtures):
        """Registration creates token via store."""
        graph, store, db = graph_fixtures
        token = graph.register("Bob Smith", "NAME")
        assert token == "[NAME_1]"
        assert token in graph.tokens
    
    def test_focus_updated_on_register(self, graph_fixtures):
        """Focus slot updates after registration."""
        graph, store, db = graph_fixtures
        token = graph.register("Bob Smith", "NAME")
        assert graph.focus["PERSON"] == token
    
    def test_turn_advancement(self, graph_fixtures):
        """Turn counter increments."""
        graph, store, db = graph_fixtures
        initial = graph.current_turn
        graph.advance_turn()
        assert graph.current_turn == initial + 1


class TestEntityGraphPronouns:
    """Pronoun resolution."""
    
    def test_resolve_he_to_male(self, graph_fixtures):
        """'he' resolves to male person."""
        graph, store, db = graph_fixtures
        token = graph.register("Bob Smith", "NAME", {"gender": "M"})
        resolved = graph.resolve_pronoun("he")
        assert resolved == token
    
    def test_resolve_she_to_female(self, graph_fixtures):
        """'she' resolves to female person."""
        graph, store, db = graph_fixtures
        graph.register("Bob Smith", "NAME", {"gender": "M"})
        token_f = graph.register("Alice Johnson", "NAME", {"gender": "F"})
        resolved = graph.resolve_pronoun("she")
        assert resolved == token_f
    
    def test_resolve_it_to_org(self, graph_fixtures):
        """'it' resolves to organization."""
        graph, store, db = graph_fixtures
        graph.register("Bob Smith", "NAME", {"gender": "M"})
        org_token = graph.register("Acme Corp", "ORG")
        resolved = graph.resolve_pronoun("it")
        assert resolved == org_token
    
    def test_resolve_they_prefers_org(self, graph_fixtures):
        """'they' prefers org when recent."""
        graph, store, db = graph_fixtures
        graph.register("Bob Smith", "NAME", {"gender": "M"})
        org_token = graph.register("Acme Corp", "ORG")
        resolved = graph.resolve_pronoun("they")
        assert resolved == org_token


class TestEntityGraphEdges:
    """Relationship edges."""
    
    def test_link_and_traverse(self, graph_fixtures):
        """Can link entities and traverse."""
        graph, store, db = graph_fixtures
        person = graph.register("Bob Smith", "NAME")
        org = graph.register("Acme Corp", "ORG")
        
        graph.link(person, org, "works_at")
        
        result = graph.traverse(person, "works_at")
        assert result == org
    
    def test_traverse_missing_relation(self, graph_fixtures):
        """Traversing missing relation returns None."""
        graph, store, db = graph_fixtures
        person = graph.register("Bob Smith", "NAME")
        
        result = graph.traverse(person, "works_at")
        assert result is None


class TestEntityGraphSerialization:
    """Serialization (zero PHI)."""
    
    def test_serialization_no_phi(self, graph_fixtures):
        """Serialized graph contains no PHI."""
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
    
    def test_serialization_has_tokens(self, graph_fixtures):
        """Serialized graph contains tokens."""
        graph, store, db = graph_fixtures
        graph.register("Bob Smith", "NAME")
        graph.register("Acme Corp", "ORG")
        
        serialized = graph.to_dict()
        
        assert "[NAME_1]" in serialized["tokens"]
        assert "[ORG_1]" in serialized["tokens"]


class TestEntityGraphIntegration:
    """Integration: fuzzy matching through graph."""
    
    def test_partial_name_through_graph(self, graph_fixtures):
        """Partial name via graph uses store's fuzzy matching."""
        graph, store, db = graph_fixtures
        t1 = graph.register("Bob Smith", "NAME", {"gender": "M"})
        t2 = graph.register("Smith", "NAME")
        
        assert t1 == t2, "Partial 'Smith' should match 'Bob Smith'"
    
    def test_full_conversation_flow(self, graph_fixtures):
        """Simulate a multi-turn conversation."""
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
        assert smith_token == bob, "Smith should resolve to Bob Smith"
        
        company = graph.resolve_pronoun("it")
        assert company == acme
        
        # Verify relationships intact
        assert graph.traverse(bob, "works_at") == acme
        assert graph.traverse(bob, "earns") == salary
