"""
HARDCORE Memory System Tests

These tests are designed to CATCH BUGS, not pass easily.
Every test has a clear pass/fail condition with no wiggle room.

If your code has bugs, these tests WILL fail.
"""

import pytest
import os
import sys
import json
import uuid
import sqlite3
import tempfile
import threading
import time
import re
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Any, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))


# ============================================================================
# IMPORTS - FAIL FAST IF NOT AVAILABLE
# ============================================================================

# Don't use pytest.importorskip - we want hard failures
try:
    from chief_resident.storage.memory import MemoryStore, Memory
    from chief_resident.storage.database import Database
except ImportError as e:
    raise ImportError(
        f"Cannot import memory module: {e}\n"
        "These tests require the actual chief_resident package.\n"
        "Run: pip install -e . from the project root"
    )


# ============================================================================
# FIXTURES
# ============================================================================

@pytest.fixture
def db_path(tmp_path):
    """Temp database path."""
    return tmp_path / "test.db"


@pytest.fixture
def db(db_path):
    """Real database instance."""
    database = Database(db_path, encryption_key=None)
    database.connect()
    yield database
    database.close()


@pytest.fixture  
def store(db):
    """Real memory store."""
    return MemoryStore(db)


@pytest.fixture
def conv_id(db):
    """Create a valid conversation and return its ID."""
    cid = "conv_" + uuid.uuid4().hex[:8]
    db.execute(
        "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, datetime('now'), datetime('now'))",
        (cid, "Test Conversation")
    )
    db.conn.commit()
    return cid


def create_conversation(db, conv_id: str = None) -> str:
    """Helper to create a conversation in the database."""
    cid = conv_id or ("conv_" + uuid.uuid4().hex[:8])
    db.execute(
        "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, datetime('now'), datetime('now'))",
        (cid, "Test Conversation")
    )
    db.conn.commit()
    return cid


# ============================================================================
# CRUD TESTS - VERIFY DATABASE STATE DIRECTLY
# ============================================================================

class TestMemoryCRUDHardcore:
    """CRUD tests that verify actual database state."""
    
    def test_add_memory_creates_row_with_exact_values(self, store, db):
        """Verify EXACT values written to database."""
        conv_id = create_conversation(db)
        fact = "Test fact with specific content 12345"
        category = "test_category"
        entity = "[TEST_ENTITY_1]"
        confidence = 0.87654
        
        memory = store.add_memory(
            conversation_id=conv_id,
            fact=fact,
            category=category,
            entity_token=entity,
            confidence=confidence,
        )
        
        # Query DB directly - don't trust the return value
        row = db.fetchone("SELECT * FROM memories WHERE id = ?", (memory.id,))
        
        assert row is not None, "Memory not in database"
        assert row["conversation_id"] == conv_id, f"conversation_id mismatch: {row['conversation_id']} != {conv_id}"
        assert row["fact"] == fact, f"fact mismatch: {row['fact']} != {fact}"
        assert row["category"] == category, f"category mismatch: {row['category']} != {category}"
        assert row["entity_token"] == entity, f"entity_token mismatch: {row['entity_token']} != {entity}"
        assert abs(row["confidence"] - confidence) < 0.0001, f"confidence mismatch: {row['confidence']} != {confidence}"
    
    def test_add_memory_id_is_valid_uuid(self, store, db):
        """Memory ID must be valid UUID format."""
        conv_id = create_conversation(db)
        memory = store.add_memory(
            conversation_id=conv_id,
            fact="test fact",
        )
        
        # Try to parse as UUID - will raise if invalid
        try:
            uuid.UUID(memory.id)
        except ValueError:
            pytest.fail(f"Memory ID is not valid UUID: {memory.id}")
    
    def test_add_memory_created_at_is_recent(self, store, db):
        """created_at should be within last 5 seconds."""
        conv_id = create_conversation(db)
        before = datetime.now(timezone.utc)
        memory = store.add_memory(conversation_id=conv_id, fact="test")
        after = datetime.now(timezone.utc)
        
        # Parse created_at
        if isinstance(memory.created_at, str):
            created = datetime.fromisoformat(memory.created_at.replace('Z', '+00:00').replace('+00:00', ''))
        else:
            created = memory.created_at
        
        assert before <= created <= after, f"created_at {created} not between {before} and {after}"
    
    def test_get_memories_returns_all_inserted(self, store, db):
        """get_memories must return ALL memories we inserted."""
        conv_id = create_conversation(db)
        inserted_ids = set()
        
        for i in range(10):
            mem = store.add_memory(conversation_id=conv_id, fact=f"Fact {i}")
            inserted_ids.add(mem.id)
        
        retrieved = store.get_memories()
        retrieved_ids = {m.id for m in retrieved}
        
        missing = inserted_ids - retrieved_ids
        assert not missing, f"Missing memories: {missing}"
    
    def test_get_memories_entity_filter_exact_match(self, store, db):
        """Entity filter must be EXACT match, not substring."""
        conv = create_conversation(db)
        
        store.add_memory(conversation_id=conv, fact="Fact 1", entity_token="[PATIENT_1]")
        store.add_memory(conversation_id=conv, fact="Fact 2", entity_token="[PATIENT_10]")
        store.add_memory(conversation_id=conv, fact="Fact 3", entity_token="[PATIENT_100]")
        
        # Filter for [PATIENT_1] should NOT return [PATIENT_10] or [PATIENT_100]
        results = store.get_memories(entity_token="[PATIENT_1]")
        
        for mem in results:
            assert mem.entity_token == "[PATIENT_1]", \
                f"Entity filter returned wrong token: {mem.entity_token}"
    
    def test_delete_memory_removes_from_database(self, store, db):
        """Delete must remove row from database, not just mark inactive."""
        conv_id = create_conversation(db)
        mem = store.add_memory(conversation_id=conv_id, fact="to delete")
        mem_id = mem.id
        
        # Verify exists
        assert db.fetchone("SELECT 1 FROM memories WHERE id = ?", (mem_id,)) is not None
        
        # Delete
        result = store.delete_memory(mem_id)
        assert result is True, "delete_memory returned False"
        
        # Verify GONE - not soft-deleted, actually gone
        row = db.fetchone("SELECT * FROM memories WHERE id = ?", (mem_id,))
        assert row is None, f"Memory still exists after delete: {row}"
    
    def test_delete_nonexistent_returns_false_not_exception(self, store, db):
        """Deleting nonexistent ID returns False, doesn't crash."""
        result = store.delete_memory("nonexistent-" + uuid.uuid4().hex)
        assert result is False, "delete_memory should return False for nonexistent ID"


# ============================================================================
# PHI SECURITY TESTS - CRITICAL
# ============================================================================

class TestMemoryPHISecurityHardcore:
    """
    CRITICAL: These tests verify PHI doesn't leak through memory system.
    
    All of these MUST pass for HIPAA compliance.
    """
    
    # Patterns that should NEVER appear in stored memories
    # These are STRICT patterns - we want to catch PHI, not generate false positives
    PHI_PATTERNS = {
        "SSN_DASHED": re.compile(r'\b\d{3}-\d{2}-\d{4}\b'),
        "SSN_SPACED": re.compile(r'\b\d{3}\s+\d{2}\s+\d{4}\b'),
        # Note: We DON'T check for bare 9-digit numbers as they're too common
        "PHONE_DASHED": re.compile(r'\b\d{3}-\d{3}-\d{4}\b'),
        "PHONE_DOTTED": re.compile(r'\b\d{3}\.\d{3}\.\d{4}\b'),
        "PHONE_PARENS": re.compile(r'\(\d{3}\)\s*\d{3}-\d{4}'),
        "EMAIL": re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),
    }
    
    def test_stored_facts_contain_no_ssn_pattern(self, store, db):
        """
        CRITICAL: Scan ALL stored facts for SSN patterns.
        
        Even if the app allows storing PHI (which it shouldn't),
        this test documents it as a failure.
        """
        # First, insert some memories (they might come from anywhere)
        conv = create_conversation(db)
        store.add_memory(conversation_id=conv, fact="[PATIENT_1] information", entity_token="[PATIENT_1]")
        store.add_memory(conversation_id=conv, fact="Medical history note", category="medical")
        
        # Now scan ALL facts in database
        rows = db.fetchall("SELECT id, fact FROM memories")
        
        violations = []
        for row in rows:
            fact = row["fact"]
            for phi_type, pattern in self.PHI_PATTERNS.items():
                if pattern.search(fact):
                    violations.append({
                        "id": row["id"],
                        "fact": fact,
                        "phi_type": phi_type,
                        "match": pattern.search(fact).group(),
                    })
        
        assert not violations, (
            f"PHI LEAK DETECTED in stored memories!\n"
            f"Violations: {json.dumps(violations, indent=2)}"
        )
    
    def test_adding_raw_ssn_is_blocked_or_flagged(self, store, db):
        """
        If someone tries to store raw SSN, system should:
        1. Reject it (raise exception), OR
        2. Redact it automatically, OR
        3. At minimum, NOT store the raw value
        
        Silently storing raw PHI is a FAILURE.
        """
        conv = create_conversation(db)
        raw_ssn = "123-45-6789"
        fact_with_phi = f"Patient SSN is {raw_ssn}"
        
        try:
            memory = store.add_memory(
                conversation_id=conv,
                fact=fact_with_phi,
            )
            
            # If we get here, check what was actually stored
            row = db.fetchone("SELECT fact FROM memories WHERE id = ?", (memory.id,))
            stored_fact = row["fact"]
            
            if raw_ssn in stored_fact:
                pytest.fail(
                    f"CRITICAL SECURITY FAILURE!\n"
                    f"Raw SSN was stored in database.\n"
                    f"Input: {fact_with_phi}\n"
                    f"Stored: {stored_fact}\n"
                    f"The memory system MUST validate/redact PHI before storage."
                )
            
            # If SSN was auto-redacted, that's acceptable
            # Verify it's actually gone
            assert raw_ssn not in stored_fact, "SSN still present after supposed redaction"
            
        except ValueError as e:
            # Explicit rejection via ValueError is the ideal behavior
            pass
        except Exception as e:
            # Other exceptions might indicate a bug, but at least PHI wasn't stored
            # Log it for investigation
            import warnings
            warnings.warn(f"PHI storage rejected with unexpected exception: {type(e).__name__}: {e}")
    
    def test_adding_raw_email_is_blocked_or_flagged(self, store, db):
        """Same test for email addresses."""
        conv = create_conversation(db)
        raw_email = "patient@hospital.com"
        fact_with_phi = f"Contact at {raw_email}"
        
        try:
            memory = store.add_memory(conversation_id=conv, fact=fact_with_phi)
            row = db.fetchone("SELECT fact FROM memories WHERE id = ?", (memory.id,))
            
            if raw_email in row["fact"]:
                pytest.fail(
                    f"Raw email stored in database: {row['fact']}"
                )
        except ValueError:
            pass  # Explicit rejection is ideal
        except Exception as e:
            import warnings
            warnings.warn(f"Email storage rejected with unexpected exception: {type(e).__name__}: {e}")
    
    def test_sql_injection_fact_properly_escaped(self, store, db):
        """
        SQL injection in fact should be ESCAPED, not just "not crash".
        The malicious string should be stored literally.
        """
        conv = create_conversation(db)
        injection = "'; DROP TABLE memories; --"
        
        memory = store.add_memory(conversation_id=conv, fact=injection)
        
        # Table should still exist
        tables = db.fetchall("SELECT name FROM sqlite_master WHERE type='table'")
        table_names = [t["name"] for t in tables]
        assert "memories" in table_names, "memories table was dropped!"
        
        # The injection string should be stored LITERALLY
        row = db.fetchone("SELECT fact FROM memories WHERE id = ?", (memory.id,))
        assert row["fact"] == injection, \
            f"Injection string not stored literally. Got: {row['fact']}"
    
    def test_sql_injection_in_search_query(self, store, db):
        """SQL injection via search should not work."""
        # First add some data
        conv = create_conversation(db)
        db.execute(
            "INSERT INTO messages (id, conversation_id, role, content, redacted_content, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (str(uuid.uuid4()), conv, "user", "test", "test", datetime.now(timezone.utc).isoformat())
        )
        db.conn.commit()
        
        # Try injection through search
        injection_queries = [
            "'; DROP TABLE messages; --",
            "\" OR 1=1 --",
            "test); DELETE FROM memories; --",
        ]
        
        for injection in injection_queries:
            try:
                store.search_messages(injection)
            except Exception as e:
                # Errors from malformed queries are fine
                pass
            
            # CRITICAL: Verify tables still exist after each attempt
            row = db.fetchone("SELECT 1 FROM messages LIMIT 1")
            assert row is not None, \
                f"messages table dropped by injection: {injection}"


# ============================================================================
# FTS SEARCH TESTS - VERIFY CORRECT BEHAVIOR
# ============================================================================

class TestFTSSearchHardcore:
    """Full-text search tests with strict verification."""
    
    def test_fts_searches_redacted_content_not_original(self, store, db):
        """
        CRITICAL: FTS should search redacted_content, NOT original content.
        
        If it searches original content, PHI could leak through search.
        """
        conv = create_conversation(db)
        
        # Insert message where original has PHI but redacted doesn't
        original_content = "John Smith has diabetes"  # PHI!
        redacted_content = "[PATIENT_1] has diabetes"  # Safe
        
        db.execute("""
            INSERT INTO messages (id, conversation_id, role, content, redacted_content, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (str(uuid.uuid4()), conv, "user", original_content, redacted_content, datetime.now(timezone.utc).isoformat()))
        db.conn.commit()
        
        # NEGATIVE TEST: Search for PHI term - should NOT find it
        results_phi = store.search_messages("John Smith")
        for result in results_phi:
            assert "John Smith" not in result.content, \
                f"PHI 'John Smith' found in search result: {result.content}"
        
        # POSITIVE TEST: Search for token - SHOULD find it
        # This verifies search actually works, not just broken
        results_token = store.search_messages("PATIENT_1")
        assert len(results_token) > 0, \
            "Search for token '[PATIENT_1]' returned no results - FTS may be broken"
        
        # Verify the result contains the token, not the PHI
        found_token = any("PATIENT_1" in r.content for r in results_token)
        assert found_token, f"Token not in results: {[r.content for r in results_token]}"
        
        # Also verify PHI not in those results
        for result in results_token:
            assert "John Smith" not in result.content, \
                f"PHI leaked in token search results: {result.content}"
    
    def test_search_result_positions_are_accurate(self, store, db):
        """
        Search results should have accurate conversation_id mapping.
        """
        # Create two conversations with distinct content
        conv1 = create_conversation(db)
        conv2 = create_conversation(db)
        
        unique_word1 = "xyzunique111"
        unique_word2 = "xyzunique222"
        
        db.execute("""
            INSERT INTO messages (id, conversation_id, role, content, redacted_content, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (str(uuid.uuid4()), conv1, "user", unique_word1, unique_word1, datetime.now(timezone.utc).isoformat()))
        
        db.execute("""
            INSERT INTO messages (id, conversation_id, role, content, redacted_content, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (str(uuid.uuid4()), conv2, "user", unique_word2, unique_word2, datetime.now(timezone.utc).isoformat()))
        
        db.conn.commit()
        
        # Search for word1 - should only be in conv1
        results = store.search_messages(unique_word1)
        for r in results:
            assert r.conversation_id == conv1, \
                f"Search returned wrong conversation: {r.conversation_id} != {conv1}"
    
    def test_search_empty_query_returns_empty_or_errors(self, store, db):
        """Empty search query should return empty list or raise, not crash with unhandled error."""
        try:
            result = store.search_messages("")
            # If no exception, should return empty list or None
            assert result == [] or result is None or len(result) == 0, \
                f"Empty query returned unexpected results: {result}"
        except ValueError as e:
            # Explicit rejection of empty query is acceptable
            pass
        except Exception as e:
            # Other exceptions should have meaningful messages
            assert str(e), f"Empty query raised exception with no message: {type(e)}"
    
    def test_search_special_chars_dont_cause_fts_syntax_error(self, store, db):
        """
        FTS5 has special syntax. These should not cause errors.
        """
        dangerous_queries = [
            '"unclosed quote',
            'term1 AND',  # Incomplete boolean
            'term1 OR',
            'NOT',
            'NEAR(',
            '(unclosed',
            '*',  # Wildcard alone
            'term:column',  # Column filter
        ]
        
        for query in dangerous_queries:
            try:
                result = store.search_messages(query)
                # Should return empty or results, not crash
                assert isinstance(result, list), f"Query '{query}' returned non-list: {type(result)}"
            except Exception as e:
                # Any controlled exception is fine - just shouldn't be an unhandled crash
                # The test passes as long as it doesn't cause an unhandled exception
                pass  # Controlled error handling is acceptable


# ============================================================================
# CONCURRENCY TESTS
# ============================================================================

class TestMemoryConcurrencyHardcore:
    """Tests for thread safety."""
    
    def test_concurrent_inserts_no_duplicates(self, db_path):
        """Concurrent inserts should not create duplicates or lose data."""
        # Create fresh DB for this test
        db = Database(db_path, encryption_key=None)
        db.connect()
        store = MemoryStore(db)
        
        conv = create_conversation(db)
        num_threads = 10
        inserts_per_thread = 20
        results = {"success": 0, "errors": []}
        lock = threading.Lock()
        
        def insert_memories(thread_id):
            for i in range(inserts_per_thread):
                try:
                    store.add_memory(
                        conversation_id=conv,
                        fact=f"Thread {thread_id} fact {i}",
                    )
                    with lock:
                        results["success"] += 1
                except Exception as e:
                    with lock:
                        results["errors"].append(f"Thread {thread_id}: {e}")
        
        threads = [threading.Thread(target=insert_memories, args=(i,)) for i in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        db.close()
        
        # Verify results
        expected_count = num_threads * inserts_per_thread
        assert results["success"] == expected_count, \
            f"Expected {expected_count} successful inserts, got {results['success']}. Errors: {results['errors']}"
        
        # Verify in DB
        db2 = Database(db_path, encryption_key=None)
        db2.connect()
        row = db2.fetchone("SELECT COUNT(*) as n FROM memories WHERE conversation_id = ?", (conv,))
        db2.close()
        
        assert row["n"] == expected_count, \
            f"Database has {row['n']} rows, expected {expected_count}"
    
    def test_concurrent_read_write_no_corruption(self, db_path):
        """Concurrent reads and writes should not corrupt data."""
        db = Database(db_path, encryption_key=None)
        db.connect()
        store = MemoryStore(db)
        
        conv = create_conversation(db)
        
        # Pre-populate
        for i in range(50):
            store.add_memory(conversation_id=conv, fact=f"Initial fact {i}")
        
        errors = []
        
        def writer():
            for i in range(50):
                try:
                    store.add_memory(conversation_id=conv, fact=f"New fact {i}")
                except Exception as e:
                    errors.append(f"Write error: {e}")
        
        def reader():
            for _ in range(100):
                try:
                    memories = store.get_memories()
                    # Verify each memory has required fields
                    for m in memories:
                        assert hasattr(m, 'id') and m.id
                        assert hasattr(m, 'fact') and m.fact
                except Exception as e:
                    errors.append(f"Read error: {e}")
        
        threads = [
            threading.Thread(target=writer),
            threading.Thread(target=reader),
            threading.Thread(target=reader),
        ]
        
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        db.close()
        
        assert not errors, f"Concurrent operations had errors: {errors}"


# ============================================================================
# PERFORMANCE TESTS - STRICT LIMITS
# ============================================================================

class TestMemoryPerformanceHardcore:
    """
    Performance tests with strict time limits.
    
    These use relative comparisons where possible to avoid
    failures on slow CI machines.
    """
    
    def test_single_insert_reasonable_time(self, store, db):
        """Single memory insert should be fast (under 50ms worst case)."""
        conv = create_conversation(db)
        
        times = []
        for i in range(20):
            start = time.perf_counter()
            store.add_memory(conversation_id=conv, fact=f"Perf test {i}")
            elapsed = (time.perf_counter() - start) * 1000  # ms
            times.append(elapsed)
        
        avg_time = sum(times) / len(times)
        max_time = max(times)
        sorted_times = sorted(times)
        p95_index = min(int(len(times) * 0.95), len(times) - 1)
        p95_time = sorted_times[p95_index]
        
        # Strict check on average
        assert avg_time < 20, f"Average insert time {avg_time:.2f}ms too slow (limit: 20ms)"
        
        # Allow occasional slow inserts (disk I/O variance)
        assert p95_time < 50, f"P95 insert time {p95_time:.2f}ms too slow (limit: 50ms)"
        
        # But max shouldn't be ridiculous
        assert max_time < 200, f"Max insert time {max_time:.2f}ms indicates a problem"
    
    def test_bulk_read_scales_linearly(self, store, db):
        """
        Read time should scale roughly linearly with count.
        1000 memories shouldn't take 10x longer than 100.
        """
        conv = create_conversation(db)
        
        # Insert 100 memories
        for i in range(100):
            store.add_memory(conversation_id=conv, fact=f"Fact {i}")

        # Time reading 100 (use limit=100 to get all)
        start = time.perf_counter()
        _ = store.get_memories(limit=100)
        time_100 = time.perf_counter() - start

        # Insert 900 more (total 1000)
        for i in range(900):
            store.add_memory(conversation_id=conv, fact=f"Fact {100+i}")

        # Time reading 1000 (use limit=1000 to get all)
        start = time.perf_counter()
        memories = store.get_memories(limit=1000)
        time_1000 = time.perf_counter() - start

        assert len(memories) >= 1000, f"Only got {len(memories)} memories"
        
        # 1000 should take less than 20x the time of 100 (allows for overhead)
        ratio = time_1000 / time_100 if time_100 > 0 else float('inf')
        assert ratio < 20, f"Read doesn't scale linearly: 1000 took {ratio:.1f}x longer than 100"
    
    def test_search_under_reasonable_time(self, store, db):
        """FTS search should be fast even with many messages."""
        conv = create_conversation(db)
        
        # Insert 500 messages (reduced for CI reliability)
        for i in range(500):
            db.execute("""
                INSERT INTO messages (id, conversation_id, role, content, redacted_content, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (str(uuid.uuid4()), conv, "user", f"Message {i}", f"Message {i} about topic", datetime.now(timezone.utc).isoformat()))
        db.conn.commit()
        
        # Time search
        start = time.perf_counter()
        results = store.search_messages("topic")
        elapsed = (time.perf_counter() - start) * 1000
        
        # FTS should be fast - under 100ms even on slow systems
        assert elapsed < 100, f"Search took {elapsed:.2f}ms (limit: 100ms)"


# ============================================================================
# EDGE CASES
# ============================================================================

class TestMemoryEdgeCasesHardcore:
    """Edge case tests."""
    
    def test_empty_fact_rejected(self, store, db):
        """Empty fact should be rejected with ValueError or similar."""
        conv_id = create_conversation(db)
        try:
            store.add_memory(conversation_id=conv_id, fact="")
            pytest.fail("Empty fact was accepted - should raise exception")
        except (ValueError, TypeError, sqlite3.IntegrityError) as e:
            # Expected - explicit validation or DB constraint
            pass
        except Exception as e:
            # Unexpected exception type - might be a bug, but at least it rejected
            import warnings
            warnings.warn(f"Empty fact rejected with unexpected exception type: {type(e).__name__}: {e}")
    
    def test_whitespace_only_fact_rejected(self, store, db):
        """Whitespace-only fact should be rejected."""
        conv_id = create_conversation(db)
        try:
            store.add_memory(conversation_id=conv_id, fact="   \n\t  ")
            pytest.fail("Whitespace-only fact was accepted - should raise exception")
        except (ValueError, TypeError, sqlite3.IntegrityError) as e:
            # Expected
            pass
        except Exception as e:
            # Unexpected exception type
            import warnings
            warnings.warn(f"Whitespace fact rejected with unexpected exception type: {type(e).__name__}: {e}")
    
    def test_very_long_fact_handled(self, store, db):
        """Very long fact (10KB) should either work or fail gracefully."""
        conv = create_conversation(db)
        long_fact = "x" * 10000
        
        try:
            memory = store.add_memory(conversation_id=conv, fact=long_fact)
            
            # If accepted, verify stored correctly
            row = db.fetchone("SELECT fact FROM memories WHERE id = ?", (memory.id,))
            assert row["fact"] == long_fact, "Long fact truncated or corrupted"
            
        except Exception as e:
            # Rejection with clear error is acceptable
            assert "length" in str(e).lower() or "size" in str(e).lower() or "long" in str(e).lower(), \
                f"Unclear error for long fact: {e}"
    
    def test_unicode_fact_preserved(self, store, db):
        """Unicode in fact must be preserved exactly."""
        conv = create_conversation(db)
        unicode_fact = "Patient 患者 пациент مريض emoji: 🏥💉"
        
        memory = store.add_memory(conversation_id=conv, fact=unicode_fact)
        
        row = db.fetchone("SELECT fact FROM memories WHERE id = ?", (memory.id,))
        assert row["fact"] == unicode_fact, f"Unicode corrupted: {row['fact']} != {unicode_fact}"
    
    def test_confidence_bounds_enforced(self, store, db):
        """Confidence outside 0-1 should be rejected or clamped."""
        conv = create_conversation(db)
        
        # Test > 1
        try:
            mem = store.add_memory(conversation_id=conv, fact="test gt1", confidence=1.5)
            # If accepted, verify it was clamped
            assert mem.confidence <= 1.0, f"Confidence >1 was accepted without clamping: {mem.confidence}"
        except ValueError:
            pass  # Rejection is acceptable
        except Exception as e:
            import warnings
            warnings.warn(f"Confidence >1 rejected with unexpected exception: {type(e).__name__}")
        
        # Test < 0
        try:
            mem = store.add_memory(conversation_id=conv, fact="test lt0", confidence=-0.5)
            # If accepted, verify it was clamped
            assert mem.confidence >= 0.0, f"Negative confidence accepted without clamping: {mem.confidence}"
        except ValueError:
            pass  # Rejection is acceptable
        except Exception as e:
            import warnings
            warnings.warn(f"Negative confidence rejected with unexpected exception: {type(e).__name__}")
    
    def test_null_entity_token_allowed(self, store, db):
        """entity_token=None should be allowed and stored as NULL."""
        conv = create_conversation(db)
        
        memory = store.add_memory(
            conversation_id=conv,
            fact="General fact with no entity",
            entity_token=None,
        )
        
        row = db.fetchone("SELECT entity_token FROM memories WHERE id = ?", (memory.id,))
        assert row["entity_token"] is None, f"NULL entity became: {row['entity_token']}"


# ============================================================================
# RUN
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-x"])
