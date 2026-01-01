#!/usr/bin/env python3
"""
Diagnostic script for entity tracking bug.

Tests:
1. Partial name matching logic (in isolation)
2. Token assignment within single tokenize() call
3. Token assignment across multiple tokenize() calls
4. Database interference / stale tokens
5. Entity type consistency

Run from project root:
    python diagnose_entity_tracking.py
"""

import sys
import os
import tempfile
import shutil
import logging
from pathlib import Path
from typing import List, Dict, Tuple

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

from chief_resident.types import Span, Tier
from chief_resident.pipeline.tokenizer import (
    _normalize_name,
    _is_partial_name_match,
    _find_matching_token,
    _assign_tokens_in_text_order,
    tokenize,
    NAME_TYPES,
)

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format="%(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger("diagnose")


# =============================================================================
# MOCK STORE FOR ISOLATED TESTING
# =============================================================================

class MockTokenStore:
    """Minimal mock that mimics TokenStore behavior for testing."""
    
    def __init__(self):
        self._tokens: Dict[str, str] = {}  # hash -> token
        self._counters: Dict[str, int] = {}
        self._values: Dict[str, str] = {}  # token -> original value
        self._entity_types: Dict[str, str] = {}  # token -> entity_type
    
    def _lookup_hash(self, value: str, entity_type: str) -> str:
        import hashlib
        normalized = f"{entity_type}:{value.lower().strip()}"
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]
    
    def _get_prefix(self, entity_type: str) -> str:
        prefixes = {
            "NAME": "NAME",
            "NAME_PATIENT": "PATIENT",
            "NAME_PROVIDER": "PROVIDER",
            "NAME_RELATIVE": "RELATIVE",
        }
        return prefixes.get(entity_type, entity_type.upper())
    
    def get_or_create(self, value: str, entity_type: str, safe_harbor_value: str = None) -> str:
        lookup = self._lookup_hash(value, entity_type)
        
        if lookup in self._tokens:
            existing = self._tokens[lookup]
            logger.debug(f"  MockStore: EXISTING token {existing} for '{value}' (hash={lookup[:8]})")
            return existing
        
        prefix = self._get_prefix(entity_type)
        self._counters[prefix] = self._counters.get(prefix, 0) + 1
        token = f"[{prefix}_{self._counters[prefix]}]"
        
        self._tokens[lookup] = token
        self._values[token] = value
        self._entity_types[token] = entity_type
        logger.debug(f"  MockStore: NEW token {token} for '{value}' (hash={lookup[:8]})")
        return token
    
    def get_name_token_mappings(self) -> Dict[str, tuple]:
        """Get all NAME-type token mappings for partial name matching."""
        name_types = ("NAME", "NAME_PATIENT", "NAME_PROVIDER", "NAME_RELATIVE")
        result = {}
        for token, value in self._values.items():
            entity_type = self._entity_types.get(token, "NAME")
            if entity_type in name_types:
                result[token] = (value, entity_type)
        return result
    
    def list_tokens(self) -> List[str]:
        return list(self._values.keys())
    
    def dump(self) -> None:
        """Print store contents for debugging."""
        logger.info("MockStore contents:")
        for token, value in self._values.items():
            logger.info(f"  {token} -> '{value}'")


# =============================================================================
# TEST 1: Partial Name Matching Logic
# =============================================================================

def test_partial_matching():
    """Test _is_partial_name_match in isolation."""
    print("\n" + "="*60)
    print("TEST 1: Partial Name Matching Logic")
    print("="*60)
    
    test_cases = [
        # (name1, name2, expected_match)
        ("Smith", "John Smith", True),
        ("John", "John Smith", True),
        ("John Smith", "Smith", True),
        ("john smith", "SMITH", True),  # Case insensitive
        ("Johnson", "John Smith", False),  # Not a word match
        ("Jane Smith", "John Smith", True),  # "Smith" matches
        ("Jane Doe", "John Smith", False),  # No word overlap
        ("Dr. Smith", "Smith", True),  # "Smith" matches
        ("", "John Smith", False),  # Empty
        ("John Smith", "John Smith", True),  # Exact match
    ]
    
    all_passed = True
    for name1, name2, expected in test_cases:
        result = _is_partial_name_match(name1, name2)
        status = "✓" if result == expected else "✗"
        if result != expected:
            all_passed = False
        print(f"  {status} _is_partial_name_match('{name1}', '{name2}') = {result} (expected {expected})")
    
    return all_passed


# =============================================================================
# TEST 2: Single tokenize() Call
# =============================================================================

def test_single_tokenize():
    """Test that partial names get same token in single tokenize() call."""
    print("\n" + "="*60)
    print("TEST 2: Single tokenize() Call")
    print("="*60)
    
    text = "John Smith was seen today. Smith reported chest pain. He was discharged."
    
    # Simulate detected spans (what detector would produce)
    spans = [
        Span(start=0, end=10, text="John Smith", entity_type="NAME", 
             confidence=0.95, detector="test", tier=Tier.ML),
        Span(start=27, end=32, text="Smith", entity_type="NAME",
             confidence=0.90, detector="test", tier=Tier.ML),
        # Note: "He" would come from coref, skip for now
    ]
    
    store = MockTokenStore()
    
    print(f"\n  Input text: '{text}'")
    print(f"  Spans: {[(s.text, s.entity_type, s.start) for s in spans]}")
    print()
    
    redacted, result_spans = tokenize(text, spans, store)
    
    print(f"\n  Redacted: '{redacted}'")
    print(f"  Tokens assigned:")
    for s in result_spans:
        print(f"    '{s.text}' -> {s.token}")
    
    store.dump()
    
    # Check: both should have same token
    tokens = [s.token for s in result_spans]
    if tokens[0] == tokens[1]:
        print(f"\n  ✓ PASS: Both 'John Smith' and 'Smith' got same token: {tokens[0]}")
        return True
    else:
        print(f"\n  ✗ FAIL: Different tokens! 'John Smith' -> {tokens[0]}, 'Smith' -> {tokens[1]}")
        return False


# =============================================================================
# TEST 3: Multiple tokenize() Calls (Cross-Invocation)
# =============================================================================

def test_multiple_tokenize():
    """Test that partial names get same token across multiple tokenize() calls."""
    print("\n" + "="*60)
    print("TEST 3: Multiple tokenize() Calls (Cross-Invocation)")
    print("="*60)
    
    store = MockTokenStore()
    
    # First message
    text1 = "John Smith was admitted today."
    spans1 = [
        Span(start=0, end=10, text="John Smith", entity_type="NAME",
             confidence=0.95, detector="test", tier=Tier.ML),
    ]
    
    print(f"\n  Message 1: '{text1}'")
    redacted1, result1 = tokenize(text1, spans1, store)
    print(f"  Redacted: '{redacted1}'")
    token1 = result1[0].token
    print(f"  'John Smith' -> {token1}")
    
    # Second message
    text2 = "Smith reported chest pain."
    spans2 = [
        Span(start=0, end=5, text="Smith", entity_type="NAME",
             confidence=0.90, detector="test", tier=Tier.ML),
    ]
    
    print(f"\n  Message 2: '{text2}'")
    redacted2, result2 = tokenize(text2, spans2, store)
    print(f"  Redacted: '{redacted2}'")
    token2 = result2[0].token
    print(f"  'Smith' -> {token2}")
    
    store.dump()
    
    # Check
    if token1 == token2:
        print(f"\n  ✓ PASS: Cross-invocation partial matching works! Both -> {token1}")
        return True
    else:
        print(f"\n  ✗ FAIL: Different tokens across calls!")
        print(f"    This is the EXPECTED bug - tokenizer doesn't query existing store tokens")
        return False


# =============================================================================
# TEST 4: Entity Type Mismatch
# =============================================================================

def test_entity_type_mismatch():
    """Test when same name detected as different entity types."""
    print("\n" + "="*60)
    print("TEST 4: Entity Type Mismatch")
    print("="*60)
    
    text = "John Smith was seen today. Smith reported chest pain."
    
    # Simulate detector giving different types
    spans = [
        Span(start=0, end=10, text="John Smith", entity_type="NAME_PATIENT",
             confidence=0.95, detector="test", tier=Tier.ML),
        Span(start=27, end=32, text="Smith", entity_type="NAME",  # Different type!
             confidence=0.90, detector="test", tier=Tier.ML),
    ]
    
    store = MockTokenStore()
    
    print(f"\n  Input: '{text}'")
    print(f"  Spans: 'John Smith' as NAME_PATIENT, 'Smith' as NAME")
    
    redacted, result_spans = tokenize(text, spans, store)
    
    print(f"\n  Redacted: '{redacted}'")
    for s in result_spans:
        print(f"    '{s.text}' ({s.entity_type}) -> {s.token}")
    
    store.dump()
    
    # Check: partial matching should still work (NAME_TYPES includes both)
    tokens = [s.token for s in result_spans]
    if tokens[0] == tokens[1]:
        print(f"\n  ✓ PASS: Partial matching works across NAME subtypes")
        return True
    else:
        print(f"\n  ✗ FAIL: Entity type mismatch causes different tokens!")
        print(f"    _find_matching_token checks NAME_TYPES but store uses exact type for prefix")
        return False


# =============================================================================
# TEST 5: Real TokenStore (if available)
# =============================================================================

def test_real_store():
    """Test with real TokenStore using temp database."""
    print("\n" + "="*60)
    print("TEST 5: Real TokenStore")
    print("="*60)
    
    # Create temp directory for database
    temp_dir = tempfile.mkdtemp(prefix="chief_resident_test_")
    
    try:
        from chief_resident.storage.database import Database
        from chief_resident.storage.tokens import TokenStore
        from chief_resident.crypto import KeyManager
        
        db_path = Path(temp_dir) / "test.db"
        
        print(f"\n  Using temp database: {db_path}")
        
        # Initialize database and crypto
        db = Database(db_path)
        
        # Create a test key (normally from PIN)
        import os
        test_key = os.urandom(32)
        keys = KeyManager(test_key)
        
        # Create store with a session ID
        session_id = "test-session-001"
        store = TokenStore(db, keys, session_id)
        
        # First message
        text1 = "John Smith was admitted."
        spans1 = [
            Span(start=0, end=10, text="John Smith", entity_type="NAME",
                 confidence=0.95, detector="test", tier=Tier.ML),
        ]
        
        print(f"\n  Message 1: '{text1}'")
        redacted1, result1 = tokenize(text1, spans1, store)
        print(f"  Redacted: '{redacted1}'")
        token1 = result1[0].token
        print(f"  'John Smith' -> {token1}")
        
        # Commit to database
        db.conn.commit()
        
        # Check what's in the database
        rows = db.fetchall("SELECT token, entity_type, lookup_hash FROM tokens WHERE session_id = ?", (session_id,))
        print(f"\n  Database contents after message 1:")
        for row in rows:
            print(f"    {row['token']} ({row['entity_type']}) hash={row['lookup_hash'][:8]}...")
        
        # Second message (simulating new tokenize() call)
        text2 = "Smith reported pain."
        spans2 = [
            Span(start=0, end=5, text="Smith", entity_type="NAME",
                 confidence=0.90, detector="test", tier=Tier.ML),
        ]
        
        print(f"\n  Message 2: '{text2}'")
        redacted2, result2 = tokenize(text2, spans2, store)
        print(f"  Redacted: '{redacted2}'")
        token2 = result2[0].token
        print(f"  'Smith' -> {token2}")
        
        # Check database again
        rows = db.fetchall("SELECT token, entity_type, lookup_hash FROM tokens WHERE session_id = ?", (session_id,))
        print(f"\n  Database contents after message 2:")
        for row in rows:
            print(f"    {row['token']} ({row['entity_type']}) hash={row['lookup_hash'][:8]}...")
        
        db.close()
        
        if token1 == token2:
            print(f"\n  ✓ PASS: Real store works correctly!")
            return True
        else:
            print(f"\n  ✗ FAIL: Real store has same cross-invocation problem")
            print(f"    TokenStore.get_or_create() uses exact hash, not partial matching")
            return False
            
    except ImportError as e:
        print(f"\n  SKIP: Could not import required modules: {e}")
        return None
    except Exception as e:
        print(f"\n  ERROR: {e}")
        import traceback
        traceback.print_exc()
        return None
    finally:
        # Cleanup
        shutil.rmtree(temp_dir, ignore_errors=True)


# =============================================================================
# TEST 6: Inspect _find_matching_token behavior
# =============================================================================

def test_find_matching_token():
    """Detailed test of _find_matching_token logic."""
    print("\n" + "="*60)
    print("TEST 6: _find_matching_token Inspection")
    print("="*60)
    
    # Simulate state after "John Smith" was tokenized
    existing_mappings = {
        ("john smith", "NAME"): "[NAME_1]",
    }
    value_for_token = {
        "[NAME_1]": "John Smith",
    }
    
    # Test cases
    test_cases = [
        ("Smith", "NAME"),
        ("John", "NAME"),
        ("John Smith", "NAME"),
        ("Smith", "NAME_PATIENT"),  # Different type
        ("Johnson", "NAME"),  # No match
    ]
    
    print("\n  existing_mappings:", existing_mappings)
    print("  value_for_token:", value_for_token)
    print()
    
    for value, entity_type in test_cases:
        result = _find_matching_token(value, entity_type, existing_mappings, value_for_token)
        print(f"  _find_matching_token('{value}', '{entity_type}') -> {result}")
    
    return True


# =============================================================================
# TEST 7: Check coref_anchor_value handling
# =============================================================================

def test_coref_anchor():
    """Test that coref_anchor_value is used for token lookup."""
    print("\n" + "="*60)
    print("TEST 7: coref_anchor_value Handling")
    print("="*60)
    
    text = "John Smith was seen. He reported pain."
    
    # Simulate coref having linked "He" to "John Smith"
    spans = [
        Span(start=0, end=10, text="John Smith", entity_type="NAME",
             confidence=0.95, detector="test", tier=Tier.ML),
        Span(start=21, end=23, text="He", entity_type="NAME",
             confidence=0.85, detector="coref", tier=Tier.ML,
             coref_anchor_value="John Smith"),  # Linked!
    ]
    
    store = MockTokenStore()
    
    print(f"\n  Input: '{text}'")
    print(f"  Spans:")
    for s in spans:
        anchor = f" (anchor: '{s.coref_anchor_value}')" if s.coref_anchor_value else ""
        print(f"    '{s.text}' as {s.entity_type}{anchor}")
    
    redacted, result_spans = tokenize(text, spans, store)
    
    print(f"\n  Redacted: '{redacted}'")
    for s in result_spans:
        print(f"    '{s.text}' -> {s.token}")
    
    store.dump()
    
    tokens = [s.token for s in result_spans]
    if tokens[0] == tokens[1]:
        print(f"\n  ✓ PASS: coref_anchor_value correctly links pronouns")
        return True
    else:
        print(f"\n  ✗ FAIL: Pronoun got different token than anchor")
        return False


# =============================================================================
# TEST 8: Full Pipeline - Coref + Tokenize (THE FIX)
# =============================================================================

def test_coref_partial_names():
    """Test that coref's partial name linking works with tokenizer."""
    print("\n" + "="*60)
    print("TEST 8: Coref Partial Name Linking (THE FIX)")
    print("="*60)
    
    from chief_resident.pipeline.coref import resolve_coreferences
    
    text = "John Smith was seen today. Smith reported chest pain. He was discharged."
    
    # Initial detected spans (before coref)
    spans = [
        Span(start=0, end=10, text="John Smith", entity_type="NAME",
             confidence=0.95, detector="test", tier=Tier.ML),
        Span(start=27, end=32, text="Smith", entity_type="NAME",
             confidence=0.90, detector="test", tier=Tier.ML),
    ]
    
    print(f"\n  Input: '{text}'")
    print(f"  Spans before coref:")
    for s in spans:
        anchor = f" (anchor: '{s.coref_anchor_value}')" if s.coref_anchor_value else ""
        print(f"    '{s.text}' at {s.start}-{s.end}{anchor}")
    
    # Run coref (this should link "Smith" to "John Smith")
    spans_after_coref = resolve_coreferences(
        text, spans,
        use_onnx=False,  # Use rules for deterministic testing
        min_anchor_confidence=0.85,
    )
    
    print(f"\n  Spans after coref:")
    for s in spans_after_coref:
        anchor = f" (anchor: '{s.coref_anchor_value}')" if s.coref_anchor_value else ""
        print(f"    '{s.text}' at {s.start}-{s.end}{anchor}")
    
    # Now tokenize
    store = MockTokenStore()
    redacted, result_spans = tokenize(text, spans_after_coref, store)
    
    print(f"\n  Redacted: '{redacted}'")
    for s in result_spans:
        print(f"    '{s.text}' -> {s.token}")
    
    store.dump()
    
    # Find tokens for "John Smith" and "Smith"
    john_smith_token = None
    smith_token = None
    for s in result_spans:
        if s.text == "John Smith":
            john_smith_token = s.token
        elif s.text == "Smith":
            smith_token = s.token
    
    if john_smith_token == smith_token:
        print(f"\n  ✓ PASS: Coref linked partial name! Both -> {john_smith_token}")
        return True
    else:
        print(f"\n  ✗ FAIL: Different tokens - 'John Smith' -> {john_smith_token}, 'Smith' -> {smith_token}")
        return False


# =============================================================================
# TEST 9: Cross-Message with Coref Pipeline
# =============================================================================

def test_cross_message_with_coref():
    """Test that partial names work across messages when coref runs each time."""
    print("\n" + "="*60)
    print("TEST 9: Cross-Message with Coref Pipeline")
    print("="*60)
    
    from chief_resident.pipeline.coref import resolve_coreferences
    
    store = MockTokenStore()
    
    # Message 1
    text1 = "John Smith was admitted today."
    spans1 = [
        Span(start=0, end=10, text="John Smith", entity_type="NAME",
             confidence=0.95, detector="test", tier=Tier.ML),
    ]
    
    print(f"\n  Message 1: '{text1}'")
    spans1_after_coref = resolve_coreferences(text1, spans1, use_onnx=False)
    redacted1, result1 = tokenize(text1, spans1_after_coref, store)
    print(f"  Redacted: '{redacted1}'")
    token1 = result1[0].token
    print(f"  'John Smith' -> {token1}")
    
    # Message 2 - Note: In real usage, this would be a new detection in a NEW message
    # The coref module only sees spans from the current message, not previous ones
    text2 = "Smith reported chest pain."
    spans2 = [
        Span(start=0, end=5, text="Smith", entity_type="NAME",
             confidence=0.90, detector="test", tier=Tier.ML),
    ]
    
    print(f"\n  Message 2: '{text2}'")
    print(f"  NOTE: Coref only sees current message spans, not 'John Smith' from message 1")
    
    spans2_after_coref = resolve_coreferences(text2, spans2, use_onnx=False)
    
    # Check if coref set anchor
    has_anchor = any(s.coref_anchor_value for s in spans2_after_coref)
    print(f"  Coref set anchor? {has_anchor}")
    
    redacted2, result2 = tokenize(text2, spans2_after_coref, store)
    print(f"  Redacted: '{redacted2}'")
    token2 = result2[0].token
    print(f"  'Smith' -> {token2}")
    
    store.dump()
    
    if token1 == token2:
        print(f"\n  ✓ PASS: Cross-message partial matching works!")
        return True
    else:
        print(f"\n  ✗ FAIL: Different tokens across messages")
        print(f"    This is EXPECTED - coref only sees current message spans")
        print(f"    Fix requires Option A (pre-load store) for cross-message linking")
        return False


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n" + "#"*60)
    print("# CHIEF RESIDENT - ENTITY TRACKING DIAGNOSTIC")
    print("#"*60)
    
    results = {}
    
    results["1_partial_matching"] = test_partial_matching()
    results["2_single_tokenize"] = test_single_tokenize()
    results["3_multiple_tokenize"] = test_multiple_tokenize()
    results["4_entity_type_mismatch"] = test_entity_type_mismatch()
    results["5_real_store"] = test_real_store()
    results["6_find_matching_token"] = test_find_matching_token()
    results["7_coref_anchor"] = test_coref_anchor()
    results["8_coref_partial_names"] = test_coref_partial_names()
    results["9_cross_message_coref"] = test_cross_message_with_coref()
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    for name, result in results.items():
        if result is True:
            status = "✓ PASS"
        elif result is False:
            status = "✗ FAIL"
        else:
            status = "? SKIP"
        print(f"  {status}: {name}")
    
    # Diagnosis
    print("\n" + "="*60)
    print("DIAGNOSIS")
    print("="*60)
    
    if results.get("8_coref_partial_names"):
        print("""
  ✓ SAME-MESSAGE partial name linking is FIXED!
  
  The coref module now links partial names (e.g., "Smith" -> "John Smith")
  by setting coref_anchor_value before tokenization.
""")
    
    if not results.get("9_cross_message_coref"):
        print("""
  ✗ CROSS-MESSAGE partial name linking still fails.
  
  This is because coref only sees spans from the current message.
  When "Smith" appears in message 2 without "John Smith", there's
  nothing for coref to link it to.
  
  Options to fix cross-message linking:
  
  A) Pre-populate tokenizer's token_map from store
     - Query existing NAME tokens at start of tokenize()
     - Partial matching would then find "John Smith" from message 1
  
  B) Pass conversation history to coref
     - Include previous message spans so coref can link across messages
     - More complex, but architecturally consistent
""")
    
    if results["2_single_tokenize"] and not results["3_multiple_tokenize"]:
        print("""
  Note: Test 3 (multiple tokenize calls) tests the tokenizer in isolation.
  The real fix is in Test 8 (coref + tokenize together).
""")
    
    return 0 if all(r for r in results.values() if r is not None) else 1


if __name__ == "__main__":
    sys.exit(main())
