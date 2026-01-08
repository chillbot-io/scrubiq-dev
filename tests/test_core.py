"""
Core Tests - HARDENED for Release
==================================

Tests for ChiefResident main class.
CRITICAL: Auth tests must verify ACTUAL rejection, not just "no crash".

Run with: pytest test_core.py -v --tb=short
"""

import pytest
import tempfile
import time
import re
from pathlib import Path
from unittest.mock import patch, MagicMock

from chief_resident.core import ChiefResident, SYSTEM_PROMPT
from chief_resident.config import Config
from chief_resident.types import PrivacyMode


# =============================================================================
# FIXTURES
# =============================================================================

TEST_PIN = "642864"
WRONG_PIN = "123789"  # Format-valid but incorrect PIN


@pytest.fixture
def temp_dir():
    """Create temporary directory for test data."""
    with tempfile.TemporaryDirectory() as td:
        yield Path(td)


@pytest.fixture
def config(temp_dir):
    """Create test config with temporary data dir."""
    return Config(data_dir=temp_dir)


@pytest.fixture
def unlocked_cr(temp_dir):
    """Create unlocked ChiefResident for tests."""
    config = Config(data_dir=temp_dir)
    cr = ChiefResident(config, pin=TEST_PIN)
    yield cr
    try:
        cr.lock()
    except Exception:
        pass


@pytest.fixture
def locked_cr(temp_dir):
    """Create LOCKED ChiefResident for auth tests."""
    config = Config(data_dir=temp_dir)
    cr = ChiefResident(config)  # No PIN = locked
    yield cr


# =============================================================================
# INITIALIZATION TESTS
# =============================================================================

class TestChiefResidentInit:
    """Test ChiefResident initialization."""
    
    def test_create_instance(self, config):
        """Should create ChiefResident instance."""
        cr = ChiefResident(config)
        
        assert cr is not None
        assert isinstance(cr, ChiefResident)
    
    def test_create_with_pin_is_unlocked(self, config):
        """Creating with PIN must result in unlocked state."""
        cr = ChiefResident(config, pin=TEST_PIN)
        
        assert cr.is_unlocked is True, "Should be unlocked when created with PIN"
    
    def test_create_without_pin_is_locked(self, config):
        """Creating without PIN must result in locked state."""
        cr = ChiefResident(config)
        
        assert cr.is_unlocked is False, "Should be locked when created without PIN"
    
    def test_context_manager_protocol(self, config):
        """ChiefResident should work as context manager."""
        with ChiefResident(config, pin=TEST_PIN) as cr:
            assert cr is not None
            assert cr.is_unlocked is True
        
        # After exiting, should be cleaned up (locked or closed)
    
    def test_context_manager_locks_on_exit(self, config):
        """Context manager should lock on exit."""
        cr_ref = None
        with ChiefResident(config, pin=TEST_PIN) as cr:
            cr_ref = cr
            assert cr.is_unlocked is True
        
        # After context exit, should be locked
        assert cr_ref.is_unlocked is False


# =============================================================================
# PIN/AUTH TESTS - CRITICAL SECURITY
# =============================================================================

class TestChiefResidentAuth:
    """Test authentication - SECURITY CRITICAL.
    
    Note: ChiefResident uses a unified unlock() method that handles both
    first-time PIN setup (when no keys exist) and subsequent unlocks.
    There is no separate needs_pin_setup() or setup_pin() method.
    """
    
    def test_first_unlock_creates_keys(self, config):
        """First unlock on new vault should create keys."""
        cr = ChiefResident(config)
        
        # Should be a new vault (no keys)
        assert cr.is_new_vault is True
        
        # First unlock creates the keys
        result = cr.unlock(TEST_PIN)
        
        assert result is True, "First unlock should succeed"
        assert cr.is_unlocked is True
        assert cr.is_new_vault is False, "Keys should now exist"
    
    def test_unlock_with_correct_pin_succeeds(self, temp_dir):
        """Correct PIN MUST result in unlocked state."""
        config = Config(data_dir=temp_dir)
        
        # Create keys with first unlock
        cr1 = ChiefResident(config, pin=TEST_PIN)
        cr1.lock()
        
        # Now test unlocking with correct PIN
        cr2 = ChiefResident(config)
        result = cr2.unlock(TEST_PIN)
        
        assert cr2.is_unlocked is True, "Failed to unlock with correct PIN"
    
    def test_unlock_with_wrong_pin_fails(self, temp_dir):
        """Wrong PIN MUST fail and keep instance locked."""
        config = Config(data_dir=temp_dir)
        
        # Create keys with first unlock
        cr1 = ChiefResident(config, pin=TEST_PIN)
        cr1.lock()
        
        # Try wrong PIN
        cr2 = ChiefResident(config)
        result = cr2.unlock(WRONG_PIN)
        
        # unlock() returns False on wrong PIN
        assert result is False, "Wrong PIN should return False"
        
        # CRITICAL: Must remain locked
        assert cr2.is_unlocked is False, "SECURITY BUG: Unlocked with wrong PIN!"
    
    def test_unlock_with_empty_pin_fails(self, temp_dir):
        """Empty PIN MUST fail."""
        config = Config(data_dir=temp_dir)
        
        # Create keys first
        cr1 = ChiefResident(config, pin=TEST_PIN)
        cr1.lock()
        
        # Try empty PIN
        cr2 = ChiefResident(config)
        try:
            result = cr2.unlock("")
            assert result is False, "Empty PIN should fail"
        except (ValueError, Exception):
            pass  # Exception is acceptable
        
        assert cr2.is_unlocked is False, "SECURITY BUG: Unlocked with empty PIN!"
    
    def test_unlock_with_short_pin_fails(self, temp_dir):
        """PIN shorter than minimum must fail."""
        config = Config(data_dir=temp_dir)
        
        # Create keys first
        cr1 = ChiefResident(config, pin=TEST_PIN)
        cr1.lock()
        
        # Try short PIN
        cr2 = ChiefResident(config)
        try:
            result = cr2.unlock("123")  # Too short
            assert result is False, "Short PIN should fail"
        except (ValueError, Exception):
            pass
        
        assert cr2.is_unlocked is False, "SECURITY BUG: Unlocked with short PIN!"
    
    def test_lock_works(self, unlocked_cr):
        """Locking must result in locked state."""
        assert unlocked_cr.is_unlocked is True, "Precondition: should start unlocked"
        
        unlocked_cr.lock()
        
        assert unlocked_cr.is_unlocked is False, "Failed to lock"
    
    def test_double_lock_is_safe(self, unlocked_cr):
        """Locking twice should not cause errors."""
        unlocked_cr.lock()
        unlocked_cr.lock()  # Should not raise
        
        assert unlocked_cr.is_unlocked is False
    
    def test_double_unlock_is_safe(self, temp_dir):
        """Unlocking twice should not cause errors."""
        config = Config(data_dir=temp_dir)
        cr = ChiefResident(config, pin=TEST_PIN)
        
        # Already unlocked, try again
        try:
            result = cr.unlock(TEST_PIN)
            # Should either return True or be a no-op
        except Exception:
            pass  # Some implementations may raise
        
        assert cr.is_unlocked is True
    
    def test_pin_not_in_error_messages(self, temp_dir):
        """PIN value must not appear in error messages."""
        config = Config(data_dir=temp_dir)
        
        # Create keys first
        cr1 = ChiefResident(config, pin=TEST_PIN)
        cr1.lock()
        
        # Try wrong PIN
        cr2 = ChiefResident(config)
        try:
            cr2.unlock(WRONG_PIN)
        except Exception as e:
            error_msg = str(e)
            assert WRONG_PIN not in error_msg, "PIN leaked in error message"
            assert TEST_PIN not in error_msg, "Correct PIN leaked in error message"


# =============================================================================
# REDACTION TESTS
# =============================================================================

class TestChiefResidentRedact:
    """Test redaction functionality."""
    
    def test_redact_returns_result_object(self, unlocked_cr):
        """redact() must return a result object with required attributes."""
        result = unlocked_cr.redact("Patient John Smith")
        
        assert result is not None, "redact() returned None"
        assert hasattr(result, 'redacted'), "Result missing .redacted"
        assert hasattr(result, 'spans'), "Result missing .spans"
        assert isinstance(result.redacted, str)
        assert isinstance(result.spans, (list, tuple))
    
    def test_redact_removes_name(self, unlocked_cr):
        """Redaction must remove/replace names."""
        result = unlocked_cr.redact("Patient John Smith was seen today")
        
        # Name must not appear in plain text
        assert "John Smith" not in result.redacted, (
            f"Name not redacted: {result.redacted}"
        )
        
        # Should have been replaced with token
        assert re.search(r'\[NAME_\d+\]', result.redacted) or \
               re.search(r'\[PATIENT_\d+\]', result.redacted), (
            f"No NAME token found: {result.redacted}"
        )
    
    def test_redact_removes_ssn(self, unlocked_cr):
        """Redaction must remove SSN."""
        result = unlocked_cr.redact("SSN: 123-45-6789")
        
        assert "123-45-6789" not in result.redacted, (
            f"SSN not redacted: {result.redacted}"
        )
    
    def test_redact_removes_multiple_phi_types(self, unlocked_cr):
        """Redaction must handle multiple PHI types."""
        result = unlocked_cr.redact("John Smith, SSN 123-45-6789, DOB 01/15/1985")
        
        assert "John Smith" not in result.redacted
        assert "123-45-6789" not in result.redacted
        assert "01/15/1985" not in result.redacted
    
    def test_redact_empty_string(self, unlocked_cr):
        """Empty string should return empty string."""
        result = unlocked_cr.redact("")
        
        assert result.redacted == "", f"Expected empty, got: {result.redacted}"
        assert len(result.spans) == 0
    
    def test_redact_no_phi_unchanged(self, unlocked_cr):
        """Text without PHI should be unchanged."""
        texts = [
            "The weather is nice today.",
            "Please take medication twice daily.",
            "Follow up in two weeks.",
        ]
        
        for text in texts:
            result = unlocked_cr.redact(text)
            assert result.redacted == text, (
                f"Text changed despite no PHI: '{text}' -> '{result.redacted}'"
            )
    
    def test_redact_returns_spans(self, unlocked_cr):
        """Redaction must return detected spans."""
        result = unlocked_cr.redact("John Smith SSN 123-45-6789")
        
        assert len(result.spans) >= 2, f"Expected >=2 spans, got {len(result.spans)}"
    
    def test_redact_spans_have_required_fields(self, unlocked_cr):
        """Each span must have required fields."""
        result = unlocked_cr.redact("John Smith SSN 123-45-6789")
        
        for span in result.spans:
            assert hasattr(span, 'start'), "Span missing start"
            assert hasattr(span, 'end'), "Span missing end"
            assert hasattr(span, 'entity_type'), "Span missing entity_type"
            assert hasattr(span, 'confidence'), "Span missing confidence"
            assert 0 <= span.confidence <= 1, f"Invalid confidence: {span.confidence}"
    
    def test_redact_returns_processing_time(self, unlocked_cr):
        """Result must include processing time."""
        result = unlocked_cr.redact("John Smith")
        
        assert hasattr(result, 'processing_time_ms')
        assert result.processing_time_ms >= 0
    
    def test_redact_when_locked_fails(self, locked_cr):
        """Redaction when locked MUST fail."""
        with pytest.raises(Exception):
            locked_cr.redact("John Smith")


# =============================================================================
# RESTORE TESTS
# =============================================================================

class TestChiefResidentRestore:
    """Test restoration functionality."""
    
    def test_restore_research_mode_returns_original(self, unlocked_cr):
        """RESEARCH mode must return original PHI."""
        original = "Patient John Smith"
        
        redact_result = unlocked_cr.redact(original)
        restore_result = unlocked_cr.restore(redact_result.redacted, PrivacyMode.RESEARCH)
        
        assert restore_result.restored == original, (
            f"RESEARCH mode roundtrip failed:\n"
            f"Original: {original}\n"
            f"Restored: {restore_result.restored}"
        )
    
    def test_restore_safe_harbor_mode_hides_phi(self, unlocked_cr):
        """SAFE_HARBOR mode must NOT return original PHI.
        
        Note: Safe Harbor returns the token itself (e.g., [NAME_1]) for most types,
        except dates (year only), ages >89 (90+), and ZIPs (3 digits).
        This is compliant per §164.514(c) as re-identification codes are permitted.
        """
        redact_result = unlocked_cr.redact("Patient John Smith, SSN 123-45-6789")
        restore_result = unlocked_cr.restore(redact_result.redacted, PrivacyMode.SAFE_HARBOR)
        
        # Original PHI must NOT appear
        assert "John Smith" not in restore_result.restored
        assert "123-45-6789" not in restore_result.restored
        
        # Should have token placeholders (Safe Harbor returns tokens for names/SSNs)
        assert re.search(r'\[[A-Z_]+_\d+\]', restore_result.restored), (
            f"No tokens found in SAFE_HARBOR mode: {restore_result.restored}"
        )
    
    def test_restore_safe_harbor_date_returns_year(self, unlocked_cr):
        """SAFE_HARBOR mode transforms dates to year only."""
        redact_result = unlocked_cr.redact("DOB: 03/15/1985")
        restore_result = unlocked_cr.restore(redact_result.redacted, PrivacyMode.SAFE_HARBOR)
        
        # Full date should not appear
        assert "03/15/1985" not in restore_result.restored
        # Year should be present
        assert "1985" in restore_result.restored
    
    def test_restore_redacted_mode_keeps_tokens(self, unlocked_cr):
        """REDACTED mode must keep tokens in place."""
        original = "Patient John Smith"
        redact_result = unlocked_cr.redact(original)
        restore_result = unlocked_cr.restore(redact_result.redacted, PrivacyMode.REDACTED)
        
        # Should be identical to redacted output
        assert restore_result.restored == redact_result.redacted
        
        # Should have token format [TYPE_N]
        assert re.search(r'\[[A-Z_]+_\d+\]', restore_result.restored), (
            f"No tokens found in REDACTED mode: {restore_result.restored}"
        )
    
    def test_restore_empty_text(self, unlocked_cr):
        """Restoring empty text should return empty text."""
        result = unlocked_cr.restore("", PrivacyMode.RESEARCH)
        
        assert result.restored == ""
    
    def test_restore_no_tokens(self, unlocked_cr):
        """Restoring text without tokens should return unchanged."""
        text = "No tokens here at all"
        result = unlocked_cr.restore(text, PrivacyMode.RESEARCH)
        
        assert result.restored == text
    
    def test_restore_unknown_tokens(self, unlocked_cr):
        """Restore should handle unknown tokens gracefully."""
        text = "The [UNKNOWN_999] was seen"
        result = unlocked_cr.restore(text, PrivacyMode.RESEARCH)
        
        # Should either leave token or return in tokens_unknown list
        assert hasattr(result, 'tokens_unknown') or "[UNKNOWN_999]" in result.restored
    
    def test_restore_when_locked_fails(self, locked_cr):
        """Restore when locked MUST fail."""
        with pytest.raises(Exception):
            locked_cr.restore("[NAME_1]", PrivacyMode.RESEARCH)
    
    def test_roundtrip_multiple_entities(self, unlocked_cr):
        """Full roundtrip with multiple entities."""
        original = "Patient John Smith, SSN 123-45-6789, phone (555) 123-4567"
        
        redact_result = unlocked_cr.redact(original)
        restore_result = unlocked_cr.restore(redact_result.redacted, PrivacyMode.RESEARCH)
        
        assert restore_result.restored == original


# =============================================================================
# CONVERSATION TESTS
# =============================================================================

class TestChiefResidentConversations:
    """Test conversation management.
    
    Note: create_conversation() returns a Conversation object, not a string ID.
    Access the ID via the .id attribute.
    """
    
    def test_create_conversation_returns_object(self, unlocked_cr):
        """Creating conversation must return a Conversation object with an ID."""
        conv = unlocked_cr.create_conversation("Test Conversation")
        
        assert conv is not None
        assert hasattr(conv, 'id'), "Conversation missing .id attribute"
        assert isinstance(conv.id, str)
        assert len(conv.id) > 0
    
    def test_create_multiple_conversations(self, unlocked_cr):
        """Should be able to create multiple conversations."""
        conv1 = unlocked_cr.create_conversation("Conversation 1")
        conv2 = unlocked_cr.create_conversation("Conversation 2")
        
        assert conv1.id != conv2.id, "Conversations have same ID"
    
    def test_get_conversation(self, unlocked_cr):
        """Should be able to retrieve conversation by ID."""
        conv = unlocked_cr.create_conversation("Test")
        conv_id = conv.id
        
        retrieved = unlocked_cr.get_conversation(conv_id)
        
        # Should return the conversation object
        assert retrieved is not None, "get_conversation returned None"
        assert retrieved.id == conv_id
    
    def test_get_nonexistent_conversation(self, unlocked_cr):
        """Getting nonexistent conversation should return None or raise."""
        try:
            conv = unlocked_cr.get_conversation("nonexistent-id-12345")
            assert conv is None, "Should return None for nonexistent conversation"
        except (KeyError, ValueError):
            pass  # Exception is also acceptable
    
    def test_list_conversations(self, unlocked_cr):
        """Should list all conversations."""
        unlocked_cr.create_conversation("Test 1")
        unlocked_cr.create_conversation("Test 2")
        
        convs = unlocked_cr.list_conversations()
        
        assert isinstance(convs, list)
        assert len(convs) >= 2
    
    def test_delete_conversation(self, unlocked_cr):
        """Should be able to delete conversation."""
        conv = unlocked_cr.create_conversation("To Delete")
        conv_id = conv.id
        
        unlocked_cr.delete_conversation(conv_id)
        
        # Should be gone
        remaining = unlocked_cr.list_conversations()
        remaining_ids = [c.id for c in remaining]
        assert conv_id not in remaining_ids
    
    def test_delete_nonexistent_conversation(self, unlocked_cr):
        """Deleting nonexistent conversation should be safe."""
        try:
            unlocked_cr.delete_conversation("nonexistent-id-12345")
            # Should either succeed silently or raise KeyError
        except (KeyError, ValueError):
            pass  # Expected


# =============================================================================
# TOKEN MANAGEMENT TESTS
# =============================================================================

class TestChiefResidentTokens:
    """Test token management."""
    
    def test_get_tokens_returns_list(self, unlocked_cr):
        """get_tokens must return a list."""
        tokens = unlocked_cr.get_tokens()
        
        assert isinstance(tokens, list)
    
    def test_redaction_creates_tokens(self, unlocked_cr):
        """Redacting PHI must create tokens."""
        result = unlocked_cr.redact("Patient John Smith, SSN 123-45-6789")
        
        # Should have created tokens
        assert len(result.tokens_created) > 0 or len(result.spans) > 0
    
    def test_tokens_stored_after_redact(self, unlocked_cr):
        """Tokens should be retrievable after redaction."""
        initial_count = len(unlocked_cr.get_tokens())
        
        unlocked_cr.redact("Patient John Smith")
        
        final_count = len(unlocked_cr.get_tokens())
        assert final_count > initial_count, "Token not stored after redaction"
    
    def test_token_has_required_fields(self, unlocked_cr):
        """Token entries should have required fields."""
        unlocked_cr.redact("John Smith")
        
        tokens = unlocked_cr.get_tokens()
        if tokens:
            token = tokens[0]
            # Should have token identifier
            assert 'token' in token or hasattr(token, 'token')
    
    def test_delete_token(self, unlocked_cr):
        """Should be able to delete a token."""
        result = unlocked_cr.redact("John Smith")
        
        if result.spans:
            token = getattr(result.spans[0], 'token', None)
            if token:
                initial_count = len(unlocked_cr.get_tokens())
                unlocked_cr.delete_token(token)
                
                # Should have fewer tokens
                final_count = len(unlocked_cr.get_tokens())
                assert final_count < initial_count
    
    def test_tokens_persist_across_lock_unlock(self, temp_dir):
        """Tokens should persist across lock/unlock cycle."""
        config = Config(data_dir=temp_dir)
        cr = ChiefResident(config, pin=TEST_PIN)
        
        # Create token
        cr.redact("John Smith")
        initial_count = len(cr.get_tokens())
        
        # Lock and unlock
        cr.lock()
        cr.unlock(TEST_PIN)
        
        # Tokens should still be there
        final_count = len(cr.get_tokens())
        assert final_count == initial_count, "Tokens lost after lock/unlock"


# =============================================================================
# CLEANUP TESTS
# =============================================================================

class TestChiefResidentCleanup:
    """Test cleanup and resource management."""
    
    def test_close_works(self, config):
        """close() should not raise."""
        cr = ChiefResident(config)
        cr.close()  # Should not raise
    
    def test_close_when_locked(self, config):
        """close() should work even when locked."""
        cr = ChiefResident(config)
        cr.close()
    
    def test_close_when_unlocked(self, temp_dir):
        """close() should work when unlocked."""
        config = Config(data_dir=temp_dir)
        cr = ChiefResident(config, pin=TEST_PIN)
        cr.close()
    
    def test_close_idempotent(self, config):
        """close() should be safe to call multiple times."""
        cr = ChiefResident(config)
        cr.close()
        cr.close()  # Should not raise


# =============================================================================
# SYSTEM PROMPT TEST
# =============================================================================

class TestSystemPrompt:
    """Test system prompt for LLM integration."""
    
    def test_system_prompt_exists(self):
        """SYSTEM_PROMPT must be defined."""
        assert SYSTEM_PROMPT is not None
    
    def test_system_prompt_is_string(self):
        """SYSTEM_PROMPT must be a non-empty string."""
        assert isinstance(SYSTEM_PROMPT, str)
        assert len(SYSTEM_PROMPT) > 0
    
    def test_system_prompt_mentions_phi(self):
        """SYSTEM_PROMPT should mention PHI handling."""
        prompt_lower = SYSTEM_PROMPT.lower()
        
        # Should mention key concepts
        has_phi = "phi" in prompt_lower or "protected health" in prompt_lower
        has_redact = "redact" in prompt_lower or "token" in prompt_lower
        has_privacy = "privacy" in prompt_lower or "hipaa" in prompt_lower
        
        assert has_phi or has_redact or has_privacy, (
            "System prompt should mention PHI/redaction/privacy"
        )
    
    def test_system_prompt_not_empty(self):
        """System prompt should have substantial content."""
        assert len(SYSTEM_PROMPT) >= 100, "System prompt seems too short"


# =============================================================================
# PRELOAD TESTS
# =============================================================================

class TestPreloading:
    """Test model preloading."""
    
    def test_preload_models_async_exists(self):
        """preload_models_async method must exist."""
        assert hasattr(ChiefResident, 'preload_models_async')
        assert callable(ChiefResident.preload_models_async)
    
    def test_preload_models_async_no_crash(self, config):
        """preload_models_async should not crash."""
        # Should not raise
        ChiefResident.preload_models_async(config)
    
    def test_is_models_ready_method_exists(self, unlocked_cr):
        """is_models_ready method must exist."""
        assert hasattr(unlocked_cr, 'is_models_ready')
        assert callable(unlocked_cr.is_models_ready)
        
        # Should return boolean
        result = unlocked_cr.is_models_ready()
        assert isinstance(result, bool)


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

class TestEdgeCases:
    """Test edge cases and boundary conditions."""
    
    def test_redact_very_long_text(self, unlocked_cr):
        """Should handle very long text without error."""
        # Load realistic synthetic hospital record instead of repeated names
        # (repeated names cause O(n²) coref explosion in coreference resolution)
        fixture_path = Path(__file__).parent / "fixtures" / "synthetic_hospital_record"
        
        if fixture_path.exists():
            long_text = fixture_path.read_text(encoding="utf-8")
        else:
            # Fallback: long text with minimal PHI repetition
            filler = "The patient was seen for follow-up. Assessment and plan documented. " * 500
            long_text = f"Patient John Smith (DOB: 01/15/1980). {filler} Follow up in 2 weeks."
        
        result = unlocked_cr.redact(long_text)
        
        assert result is not None
        assert len(result.redacted) > 0
    
    def test_redact_unicode_text(self, unlocked_cr):
        """Should handle Unicode correctly."""
        text = "Patient: José García-López, 日本語テスト"
        
        result = unlocked_cr.redact(text)
        
        assert result is not None
        # Unicode characters should be preserved (not corrupted)
        assert "日本語テスト" in result.redacted or "テスト" in result.redacted
    
    def test_redact_unicode_names(self, unlocked_cr):
        """Should detect Unicode names."""
        text = "Patient José García-López was seen"
        
        result = unlocked_cr.redact(text)
        
        # Name should be redacted
        assert "José García-López" not in result.redacted
    
    def test_redact_special_characters(self, unlocked_cr):
        """Should handle special characters without crashing."""
        text = "Patient: O'Brien-Smith <test> & \"quoted\" $100"
        
        result = unlocked_cr.redact(text)
        
        assert result is not None
        # Should process without error, name should be redacted
        assert "O'Brien-Smith" not in result.redacted
    
    def test_redact_only_whitespace(self, unlocked_cr):
        """Whitespace-only text should return unchanged."""
        texts = ["   ", "\n\n", "\t\t", "   \n\t\n   "]
        
        for text in texts:
            result = unlocked_cr.redact(text)
            assert result.redacted == text, f"Whitespace changed: '{text}'"
    
    def test_redact_newlines_preserved(self, unlocked_cr):
        """Newlines should be preserved in output."""
        text = "Line 1\nLine 2\nLine 3"
        
        result = unlocked_cr.redact(text)
        
        # Should have same number of newlines
        assert result.redacted.count('\n') == text.count('\n')


# =============================================================================
# AUDIT LOG TESTS
# =============================================================================

class TestAuditLog:
    """Test audit logging functionality."""
    
    def test_audit_entries_after_redact(self, unlocked_cr):
        """Redaction should create audit entries."""
        unlocked_cr.redact("Patient John Smith")
        
        entries = unlocked_cr.get_audit_entries(limit=10)
        
        assert isinstance(entries, list)
        # Should have at least one entry
        assert len(entries) >= 1
    
    def test_verify_audit_chain(self, unlocked_cr):
        """Audit chain verification should work."""
        unlocked_cr.redact("Patient John Smith")
        
        valid, error = unlocked_cr.verify_audit_chain()
        
        assert isinstance(valid, bool)
        if not valid:
            assert error is not None
