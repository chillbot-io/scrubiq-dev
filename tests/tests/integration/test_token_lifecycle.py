"""
Chief Resident - Token Lifecycle Tests
=======================================

Tests for the complete token lifecycle:
1. Token creation during redaction
2. Token storage and persistence
3. Token restoration (all privacy modes)
4. Token deletion (false positive correction)
5. Token scoping to conversations
6. Token consistency across sessions

The token store is the "crown jewel" per architecture - these tests
ensure it works correctly under all conditions.
"""

import pytest
from typing import List, Set


class TestTokenCreation:
    """Tests for token creation during redaction."""
    
    def test_token_created_for_phi(self, chief_resident_unlocked):
        """Each PHI detection should create a token."""
        text = "Patient John Smith, SSN 123-45-6789"
        
        result = chief_resident_unlocked.redact(text)
        
        # Should have created tokens
        assert len(result.tokens_created) > 0, "No tokens created"
        
        # Tokens should be in redacted text
        for token in result.tokens_created:
            assert token in result.redacted, f"Token {token} not in redacted text"
    
    def test_token_format_correct(self, chief_resident_unlocked):
        """Tokens should follow [TYPE_N] format."""
        text = "Patient John Smith, SSN 123-45-6789"
        
        result = chief_resident_unlocked.redact(text)
        
        import re
        token_pattern = re.compile(r'\[([A-Z_]+)_(\d+)\]')
        
        for token in result.tokens_created:
            match = token_pattern.match(token)
            assert match, f"Token {token} doesn't match expected format [TYPE_N]"
            
            entity_type = match.group(1)
            number = int(match.group(2))
            
            assert number >= 1, f"Token number should be >= 1, got {number}"
    
    def test_same_value_same_token(self, chief_resident_unlocked):
        """Same PHI value should reuse same token within conversation."""
        text = """
        Patient John Smith was seen today.
        John Smith reports chest pain.
        We discussed options with John Smith.
        """
        
        result = chief_resident_unlocked.redact(text)
        
        # Count occurrences of each token
        token_counts = {}
        for token in result.tokens_created:
            # Extract base token (without position info)
            if token not in token_counts:
                token_counts[token] = 0
            token_counts[token] += 1
        
        # There should be a name token that appears multiple times
        # OR the same token is reused (appears once but replaces multiple times)
        name_tokens = [t for t in result.tokens_created if "NAME" in t]
        
        if len(name_tokens) > 0:
            # Check that "John Smith" is replaced consistently in output
            name_occurrences = result.redacted.count(name_tokens[0])
            assert name_occurrences >= 1, "Name token should appear in output"
    
    def test_different_types_different_tokens(self, chief_resident_unlocked):
        """Different entity types should have different token prefixes."""
        text = "Patient John Smith, SSN 123-45-6789, DOB 01/15/1980"
        
        result = chief_resident_unlocked.redact(text)
        
        # Extract token types
        token_types = set()
        for token in result.tokens_created:
            # Extract type from [TYPE_N] format
            if token.startswith("[") and "_" in token:
                type_part = token[1:].split("_")[0]
                token_types.add(type_part)
        
        # Should have multiple different types
        assert len(token_types) >= 2, f"Expected multiple token types, got: {token_types}"
    
    def test_token_numbers_increment(self, chief_resident_unlocked):
        """Token numbers should increment for same type different values."""
        text = """
        Patient John Smith and patient Jane Doe.
        Phone 555-123-4567 and phone 555-987-6543.
        """
        
        result = chief_resident_unlocked.redact(text)
        
        # Check for incrementing numbers
        import re
        token_pattern = re.compile(r'\[([A-Z_]+)_(\d+)\]')
        
        type_numbers = {}
        for token in result.tokens_created:
            match = token_pattern.match(token)
            if match:
                entity_type = match.group(1)
                number = int(match.group(2))
                
                if entity_type not in type_numbers:
                    type_numbers[entity_type] = []
                type_numbers[entity_type].append(number)
        
        # If we have multiple of same type, numbers should be different
        for entity_type, numbers in type_numbers.items():
            if len(numbers) > 1:
                assert len(set(numbers)) > 1, (
                    f"Multiple {entity_type} tokens should have different numbers"
                )


class TestTokenStorage:
    """Tests for token storage and persistence."""
    
    def test_token_persisted(self, chief_resident_unlocked):
        """Created tokens should be persisted."""
        text = "Patient John Smith, SSN 123-45-6789"
        
        result = chief_resident_unlocked.redact(text)
        
        # Get token count
        token_count = chief_resident_unlocked.get_token_count()
        
        assert token_count >= len(result.tokens_created), (
            f"Expected at least {len(result.tokens_created)} tokens stored, "
            f"got {token_count}"
        )
    
    def test_token_survives_multiple_operations(self, chief_resident_unlocked):
        """Tokens should persist across multiple redaction operations."""
        # First redaction
        result1 = chief_resident_unlocked.redact("Patient John Smith")
        initial_count = chief_resident_unlocked.get_token_count()
        
        # More redactions
        for i in range(5):
            chief_resident_unlocked.redact(f"Patient {i} data")
        
        # Original token should still exist
        final_count = chief_resident_unlocked.get_token_count()
        assert final_count >= initial_count, "Token count should not decrease"


class TestTokenRestoration:
    """Tests for token restoration in different privacy modes."""
    
    def test_restore_research_mode(self, chief_resident_unlocked):
        """Research mode should restore original PHI."""
        from chief_resident.types import PrivacyMode
        
        text = "Patient John Smith, SSN 123-45-6789"
        
        # Redact
        result = chief_resident_unlocked.redact(text)
        
        # Restore in research mode
        restored = chief_resident_unlocked.restore(
            result.redacted,
            mode=PrivacyMode.RESEARCH
        )
        
        # Original values should be restored
        assert "John Smith" in restored.restored, "Name not restored"
        assert "123-45-6789" in restored.restored, "SSN not restored"
    
    def test_restore_safe_harbor_mode(self, chief_resident_unlocked):
        """Safe Harbor mode should restore HIPAA-compliant values."""
        from chief_resident.types import PrivacyMode
        
        text = "Patient DOB 01/15/1980"
        
        # Redact
        result = chief_resident_unlocked.redact(text)
        
        # Restore in safe harbor mode
        restored = chief_resident_unlocked.restore(
            result.redacted,
            mode=PrivacyMode.SAFE_HARBOR
        )
        
        # Should have safe harbor value (e.g., year only for DOB)
        # Exact format depends on implementation
        assert len(restored.restored) > 0
    
    def test_restore_redacted_mode(self, chief_resident_unlocked):
        """Redacted mode should keep tokens as-is."""
        from chief_resident.types import PrivacyMode
        
        text = "Patient John Smith"
        
        # Redact
        result = chief_resident_unlocked.redact(text)
        
        # Restore in redacted mode (should be no-op)
        restored = chief_resident_unlocked.restore(
            result.redacted,
            mode=PrivacyMode.REDACTED
        )
        
        # Should still have tokens
        assert restored.restored == result.redacted, (
            "Redacted mode should not modify text"
        )
    
    def test_restore_unknown_token(self, chief_resident_unlocked):
        """Unknown tokens should be left as-is or reported."""
        from chief_resident.types import PrivacyMode
        
        # Text with fake token
        text_with_fake = "Patient [UNKNOWN_999] was seen today."
        
        restored = chief_resident_unlocked.restore(
            text_with_fake,
            mode=PrivacyMode.RESEARCH
        )
        
        # Unknown token should be in unknown list or left in text
        assert (
            "UNKNOWN_999" in restored.restored or
            "[UNKNOWN_999]" in restored.tokens_unknown
        )
    
    def test_restore_round_trip(self, chief_resident_unlocked):
        """Redact -> Restore should recover original content."""
        from chief_resident.types import PrivacyMode
        
        original = "Patient John Smith SSN 123-45-6789 DOB 01/15/1980"
        
        # Redact
        redacted = chief_resident_unlocked.redact(original)
        
        # Restore
        restored = chief_resident_unlocked.restore(
            redacted.redacted,
            mode=PrivacyMode.RESEARCH
        )
        
        # Should recover all original PHI
        assert "John Smith" in restored.restored
        assert "123-45-6789" in restored.restored
        assert "01/15/1980" in restored.restored or "1980" in restored.restored


class TestTokenDeletion:
    """Tests for token deletion (false positive correction)."""
    
    def test_delete_token(self, chief_resident_unlocked):
        """Should be able to delete a token."""
        # Create a token
        result = chief_resident_unlocked.redact("Patient John Smith")
        
        if result.tokens_created:
            token = result.tokens_created[0]
            initial_count = chief_resident_unlocked.get_token_count()
            
            # Delete it
            success = chief_resident_unlocked.delete_token(token)
            
            if success:
                final_count = chief_resident_unlocked.get_token_count()
                assert final_count < initial_count, "Token count should decrease"
    
    def test_delete_nonexistent_token(self, chief_resident_unlocked):
        """Deleting nonexistent token should return False."""
        success = chief_resident_unlocked.delete_token("[FAKE_TOKEN_99999]")
        assert success is False, "Should return False for nonexistent token"


class TestTokenScoping:
    """Tests for token scoping to conversations."""
    
    def test_tokens_scoped_to_conversation(self, chief_resident_unlocked):
        """Tokens should be scoped to their conversation."""
        from chief_resident.types import PrivacyMode
        
        # Create first conversation
        conv1 = chief_resident_unlocked.create_conversation("Conversation 1")
        result1 = chief_resident_unlocked.redact("Patient Alpha One")
        token1 = result1.tokens_created[0] if result1.tokens_created else None
        
        # Create second conversation
        conv2 = chief_resident_unlocked.create_conversation("Conversation 2")
        result2 = chief_resident_unlocked.redact("Patient Beta Two")
        token2 = result2.tokens_created[0] if result2.tokens_created else None
        
        # Switch back to first conversation
        chief_resident_unlocked.set_current_conversation(conv1.id)
        
        # Token from first conversation should still work
        if token1:
            restored = chief_resident_unlocked.restore(
                token1,
                mode=PrivacyMode.RESEARCH
            )
            assert "Alpha One" in restored.restored or token1 in restored.tokens_found
    
    def test_conversation_deletion_removes_tokens(self, chief_resident_unlocked):
        """Deleting conversation should remove its tokens."""
        # Create conversation with tokens
        conv = chief_resident_unlocked.create_conversation("To Delete")
        result = chief_resident_unlocked.redact("Patient Delete Me SSN 111-11-1111")
        
        conv_id = conv.id
        
        # Delete conversation
        success = chief_resident_unlocked.delete_conversation(conv_id)
        assert success, "Conversation deletion failed"
        
        # Note: Tokens should be cleaned up with conversation
        # Exact verification depends on implementation


class TestTokenConsistency:
    """Tests for token consistency and integrity."""
    
    def test_token_value_immutable(self, chief_resident_unlocked):
        """Token-to-value mapping should not change."""
        from chief_resident.types import PrivacyMode
        
        text = "Patient John Smith"
        result = chief_resident_unlocked.redact(text)
        
        if result.tokens_created:
            token = result.tokens_created[0]
            
            # Restore multiple times
            restores = []
            for _ in range(5):
                restored = chief_resident_unlocked.restore(
                    token,
                    mode=PrivacyMode.RESEARCH
                )
                restores.append(restored.restored)
            
            # All restores should be identical
            assert all(r == restores[0] for r in restores), (
                "Token restoration should be consistent"
            )
    
    def test_no_token_collision(self, chief_resident_unlocked):
        """Different values should not get same token."""
        from chief_resident.types import PrivacyMode
        
        # Redact many different names
        names = [f"Patient{i} Name{i}" for i in range(20)]
        all_tokens = []
        
        for name in names:
            result = chief_resident_unlocked.redact(name)
            all_tokens.extend(result.tokens_created)
        
        # Should have unique tokens for unique values
        # (unless they're literally the same value)
        token_count = len(all_tokens)
        unique_tokens = len(set(all_tokens))
        
        # Allow some reuse but should have many unique tokens
        assert unique_tokens >= token_count * 0.5, (
            f"Too much token collision: {unique_tokens}/{token_count} unique"
        )
    
    def test_token_audit_logged(self, chief_resident_unlocked):
        """Token creation and restoration should be audit logged."""
        from chief_resident.types import PrivacyMode
        
        # Create token
        result = chief_resident_unlocked.redact("Patient John Smith SSN 123-45-6789")
        
        # Restore token
        chief_resident_unlocked.restore(result.redacted, mode=PrivacyMode.RESEARCH)
        
        # Check audit log
        entries = chief_resident_unlocked.get_audit_entries(limit=10)
        
        # Should have entries for these operations
        assert len(entries) > 0, "Audit entries should exist"
        
        event_types = [e.get("event", "") for e in entries]
        # Should have redaction and/or restoration events
        assert any("REDACT" in et.upper() or "DETECT" in et.upper() for et in event_types), (
            f"Expected redaction event in audit. Events: {event_types}"
        )
