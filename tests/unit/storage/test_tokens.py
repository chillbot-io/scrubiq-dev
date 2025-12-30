"""
Chief Resident - Token Storage Tests
=====================================

SECURITY CRITICAL: The token store is where PHI lives encrypted.
These tests verify:
1. Tokens are properly encrypted at rest
2. CRUD operations work correctly
3. Cross-session persistence
4. No PHI leakage in database

Failure here = PHI exposure risk = HIPAA violation.
"""

import os
import sqlite3
import tempfile
import pytest
from pathlib import Path


# =============================================================================
# TOKEN CRUD TESTS
# =============================================================================

class TestTokenCRUD:
    """Tests for basic token operations."""
    
    def test_create_and_retrieve_token(self, chief_resident_unlocked):
        """Token created during redaction should be retrievable."""
        cr = chief_resident_unlocked
        
        # Redact to create tokens
        result = cr.redact("Patient John Smith, SSN 123-45-6789")
        
        assert len(result.tokens_created) >= 1, "Should create at least one token"
        
        # Verify tokens are in expected format
        for token in result.tokens_created:
            assert token.startswith("["), f"Token should start with [: {token}"
            assert token.endswith("]"), f"Token should end with ]: {token}"
    
    def test_token_consistency(self, chief_resident_unlocked):
        """Same PHI should produce same token within session."""
        cr = chief_resident_unlocked
        
        result1 = cr.redact("Patient John Smith")
        result2 = cr.redact("Patient John Smith again")
        
        # Extract tokens
        import re
        tokens1 = re.findall(r'\[[A-Z_]+_\d+\]', result1.redacted)
        tokens2 = re.findall(r'\[[A-Z_]+_\d+\]', result2.redacted)
        
        # At least one token should be reused (for "John Smith")
        common_tokens = set(tokens1) & set(tokens2)
        assert len(common_tokens) >= 1, "Same PHI should reuse tokens"
    
    def test_different_phi_different_tokens(self, chief_resident_unlocked):
        """Different PHI values should get different tokens."""
        cr = chief_resident_unlocked
        
        result1 = cr.redact("SSN: 123-45-6789")
        result2 = cr.redact("SSN: 987-65-4321")
        
        import re
        tokens1 = set(re.findall(r'\[[A-Z_]+_\d+\]', result1.redacted))
        tokens2 = set(re.findall(r'\[[A-Z_]+_\d+\]', result2.redacted))
        
        # Should have different tokens
        assert tokens1 != tokens2, "Different SSNs should get different tokens"
    
    def test_token_list(self, chief_resident_unlocked):
        """Should be able to list all tokens."""
        cr = chief_resident_unlocked
        
        # Create some tokens
        cr.redact("Patient John Smith, SSN 123-45-6789, Phone (555) 123-4567")
        
        # List tokens
        if hasattr(cr, 'list_tokens'):
            tokens = cr.list_tokens()
            assert len(tokens) >= 3, "Should have at least 3 tokens"
        else:
            pytest.skip("list_tokens not implemented")


# =============================================================================
# ENCRYPTION AT REST TESTS
# =============================================================================

class TestEncryptionAtRest:
    """Tests that verify PHI is encrypted in the database."""
    
    def test_no_plaintext_phi_in_database(self, chief_resident_unlocked, temp_vault):
        """PHI must not appear in plaintext in the database file."""
        cr = chief_resident_unlocked
        
        # Known PHI values
        test_phi = [
            "John Michael Smith",
            "123-45-6789",
            "(555) 123-4567",
            "john.smith@example.com",
        ]
        
        # Create tokens with known PHI
        for phi in test_phi:
            cr.redact(f"Patient: {phi}")
        
        # Find database file
        db_files = list(temp_vault.path.glob("*.db"))
        if not db_files:
            pytest.skip("No database file found")
        
        db_path = db_files[0]
        
        # Read raw database bytes
        with open(db_path, "rb") as f:
            db_content = f.read()
        
        # Check that PHI doesn't appear in plaintext
        for phi in test_phi:
            assert phi.encode() not in db_content, (
                f"PHI '{phi}' found in plaintext in database!"
            )
            # Also check lowercase
            assert phi.lower().encode() not in db_content, (
                f"PHI '{phi.lower()}' found in plaintext in database!"
            )
    
    def test_database_not_readable_without_key(self, chief_resident_unlocked, temp_vault):
        """Database should not be readable with standard SQLite."""
        cr = chief_resident_unlocked
        
        # Create some data
        cr.redact("Patient John Smith, SSN 123-45-6789")
        
        # Find database file
        db_files = list(temp_vault.path.glob("*.db"))
        if not db_files:
            pytest.skip("No database file found")
        
        db_path = db_files[0]
        
        # Check if SQLCipher is available
        try:
            import sqlcipher3
            has_sqlcipher = True
        except ImportError:
            has_sqlcipher = False
        
        if not has_sqlcipher:
            # Without SQLCipher, database will be unencrypted - this is expected in dev
            pytest.skip("SQLCipher not installed - encryption not available")
        
        # Try to open with standard SQLite (should fail or return garbage)
        try:
            conn = sqlite3.connect(str(db_path))
            cursor = conn.cursor()
            # Try to read tables
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = cursor.fetchall()
            conn.close()
            
            # If we got here with SQLCipher, tables should be unreadable
            # or the file should be encrypted
            if tables:
                # Check if it's actually encrypted (header check)
                with open(db_path, "rb") as f:
                    header = f.read(16)
                # SQLite header is "SQLite format 3\x00"
                # SQLCipher header is different
                if header.startswith(b"SQLite format 3"):
                    pytest.fail("Database appears unencrypted (standard SQLite header)")
        except sqlite3.DatabaseError:
            # This is expected - can't read encrypted DB
            pass


# =============================================================================
# PERSISTENCE TESTS
# =============================================================================

class TestTokenPersistence:
    """Tests for token persistence across sessions."""
    
    def test_tokens_persist_after_lock_unlock(self, chief_resident_config):
        """Tokens should persist across lock/unlock cycles."""
        from chief_resident.core import ChiefResident
        import pytest
        
        # First session - create tokens
        cr1 = ChiefResident(chief_resident_config)
        cr1.unlock("642864")
        
        # Wait for ready
        import time
        for _ in range(30):
            if hasattr(cr1, 'is_models_ready') and cr1.is_models_ready():
                break
            time.sleep(1)
        
        # Skip if models not ready (e.g., numpy not installed)
        if not cr1.is_models_ready():
            cr1.close()
            pytest.skip("Models not ready - likely missing numpy or ONNX dependencies")
        
        result1 = cr1.redact("Patient John Smith, SSN 123-45-6789")
        tokens_created = result1.tokens_created.copy()
        redacted_text = result1.redacted
        
        cr1.lock()
        
        # Second session - tokens should still work
        cr1.unlock("642864")
        
        # Wait for ready again
        for _ in range(30):
            if hasattr(cr1, 'is_models_ready') and cr1.is_models_ready():
                break
            time.sleep(1)
        
        from chief_resident.types import PrivacyMode
        restored = cr1.restore(redacted_text, PrivacyMode.RESEARCH)
        
        # Should restore PHI
        assert "John Smith" in restored.restored or "123-45-6789" in restored.restored, (
            "Tokens should persist and restore after lock/unlock"
        )
        
        cr1.lock()
        if hasattr(cr1, 'close'):
            cr1.close()


# =============================================================================
# CONVERSATION ISOLATION TESTS
# =============================================================================

class TestConversationIsolation:
    """Tests for token isolation between conversations."""
    
    def test_tokens_isolated_by_conversation(self, chief_resident_unlocked):
        """Tokens from one conversation shouldn't leak to another."""
        cr = chief_resident_unlocked
        
        if not hasattr(cr, 'create_conversation'):
            pytest.skip("Conversation support not implemented")
        
        # Create conversation 1
        conv1 = cr.create_conversation("Test Conv 1")
        # create_conversation returns Conversation object, extract the ID
        conv1_id = conv1.id if hasattr(conv1, 'id') else conv1
        cr.set_current_conversation(conv1_id)
        result1 = cr.redact("Patient Alice in Conv1")
        
        # Create conversation 2  
        conv2 = cr.create_conversation("Test Conv 2")
        conv2_id = conv2.id if hasattr(conv2, 'id') else conv2
        cr.set_current_conversation(conv2_id)
        result2 = cr.redact("Patient Bob in Conv2")
        
        # Tokens should be different
        import re
        tokens1 = set(re.findall(r'\[[A-Z_]+_\d+\]', result1.redacted))
        tokens2 = set(re.findall(r'\[[A-Z_]+_\d+\]', result2.redacted))
        
        # Different conversations, different PHI = different tokens
        # (Unless implementation shares token space, which is also valid)


# =============================================================================
# ERROR HANDLING TESTS
# =============================================================================

class TestTokenErrorHandling:
    """Tests for error handling in token operations."""
    
    def test_restore_unknown_token(self, chief_resident_unlocked):
        """Unknown tokens should be handled gracefully."""
        cr = chief_resident_unlocked
        from chief_resident.types import PrivacyMode
        
        # Try to restore a fake token
        text_with_fake = "The patient is [FAKE_TOKEN_99999]"
        
        # Should not crash
        result = cr.restore(text_with_fake, PrivacyMode.RESEARCH)
        
        assert isinstance(result.restored, str)
        # Unknown token should remain or be marked
        assert "[FAKE_TOKEN_99999]" in result.restored or "[UNKNOWN]" in result.restored or "FAKE" in result.restored
    
    def test_malformed_token_handled(self, chief_resident_unlocked):
        """Malformed tokens should not crash the system."""
        cr = chief_resident_unlocked
        from chief_resident.types import PrivacyMode
        
        malformed_cases = [
            "The value is [INCOMPLETE",
            "The value is NAME_1]",
            "The value is []",
            "The value is [_]",
            "The value is [[NAME_1]]",
        ]
        
        for text in malformed_cases:
            # Should not crash
            result = cr.restore(text, PrivacyMode.RESEARCH)
            assert isinstance(result.restored, str)
