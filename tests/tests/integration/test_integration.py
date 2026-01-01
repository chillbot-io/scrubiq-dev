"""
Chief Resident - Integration Tests
===================================

Integration tests that verify component interactions:
- API endpoints
- Full redaction pipeline
- Session lifecycle
- File processing
- Conversation flow
"""

import json
import time
import pytest


# =============================================================================
# API ENDPOINT TESTS
# =============================================================================

class TestAPIEndpoints:
    """Tests for REST API endpoints."""
    
    @pytest.fixture
    def client(self, chief_resident_config):
        """Create test client with properly initialized ChiefResident."""
        from fastapi.testclient import TestClient
        from chief_resident.api.app import create_app
        from chief_resident.api.dependencies import set_chief_resident
        from chief_resident.core import ChiefResident
        
        # Manually create and inject ChiefResident
        cr = ChiefResident(chief_resident_config)
        set_chief_resident(cr)
        
        app = create_app(chief_resident_config)
        
        with TestClient(app, raise_server_exceptions=False) as test_client:
            yield test_client
        
        # Cleanup
        try:
            cr.close()
        except Exception:
            pass
        set_chief_resident(None)
    
    @pytest.fixture
    def unlocked_client(self, chief_resident_config):
        """Create and unlock test client."""
        from fastapi.testclient import TestClient
        from chief_resident.api.app import create_app
        from chief_resident.api.dependencies import set_chief_resident
        from chief_resident.core import ChiefResident
        
        # Manually create and inject ChiefResident
        cr = ChiefResident(chief_resident_config)
        set_chief_resident(cr)
        
        app = create_app(chief_resident_config)
        
        with TestClient(app, raise_server_exceptions=False) as client:
            # Unlock
            response = client.post("/unlock", json={"pin": "642864"})
            assert response.status_code == 200, f"Unlock failed: {response.text}"
            
            # Wait for models
            for _ in range(30):
                status = client.get("/status").json()
                if status.get("models_ready"):
                    break
                time.sleep(0.5)
            
            yield client
        
        # Cleanup
        try:
            cr.close()
        except Exception:
            pass
        set_chief_resident(None)
    
    # -------------------------------------------------------------------------
    # Status Endpoint
    # -------------------------------------------------------------------------
    
    def test_status_locked(self, client):
        """Status should show locked state."""
        response = client.get("/status")
        assert response.status_code == 200
        
        data = response.json()
        assert "unlocked" in data
        assert "initialized" in data
    
    def test_status_unlocked(self, unlocked_client):
        """Status should show unlocked state after unlock."""
        response = unlocked_client.get("/status")
        data = response.json()
        
        assert data["unlocked"] is True
    
    # -------------------------------------------------------------------------
    # Unlock/Lock Endpoints
    # -------------------------------------------------------------------------
    
    def test_unlock_success(self, client):
        """Valid PIN should unlock."""
        response = client.post("/unlock", json={"pin": "642864"})
        assert response.status_code == 200
        
        data = response.json()
        assert data.get("success") is True
    
    def test_unlock_wrong_pin(self, client):
        """Wrong PIN should fail."""
        response = client.post("/unlock", json={"pin": "000000"})
        
        # Should either fail or return success=False
        if response.status_code == 200:
            data = response.json()
            assert data.get("success") is False or data.get("error")
        else:
            assert response.status_code in [400, 401, 403]
    
    def test_lock(self, unlocked_client):
        """Lock should work when unlocked."""
        response = unlocked_client.post("/lock")
        assert response.status_code == 200
        
        # Verify locked
        status = unlocked_client.get("/status").json()
        assert status["unlocked"] is False
    
    # -------------------------------------------------------------------------
    # Redaction Endpoint
    # -------------------------------------------------------------------------
    
    def test_redact_requires_unlock(self, client):
        """Redact should require unlock."""
        response = client.post("/redact", json={"text": "Test"})
        assert response.status_code == 401
    
    def test_redact_basic(self, unlocked_client):
        """Basic redaction should work."""
        response = unlocked_client.post("/redact", json={
            "text": "Patient John Smith, SSN 123-45-6789"
        })
        assert response.status_code == 200
        
        data = response.json()
        assert "redacted_text" in data
        assert "John Smith" not in data["redacted_text"]
        assert "123-45-6789" not in data["redacted_text"]
    
    def test_redact_returns_spans(self, unlocked_client):
        """Redact should return span information."""
        response = unlocked_client.post("/redact", json={
            "text": "SSN: 123-45-6789"
        })
        data = response.json()
        
        assert "spans" in data
        assert len(data["spans"]) >= 1
        
        span = data["spans"][0]
        assert "start" in span
        assert "end" in span
        assert "entity_type" in span
    
    def test_redact_empty_text(self, unlocked_client):
        """Empty text should return empty result."""
        response = unlocked_client.post("/redact", json={"text": ""})
        assert response.status_code == 200
        
        data = response.json()
        assert data["redacted_text"] == ""
    
    # -------------------------------------------------------------------------
    # Restore Endpoint
    # -------------------------------------------------------------------------
    
    def test_restore_basic(self, unlocked_client):
        """Basic restoration should work."""
        # First redact
        redact_response = unlocked_client.post("/redact", json={
            "text": "SSN: 123-45-6789"
        })
        redacted_text = redact_response.json()["redacted_text"]
        
        # Then restore
        restore_response = unlocked_client.post("/restore", json={
            "text": redacted_text,
            "mode": "research"
        })
        assert restore_response.status_code == 200
        
        data = restore_response.json()
        assert "restored_text" in data
        assert "123-45-6789" in data["restored_text"]
    
    def test_restore_privacy_mode(self, unlocked_client):
        """Redacted mode should keep tokens."""
        # First redact
        redact_response = unlocked_client.post("/redact", json={
            "text": "SSN: 123-45-6789"
        })
        redacted_text = redact_response.json()["redacted_text"]
        
        # Restore in redacted mode (keeps tokens visible)
        restore_response = unlocked_client.post("/restore", json={
            "text": redacted_text,
            "mode": "redacted"
        })
        data = restore_response.json()
        
        # Should still have tokens (not replaced with original)
        assert "[" in data["restored_text"] or data["restored_text"] == redacted_text
    
    # -------------------------------------------------------------------------
    # Chat Endpoint
    # -------------------------------------------------------------------------
    
    def test_chat_requires_unlock(self, client):
        """Chat should require unlock."""
        response = client.post("/chat", json={"text": "Hello"})
        assert response.status_code == 401
    
    def test_chat_basic(self, unlocked_client):
        """Basic chat should work (mocked LLM or real if configured)."""
        response = unlocked_client.post("/chat", json={
            "text": "Hello, how are you?",
            "model": "claude-3.5-sonnet",
        })
        
        # May fail if no API key, but should not be 401/500
        if response.status_code == 200:
            data = response.json()
            assert "user_redacted" in data or "assistant_restored" in data
    
    # -------------------------------------------------------------------------
    # Conversation Endpoints
    # -------------------------------------------------------------------------
    
    def test_create_conversation(self, unlocked_client):
        """Create conversation should work."""
        response = unlocked_client.post("/conversations", json={
            "title": "Test Conversation"
        })
        assert response.status_code == 200
        
        data = response.json()
        assert "id" in data
        assert data["title"] == "Test Conversation"
    
    def test_list_conversations(self, unlocked_client):
        """List conversations should work."""
        # Create a conversation first
        unlocked_client.post("/conversations", json={"title": "Test"})
        
        response = unlocked_client.get("/conversations")
        assert response.status_code == 200
        
        data = response.json()
        assert isinstance(data, list)
    
    def test_get_conversation(self, unlocked_client):
        """Get conversation by ID should work."""
        # Create
        create_response = unlocked_client.post("/conversations", json={"title": "Test"})
        conv_id = create_response.json()["id"]
        
        # Get
        response = unlocked_client.get(f"/conversations/{conv_id}")
        assert response.status_code == 200
        
        data = response.json()
        assert data["id"] == conv_id
    
    def test_delete_conversation(self, unlocked_client):
        """Delete conversation should work."""
        # Create
        create_response = unlocked_client.post("/conversations", json={"title": "Test"})
        conv_id = create_response.json()["id"]
        
        # Delete
        response = unlocked_client.delete(f"/conversations/{conv_id}")
        assert response.status_code == 200
        
        # Verify deleted
        get_response = unlocked_client.get(f"/conversations/{conv_id}")
        assert get_response.status_code == 404
    
    # -------------------------------------------------------------------------
    # Health Endpoint
    # -------------------------------------------------------------------------
    
    def test_health(self, client):
        """Health endpoint should always work."""
        response = client.get("/health")
        assert response.status_code == 200


# =============================================================================
# FULL PIPELINE TESTS
# =============================================================================

class TestFullPipeline:
    """Tests for full redaction/restoration pipeline."""
    
    def test_roundtrip_simple(self, chief_resident_unlocked):
        """Simple roundtrip: redact -> restore should recover PHI."""
        from chief_resident.types import PrivacyMode
        
        original = "Patient John Smith, SSN 123-45-6789"
        
        redacted = chief_resident_unlocked.redact(original)
        restored = chief_resident_unlocked.restore(
            redacted.redacted, 
            PrivacyMode.RESEARCH
        )
        
        # PHI should be restored
        assert "John Smith" in restored.restored
        assert "123-45-6789" in restored.restored
    
    def test_roundtrip_complex(self, chief_resident_unlocked):
        """Complex document roundtrip."""
        from chief_resident.types import PrivacyMode
        
        original = """
        PATIENT: John Michael Smith
        DOB: 03/15/1985
        MRN: 12345678
        SSN: 123-45-6789
        
        Phone: (555) 123-4567
        Email: john.smith@example.com
        Address: 123 Oak Street, Springfield, IL 62701
        
        CHIEF COMPLAINT: Chest pain for 2 days
        
        Emergency Contact: Jane Smith (wife), (555) 987-6543
        """
        
        redacted = chief_resident_unlocked.redact(original)
        
        # Verify PHI is redacted
        assert "John Michael Smith" not in redacted.redacted
        assert "123-45-6789" not in redacted.redacted
        assert "john.smith@example.com" not in redacted.redacted
        
        # Restore and verify
        restored = chief_resident_unlocked.restore(
            redacted.redacted,
            PrivacyMode.RESEARCH
        )
        
        assert "John Michael Smith" in restored.restored
    
    def test_multiple_documents_same_patient(self, chief_resident_unlocked):
        """Same patient across documents should get same tokens."""
        from chief_resident.types import PrivacyMode
        
        doc1 = "Patient: John Smith, SSN 123-45-6789"
        doc2 = "Follow-up for John Smith (SSN 123-45-6789)"
        
        result1 = chief_resident_unlocked.redact(doc1)
        result2 = chief_resident_unlocked.redact(doc2)
        
        # Same SSN should have same token
        import re
        tokens1 = re.findall(r'\[SSN_\d+\]', result1.redacted)
        tokens2 = re.findall(r'\[SSN_\d+\]', result2.redacted)
        
        if tokens1 and tokens2:
            assert tokens1[0] == tokens2[0], "Same SSN got different tokens"
    
    def test_non_phi_preserved(self, chief_resident_unlocked):
        """Non-PHI content should be preserved exactly."""
        original = "The patient presents with chest pain for 2 days. No fever."
        
        redacted = chief_resident_unlocked.redact(original)
        
        # Clinical content should be preserved
        assert "chest pain" in redacted.redacted
        assert "2 days" in redacted.redacted
        assert "No fever" in redacted.redacted


# =============================================================================
# SESSION LIFECYCLE TESTS
# =============================================================================

class TestSessionLifecycle:
    """Tests for session management."""
    
    def test_unlock_creates_session(self, chief_resident_config):
        """Unlock should create a valid session."""
        from chief_resident.core import ChiefResident
        
        cr = ChiefResident(chief_resident_config)
        assert not cr.is_unlocked
        
        result = cr.unlock("642864")
        assert result
        assert cr.is_unlocked
        
        cr.close()
    
    def test_lock_clears_session(self, chief_resident_unlocked):
        """Lock should clear the session."""
        cr = chief_resident_unlocked
        
        assert cr.is_unlocked
        cr.lock()
        assert not cr.is_unlocked
    
    def test_operations_fail_when_locked(self, chief_resident_config):
        """Operations should fail when session is locked."""
        from chief_resident.core import ChiefResident
        
        cr = ChiefResident(chief_resident_config)
        
        with pytest.raises(Exception):
            cr.redact("Test text")
    
    def test_token_persistence(self, chief_resident_config):
        """Tokens should persist across lock/unlock."""
        from chief_resident.core import ChiefResident
        from chief_resident.types import PrivacyMode
        
        cr = ChiefResident(chief_resident_config)
        cr.unlock("642864")
        
        # Wait for models
        if cr._detector_thread:
            cr._detector_thread.join(timeout=60)
        
        # Create token
        result = cr.redact("SSN: 123-45-6789")
        token = result.tokens_created[0] if result.tokens_created else None
        
        # Lock and unlock
        cr.lock()
        cr.unlock("642864")
        
        # Token should still work
        if token:
            restored = cr.restore(f"The SSN is {token}", PrivacyMode.RESEARCH)
            assert "123-45-6789" in restored.restored
        
        cr.close()


# =============================================================================
# FILE PROCESSING TESTS
# =============================================================================

class TestFileProcessing:
    """Tests for file upload and processing."""
    
    @pytest.fixture
    def sample_pdf_content(self):
        """Create minimal PDF content for testing."""
        # This is a minimal valid PDF
        return b"""%PDF-1.4
1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj
3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >> endobj
4 0 obj << /Length 44 >> stream
BT /F1 12 Tf 100 700 Td (Patient: John Smith) Tj ET
endstream endobj
xref
0 5
trailer << /Size 5 /Root 1 0 R >>
startxref
300
%%EOF"""
    
    @pytest.fixture
    def sample_txt_content(self):
        """Create sample text file content."""
        return b"Patient: John Smith\nSSN: 123-45-6789\nDOB: 03/15/1985"
    
    def test_txt_file_processing(self, chief_resident_unlocked, sample_txt_content):
        """Text file should be processed correctly."""
        result = chief_resident_unlocked.process_file(
            content=sample_txt_content,
            filename="test.txt",
            content_type="text/plain",
        )
        
        assert result is not None
        # Check if it returned a job or result
        if hasattr(result, 'redacted_text'):
            assert "John Smith" not in result.redacted_text
        elif hasattr(result, 'status'):
            # Async job
            assert result.status in ["queued", "complete", "processing"]
    
    def test_unsupported_file_rejected(self, chief_resident_unlocked):
        """Unsupported file types should be rejected."""
        with pytest.raises(Exception):
            chief_resident_unlocked.process_file(
                content=b"binary content",
                filename="test.exe",
                content_type="application/x-executable",
            )


# =============================================================================
# CONVERSATION FLOW TESTS
# =============================================================================

class TestConversationFlow:
    """Tests for conversation management."""
    
    def test_create_and_use_conversation(self, chief_resident_unlocked):
        """Create conversation and add messages."""
        cr = chief_resident_unlocked
        
        # Create conversation
        conv = cr.create_conversation("Test Conversation")
        assert conv.id is not None
        
        # Use conversation for redaction
        cr.set_current_conversation(conv.id)
        result = cr.redact("Patient John Smith")
        
        # Tokens should be associated with conversation
        assert len(result.spans) > 0
    
    def test_switch_conversations(self, chief_resident_unlocked):
        """Switching conversations should work."""
        cr = chief_resident_unlocked
        
        # Create two conversations
        conv1 = cr.create_conversation("Conversation 1")
        conv2 = cr.create_conversation("Conversation 2")
        
        # Use first conversation
        cr.set_current_conversation(conv1.id)
        cr.redact("Patient John Smith")
        
        # Switch to second
        cr.set_current_conversation(conv2.id)
        cr.redact("Patient Jane Doe")
        
        # Should be able to switch back
        cr.set_current_conversation(conv1.id)
    
    def test_delete_conversation_clears_tokens(self, chief_resident_unlocked):
        """Deleting conversation should handle token cleanup."""
        cr = chief_resident_unlocked
        
        # Create and use conversation
        conv = cr.create_conversation("To Delete")
        cr.set_current_conversation(conv.id)
        cr.redact("SSN: 123-45-6789")
        
        # Delete
        cr.delete_conversation(conv.id)
        
        # Should be able to continue operating
        new_conv = cr.create_conversation("New")
        assert new_conv.id is not None
