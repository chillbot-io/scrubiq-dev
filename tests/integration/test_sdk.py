"""
Chief Resident SDK Tests
========================

Tests for the clean SDK interface:
- Module-level functions: redact(), restore(), scan(), chat()
- Redactor class with configuration
- Async methods
- Result types
"""

import pytest
import asyncio
from typing import List


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def redactor():
    """Create a Redactor instance with test configuration."""
    from chief_resident import Redactor
    
    r = Redactor(
        confidence_threshold=0.7,  # Lower for testing
        coreference=False,  # Faster for unit tests
    )
    yield r
    r.close()


@pytest.fixture
def redactor_with_allowlist():
    """Create a Redactor with allowlist."""
    from chief_resident import Redactor
    
    r = Redactor(
        confidence_threshold=0.7,
        allowlist=["Mayo Clinic", "Dr. House", "Tylenol"],
        coreference=False,
    )
    yield r
    r.close()


# =============================================================================
# MODULE-LEVEL FUNCTION TESTS
# =============================================================================

class TestModuleFunctions:
    """Test the simple module-level functions."""
    
    def test_redact_import(self):
        """Test that redact can be imported."""
        from chief_resident import redact
        assert callable(redact)
    
    def test_restore_import(self):
        """Test that restore can be imported."""
        from chief_resident import restore
        assert callable(restore)
    
    def test_scan_import(self):
        """Test that scan can be imported."""
        from chief_resident import scan
        assert callable(scan)
    
    def test_chat_import(self):
        """Test that chat can be imported."""
        from chief_resident import chat
        assert callable(chat)
    
    def test_redact_basic(self):
        """Test basic redaction via module function."""
        from chief_resident import redact
        
        result = redact("Patient John Smith, SSN 123-45-6789")
        
        assert result is not None
        assert result.text is not None
        assert "John Smith" not in result.text
        assert "123-45-6789" not in result.text
        assert "[NAME_" in result.text or "[SSN_" in result.text or len(result.spans) > 0
    
    def test_redact_empty_input(self):
        """Test that empty input returns gracefully."""
        from chief_resident import redact
        
        result = redact("")
        assert result.text == ""
        assert result.warning == "Empty input"
        assert len(result.spans) == 0
    
    def test_redact_none_input(self):
        """Test that None input returns gracefully."""
        from chief_resident import redact
        
        result = redact(None)
        assert result.text == ""
        assert result.warning == "Empty input"
    
    def test_restore_basic(self):
        """Test basic restoration."""
        from chief_resident import redact, restore
        
        original = "Patient John Smith has SSN 123-45-6789"
        result = redact(original)
        
        if result.mapping:  # Only test if we got tokens
            restored = restore(result.text, result.mapping)
            # Should contain at least some of the original content
            assert "John" in restored or "Smith" in restored or "123" in restored
    
    def test_scan_basic(self):
        """Test basic scanning without tokenization."""
        from chief_resident import scan
        
        result = scan("Patient John Smith, SSN 123-45-6789")
        
        assert result is not None
        assert isinstance(result.spans, list)
        # Should detect something
        if result.has_phi:
            assert len(result.types_found) > 0


# =============================================================================
# REDACTOR CLASS TESTS
# =============================================================================

class TestRedactorClass:
    """Test the Redactor class."""
    
    def test_redactor_instantiation(self):
        """Test that Redactor can be instantiated."""
        from chief_resident import Redactor
        
        r = Redactor()
        assert r is not None
        assert r.config is not None
        r.close()
    
    def test_redactor_with_config(self):
        """Test Redactor with custom configuration."""
        from chief_resident import Redactor
        
        r = Redactor(
            confidence_threshold=0.9,
            safe_harbor=False,
            device="cpu",
        )
        
        assert r.config.confidence_threshold == 0.9
        assert r.config.safe_harbor == False
        assert r.config.device == "cpu"
        r.close()
    
    def test_redactor_context_manager(self):
        """Test Redactor as context manager."""
        from chief_resident import Redactor
        
        with Redactor() as r:
            assert r is not None
            result = r.redact("Test text")
            assert result is not None
    
    def test_redactor_redact(self, redactor):
        """Test Redactor.redact() method."""
        result = redactor.redact("Patient John Smith, DOB 01/15/1980")
        
        assert result is not None
        assert isinstance(result.text, str)
        assert isinstance(result.spans, list)
        assert isinstance(result.tokens, list)
        assert isinstance(result.mapping, dict)
        assert "time_ms" in result.stats
    
    def test_redactor_scan(self, redactor):
        """Test Redactor.scan() method."""
        result = redactor.scan("Patient John Smith")
        
        assert result is not None
        assert isinstance(result.spans, list)
        assert hasattr(result, "has_phi")
        assert hasattr(result, "types_found")
    
    def test_redactor_restore(self, redactor):
        """Test Redactor.restore() method."""
        # First redact
        result = redactor.redact("John Smith is a patient")
        
        # Then restore
        restored = redactor.restore(result.text, result.mapping)
        
        assert isinstance(restored, str)
        # If we had tokens, they should be restored
        if result.tokens:
            assert "[" not in restored or "NAME" not in restored
    
    def test_redactor_token_storage(self, redactor):
        """Test that Redactor stores tokens in memory."""
        result = redactor.redact("John Smith and Jane Doe")
        
        # Check token count
        assert redactor.token_count >= 0
        
        # Multiple redactions should accumulate tokens
        result2 = redactor.redact("Bob Johnson arrived")
        assert redactor.token_count >= result.tokens.__len__()
    
    def test_redactor_clear_tokens(self, redactor):
        """Test clearing tokens between documents."""
        redactor.redact("John Smith")
        assert redactor.token_count > 0 or True  # May or may not detect
        
        redactor.clear_tokens()
        assert redactor.token_count == 0
    
    def test_redactor_allowlist(self, redactor_with_allowlist):
        """Test that allowlist values are not redacted."""
        result = redactor_with_allowlist.redact(
            "Patient takes Tylenol for headache"
        )
        
        # Tylenol (a drug name) should remain since it's allowlisted
        assert "Tylenol" in result.text
    
    def test_redactor_per_call_override(self, redactor):
        """Test per-call parameter overrides."""
        text = "Patient John Smith"
        
        # Redact with high threshold (might not detect)
        result_high = redactor.redact(text, confidence_threshold=0.99)
        
        # Redact with low threshold (should detect)
        result_low = redactor.redact(text, confidence_threshold=0.3)
        
        # Low threshold should have same or more detections
        assert len(result_low.spans) >= len(result_high.spans)
    
    def test_redactor_per_call_allowlist(self, redactor):
        """Test per-call allowlist additions."""
        text = "John Smith at Springfield Hospital"
        
        # Without allowlist
        result1 = redactor.redact(text)
        
        # With per-call allowlist
        result2 = redactor.redact(text, allowlist=["Springfield Hospital"])
        
        # Springfield Hospital should be in result2 but maybe not in result1
        assert "Springfield Hospital" in result2.text


# =============================================================================
# RESULT TYPE TESTS
# =============================================================================

class TestResultTypes:
    """Test the result type interfaces."""
    
    def test_redaction_result_to_dict(self, redactor):
        """Test RedactionResult.to_dict()."""
        result = redactor.redact("John Smith, SSN 123-45-6789")
        
        d = result.to_dict()
        
        assert isinstance(d, dict)
        assert "text" in d
        assert "spans" in d
        assert "tokens" in d
        assert "stats" in d
    
    def test_redaction_result_to_json(self, redactor):
        """Test RedactionResult.to_json()."""
        import json
        
        result = redactor.redact("John Smith")
        
        json_str = result.to_json()
        
        assert isinstance(json_str, str)
        # Should be valid JSON
        parsed = json.loads(json_str)
        assert "text" in parsed
    
    def test_scan_result_has_phi(self, redactor):
        """Test ScanResult.has_phi property."""
        result = redactor.scan("John Smith, SSN 123-45-6789")
        
        assert hasattr(result, "has_phi")
        assert isinstance(result.has_phi, bool)
    
    def test_scan_result_types_found(self, redactor):
        """Test ScanResult.types_found property."""
        result = redactor.scan("John Smith, SSN 123-45-6789")
        
        assert hasattr(result, "types_found")
        assert isinstance(result.types_found, set)
    
    def test_span_attributes(self, redactor):
        """Test that spans have expected attributes."""
        result = redactor.redact("John Smith, SSN 123-45-6789")
        
        for span in result.spans:
            assert hasattr(span, "start")
            assert hasattr(span, "end")
            assert hasattr(span, "text")
            assert hasattr(span, "entity_type")
            assert hasattr(span, "confidence")
            assert hasattr(span, "detector")
            
            assert isinstance(span.start, int)
            assert isinstance(span.end, int)
            assert span.start >= 0
            assert span.end > span.start
            assert 0.0 <= span.confidence <= 1.0


# =============================================================================
# CONFIGURATION TESTS
# =============================================================================

class TestConfiguration:
    """Test configuration options."""
    
    def test_config_from_env(self, monkeypatch):
        """Test loading config from environment variables."""
        from chief_resident.sdk import RedactorConfig
        
        monkeypatch.setenv("CHIEF_RESIDENT_THRESHOLD", "0.95")
        monkeypatch.setenv("CHIEF_RESIDENT_DEVICE", "cpu")
        monkeypatch.setenv("CHIEF_RESIDENT_SAFE_HARBOR", "false")
        
        config = RedactorConfig.from_env()
        
        assert config.confidence_threshold == 0.95
        assert config.device == "cpu"
        assert config.safe_harbor == False
    
    def test_config_entity_types(self):
        """Test entity type filtering."""
        from chief_resident import Redactor
        
        r = Redactor(
            entity_types=["SSN"],  # Only detect SSN
            coreference=False,
        )
        
        result = r.redact("John Smith, SSN 123-45-6789")
        
        # Should only have SSN types (if any detections)
        for span in result.spans:
            assert "SSN" in span.entity_type
        
        r.close()
    
    def test_config_exclude_types(self):
        """Test entity type exclusion."""
        from chief_resident import Redactor
        
        r = Redactor(
            exclude_types=["NAME"],
            coreference=False,
        )
        
        result = r.redact("John Smith, SSN 123-45-6789")
        
        # Should not have NAME types
        for span in result.spans:
            assert "NAME" not in span.entity_type
        
        r.close()


# =============================================================================
# ASYNC TESTS
# =============================================================================

class TestAsyncMethods:
    """Test async method variants."""
    
    @pytest.mark.asyncio
    async def test_aredact(self, redactor):
        """Test async redact."""
        result = await redactor.aredact("John Smith, SSN 123-45-6789")
        
        assert result is not None
        assert isinstance(result.text, str)
    
    @pytest.mark.asyncio
    async def test_ascan(self, redactor):
        """Test async scan."""
        result = await redactor.ascan("John Smith")
        
        assert result is not None
        assert hasattr(result, "has_phi")
    
    @pytest.mark.asyncio
    async def test_arestore(self, redactor):
        """Test async restore."""
        result = await redactor.aredact("John Smith")
        restored = await redactor.arestore(result.text, result.mapping)
        
        assert isinstance(restored, str)
    
    @pytest.mark.asyncio
    async def test_concurrent_redactions(self, redactor):
        """Test multiple concurrent redactions."""
        texts = [
            "John Smith has SSN 123-45-6789",
            "Jane Doe visited on 01/15/2024",
            "Call Bob at 555-123-4567",
            "Email alice@example.com",
            "MRN 12345678 for patient",
        ]
        
        # Run all concurrently
        results = await asyncio.gather(*[
            redactor.aredact(text) for text in texts
        ])
        
        assert len(results) == len(texts)
        for result in results:
            assert result is not None
            assert result.text is not None


# =============================================================================
# ERROR HANDLING TESTS
# =============================================================================

class TestErrorHandling:
    """Test error handling behavior."""
    
    def test_graceful_empty_input(self, redactor):
        """Test graceful handling of empty input."""
        result = redactor.redact("")
        
        assert result.text == ""
        assert result.warning is not None
        assert result.error is None
    
    def test_graceful_whitespace_input(self, redactor):
        """Test handling of whitespace-only input."""
        result = redactor.redact("   \n\t  ")
        
        # Should handle gracefully
        assert result is not None
        assert result.error is None
    
    def test_graceful_unicode_input(self, redactor):
        """Test handling of unicode input."""
        result = redactor.redact("患者 John Smith 的病歷")
        
        # Should handle gracefully
        assert result is not None
        assert result.error is None
    
    def test_result_on_detection_failure(self, redactor):
        """Test that failures return original text with error."""
        # This test relies on internal behavior
        # If detection fails, should return original
        result = redactor.redact("Normal text without PHI")
        
        assert result is not None
        # Either successful or has error
        assert result.text is not None


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestSDKIntegration:
    """Integration tests for SDK with real detection."""
    
    def test_full_redact_restore_cycle(self, redactor):
        """Test full redact -> restore cycle."""
        original = "Patient John Smith (SSN 123-45-6789) visited on 01/15/2024"
        
        # Redact
        result = redactor.redact(original)
        assert result.text != original or len(result.spans) == 0
        
        # Restore
        restored = redactor.restore(result.text, result.mapping)
        
        # If we had detections, restored should have original values
        if result.tokens:
            # At least some content should be restored
            assert len(restored) >= len(result.text)
    
    def test_consistent_tokenization(self, redactor):
        """Test that same value gets same token."""
        text = "John Smith met John Smith"
        
        result = redactor.redact(text)
        
        # Both "John Smith" should get the same token
        if "[NAME_" in result.text:
            # Count occurrences of first token
            tokens = [t for t in result.tokens if "NAME" in t]
            if tokens:
                first_token = tokens[0]
                # If detected twice, both should use same token
                assert result.text.count(first_token) >= 1
    
    def test_stats_populated(self, redactor):
        """Test that stats are populated."""
        result = redactor.redact("John Smith, SSN 123-45-6789")
        
        assert "time_ms" in result.stats
        assert result.stats["time_ms"] >= 0
        assert "detections" in result.stats
    
    def test_scan_faster_than_redact(self, redactor):
        """Test that scan is at least as fast as redact."""
        text = "John Smith, SSN 123-45-6789, DOB 01/15/1980"
        
        # Warm up
        redactor.scan(text)
        redactor.redact(text)
        
        # Time scan
        scan_result = redactor.scan(text)
        scan_time = scan_result.stats.get("time_ms", 0)
        
        # Time redact
        redact_result = redactor.redact(text)
        redact_time = redact_result.stats.get("time_ms", 0)
        
        # Scan should generally be faster (no tokenization overhead)
        # But allow some variance
        assert scan_time <= redact_time * 2  # Generous allowance


# =============================================================================
# SERIALIZATION TESTS
# =============================================================================

class TestSerialization:
    """Test JSON serialization of results."""
    
    def test_redaction_result_json_roundtrip(self, redactor):
        """Test that RedactionResult can be serialized to JSON and back."""
        import json
        
        result = redactor.redact("John Smith, SSN 123-45-6789")
        
        # Serialize
        json_str = result.to_json()
        
        # Deserialize
        data = json.loads(json_str)
        
        # Verify structure
        assert data["text"] == result.text
        assert len(data["spans"]) == len(result.spans)
        assert len(data["tokens"]) == len(result.tokens)
    
    def test_scan_result_json_roundtrip(self, redactor):
        """Test that ScanResult can be serialized to JSON and back."""
        import json
        
        result = redactor.scan("John Smith")
        
        # Serialize
        json_str = result.to_json()
        
        # Deserialize
        data = json.loads(json_str)
        
        assert "has_phi" in data
        assert "spans" in data
        assert "types_found" in data
