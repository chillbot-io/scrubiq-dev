"""
SDK Tests - Tests for the public API that developers will pip install (HARDENED).

This is the highest priority test file for HN launch since it covers
what developers will actually use:
    from chief_resident import redact, restore, scan, chat
    from chief_resident import Redactor, RedactionResult, ScanResult, ChatResult

CRITICAL ADDITIONS from original:
- chat() function and ChatResult tests
- Async methods (aredact, arestore, ascan, achat)
- Context manager and resource cleanup
- clear_tokens(), token_count, close()
- allowlist_file, patterns, thresholds parameters
- Error and warning result handling
- Public API exports validation
"""

import pytest
import os
import asyncio
import tempfile
from typing import Dict, List
from unittest.mock import MagicMock, patch
import json

# Import the public API
from chief_resident import (
    redact,
    restore,
    scan,
    chat,
    Redactor,
    RedactionResult,
    ScanResult,
    ChatResult,
    Span,
    RedactorConfig,
)
from chief_resident.sdk import (
    _env_bool,
    _env_float,
    _env_int,
    _env_list,
    __all__ as SDK_EXPORTS,
)


# =============================================================================
# PUBLIC API EXPORTS TEST
# =============================================================================

class TestPublicAPIExports:
    """Verify all public API exports are available."""
    
    def test_sdk_all_exports_defined(self):
        """SDK __all__ should define expected exports."""
        # Core public API that must be present
        required_exports = {
            "Redactor",
            "RedactorConfig",
            "RedactionResult",
            "ScanResult",
            "ChatResult",
            "redact",
            "restore",
            "scan",
            "chat",
        }

        # Full expected exports (SDK may export these additional items)
        expected = {
            "Redactor",
            "RedactorConfig",
            "RedactionResult",
            "ScanResult",
            "ChatResult",
            "FileResult",
            "Entity",
            "ReviewItem",
            "redact",
            "restore",
            "scan",
            "chat",
            "preload",
            "preload_async",
            "ConversationsInterface",
            "ReviewInterface",
            "MemoryInterface",
            "AuditInterface",
        }

        # Verify required exports are present
        missing_required = required_exports - set(SDK_EXPORTS)
        assert not missing_required, f"Missing required exports: {missing_required}"

        # Verify exports match expected set
        assert set(SDK_EXPORTS) == expected, (
            f"Missing exports: {expected - set(SDK_EXPORTS)}, "
            f"Extra exports: {set(SDK_EXPORTS) - expected}"
        )
    
    def test_imports_work(self):
        """All exports should be importable."""
        # These imports should not raise
        from chief_resident import redact
        from chief_resident import restore
        from chief_resident import scan
        from chief_resident import chat
        from chief_resident import Redactor
        from chief_resident import RedactionResult
        from chief_resident import ScanResult
        from chief_resident import ChatResult
        from chief_resident import Span
        from chief_resident import RedactorConfig
        
        # All should be defined
        assert callable(redact)
        assert callable(restore)
        assert callable(scan)
        assert callable(chat)
        assert Redactor is not None
        assert RedactionResult is not None
        assert ScanResult is not None
        assert ChatResult is not None
        assert Span is not None
        assert RedactorConfig is not None


# =============================================================================
# MODULE-LEVEL FUNCTION TESTS (Simple API)
# =============================================================================

@pytest.fixture(autouse=True, scope="module")
def ensure_models_ready_for_sdk():
    """
    HARDCORE: Ensure models are loaded before running SDK detection tests.

    Tests FAIL if models aren't ready - no degraded mode allowed.
    This runs once at the start of the test_sdk module.
    """
    from chief_resident.core import ChiefResident

    # Wait for preloading to complete (session-level fixture should have started this)
    if ChiefResident._preload_started:
        loaded = ChiefResident.wait_for_preload(timeout=180.0)
        assert loaded, "Model preloading failed or timed out after 180s"
        assert ChiefResident._preloaded_detectors is not None, \
            "Preloaded detectors are None - models failed to load"
    else:
        pytest.fail("Model preloading was never started - check conftest.py")

    yield


class TestRedactFunction:
    """Test the top-level redact() function."""
    
    def test_basic_redaction(self):
        """Simple name should be redacted."""
        result = redact("Patient John Smith was seen today.")
        
        assert isinstance(result, RedactionResult)
        assert "John Smith" not in result.text
        assert "[" in result.text and "]" in result.text
        assert len(result.spans) >= 1
    
    def test_ssn_redaction(self):
        """SSN should be detected and redacted."""
        result = redact("SSN: 123-45-6789")
        
        assert "123-45-6789" not in result.text
        assert "[" in result.text and "]" in result.text
        ssn_spans = [s for s in result.spans if "SSN" in s.entity_type.upper()]
        assert len(ssn_spans) >= 1
    
    def test_email_redaction(self):
        """Email should be detected."""
        result = redact("Contact: john.smith@example.com")
        
        assert "john.smith@example.com" not in result.text
    
    def test_phone_redaction(self):
        """Phone number should be detected."""
        result = redact("Call me at 555-123-4567")
        
        assert "555-123-4567" not in result.text
    
    def test_empty_input(self):
        """Empty string should return empty result."""
        result = redact("")
        
        assert result.text == ""
        assert len(result.spans) == 0
        assert len(result.tokens) == 0
        # May or may not have warning for empty input
    
    def test_none_input_handled(self):
        """None input should be handled gracefully - either raise or return empty."""
        raised_expected = False
        returned_empty = False
        returned_error = False
        
        try:
            result = redact(None)  # type: ignore
            # If no exception, verify result is sensible
            if result.text == "" and len(result.spans) == 0:
                returned_empty = True
            elif result.error is not None:
                returned_error = True
                # If error set, text should also be empty or indicate error
                assert result.text == "" or "error" in result.text.lower(), (
                    f"Error set but text is non-empty: {result.text}"
                )
        except (TypeError, AttributeError) as e:
            raised_expected = True
            # Verify error message is meaningful
            assert len(str(e)) > 0, "Exception should have a message"
        
        # Must have done ONE of these - not just silently passed
        assert raised_expected or returned_empty or returned_error, (
            "None input must either raise TypeError/AttributeError, return empty result, or set error"
        )
    
    def test_no_phi_text(self):
        """Text without PHI should pass through unchanged."""
        text = "The weather is nice today."
        result = redact(text)
        
        assert result.text == text
        assert len(result.spans) == 0
    
    def test_returns_mapping(self):
        """Result should include token mapping for restore."""
        result = redact("Patient John Smith")

        assert isinstance(result.mapping, dict)
        assert len(result.spans) > 0, f"Name should be detected in 'Patient John Smith'. Got spans: {result.spans}"
        assert len(result.mapping) > 0, "Mapping should contain detected entities"
        for key in result.mapping.keys():
            assert "[" in key and "]" in key, f"Mapping key should be token format: {key}"
    
    def test_confidence_threshold_parameter(self):
        """Confidence threshold should filter detections."""
        text = "Patient John Smith"
        
        result_high = redact(text, confidence_threshold=0.99)
        result_low = redact(text, confidence_threshold=0.1)
        
        assert isinstance(result_high, RedactionResult)
        assert isinstance(result_low, RedactionResult)
        assert len(result_low.spans) >= len(result_high.spans)
    
    def test_allowlist_parameter(self):
        """Allowlist should prevent redaction of specific values."""
        text = "Dr. Smith works at Mayo Clinic"
        
        result = redact(text, allowlist=["Mayo Clinic"])
        
        assert "Mayo Clinic" in result.text
    
    def test_entity_types_parameter(self):
        """entity_types should limit what's detected."""
        text = "John Smith SSN 123-45-6789"
        
        # Only detect NAME types
        result = redact(text, entity_types=["NAME", "NAME_PATIENT"])
        
        # SSN should NOT be redacted
        assert "123-45-6789" in result.text
    
    def test_exclude_types_parameter(self):
        """exclude_types should skip specific types."""
        text = "John Smith email john@test.com"
        
        result = redact(text, exclude_types=["EMAIL"])
        
        # Email should NOT be redacted
        assert "john@test.com" in result.text
    
    def test_safe_harbor_parameter(self):
        """safe_harbor parameter should control date transformation."""
        text = "DOB: 01/15/1985"
        
        result_with_sh = redact(text, safe_harbor=True)
        result_without_sh = redact(text, safe_harbor=False)
        
        # Both should redact the date
        assert "01/15/1985" not in result_with_sh.text
        assert "01/15/1985" not in result_without_sh.text
    
    def test_result_to_dict(self):
        """Result should be serializable to dict."""
        result = redact("Patient John Smith")
        
        d = result.to_dict()
        assert isinstance(d, dict)
        assert "text" in d
        assert "spans" in d
        assert "tokens" in d
        assert "stats" in d
    
    def test_result_to_json(self):
        """Result should be serializable to JSON."""
        result = redact("Patient John Smith")
        
        json_str = result.to_json()
        assert isinstance(json_str, str)
        
        parsed = json.loads(json_str)
        assert "text" in parsed
        assert "spans" in parsed


class TestScanFunction:
    """Test the top-level scan() function."""
    
    def test_basic_scan(self):
        """Scan should detect PHI without tokenizing."""
        result = scan("Patient John Smith, SSN 123-45-6789")
        
        assert isinstance(result, ScanResult)
        assert result.has_phi
        assert len(result.spans) >= 1
    
    def test_scan_types_found(self):
        """Scan should report types found."""
        result = scan("John Smith, SSN 123-45-6789, email john@test.com")
        
        assert isinstance(result.types_found, set)
        assert len(result.types_found) >= 1
        for t in result.types_found:
            assert isinstance(t, str)
    
    def test_scan_no_phi(self):
        """Scan with no PHI should report has_phi=False."""
        result = scan("The weather is nice.")
        
        assert result.has_phi is False
        assert len(result.spans) == 0
    
    def test_scan_preserves_original_text(self):
        """Scan should return spans with original text."""
        result = scan("Patient John Smith")
        
        for span in result.spans:
            assert hasattr(span, 'text')
            assert hasattr(span, 'start')
            assert hasattr(span, 'end')
            assert len(span.text) > 0
            assert span.end > span.start
    
    def test_scan_to_dict(self):
        """Scan result should be serializable."""
        result = scan("Patient John Smith")
        
        d = result.to_dict()
        assert "has_phi" in d
        assert "spans" in d
    
    def test_scan_to_json(self):
        """Scan result should serialize to JSON."""
        result = scan("Patient John Smith")
        
        json_str = result.to_json()
        assert isinstance(json_str, str)
        
        parsed = json.loads(json_str)
        assert "has_phi" in parsed
    
    def test_scan_confidence_threshold(self):
        """Scan should respect confidence_threshold."""
        text = "John Smith"
        
        result_high = scan(text, confidence_threshold=0.99)
        result_low = scan(text, confidence_threshold=0.1)
        
        assert len(result_low.spans) >= len(result_high.spans)
    
    def test_scan_entity_types(self):
        """Scan should respect entity_types filter."""
        text = "John Smith SSN 123-45-6789"
        
        result = scan(text, entity_types=["SSN"])
        
        # Should only have SSN spans
        for span in result.spans:
            assert "SSN" in span.entity_type


class TestRestoreFunction:
    """Test the top-level restore() function."""

    def test_basic_restore(self):
        """Restore should replace tokens with original values."""
        result = redact("Patient John Smith")
        # Use result.restore() - result.mapping is intentionally redacted for security
        restored = result.restore()

        assert "John Smith" in restored

    def test_restore_multiple_tokens(self):
        """Restore should handle multiple tokens."""
        result = redact("John Smith SSN 123-45-6789")
        restored = result.restore()

        assert "John Smith" in restored
        assert "123-45-6789" in restored

    def test_restore_empty_mapping(self):
        """Restore with empty mapping should return text unchanged."""
        text = "[NAME_1] was seen"
        restored = restore(text, {})

        assert restored == text
    
    def test_restore_unknown_tokens_preserved(self):
        """Tokens not in mapping should be preserved."""
        text = "Patient [UNKNOWN_999] was seen"
        restored = restore(text, {"[NAME_1]": "John"})
        
        assert "[UNKNOWN_999]" in restored
    
    def test_restore_empty_text(self):
        """Restore empty text should return empty."""
        restored = restore("", {"[NAME_1]": "John"})
        
        assert restored == ""


class TestChatFunction:
    """Test the top-level chat() function."""
    
    @patch('chief_resident.sdk.Redactor.chat')
    def test_chat_basic(self, mock_chat):
        """Chat function should work."""
        mock_chat.return_value = ChatResult(
            response="John Smith is doing well.",
            redacted_prompt="[NAME_1] is doing well?",
            redacted_response="[NAME_1] is doing well.",
            model="claude-sonnet-4-20250514",
            provider="anthropic",
            tokens_used=50,
            latency_ms=100.0,
            entities=[],
        )

        result = chat("How is John Smith?")

        assert isinstance(result, ChatResult)
        mock_chat.assert_called_once()

    def test_chat_result_attributes(self):
        """ChatResult should have expected attributes."""
        result = ChatResult(
            response="Test response",
            redacted_prompt="Test prompt",
            redacted_response="Test",
            model="test-model",
            provider="test",
            tokens_used=10,
            latency_ms=50.0,
            entities=[],
        )

        assert result.response == "Test response"
        assert result.redacted_prompt == "Test prompt"
        assert result.model == "test-model"
        assert result.provider == "test"
        assert result.tokens_used == 10
        assert result.latency_ms == 50.0

    def test_chat_result_to_dict(self):
        """ChatResult should serialize to dict."""
        result = ChatResult(
            response="Test",
            redacted_prompt="Test",
            redacted_response="Test",
            model="model",
            provider="provider",
            tokens_used=10,
            latency_ms=50.0,
            entities=[],
        )
        
        d = result.to_dict()
        assert "response" in d
        assert "model" in d
        assert "provider" in d
        assert "tokens_used" in d
        assert "latency_ms" in d
    
    def test_chat_result_error(self):
        """ChatResult should handle error field."""
        result = ChatResult(
            response="",
            redacted_prompt="Test",
            redacted_response="",
            model="model",
            provider="provider",
            tokens_used=0,
            latency_ms=50.0,
            entities=[],
            error="API error",
        )

        assert result.error == "API error"


# =============================================================================
# REDACTOR CLASS TESTS
# =============================================================================

class TestRedactorClass:
    """Test the Redactor class for full control."""
    
    def test_create_redactor(self):
        """Should be able to create a Redactor instance."""
        r = Redactor()
        assert r is not None
        assert hasattr(r, 'redact')
        assert hasattr(r, 'scan')
        assert hasattr(r, 'restore')
        assert hasattr(r, 'chat')
        assert callable(r.redact)
    
    def test_redactor_with_threshold(self):
        """Should accept confidence_threshold parameter."""
        r = Redactor(confidence_threshold=0.9)
        result = r.redact("Patient John Smith")
        
        assert isinstance(result, RedactionResult)
        assert r.config.confidence_threshold == 0.9
    
    def test_redactor_with_allowlist(self):
        """Should accept allowlist parameter."""
        r = Redactor(allowlist=["Mayo Clinic", "Tylenol"])
        result = r.redact("Patient at Mayo Clinic takes Tylenol")
        
        assert "Mayo Clinic" in result.text
        assert "Tylenol" in result.text
    
    def test_redactor_with_entity_types(self):
        """Should be able to limit entity types."""
        r = Redactor(entity_types=["NAME", "NAME_PATIENT"])
        result = r.redact("John Smith SSN 123-45-6789")
        
        assert "John Smith" not in result.text
        assert "123-45-6789" in result.text  # SSN not in entity_types
    
    def test_redactor_with_exclude_types(self):
        """Should be able to exclude entity types."""
        r = Redactor(exclude_types=["EMAIL"])
        result = r.redact("John Smith email john@test.com")
        
        assert "John Smith" not in result.text
        assert "john@test.com" in result.text
    
    def test_redactor_with_thresholds_dict(self):
        """Should accept per-type thresholds."""
        r = Redactor(thresholds={"SSN": 0.99, "NAME": 0.5})
        
        assert r.config.thresholds == {"SSN": 0.99, "NAME": 0.5}
    
    def test_redactor_scan_method(self):
        """Redactor should have scan method."""
        r = Redactor()
        result = r.scan("Patient John Smith")
        
        assert isinstance(result, ScanResult)
    
    def test_redactor_restore_method(self):
        """Redactor should have restore method."""
        r = Redactor()

        redact_result = r.redact("Patient John Smith")
        # Use redact_result.restore() - mapping property is redacted for security
        restored = redact_result.restore()

        assert isinstance(restored, str)
        assert "John Smith" in restored
    
    def test_redactor_multiple_calls_same_instance(self):
        """Same Redactor instance should work for multiple calls."""
        r = Redactor()
        
        result1 = r.redact("Patient John Smith")
        result2 = r.redact("Patient Jane Doe")
        
        assert "John Smith" not in result1.text
        assert "Jane Doe" not in result2.text
    
    def test_redactor_consistent_tokens(self):
        """Same value should get same token within session."""
        r = Redactor()
        
        result1 = r.redact("John Smith was seen")
        result2 = r.redact("John Smith returned")
        
        import re
        tokens1 = re.findall(r'\[[A-Z_]+_\d+\]', result1.text)
        tokens2 = re.findall(r'\[[A-Z_]+_\d+\]', result2.text)
        
        assert len(tokens1) >= 1
        assert len(tokens2) >= 1
        assert tokens1[0] == tokens2[0]  # Same token for same value
    
    def test_redactor_clear_tokens(self):
        """clear_tokens should reset token mappings."""
        r = Redactor()

        # Use labeled context so pattern detector can find names
        result1 = r.redact("Patient: John Smith")
        assert r.token_count > 0

        r.clear_tokens()
        assert r.token_count == 0

        result2 = r.redact("Patient: John Smith")
        # After clear, should get new token (NAME_1 again, not NAME_2)
        assert "[NAME_1]" in result2.text or len(result2.tokens) > 0

    def test_redactor_token_count_property(self):
        """token_count should return number of stored tokens."""
        r = Redactor()

        assert r.token_count == 0

        # Use labeled context so pattern detector can find names
        result1 = r.redact("Patient: John Smith")
        assert result1.error is None, f"Redaction failed: {result1.error}"
        assert r.token_count >= 1

        result2 = r.redact("Patient: Jane Doe")
        assert result2.error is None, f"Redaction failed: {result2.error}"
        assert r.token_count >= 2
    
    def test_redactor_config_property(self):
        """config property should return current configuration."""
        r = Redactor(confidence_threshold=0.8, safe_harbor=False)
        
        config = r.config
        assert isinstance(config, RedactorConfig)
        assert config.confidence_threshold == 0.8
        assert config.safe_harbor is False
    
    def test_redactor_context_manager(self):
        """Redactor should work as context manager."""
        with Redactor() as r:
            # Use labeled context so pattern detector can find names
            result = r.redact("Patient: John Smith")
            # If redaction succeeded, original should not be in result
            # If it failed, error should be set and PHI should not be exposed
            if result.error:
                assert "John Smith" not in result.text, "PHI should not be exposed on error"
            else:
                assert "John Smith" not in result.text
        # Should not raise after exit
    
    def test_redactor_close(self):
        """close() should cleanup resources."""
        r = Redactor()
        r.redact("Test")
        r.close()
        # Should not raise


class TestRedactorAllowlistFile:
    """Test allowlist_file functionality."""
    
    def test_allowlist_from_file(self):
        """Should load allowlist entries from file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("Mayo Clinic\n")
            f.write("# This is a comment\n")
            f.write("Cleveland Clinic\n")
            f.write("\n")  # Empty line
            f.write("Johns Hopkins\n")
            f.name
        
        try:
            r = Redactor(allowlist_file=f.name)
            
            result = r.redact("Patient at Mayo Clinic and Cleveland Clinic")
            
            assert "Mayo Clinic" in result.text
            assert "Cleveland Clinic" in result.text
        finally:
            os.unlink(f.name)
    
    def test_allowlist_file_combined_with_param(self):
        """File and param allowlists should combine."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("Mayo Clinic\n")
            f.name
        
        try:
            r = Redactor(allowlist_file=f.name, allowlist=["Cleveland Clinic"])
            
            result = r.redact("Mayo Clinic and Cleveland Clinic")
            
            assert "Mayo Clinic" in result.text
            assert "Cleveland Clinic" in result.text
        finally:
            os.unlink(f.name)
    
    def test_allowlist_file_missing_handled(self):
        """Missing allowlist file should warn but not crash."""
        r = Redactor(allowlist_file="/nonexistent/file.txt")

        # Should not raise, just warn
        # Use labeled context so pattern detector can find names
        result = r.redact("Patient: John Smith")
        assert "John Smith" not in result.text


# =============================================================================
# ASYNC METHODS TESTS
# =============================================================================

class TestRedactorAsync:
    """Test async methods."""
    
    @pytest.mark.asyncio
    async def test_aredact(self):
        """aredact should work asynchronously."""
        r = Redactor()
        
        result = await r.aredact("Patient John Smith")
        
        assert isinstance(result, RedactionResult)
        assert "John Smith" not in result.text
    
    @pytest.mark.asyncio
    async def test_arestore(self):
        """arestore should work asynchronously."""
        r = Redactor()

        redact_result = await r.aredact("Patient John Smith")
        # Use redact_result.restore() - mapping property is redacted for security
        restored = redact_result.restore()

        assert "John Smith" in restored
    
    @pytest.mark.asyncio
    async def test_ascan(self):
        """ascan should work asynchronously."""
        r = Redactor()
        
        result = await r.ascan("Patient John Smith")
        
        assert isinstance(result, ScanResult)
        assert result.has_phi
    
    @pytest.mark.asyncio
    async def test_multiple_async_calls(self):
        """Multiple async calls should work concurrently."""
        r = Redactor()
        
        results = await asyncio.gather(
            r.aredact("John Smith"),
            r.aredact("Jane Doe"),
            r.ascan("Bob Wilson"),
        )
        
        assert len(results) == 3
        assert isinstance(results[0], RedactionResult)
        assert isinstance(results[1], RedactionResult)
        assert isinstance(results[2], ScanResult)


# =============================================================================
# REDACTOR CONFIG TESTS
# =============================================================================

class TestRedactorConfig:
    """Test configuration handling."""
    
    def test_default_config(self):
        """Default config should have sensible values."""
        config = RedactorConfig()
        
        assert config.confidence_threshold == 0.85
        assert config.safe_harbor is True
        assert config.coreference is True
        assert config.device == "auto"
        assert config.workers == 1
        assert config.review_threshold == 0.7
    
    def test_config_from_env(self):
        """Config should load from environment."""
        os.environ["CHIEF_RESIDENT_THRESHOLD"] = "0.9"
        os.environ["CHIEF_RESIDENT_SAFE_HARBOR"] = "false"
        os.environ["CHIEF_RESIDENT_COREFERENCE"] = "false"
        os.environ["CHIEF_RESIDENT_DEVICE"] = "cpu"
        os.environ["CHIEF_RESIDENT_WORKERS"] = "4"
        
        try:
            config = RedactorConfig.from_env()
            
            assert config.confidence_threshold == 0.9
            assert config.safe_harbor is False
            assert config.coreference is False
            assert config.device == "cpu"
            assert config.workers == 4
        finally:
            del os.environ["CHIEF_RESIDENT_THRESHOLD"]
            del os.environ["CHIEF_RESIDENT_SAFE_HARBOR"]
            del os.environ["CHIEF_RESIDENT_COREFERENCE"]
            del os.environ["CHIEF_RESIDENT_DEVICE"]
            del os.environ["CHIEF_RESIDENT_WORKERS"]
    
    def test_config_env_allowlist(self):
        """Allowlist should load from env."""
        os.environ["CHIEF_RESIDENT_ALLOWLIST"] = "Mayo Clinic, Cleveland Clinic"
        
        try:
            config = RedactorConfig.from_env()
            assert config.allowlist == ["Mayo Clinic", "Cleveland Clinic"]
        finally:
            del os.environ["CHIEF_RESIDENT_ALLOWLIST"]
    
    def test_config_env_entity_types(self):
        """Entity types should load from env."""
        os.environ["CHIEF_RESIDENT_ENTITY_TYPES"] = "NAME, SSN, EMAIL"
        
        try:
            config = RedactorConfig.from_env()
            assert config.entity_types == ["NAME", "SSN", "EMAIL"]
        finally:
            del os.environ["CHIEF_RESIDENT_ENTITY_TYPES"]


class TestEnvParsing:
    """Test environment variable parsing functions."""
    
    def test_env_bool_true_values(self):
        """True values should parse correctly."""
        for val in ["1", "true", "TRUE", "yes", "YES", "on", "ON"]:
            os.environ["TEST_BOOL"] = val
            assert _env_bool("TEST_BOOL", False) is True
            del os.environ["TEST_BOOL"]
    
    def test_env_bool_false_values(self):
        """False values should parse correctly."""
        for val in ["0", "false", "FALSE", "no", "NO", "off", "OFF"]:
            os.environ["TEST_BOOL"] = val
            assert _env_bool("TEST_BOOL", True) is False
            del os.environ["TEST_BOOL"]
    
    def test_env_bool_default(self):
        """Missing env var should use default."""
        assert _env_bool("NONEXISTENT_VAR", True) is True
        assert _env_bool("NONEXISTENT_VAR", False) is False
    
    def test_env_float_valid(self):
        """Valid float should parse."""
        os.environ["TEST_FLOAT"] = "0.9"
        assert _env_float("TEST_FLOAT", 0.5) == 0.9
        del os.environ["TEST_FLOAT"]
    
    def test_env_float_invalid(self):
        """Invalid float should use default."""
        os.environ["TEST_FLOAT"] = "not_a_float"
        assert _env_float("TEST_FLOAT", 0.5) == 0.5
        del os.environ["TEST_FLOAT"]
    
    def test_env_float_default(self):
        """Missing env var should use default."""
        assert _env_float("NONEXISTENT", 0.5) == 0.5
    
    def test_env_int_valid(self):
        """Valid int should parse."""
        os.environ["TEST_INT"] = "8"
        assert _env_int("TEST_INT", 4) == 8
        del os.environ["TEST_INT"]
    
    def test_env_int_invalid(self):
        """Invalid int should use default."""
        os.environ["TEST_INT"] = "not_an_int"
        assert _env_int("TEST_INT", 4) == 4
        del os.environ["TEST_INT"]
    
    def test_env_list_valid(self):
        """Valid list should parse."""
        os.environ["TEST_LIST"] = "a, b, c"
        result = _env_list("TEST_LIST")
        assert result == ["a", "b", "c"]
        del os.environ["TEST_LIST"]
    
    def test_env_list_default(self):
        """Missing env var should use default."""
        assert _env_list("NONEXISTENT") is None
        assert _env_list("NONEXISTENT", ["default"]) == ["default"]
    
    def test_env_list_strips_whitespace(self):
        """List parsing should strip whitespace."""
        os.environ["TEST_LIST"] = "  item1  ,  item2  ,  item3  "
        result = _env_list("TEST_LIST")
        assert result == ["item1", "item2", "item3"]
        del os.environ["TEST_LIST"]


# =============================================================================
# RESULT TYPES TESTS
# =============================================================================

class TestRedactionResult:
    """Test RedactionResult dataclass."""
    
    def test_result_repr(self):
        """Result should have readable repr."""
        result = redact("Patient John Smith")
        
        repr_str = repr(result)
        assert "RedactionResult" in repr_str
    
    def test_result_stats_has_expected_keys(self):
        """Stats should have time_ms."""
        result = redact("Patient John Smith, SSN 123-45-6789")
        
        assert "time_ms" in result.stats
        assert isinstance(result.stats["time_ms"], (int, float))
        assert result.stats["time_ms"] >= 0
    
    def test_result_error_on_failure(self):
        """Failures should set error field."""
        result = RedactionResult(
            text="",
            entities=[],
            tokens=[],
            needs_review=[],
            stats={},
            _mapping={},
            error="Test error",
        )
        assert result.error == "Test error"
    
    def test_result_normalized_input_stored(self):
        """Result should store normalized input."""
        result = redact("Patient John Smith")
        
        assert hasattr(result, '_normalized_input')


class TestScanResult:
    """Test ScanResult dataclass."""
    
    def test_has_phi_property_true(self):
        """has_phi should be True when PHI found."""
        result = scan("John Smith SSN 123-45-6789")
        
        assert result.has_phi is True
    
    def test_has_phi_property_false(self):
        """has_phi should be False when no PHI."""
        result = scan("The weather is nice today")
        
        assert result.has_phi is False
    
    def test_types_found_property(self):
        """types_found should list detected entity types."""
        result = scan("John Smith SSN 123-45-6789")
        
        assert isinstance(result.types_found, set)
        assert len(result.types_found) >= 1


class TestSpan:
    """Test Span dataclass."""
    
    def test_span_from_redaction(self):
        """Spans from redaction should have required fields."""
        result = redact("Patient John Smith, SSN 123-45-6789")
        
        for span in result.spans:
            assert hasattr(span, 'start')
            assert hasattr(span, 'end')
            assert hasattr(span, 'text')
            assert hasattr(span, 'entity_type')
            assert hasattr(span, 'confidence')
            
            assert isinstance(span.start, int)
            assert isinstance(span.end, int)
            assert isinstance(span.text, str)
            assert isinstance(span.entity_type, str)
            assert isinstance(span.confidence, float)
            
            assert span.start >= 0
            assert span.end > span.start
            assert 0 <= span.confidence <= 1


# =============================================================================
# ERROR HANDLING TESTS
# =============================================================================

class TestErrorHandling:
    """Test error handling and edge cases."""
    
    def test_unicode_input(self):
        """Should handle Unicode text."""
        result = redact("患者 John Smith 来看病")
        
        assert isinstance(result, RedactionResult)
        assert "John Smith" not in result.text
    
    def test_emoji_input(self):
        """Should handle emoji."""
        result = redact("Patient John Smith 👨‍⚕️")
        
        assert isinstance(result, RedactionResult)
        assert "John Smith" not in result.text
    
    def test_very_long_input(self):
        """Should handle long text."""
        text = "Patient John Smith. " * 100
        result = redact(text)
        
        assert isinstance(result, RedactionResult)
        assert "John Smith" not in result.text
    
    def test_special_characters(self):
        """Should handle special characters in names."""
        result = redact("Patient: John O'Smith-Jones Jr.")
        
        assert isinstance(result, RedactionResult)
    
    def test_newlines(self):
        """Should handle newlines."""
        text = "Patient: John Smith\nDOB: 01/15/1980\nSSN: 123-45-6789"
        result = redact(text)
        
        assert "John Smith" not in result.text
        assert "123-45-6789" not in result.text
    
    def test_tabs(self):
        """Should handle tabs."""
        text = "Name:\tJohn Smith\tSSN:\t123-45-6789"
        result = redact(text)
        
        assert "John Smith" not in result.text
        assert "123-45-6789" not in result.text


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestIntegration:
    """Integration tests for full workflows."""
    
    def test_redact_restore_roundtrip(self):
        """Redact then restore should recover original text."""
        original = "Patient John Smith, SSN 123-45-6789"

        result = redact(original)
        # Use result.restore() - result.mapping is intentionally redacted for security
        restored = result.restore()

        assert "John Smith" in restored
        assert "123-45-6789" in restored

    def test_clinical_note_workflow(self):
        """Test typical clinical note workflow."""
        note = """
        Patient: John Smith
        DOB: 01/15/1980
        MRN: 12345678

        Chief Complaint: Patient presents with chest pain.

        Assessment: Mr. Smith appears to be in good health.
        """

        result = redact(note)

        assert result.error is None, f"Redaction failed: {result.error}"
        assert "John Smith" not in result.text
        assert "12345678" not in result.text
        assert "[" in result.text and "]" in result.text

        # Use result.restore() - result.mapping is intentionally redacted for security
        restored = result.restore()
        # The full name "John Smith" should be restored
        # Coreference links "Mr. Smith" to "John Smith", so restore uses the full name
        assert "John Smith" in restored, f"Expected 'John Smith' in restored text: {restored}"
    
    def test_multiple_same_entity(self):
        """Same entity appearing multiple times should use same token."""
        text = "John Smith was admitted. John Smith was discharged. John Smith is doing well."
        
        result = redact(text)
        assert "John Smith" not in result.text
        
        import re
        tokens = re.findall(r'\[[A-Z_]+_\d+\]', result.text)
        
        assert len(tokens) >= 2
        unique_tokens = set(tokens)
        assert len(unique_tokens) == 1  # All same token
    
    def test_scan_then_redact_workflow(self):
        """Scan to check, then redact if needed."""
        text = "John Smith SSN 123-45-6789"
        
        scan_result = scan(text)
        
        if scan_result.has_phi:
            redact_result = redact(text)
            assert "John Smith" not in redact_result.text
    
    def test_multiple_redactors_isolation(self, tmp_path):
        """Multiple Redactor instances should be isolated."""
        # Each Redactor needs its own data_dir to be truly isolated
        # (otherwise they share database and conflict on auto-generated PINs)
        r1 = Redactor(data_dir=tmp_path / "r1")
        r2 = Redactor(data_dir=tmp_path / "r2")

        # Use labeled context so pattern detector can find names
        result1 = r1.redact("Patient: John Smith")
        result2 = r2.redact("Patient: Jane Doe")

        assert result1.error is None, f"Redaction 1 failed: {result1.error}"
        assert result2.error is None, f"Redaction 2 failed: {result2.error}"

        # Tokens should start at _1 for both (isolated)
        assert (
            "[NAME_1]" in result1.text or
            "[PATIENT_1]" in result1.text or
            (result1.tokens and result1.tokens[0].endswith("_1]"))
        ), f"Expected token ending in _1, got: {result1.text}"
        assert (
            "[NAME_1]" in result2.text or
            "[PATIENT_1]" in result2.text or
            (result2.tokens and result2.tokens[0].endswith("_1]"))
        ), f"Expected token ending in _1, got: {result2.text}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
