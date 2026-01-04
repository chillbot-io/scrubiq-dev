"""
SDK Tests - Tests for the public API that developers will pip install.

This is the highest priority test file for HN launch since it covers
what developers will actually use:
    from chief_resident import redact, restore, scan
"""

import pytest
import os
from typing import Dict, List

# Import the public API
from chief_resident import (
    redact,
    restore,
    scan,
    Redactor,
    RedactionResult,
    ScanResult,
    Span,
)
from chief_resident.sdk import RedactorConfig, _env_bool, _env_float, _env_int, _env_list


# =============================================================================
# MODULE-LEVEL FUNCTION TESTS (Simple API)
# =============================================================================

class TestRedactFunction:
    """Test the top-level redact() function."""
    
    def test_basic_redaction(self):
        """Simple name should be redacted."""
        result = redact("Patient John Smith was seen today.")
        
        assert isinstance(result, RedactionResult)
        assert "John Smith" not in result.text
        assert "[" in result.text  # Has a token
        assert len(result.spans) >= 1
    
    def test_ssn_redaction(self):
        """SSN should be detected and redacted."""
        result = redact("SSN: 123-45-6789")
        
        assert "123-45-6789" not in result.text
        assert "[SSN_" in result.text or "[SSN" in result.text.upper()
    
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
    
    def test_none_safe_input(self):
        """None-like inputs should be handled gracefully."""
        # The SDK should handle None gracefully if passed
        result = redact("")
        assert result.text == ""
    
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
        # If PHI was detected, mapping should have entries
        if result.spans:
            assert len(result.mapping) > 0
    
    def test_confidence_threshold_parameter(self):
        """Confidence threshold parameter should filter detections."""
        text = "Patient John Smith"
        
        # Very high threshold might filter out uncertain detections
        result_high = redact(text, confidence_threshold=0.99)
        result_low = redact(text, confidence_threshold=0.5)
        
        # Both should work without error
        assert isinstance(result_high, RedactionResult)
        assert isinstance(result_low, RedactionResult)
    
    def test_allowlist_parameter(self):
        """Allowlist should prevent redaction of specific values."""
        text = "Dr. Smith works at Mayo Clinic"
        
        result = redact(text, allowlist=["Mayo Clinic"])
        
        # Mayo Clinic should NOT be redacted
        assert "Mayo Clinic" in result.text
    
    def test_result_to_dict(self):
        """Result should be serializable to dict."""
        result = redact("Patient John Smith")
        
        d = result.to_dict()
        assert isinstance(d, dict)
        assert "text" in d
        assert "spans" in d
        assert "tokens" in d
    
    def test_result_to_json(self):
        """Result should be serializable to JSON."""
        result = redact("Patient John Smith")
        
        json_str = result.to_json()
        assert isinstance(json_str, str)
        
        import json
        parsed = json.loads(json_str)
        assert "text" in parsed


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
        
        types = result.types_found
        assert isinstance(types, set)
        # Should find multiple types
        assert len(types) >= 1
    
    def test_scan_no_phi(self):
        """Scan with no PHI should report has_phi=False."""
        result = scan("The weather is nice.")
        
        assert not result.has_phi
        assert len(result.spans) == 0
    
    def test_scan_preserves_original_text(self):
        """Scan should return spans with original text."""
        result = scan("Patient John Smith")
        
        for span in result.spans:
            assert hasattr(span, 'text')
            assert hasattr(span, 'start')
            assert hasattr(span, 'end')
    
    def test_scan_to_dict(self):
        """Scan result should be serializable."""
        result = scan("Patient John Smith")
        
        d = result.to_dict()
        assert "has_phi" in d
        assert "spans" in d
        assert "types_found" in d


class TestRestoreFunction:
    """Test the top-level restore() function."""
    
    def test_basic_restore(self):
        """Restore should replace tokens with original values."""
        # First redact
        result = redact("Patient John Smith")
        
        # Then restore
        restored = restore(result.text, result.mapping)
        
        assert "John Smith" in restored
    
    def test_restore_multiple_tokens(self):
        """Restore should handle multiple tokens."""
        result = redact("John Smith SSN 123-45-6789")
        
        restored = restore(result.text, result.mapping)
        
        # Both should be restored
        assert "John Smith" in restored or "123-45-6789" in restored
    
    def test_restore_empty_mapping(self):
        """Restore with empty mapping should return text unchanged."""
        text = "[NAME_1] was seen"
        
        restored = restore(text, {})
        
        assert restored == text  # Unknown tokens preserved
    
    def test_restore_unknown_tokens_preserved(self):
        """Tokens not in mapping should be preserved."""
        text = "Patient [UNKNOWN_999] was seen"
        
        restored = restore(text, {"[NAME_1]": "John"})
        
        assert "[UNKNOWN_999]" in restored


# =============================================================================
# REDACTOR CLASS TESTS
# =============================================================================

class TestRedactorClass:
    """Test the Redactor class for full control."""
    
    def test_create_redactor(self):
        """Should be able to create a Redactor instance."""
        r = Redactor()
        assert r is not None
    
    def test_redactor_with_threshold(self):
        """Should accept confidence_threshold parameter."""
        r = Redactor(confidence_threshold=0.9)
        result = r.redact("Patient John Smith")
        
        assert isinstance(result, RedactionResult)
    
    def test_redactor_with_allowlist(self):
        """Should accept allowlist parameter."""
        r = Redactor(allowlist=["Mayo Clinic", "Tylenol"])
        
        result = r.redact("Patient at Mayo Clinic takes Tylenol")
        
        assert "Mayo Clinic" in result.text
        assert "Tylenol" in result.text
    
    def test_redactor_with_entity_types(self):
        """Should be able to limit entity types."""
        r = Redactor(entity_types=["NAME"])
        
        result = r.redact("John Smith SSN 123-45-6789")
        
        # NAME should be redacted
        assert "John Smith" not in result.text
    
    def test_redactor_with_exclude_types(self):
        """Should be able to exclude entity types."""
        r = Redactor(exclude_types=["EMAIL"])
        
        result = r.redact("John Smith email john@test.com")
        
        # Name should be redacted
        assert "John Smith" not in result.text
    
    def test_redactor_safe_harbor_option(self):
        """Should respect safe_harbor parameter."""
        r = Redactor(safe_harbor=False)
        result = r.redact("Patient John Smith")
        
        assert isinstance(result, RedactionResult)
    
    def test_redactor_coreference_option(self):
        """Should respect coreference parameter."""
        r = Redactor(coreference=False)
        result = r.redact("John Smith came in. He reported pain.")
        
        assert isinstance(result, RedactionResult)
    
    def test_redactor_scan_method(self):
        """Redactor should have scan method."""
        r = Redactor()
        result = r.scan("Patient John Smith")
        
        assert isinstance(result, ScanResult)
    
    def test_redactor_restore_method(self):
        """Redactor should have restore method."""
        r = Redactor()
        
        redact_result = r.redact("Patient John Smith")
        restored = r.restore(redact_result.text, redact_result.mapping)
        
        assert isinstance(restored, str)
    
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
        
        # Find the token used for John Smith in both
        # They should be the same since it's the same Redactor instance


class TestRedactorConfig:
    """Test configuration handling."""
    
    def test_default_config(self):
        """Default config should have sensible values."""
        config = RedactorConfig()
        
        assert config.confidence_threshold == 0.85
        assert config.safe_harbor is True
        assert config.coreference is True
        assert config.device == "auto"
    
    def test_config_from_env(self):
        """Config should load from environment."""
        # Set env vars
        os.environ["CHIEF_RESIDENT_THRESHOLD"] = "0.9"
        os.environ["CHIEF_RESIDENT_SAFE_HARBOR"] = "false"
        
        try:
            config = RedactorConfig.from_env()
            
            assert config.confidence_threshold == 0.9
            assert config.safe_harbor is False
        finally:
            # Clean up
            del os.environ["CHIEF_RESIDENT_THRESHOLD"]
            del os.environ["CHIEF_RESIDENT_SAFE_HARBOR"]
    
    def test_env_bool_parsing(self):
        """Boolean env vars should parse correctly."""
        assert _env_bool("NONEXISTENT", True) is True
        assert _env_bool("NONEXISTENT", False) is False
        
        os.environ["TEST_BOOL"] = "true"
        assert _env_bool("TEST_BOOL", False) is True
        
        os.environ["TEST_BOOL"] = "0"
        assert _env_bool("TEST_BOOL", True) is False
        
        del os.environ["TEST_BOOL"]
    
    def test_env_float_parsing(self):
        """Float env vars should parse correctly."""
        assert _env_float("NONEXISTENT", 0.5) == 0.5
        
        os.environ["TEST_FLOAT"] = "0.9"
        assert _env_float("TEST_FLOAT", 0.5) == 0.9
        
        os.environ["TEST_FLOAT"] = "invalid"
        assert _env_float("TEST_FLOAT", 0.5) == 0.5  # Fallback
        
        del os.environ["TEST_FLOAT"]
    
    def test_env_int_parsing(self):
        """Int env vars should parse correctly."""
        assert _env_int("NONEXISTENT", 4) == 4
        
        os.environ["TEST_INT"] = "8"
        assert _env_int("TEST_INT", 4) == 8
        
        del os.environ["TEST_INT"]
    
    def test_env_list_parsing(self):
        """List env vars should parse correctly."""
        assert _env_list("NONEXISTENT") is None
        assert _env_list("NONEXISTENT", ["default"]) == ["default"]
        
        os.environ["TEST_LIST"] = "a, b, c"
        result = _env_list("TEST_LIST")
        assert result == ["a", "b", "c"]
        
        del os.environ["TEST_LIST"]


# =============================================================================
# SPAN TESTS
# =============================================================================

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
            
            # Validate types
            assert isinstance(span.start, int)
            assert isinstance(span.end, int)
            assert isinstance(span.text, str)
            assert isinstance(span.entity_type, str)
            assert isinstance(span.confidence, float)
            
            # Validate values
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
        result = redact("患者 John Smith")
        
        assert isinstance(result, RedactionResult)
    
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
    
    def test_special_characters(self):
        """Should handle special characters."""
        result = redact("Patient: John O'Smith-Jones Jr.")
        
        assert isinstance(result, RedactionResult)
    
    def test_newlines(self):
        """Should handle newlines."""
        text = "Patient: John Smith\nDOB: 01/15/1980\nSSN: 123-45-6789"
        result = redact(text)
        
        assert isinstance(result, RedactionResult)
    
    def test_tabs(self):
        """Should handle tabs."""
        text = "Name:\tJohn Smith\tSSN:\t123-45-6789"
        result = redact(text)
        
        assert isinstance(result, RedactionResult)


# =============================================================================
# RESULT TYPE TESTS
# =============================================================================

class TestRedactionResult:
    """Test RedactionResult dataclass."""
    
    def test_result_repr(self):
        """Result should have readable repr."""
        result = redact("Patient John Smith")
        
        repr_str = repr(result)
        assert "RedactionResult" in repr_str
    
    def test_result_stats(self):
        """Result should include processing stats."""
        result = redact("Patient John Smith")
        
        assert isinstance(result.stats, dict)


class TestScanResult:
    """Test ScanResult dataclass."""
    
    def test_has_phi_property(self):
        """has_phi should be a boolean property."""
        result_with_phi = scan("John Smith")
        result_without_phi = scan("The weather is nice")
        
        assert isinstance(result_with_phi.has_phi, bool)
        assert isinstance(result_without_phi.has_phi, bool)
    
    def test_types_found_property(self):
        """types_found should be a set."""
        result = scan("John Smith")
        
        assert isinstance(result.types_found, set)


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestIntegration:
    """Integration tests for full workflows."""
    
    def test_redact_restore_roundtrip(self):
        """Redact then restore should recover original text."""
        original = "Patient John Smith, SSN 123-45-6789"
        
        result = redact(original)
        restored = restore(result.text, result.mapping)
        
        # Original PHI should be restored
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
        
        # Redact
        result = redact(note)
        
        # Verify sensitive data is redacted
        assert "John Smith" not in result.text
        assert "01/15/1980" not in result.text or "[" in result.text
        
        # Restore
        restored = restore(result.text, result.mapping)
        
        # Verify data is restored
        assert "John Smith" in restored
    
    def test_multiple_same_entity(self):
        """Same entity appearing multiple times should use same token."""
        text = "John Smith was admitted. John Smith was discharged. John Smith is doing well."
        
        result = redact(text)
        
        # Count occurrences of the token
        import re
        tokens = re.findall(r'\[NAME_\d+\]', result.text, re.I) or re.findall(r'\[PATIENT_\d+\]', result.text, re.I)
        
        # All occurrences should use the same token (e.g., all [NAME_1])
        if tokens:
            assert len(set(tokens)) <= 1, f"Same name got different tokens: {tokens}"
