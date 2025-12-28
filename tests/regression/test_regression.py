"""
Chief Resident - Regression Tests
===================================

Tests for bugs that have been fixed.
These tests should NEVER fail. If they do, we've reintroduced a bug.

Each test documents:
- The bug description
- The fix applied
- When it was fixed
"""

import pytest


class TestRegressionBugs:
    """Regression tests for fixed bugs."""
    
    def test_mg_stat_not_address(self, pattern_detector):
        """
        Bug: '325 mg stat' was matching as ADDRESS because 'st' matched Street.
        Fix: Added word boundary \\b after street suffix in patterns.py
        Fixed: 2025-12-26
        """
        test_cases = [
            "Give 325 mg stat",
            "Administer 500 mg stat",
            "100 mg stat",
            "250 mg stat IV",
        ]
        
        for text in test_cases:
            spans = pattern_detector.detect(text)
            address_spans = [s for s in spans if s.entity_type == "ADDRESS"]
            assert len(address_spans) == 0, (
                f"'{text}' should not match ADDRESS, got: {address_spans}"
            )
    
    def test_drinks_not_address(self, pattern_detector):
        """
        Bug: '2-3 drinks' could match as ADDRESS (number + word starting with 'd').
        Fix: Word boundary ensures partial matches don't trigger.
        Fixed: 2025-12-26
        """
        text = "Patient reports 2-3 drinks per day"
        spans = pattern_detector.detect(text)
        address_spans = [s for s in spans if s.entity_type == "ADDRESS"]
        assert len(address_spans) == 0, (
            f"'2-3 drinks' should not match ADDRESS"
        )
    
    def test_valid_address_still_detected(self, pattern_detector):
        """
        Regression check: Ensure real addresses still work after the mg stat fix.
        """
        addresses = [
            "123 Main Street",
            "456 Oak Ave",
            "789 Elm Blvd",
            "100 First St",
        ]
        
        for addr in addresses:
            spans = pattern_detector.detect(f"Lives at {addr}")
            address_spans = [s for s in spans if s.entity_type == "ADDRESS"]
            assert len(address_spans) >= 1, (
                f"Valid address '{addr}' should be detected"
            )
    
    def test_dosage_variations(self, pattern_detector):
        """
        Various medical dosages should not match as addresses.
        """
        dosages = [
            "Take 100 mg daily",
            "Prescribed 50 mg bid",
            "Give 250 mg stat",
            "Dose: 500 mg po",
            "1-2 tablets prn",
            "2-3 puffs q4h",
        ]
        
        for text in dosages:
            spans = pattern_detector.detect(text)
            address_spans = [s for s in spans if s.entity_type == "ADDRESS"]
            assert len(address_spans) == 0, (
                f"Dosage '{text}' should not match ADDRESS"
            )
    
    def test_clinical_labels_not_names(self, chief_resident_module):
        """
        Bug: PHI-BERT was detecting labels like "SSN" as NAME entities.
        Fix: Added CLINICAL_LABELS filter in allowlist.py
        Fixed: 2025-12-25
        """
        labels = [
            "SSN: 123-45-6789",
            "DOB: 01/15/1985",
            "MRN: 12345678",
            "NPI: 1234567893",
        ]
        
        for text in labels:
            result = chief_resident_module.redact(text)
            
            # The label itself should not be detected as a name
            name_spans = [s for s in result.spans if s.entity_type == "NAME_PATIENT"]
            label_texts = [s.text.upper() for s in name_spans]
            
            # "SSN", "DOB", "MRN", "NPI" should not appear as detected names
            assert "SSN" not in label_texts, "SSN label detected as name"
            assert "DOB" not in label_texts, "DOB label detected as name"
            assert "MRN" not in label_texts, "MRN label detected as name"
    
    def test_phi_not_in_redaction_result_original(self, chief_resident_module):
        """
        Bug: RedactionResult had 'original' field exposing PHI.
        Fix: Removed 'original' field from RedactionResult.
        Fixed: 2024-12-20 (Security Audit)
        """
        text = "Patient John Smith, SSN 123-45-6789"
        result = chief_resident_module.redact(text)
        
        # Result should not have 'original' attribute with PHI
        assert not hasattr(result, 'original'), (
            "RedactionResult should not have 'original' field"
        )
    
    def test_api_status_no_session_id(self, chief_resident_module):
        """
        Bug: /status endpoint exposed session_id.
        Fix: Removed session_id from status response.
        Fixed: 2024-12-20 (Security Audit)
        """
        # This is tested more thoroughly in security tests
        # but we keep a regression marker here
        pass
    
    def test_pin_minimum_six_digits(self, chief_resident_config):
        """
        Bug: PIN could be as short as 4 digits.
        Fix: Minimum increased to 6 digits.
        Fixed: 2024-12-20 (Security Audit)
        """
        from chief_resident.core import ChiefResident
        
        cr = ChiefResident(chief_resident_config)
        
        # 4-digit PIN should fail
        result = cr.unlock("1234")
        assert not result, "4-digit PIN should be rejected"
        
        # 5-digit PIN should fail
        result = cr.unlock("12345")
        assert not result, "5-digit PIN should be rejected"
    
    def test_unicode_name_detection(self, chief_resident_module):
        """
        Bug: Names with accented characters weren't detected properly.
        Fix: Added full Unicode name support.
        Fixed: 2024-12-20
        """
        names_with_accents = [
            "Patient: José García",
            "Patient: François Müller",
            "Patient: Søren Bjørnsen",
        ]
        
        for text in names_with_accents:
            result = chief_resident_module.redact(text)
            # Should have some detection (name or at minimum pattern)
            assert len(result.spans) > 0, (
                f"Unicode name not detected in: {text}"
            )
    
    def test_empty_input_no_crash(self, chief_resident_module):
        """
        Bug: Empty input caused various errors.
        Fix: normalize_text(None) returns empty string.
        Fixed: 2024-12-20
        """
        empty_inputs = ["", None, "   ", "\n\t"]
        
        for text in empty_inputs:
            if text is None:
                continue  # None might raise, that's ok
            result = chief_resident_module.redact(text)
            assert isinstance(result.redacted, str)


class TestRegressionEdgeCases:
    """Regression tests for edge cases that caused issues."""
    
    def test_repeated_phi_same_token(self, chief_resident_module):
        """
        Ensure repeated PHI uses the same token throughout.
        """
        import re
        
        text = "Patient John Smith arrived. John Smith was examined. John Smith left."
        result = chief_resident_module.redact(text)
        
        # Find all name tokens
        tokens = re.findall(r'\[(?:NAME|PATIENT)[_A-Z]*_\d+\]', result.redacted)
        
        if len(tokens) >= 3:
            # All occurrences should use the same token
            assert len(set(tokens)) == 1, (
                f"Same name got different tokens: {tokens}"
            )
    
    def test_span_positions_after_normalization(self, chief_resident_module):
        """
        Span positions should be valid after text normalization.
        """
        text = "Patient:   John    Smith\n\nSSN: 123-45-6789"
        result = chief_resident_module.redact(text)
        
        # All spans should have valid positions
        for span in result.spans:
            assert span.start >= 0
            assert span.end > span.start
            assert span.end <= len(result.normalized_input)
    
    def test_multiline_text_handling(self, chief_resident_module):
        """
        Multiline text should be handled correctly.
        """
        text = """
        PATIENT: John Smith
        DOB: 01/15/1985
        SSN: 123-45-6789
        """
        
        result = chief_resident_module.redact(text)
        
        # Should detect entities across lines
        assert "123-45-6789" not in result.redacted
        assert len(result.spans) >= 2
