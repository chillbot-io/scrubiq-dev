"""
Unit tests for pipeline/restorer.py - Token restoration.

Tests token replacement functionality that converts tokens back to
original PHI values or Safe Harbor substitutes.
"""

import pytest
from unittest.mock import Mock, MagicMock


class TestTokenPattern:
    """Test TOKEN_PATTERN regex matching."""
    
    def test_import_module(self):
        """Module should be importable."""
        from chief_resident.pipeline.restorer import TOKEN_PATTERN, restore
        assert TOKEN_PATTERN is not None
        assert restore is not None
    
    def test_pattern_matches_standard_token(self):
        """Should match standard token format [TYPE_N]."""
        from chief_resident.pipeline.restorer import TOKEN_PATTERN
        
        text = "Hello [NAME_1] how are you?"
        matches = TOKEN_PATTERN.findall(text)
        assert matches == ["NAME_1"]
    
    def test_pattern_matches_multiple_tokens(self):
        """Should match all tokens in text."""
        from chief_resident.pipeline.restorer import TOKEN_PATTERN
        
        text = "[NAME_1] called [PHONE_2] on [DATE_3]"
        matches = TOKEN_PATTERN.findall(text)
        assert matches == ["NAME_1", "PHONE_2", "DATE_3"]
    
    def test_pattern_matches_underscore_types(self):
        """Should match types with underscores like NAME_PATIENT."""
        from chief_resident.pipeline.restorer import TOKEN_PATTERN
        
        text = "Patient [NAME_PATIENT_1] visited Dr. [NAME_PROVIDER_2]"
        matches = TOKEN_PATTERN.findall(text)
        assert matches == ["NAME_PATIENT_1", "NAME_PROVIDER_2"]
    
    def test_pattern_matches_numeric_types(self):
        """Should match types with numbers like SSN4."""
        from chief_resident.pipeline.restorer import TOKEN_PATTERN
        
        text = "SSN: [SSN_1] partial [SSN4_2]"
        matches = TOKEN_PATTERN.findall(text)
        assert matches == ["SSN_1", "SSN4_2"]
    
    def test_pattern_no_match_lowercase(self):
        """Should not match lowercase tokens."""
        from chief_resident.pipeline.restorer import TOKEN_PATTERN
        
        text = "[name_1] is lowercase"
        matches = TOKEN_PATTERN.findall(text)
        assert matches == []
    
    def test_pattern_no_match_no_number(self):
        """Should not match tokens without number suffix."""
        from chief_resident.pipeline.restorer import TOKEN_PATTERN
        
        text = "[NAME] has no number"
        matches = TOKEN_PATTERN.findall(text)
        assert matches == []
    
    def test_pattern_no_match_partial_brackets(self):
        """Should not match partial brackets."""
        from chief_resident.pipeline.restorer import TOKEN_PATTERN
        
        text = "NAME_1] missing open bracket"
        matches = TOKEN_PATTERN.findall(text)
        assert matches == []
        
        text = "[NAME_1 missing close bracket"
        matches = TOKEN_PATTERN.findall(text)
        assert matches == []
    
    def test_pattern_large_numbers(self):
        """Should match tokens with large numbers."""
        from chief_resident.pipeline.restorer import TOKEN_PATTERN
        
        text = "[NAME_999] and [PHONE_12345]"
        matches = TOKEN_PATTERN.findall(text)
        assert matches == ["NAME_999", "PHONE_12345"]


class TestRestore:
    """Test restore() function."""
    
    def _create_mock_store(self, token_map: dict) -> Mock:
        """Create a mock TokenStore with predefined token mappings."""
        store = Mock()
        def get_side_effect(token, use_safe_harbor=False):
            base = token_map.get(token)
            if base is None:
                return None
            if use_safe_harbor and isinstance(base, tuple):
                return base[1]  # Safe harbor value
            elif isinstance(base, tuple):
                return base[0]  # Original value
            return base
        store.get = Mock(side_effect=get_side_effect)
        return store
    
    def test_restore_empty_text(self):
        """Empty text should return empty result."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({})
        result, restored, unknown = restore("", store)
        
        assert result == ""
        assert restored == []
        assert unknown == []
    
    def test_restore_no_tokens(self):
        """Text without tokens should be unchanged."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({})
        text = "This text has no tokens in it."
        result, restored, unknown = restore(text, store)
        
        assert result == text
        assert restored == []
        assert unknown == []
    
    def test_restore_single_token(self):
        """Single token should be replaced."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({
            "[NAME_1]": "John Smith"
        })
        result, restored, unknown = restore("Hello [NAME_1]", store)
        
        assert result == "Hello John Smith"
        assert restored == ["[NAME_1]"]
        assert unknown == []
    
    def test_restore_multiple_tokens(self):
        """Multiple tokens should all be replaced."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({
            "[NAME_1]": "John Smith",
            "[PHONE_2]": "555-123-4567",
            "[DATE_3]": "01/15/1985"
        })
        text = "[NAME_1] called [PHONE_2] on [DATE_3]"
        result, restored, unknown = restore(text, store)
        
        assert result == "John Smith called 555-123-4567 on 01/15/1985"
        assert set(restored) == {"[NAME_1]", "[PHONE_2]", "[DATE_3]"}
        assert unknown == []
    
    def test_restore_unknown_token(self):
        """Unknown token should be left unchanged and tracked."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({
            "[NAME_1]": "John"
        })
        text = "[NAME_1] and [NAME_2]"
        result, restored, unknown = restore(text, store)
        
        assert result == "John and [NAME_2]"
        assert restored == ["[NAME_1]"]
        assert unknown == ["[NAME_2]"]
    
    def test_restore_same_token_twice(self):
        """Same token appearing twice should both be replaced."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({
            "[NAME_1]": "John"
        })
        text = "[NAME_1] said hello to [NAME_1]"
        result, restored, unknown = restore(text, store)
        
        assert result == "John said hello to John"
        # Token should appear twice in restored list
        assert restored.count("[NAME_1]") == 2
    
    def test_restore_safe_harbor_mode(self):
        """Safe harbor mode should return Safe Harbor values."""
        from chief_resident.pipeline.restorer import restore
        
        # Tuple format: (original, safe_harbor)
        store = self._create_mock_store({
            "[NAME_1]": ("John Smith", "Patient A"),
            "[DOB_2]": ("01/15/1985", "01/15/1975")  # Shifted date
        })
        
        text = "[NAME_1] born [DOB_2]"
        result, restored, unknown = restore(text, store, use_safe_harbor=True)
        
        assert result == "Patient A born 01/15/1975"
    
    def test_restore_original_mode(self):
        """Original mode (default) should return original values."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({
            "[NAME_1]": ("John Smith", "Patient A")
        })
        
        text = "[NAME_1] is the patient"
        result, restored, unknown = restore(text, store, use_safe_harbor=False)
        
        assert result == "John Smith is the patient"
    
    def test_restore_mixed_known_unknown(self):
        """Mixed known and unknown tokens."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({
            "[NAME_1]": "John",
            "[SSN_3]": "123-45-6789"
        })
        text = "[NAME_1] [NAME_2] [SSN_3] [PHONE_4]"
        result, restored, unknown = restore(text, store)
        
        assert result == "John [NAME_2] 123-45-6789 [PHONE_4]"
        assert set(restored) == {"[NAME_1]", "[SSN_3]"}
        assert set(unknown) == {"[NAME_2]", "[PHONE_4]"}
    
    def test_restore_complex_types(self):
        """Complex entity type tokens like NAME_PATIENT_1."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({
            "[NAME_PATIENT_1]": "Jane Doe",
            "[NAME_PROVIDER_2]": "Dr. Smith"
        })
        text = "[NAME_PATIENT_1] visited [NAME_PROVIDER_2]"
        result, restored, unknown = restore(text, store)
        
        assert result == "Jane Doe visited Dr. Smith"
    
    def test_restore_preserves_surrounding_text(self):
        """Restoration should preserve all surrounding text."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({
            "[NAME_1]": "John"
        })
        text = "  [NAME_1]  has  spaces  "
        result, restored, unknown = restore(text, store)
        
        assert result == "  John  has  spaces  "
    
    def test_restore_newlines(self):
        """Restoration should handle newlines correctly."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({
            "[NAME_1]": "John",
            "[PHONE_2]": "555-1234"
        })
        text = "[NAME_1]\ncalled\n[PHONE_2]"
        result, restored, unknown = restore(text, store)
        
        assert result == "John\ncalled\n555-1234"
    
    def test_restore_unicode(self):
        """Restoration should handle Unicode values."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({
            "[NAME_1]": "José García"
        })
        text = "Patient: [NAME_1]"
        result, restored, unknown = restore(text, store)
        
        assert result == "Patient: José García"


class TestRestoreEdgeCases:
    """Edge cases and error handling for restore."""
    
    def _create_mock_store(self, token_map: dict) -> Mock:
        """Create a mock TokenStore with predefined token mappings."""
        store = Mock()
        store.get = Mock(side_effect=lambda t, use_safe_harbor=False: token_map.get(t))
        return store
    
    def test_restore_adjacent_tokens(self):
        """Adjacent tokens without space."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({
            "[NAME_1]": "John",
            "[NAME_2]": "Smith"
        })
        text = "[NAME_1][NAME_2]"
        result, restored, unknown = restore(text, store)
        
        assert result == "JohnSmith"
    
    def test_restore_token_at_boundaries(self):
        """Token at start and end of text."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({
            "[NAME_1]": "Start",
            "[NAME_2]": "End"
        })
        text = "[NAME_1] middle [NAME_2]"
        result, restored, unknown = restore(text, store)
        
        assert result == "Start middle End"
    
    def test_restore_token_only(self):
        """Text that is only a token."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({
            "[NAME_1]": "John Smith"
        })
        text = "[NAME_1]"
        result, restored, unknown = restore(text, store)
        
        assert result == "John Smith"
    
    def test_restore_empty_value(self):
        """Token mapping to empty string."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({
            "[NAME_1]": ""
        })
        text = "Hello [NAME_1] there"
        result, restored, unknown = restore(text, store)
        
        assert result == "Hello  there"
        assert restored == ["[NAME_1]"]
    
    def test_restore_value_with_brackets(self):
        """Value that contains brackets (unusual but possible)."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({
            "[NOTE_1]": "[Patient note]"
        })
        text = "See: [NOTE_1]"
        result, restored, unknown = restore(text, store)
        
        assert result == "See: [Patient note]"
    
    def test_restore_special_characters(self):
        """Values with special regex characters."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({
            "[EMAIL_1]": "test@example.com",
            "[URL_2]": "https://example.com/path?q=1&x=2"
        })
        text = "Email: [EMAIL_1] Web: [URL_2]"
        result, restored, unknown = restore(text, store)
        
        assert result == "Email: test@example.com Web: https://example.com/path?q=1&x=2"
    
    def test_restore_multiline_value(self):
        """Value that contains newlines."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({
            "[ADDRESS_1]": "123 Main St\nApt 4\nBoston, MA"
        })
        text = "Address: [ADDRESS_1]"
        result, restored, unknown = restore(text, store)
        
        assert result == "Address: 123 Main St\nApt 4\nBoston, MA"


class TestRestoreIntegration:
    """Integration tests with realistic scenarios."""
    
    def _create_mock_store(self, token_map: dict) -> Mock:
        """Create a mock TokenStore."""
        store = Mock()
        store.get = Mock(side_effect=lambda t, use_safe_harbor=False: token_map.get(t))
        return store
    
    def test_clinical_note_restoration(self):
        """Restore a clinical note with multiple PHI types."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({
            "[NAME_PATIENT_1]": "John Smith",
            "[DOB_2]": "03/15/1965",
            "[SSN_3]": "123-45-6789",
            "[NAME_PROVIDER_4]": "Dr. Jane Wilson",
            "[PHONE_5]": "(555) 123-4567"
        })
        
        redacted = """
PATIENT: [NAME_PATIENT_1]
DOB: [DOB_2]
SSN: [SSN_3]

[NAME_PATIENT_1] was seen by [NAME_PROVIDER_4] today.
Contact: [PHONE_5]
"""
        
        result, restored, unknown = restore(redacted, store)
        
        assert "John Smith" in result
        assert "03/15/1965" in result
        assert "123-45-6789" in result
        assert "Dr. Jane Wilson" in result
        assert "(555) 123-4567" in result
        assert len(unknown) == 0
        # NAME_PATIENT_1 appears twice
        assert restored.count("[NAME_PATIENT_1]") == 2
    
    def test_partial_restoration(self):
        """Some tokens known, some unknown."""
        from chief_resident.pipeline.restorer import restore
        
        store = self._create_mock_store({
            "[NAME_1]": "John"
        })
        
        text = "[NAME_1] called [PHONE_2] about [MRN_3]"
        result, restored, unknown = restore(text, store)
        
        assert "John" in result
        assert "[PHONE_2]" in result  # Left as-is
        assert "[MRN_3]" in result  # Left as-is
        assert len(restored) == 1
        assert len(unknown) == 2
