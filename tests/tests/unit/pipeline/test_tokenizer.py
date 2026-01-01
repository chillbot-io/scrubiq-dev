"""
Unit tests for pipeline/tokenizer.py - PHI tokenization.

Tests the tokenization process that replaces detected PHI spans
with standardized tokens like [NAME_1], [SSN_2], etc.
"""

import pytest
from unittest.mock import Mock, MagicMock
from dataclasses import dataclass


class TestTokenize:
    """Test tokenize() function."""
    
    def _create_span(self, start: int, end: int, text: str, entity_type: str, 
                     confidence: float = 0.95, safe_harbor_value: str = None,
                     coref_anchor_value: str = None):
        """Create a mock Span object."""
        from chief_resident.types import Span, Tier
        return Span(
            start=start,
            end=end,
            text=text,
            entity_type=entity_type,
            confidence=confidence,
            detector="test",
            tier=Tier.ML,
            safe_harbor_value=safe_harbor_value or f"[{entity_type}]",
            coref_anchor_value=coref_anchor_value
        )
    
    def _create_mock_store(self):
        """Create a mock TokenStore that generates sequential tokens."""
        store = Mock()
        token_counter = {}
        
        def get_or_create(value, entity_type, safe_harbor_value):
            # Use entity type prefix for counter
            prefix = entity_type.split("_")[0]  # NAME_PATIENT -> NAME
            if prefix not in token_counter:
                token_counter[prefix] = 0
            token_counter[prefix] += 1
            return f"[{entity_type}_{token_counter[prefix]}]"
        
        store.get_or_create = Mock(side_effect=get_or_create)
        return store
    
    def test_import_module(self):
        """Module should be importable."""
        from chief_resident.pipeline.tokenizer import tokenize
        assert tokenize is not None
    
    def test_tokenize_empty_text(self):
        """Empty text should return empty result."""
        from chief_resident.pipeline.tokenizer import tokenize
        
        store = self._create_mock_store()
        result, spans = tokenize("", [], store)
        
        assert result == ""
        assert spans == []
    
    def test_tokenize_no_spans(self):
        """Text with no spans should be unchanged."""
        from chief_resident.pipeline.tokenizer import tokenize
        
        store = self._create_mock_store()
        text = "This text has no PHI."
        result, spans = tokenize(text, [], store)
        
        assert result == text
        assert spans == []
    
    def test_tokenize_single_span(self):
        """Single span should be tokenized."""
        from chief_resident.pipeline.tokenizer import tokenize
        
        store = self._create_mock_store()
        text = "Hello John Smith how are you"
        spans = [self._create_span(6, 16, "John Smith", "NAME")]
        
        result, result_spans = tokenize(text, spans, store)
        
        assert "[NAME_" in result
        assert "John Smith" not in result
        assert result_spans[0].token is not None
    
    def test_tokenize_multiple_spans(self):
        """Multiple spans should all be tokenized."""
        from chief_resident.pipeline.tokenizer import tokenize
        
        store = self._create_mock_store()
        text = "John Smith called 555-123-4567 on 01/15/2023"
        spans = [
            self._create_span(0, 10, "John Smith", "NAME"),
            self._create_span(18, 30, "555-123-4567", "PHONE"),
            self._create_span(34, 44, "01/15/2023", "DATE")
        ]
        
        result, result_spans = tokenize(text, spans, store)
        
        assert "John Smith" not in result
        assert "555-123-4567" not in result
        assert "01/15/2023" not in result
        assert "[NAME_" in result
        assert "[PHONE_" in result
        assert "[DATE_" in result
    
    def test_tokenize_preserves_text_outside_spans(self):
        """Text outside spans should be preserved."""
        from chief_resident.pipeline.tokenizer import tokenize
        
        store = self._create_mock_store()
        text = "Hello John there"
        spans = [self._create_span(6, 10, "John", "NAME")]
        
        result, _ = tokenize(text, spans, store)
        
        assert result.startswith("Hello ")
        assert result.endswith(" there")
    
    def test_tokenize_span_at_start(self):
        """Span at start of text."""
        from chief_resident.pipeline.tokenizer import tokenize
        
        store = self._create_mock_store()
        text = "John called today"
        spans = [self._create_span(0, 4, "John", "NAME")]
        
        result, _ = tokenize(text, spans, store)
        
        assert result.endswith(" called today")
        assert result.startswith("[NAME_")
    
    def test_tokenize_span_at_end(self):
        """Span at end of text."""
        from chief_resident.pipeline.tokenizer import tokenize
        
        store = self._create_mock_store()
        text = "Call John"
        spans = [self._create_span(5, 9, "John", "NAME")]
        
        result, _ = tokenize(text, spans, store)
        
        assert result.startswith("Call ")
        assert "[NAME_" in result
    
    def test_tokenize_adjacent_spans(self):
        """Adjacent spans without space between."""
        from chief_resident.pipeline.tokenizer import tokenize
        
        store = self._create_mock_store()
        text = "JohnSmith"  # No space
        spans = [
            self._create_span(0, 4, "John", "NAME"),
            self._create_span(4, 9, "Smith", "NAME")
        ]
        
        result, _ = tokenize(text, spans, store)
        
        # Both should be tokenized
        assert "John" not in result
        assert "Smith" not in result
    
    def test_tokenize_populates_token_field(self):
        """Spans should have token field populated after tokenization."""
        from chief_resident.pipeline.tokenizer import tokenize
        
        store = self._create_mock_store()
        text = "Call John at 555-1234"
        spans = [
            self._create_span(5, 9, "John", "NAME"),
            self._create_span(13, 21, "555-1234", "PHONE")
        ]
        
        result, result_spans = tokenize(text, spans, store)
        
        for span in result_spans:
            assert span.token is not None
            assert span.token.startswith("[")
            assert span.token.endswith("]")
    
    def test_tokenize_coref_uses_anchor(self):
        """Coref spans should use anchor value for token lookup."""
        from chief_resident.pipeline.tokenizer import tokenize
        
        store = Mock()
        calls = []
        def track_get_or_create(value, entity_type, safe_harbor_value):
            calls.append(value)
            return f"[{entity_type}_1]"
        store.get_or_create = Mock(side_effect=track_get_or_create)
        
        text = "John said he is fine"
        spans = [
            self._create_span(0, 4, "John", "NAME"),
            self._create_span(10, 12, "he", "NAME", coref_anchor_value="John")
        ]
        
        result, _ = tokenize(text, spans, store)
        
        # "he" should use "John" for lookup, not "he"
        assert "John" in calls
        # "he" should NOT be in calls - it uses coref_anchor_value
        assert calls.count("John") == 2  # Both use "John"
    
    def test_tokenize_order_independence(self):
        """Tokenization should work regardless of span order in input."""
        from chief_resident.pipeline.tokenizer import tokenize
        
        store = self._create_mock_store()
        text = "A B C D E"
        
        # Spans in reverse order
        spans = [
            self._create_span(8, 9, "E", "NAME"),
            self._create_span(4, 5, "C", "NAME"),
            self._create_span(0, 1, "A", "NAME"),
        ]
        
        result, result_spans = tokenize(text, spans, store)
        
        # All should be tokenized
        assert "A" not in result or "[" in result
        assert "C" not in result or "[" in result
        assert "E" not in result or "[" in result


class TestTokenizeEdgeCases:
    """Edge cases and special scenarios for tokenization."""
    
    def _create_span(self, start: int, end: int, text: str, entity_type: str,
                     safe_harbor_value: str = None, coref_anchor_value: str = None):
        from chief_resident.types import Span, Tier
        return Span(
            start=start,
            end=end,
            text=text,
            entity_type=entity_type,
            confidence=0.95,
            detector="test",
            tier=Tier.ML,
            safe_harbor_value=safe_harbor_value or "REDACTED",
            coref_anchor_value=coref_anchor_value
        )
    
    def _create_mock_store(self):
        store = Mock()
        counter = [0]
        def get_or_create(value, entity_type, safe_harbor_value):
            counter[0] += 1
            return f"[{entity_type}_{counter[0]}]"
        store.get_or_create = Mock(side_effect=get_or_create)
        return store
    
    def test_tokenize_unicode_text(self):
        """Unicode text should be handled correctly."""
        from chief_resident.pipeline.tokenizer import tokenize
        
        store = self._create_mock_store()
        text = "Patient José García visited today"
        # "José García" is 11 characters, starting at position 8
        spans = [self._create_span(8, 19, "José García", "NAME")]
        
        result, _ = tokenize(text, spans, store)
        
        assert "José García" not in result
        assert "[NAME_" in result
        assert "Patient " in result
        assert " visited today" in result
    
    def test_tokenize_multiline_text(self):
        """Multiline text should be handled correctly."""
        from chief_resident.pipeline.tokenizer import tokenize
        
        store = self._create_mock_store()
        text = "Name: John\nPhone: 555-1234\nDOB: 01/01/1980"
        # Position check: Name:(5) space(5) John(6-9) \n(10)
        # Phone:(16) space(17) 555-1234(18-25) \n(26)
        # DOB:(30) space(31) 01/01/1980(32-41)
        spans = [
            self._create_span(6, 10, "John", "NAME"),
            self._create_span(18, 26, "555-1234", "PHONE"),
            self._create_span(32, 42, "01/01/1980", "DOB")
        ]
        
        result, _ = tokenize(text, spans, store)
        
        assert "Name: [NAME_" in result
        assert "Phone: [PHONE_" in result
        assert "DOB: [DOB_" in result
    
    def test_tokenize_long_text(self):
        """Long text with many spans."""
        from chief_resident.pipeline.tokenizer import tokenize
        
        store = self._create_mock_store()
        # Create text with 100 names
        names = [f"Name{i}" for i in range(100)]
        text = " ".join(names)
        
        spans = []
        pos = 0
        for name in names:
            spans.append(self._create_span(pos, pos + len(name), name, "NAME"))
            pos += len(name) + 1
        
        result, result_spans = tokenize(text, spans, store)
        
        # All names should be tokenized
        for name in names:
            assert name not in result
        assert len(result_spans) == 100
    
    def test_tokenize_same_value_different_types(self):
        """Same value with different entity types."""
        from chief_resident.pipeline.tokenizer import tokenize
        
        store = self._create_mock_store()
        # "2023" could be a year or part of an ID
        text = "Year 2023 ID 2023"
        spans = [
            self._create_span(5, 9, "2023", "DATE"),
            self._create_span(13, 17, "2023", "ID")
        ]
        
        result, result_spans = tokenize(text, spans, store)
        
        # Should have different tokens for different types
        assert "[DATE_" in result
        assert "[ID_" in result
    
    def test_tokenize_complex_entity_types(self):
        """Complex entity types with underscores."""
        from chief_resident.pipeline.tokenizer import tokenize
        
        store = Mock()
        store.get_or_create = Mock(return_value="[NAME_PATIENT_1]")
        
        text = "Patient John Smith"
        spans = [self._create_span(8, 18, "John Smith", "NAME_PATIENT")]
        
        result, _ = tokenize(text, spans, store)
        
        assert "[NAME_PATIENT_1]" in result
    
    def test_tokenize_empty_span_text(self):
        """Span with empty text (edge case) should raise validation error."""
        # Invalid span with start >= end should be caught during Span creation
        from chief_resident.types import Span, Tier
        
        with pytest.raises(ValueError, match="start.*>=.*end"):
            # This should fail because start=5, end=5 means length 0
            Span(start=5, end=5, text="", entity_type="NAME",
                 confidence=0.9, detector="test", tier=Tier.ML)


class TestTokenizeStoreInteraction:
    """Test interaction with TokenStore."""
    
    def _create_span(self, start: int, end: int, text: str, entity_type: str,
                     safe_harbor_value: str = "REDACTED", coref_anchor_value: str = None):
        from chief_resident.types import Span, Tier
        return Span(
            start=start,
            end=end,
            text=text,
            entity_type=entity_type,
            confidence=0.95,
            detector="test",
            tier=Tier.ML,
            safe_harbor_value=safe_harbor_value,
            coref_anchor_value=coref_anchor_value
        )
    
    def test_store_called_with_correct_params(self):
        """Store should be called with correct parameters."""
        from chief_resident.pipeline.tokenizer import tokenize
        
        store = Mock()
        store.get_or_create = Mock(return_value="[NAME_1]")
        
        text = "Hello John Smith"
        spans = [self._create_span(6, 16, "John Smith", "NAME", "Patient A")]
        
        tokenize(text, spans, store)
        
        store.get_or_create.assert_called_once_with(
            value="John Smith",
            entity_type="NAME",
            safe_harbor_value="Patient A"
        )
    
    def test_store_called_with_coref_anchor(self):
        """Store should use coref_anchor_value when present."""
        from chief_resident.pipeline.tokenizer import tokenize
        
        store = Mock()
        store.get_or_create = Mock(return_value="[NAME_1]")
        
        text = "John said he was fine"
        spans = [
            self._create_span(0, 4, "John", "NAME", "Patient A"),
            self._create_span(10, 12, "he", "NAME", "Patient A", coref_anchor_value="John")
        ]
        
        tokenize(text, spans, store)
        
        # Both calls should use "John" as the value (coref anchor)
        calls = store.get_or_create.call_args_list
        assert calls[0][1]["value"] == "John"
        assert calls[1][1]["value"] == "John"  # Uses coref anchor
    
    def test_store_returns_consistent_tokens(self):
        """Same value+type should get same token from store."""
        from chief_resident.pipeline.tokenizer import tokenize
        
        token_cache = {}
        def cached_get_or_create(value, entity_type, safe_harbor_value):
            key = (value, entity_type)
            if key not in token_cache:
                token_cache[key] = f"[{entity_type}_{len(token_cache)+1}]"
            return token_cache[key]
        
        store = Mock()
        store.get_or_create = Mock(side_effect=cached_get_or_create)
        
        text = "John met John again"
        spans = [
            self._create_span(0, 4, "John", "NAME"),
            self._create_span(9, 13, "John", "NAME")
        ]
        
        result, result_spans = tokenize(text, spans, store)
        
        # Both "John" should get the same token
        assert result_spans[0].token == result_spans[1].token


class TestTokenizeIntegration:
    """Integration tests with realistic scenarios."""
    
    def _create_span(self, start: int, end: int, text: str, entity_type: str,
                     safe_harbor_value: str = None):
        from chief_resident.types import Span, Tier
        return Span(
            start=start,
            end=end,
            text=text,
            entity_type=entity_type,
            confidence=0.95,
            detector="test",
            tier=Tier.ML,
            safe_harbor_value=safe_harbor_value or "REDACTED"
        )
    
    def _create_mock_store(self):
        store = Mock()
        counter = {}
        def get_or_create(value, entity_type, safe_harbor_value):
            if entity_type not in counter:
                counter[entity_type] = 0
            counter[entity_type] += 1
            return f"[{entity_type}_{counter[entity_type]}]"
        store.get_or_create = Mock(side_effect=get_or_create)
        return store
    
    def test_clinical_note_tokenization(self):
        """Tokenize a realistic clinical note."""
        from chief_resident.pipeline.tokenizer import tokenize
        
        store = self._create_mock_store()
        
        text = """PATIENT: John Smith
DOB: 03/15/1965
SSN: 123-45-6789
MRN: MRN123456

John Smith presented today with complaints of chest pain.
Dr. Jane Wilson performed the examination.
Contact: (555) 123-4567"""
        
        spans = [
            self._create_span(9, 19, "John Smith", "NAME_PATIENT"),
            self._create_span(25, 35, "03/15/1965", "DOB"),
            self._create_span(41, 52, "123-45-6789", "SSN"),
            self._create_span(58, 67, "MRN123456", "MRN"),
            self._create_span(69, 79, "John Smith", "NAME_PATIENT"),
            self._create_span(131, 142, "Jane Wilson", "NAME_PROVIDER"),
            self._create_span(179, 193, "(555) 123-4567", "PHONE"),
        ]
        
        result, result_spans = tokenize(text, spans, store)
        
        # Verify all PHI is redacted
        assert "John Smith" not in result
        assert "03/15/1965" not in result
        assert "123-45-6789" not in result
        assert "MRN123456" not in result
        assert "Jane Wilson" not in result
        assert "(555) 123-4567" not in result
        
        # Verify structure preserved
        assert "PATIENT:" in result
        assert "DOB:" in result
        assert "SSN:" in result
        assert "Contact:" in result
        
        # Verify tokens present
        assert "[NAME_PATIENT_" in result
        assert "[DOB_" in result
        assert "[SSN_" in result
        assert "[MRN_" in result
        assert "[NAME_PROVIDER_" in result
        assert "[PHONE_" in result
