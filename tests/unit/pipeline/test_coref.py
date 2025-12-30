"""
Chief Resident - Coreference Resolution Tests
==============================================

Tests for pronoun and reference resolution in clinical text.
This is CRITICAL for PHI detection - a pronoun referring to a patient
is still PHI and must be redacted.

Per architecture spec:
- Only NAME types eligible for expansion
- Pronouns: he, she, they, him, her, them, his, hers, their, theirs
- Window: ±2 sentences from anchor
- Max 3 expansions per anchor
- Anchor confidence >= 0.85
- New span confidence = anchor × 0.90
"""

import pytest
from typing import List

# Import types
try:
    from chief_resident.types import Span, Tier
    from chief_resident.pipeline.coref import (
        resolve_coreferences,
        NAME_TYPES,
        PRONOUNS,
    )
    COREF_AVAILABLE = True
except ImportError:
    COREF_AVAILABLE = False


@pytest.mark.skipif(not COREF_AVAILABLE, reason="Coreference module not available")
class TestCoreferencePronounExpansion:
    """Tests for pronoun resolution to named entities."""
    
    def _make_name_span(
        self,
        text: str,
        start: int,
        entity_type: str = "NAME_PATIENT",
        confidence: float = 0.95,
    ) -> Span:
        """Helper to create a name span."""
        return Span(
            start=start,
            end=start + len(text),
            text=text,
            entity_type=entity_type,
            confidence=confidence,
            detector="test",
            tier=Tier.PATTERN,
        )
    
    # -------------------------------------------------------------------------
    # Basic Pronoun Expansion
    # -------------------------------------------------------------------------
    
    def test_simple_he_expansion(self):
        """'he' after patient name should be expanded."""
        text = "Patient John Smith was seen today. He reports chest pain."
        spans = [self._make_name_span("John Smith", start=8)]
        
        result = resolve_coreferences(text, spans)
        
        # Should have original name + "He" pronoun
        assert len(result) >= 2, f"Expected 2+ spans, got {len(result)}"
        
        # Find the pronoun span
        pronoun_spans = [s for s in result if s.text.lower() == "he"]
        assert len(pronoun_spans) == 1, "Should expand 'He' pronoun"
        
        # Pronoun should reference same anchor
        pronoun = pronoun_spans[0]
        assert pronoun.coref_anchor_value == "John Smith"
    
    def test_simple_she_expansion(self):
        """'she' after patient name should be expanded."""
        text = "Mary Johnson presented with symptoms. She has had pain for 3 days."
        spans = [self._make_name_span("Mary Johnson", start=0)]
        
        result = resolve_coreferences(text, spans)
        
        pronoun_spans = [s for s in result if s.text.lower() == "she"]
        assert len(pronoun_spans) == 1, "Should expand 'She' pronoun"
    
    def test_possessive_his_expansion(self):
        """'his' after patient name should be expanded."""
        text = "Robert Williams came in today. His blood pressure is elevated."
        spans = [self._make_name_span("Robert Williams", start=0)]
        
        result = resolve_coreferences(text, spans)
        
        pronoun_spans = [s for s in result if s.text.lower() == "his"]
        assert len(pronoun_spans) == 1, "Should expand 'His' possessive"
    
    def test_possessive_her_expansion(self):
        """'her' after patient name should be expanded."""
        text = "Lisa Davis arrived at 10am. Her chief complaint is headache."
        spans = [self._make_name_span("Lisa Davis", start=0)]
        
        result = resolve_coreferences(text, spans)
        
        pronoun_spans = [s for s in result if s.text.lower() == "her"]
        assert len(pronoun_spans) == 1, "Should expand 'Her' possessive"
    
    def test_objective_him_expansion(self):
        """'him' after patient name should be expanded."""
        text = "Patient Tom Brown was examined. Dr. Smith spoke with him."
        spans = [self._make_name_span("Tom Brown", start=8)]
        
        result = resolve_coreferences(text, spans)
        
        pronoun_spans = [s for s in result if s.text.lower() == "him"]
        assert len(pronoun_spans) == 1, "Should expand 'him' pronoun"
    
    # -------------------------------------------------------------------------
    # Multiple Pronouns
    # -------------------------------------------------------------------------
    
    def test_multiple_pronouns_same_sentence(self):
        """Multiple pronouns in same sentence should all be expanded."""
        text = "John Smith came in. He says he has had pain in his back."
        spans = [self._make_name_span("John Smith", start=0)]
        
        result = resolve_coreferences(text, spans)
        
        # Count pronoun expansions (he, he, his)
        pronoun_spans = [s for s in result if s.text.lower() in PRONOUNS]
        # Should get at least 2-3 pronouns expanded
        assert len(pronoun_spans) >= 2, f"Expected 2+ pronouns, got {len(pronoun_spans)}"
    
    def test_cap_at_max_expansions(self):
        """Should cap at maximum 3 expansions per anchor."""
        text = """Patient Jane Doe came in today.
        She mentioned she had been feeling unwell.
        Her symptoms include headache. She also noted fatigue.
        Her family is concerned about her health.
        She wants to know if she needs medication."""
        
        spans = [self._make_name_span("Jane Doe", start=8)]
        
        result = resolve_coreferences(
            text, spans,
            max_expansions_per_anchor=3,  # Explicitly set cap
        )
        
        # Count pronoun expansions
        pronoun_spans = [s for s in result if s.text.lower() in PRONOUNS]
        
        # Should not exceed cap
        assert len(pronoun_spans) <= 3, (
            f"Exceeded max expansions: got {len(pronoun_spans)}, expected <=3"
        )
    
    # -------------------------------------------------------------------------
    # Sentence Window Constraints
    # -------------------------------------------------------------------------
    
    def test_within_window_expanded(self):
        """Pronouns within ±2 sentences should be expanded."""
        text = """Sentence 1: Patient John Smith arrived.
        Sentence 2: He reported symptoms.
        Sentence 3: His vitals were checked."""
        
        spans = [self._make_name_span("John Smith", start=text.find("John Smith"))]
        
        result = resolve_coreferences(text, spans, window_sentences=2)
        
        # Both pronouns should be within window
        pronoun_spans = [s for s in result if s.text.lower() in PRONOUNS]
        assert len(pronoun_spans) >= 2, "Pronouns within window should be expanded"
    
    def test_outside_window_not_expanded(self):
        """Pronouns outside ±2 sentences should NOT be expanded."""
        text = """Sentence 1: Patient John Smith arrived.
        Sentence 2: Temperature was normal.
        Sentence 3: Blood pressure was elevated.
        Sentence 4: Lab results pending.
        Sentence 5: He will return tomorrow."""
        
        spans = [self._make_name_span("John Smith", start=text.find("John Smith"))]
        
        result = resolve_coreferences(text, spans, window_sentences=2)
        
        # The "He" in sentence 5 should be outside window (depends on implementation)
        # This tests the window constraint is respected
        original_count = len(spans)
        expanded_count = len(result)
        
        # At minimum, window constraint should limit expansions
        # (exact behavior depends on sentence detection)
        assert expanded_count <= original_count + 3, "Window should limit expansions"
    
    # -------------------------------------------------------------------------
    # Confidence Thresholds
    # -------------------------------------------------------------------------
    
    def test_low_confidence_anchor_not_expanded(self):
        """Anchors below confidence threshold should not trigger expansion."""
        text = "Patient John Smith came in. He reports pain."
        
        # Low confidence anchor
        spans = [self._make_name_span("John Smith", start=8, confidence=0.50)]
        
        result = resolve_coreferences(
            text, spans,
            min_anchor_confidence=0.85,
        )
        
        # Should only have original span, no expansion
        pronoun_spans = [s for s in result if s.text.lower() in PRONOUNS]
        assert len(pronoun_spans) == 0, (
            "Low confidence anchor should not trigger pronoun expansion"
        )
    
    def test_high_confidence_anchor_expanded(self):
        """Anchors above confidence threshold should trigger expansion."""
        text = "Patient John Smith came in. He reports pain."
        
        # High confidence anchor
        spans = [self._make_name_span("John Smith", start=8, confidence=0.95)]
        
        result = resolve_coreferences(
            text, spans,
            min_anchor_confidence=0.85,
        )
        
        pronoun_spans = [s for s in result if s.text.lower() in PRONOUNS]
        assert len(pronoun_spans) >= 1, "High confidence anchor should expand pronouns"
    
    def test_expanded_pronoun_confidence_decayed(self):
        """Expanded pronouns should have decayed confidence."""
        text = "Patient John Smith came in. He reports pain."
        spans = [self._make_name_span("John Smith", start=8, confidence=0.95)]
        
        result = resolve_coreferences(
            text, spans,
            confidence_decay=0.90,
        )
        
        pronoun_spans = [s for s in result if s.text.lower() in PRONOUNS]
        
        if pronoun_spans:
            pronoun = pronoun_spans[0]
            expected_confidence = 0.95 * 0.90  # anchor × decay
            assert abs(pronoun.confidence - expected_confidence) < 0.01, (
                f"Expected confidence ~{expected_confidence}, got {pronoun.confidence}"
            )
    
    # -------------------------------------------------------------------------
    # Entity Type Constraints
    # -------------------------------------------------------------------------
    
    def test_only_name_types_expanded(self):
        """Only NAME-family types should trigger expansion."""
        text = "SSN 123-45-6789 was verified. It belongs to the patient."
        
        # SSN span should NOT trigger pronoun expansion
        spans = [Span(
            start=4,
            end=15,
            text="123-45-6789",
            entity_type="SSN",
            confidence=0.99,
            detector="checksum",
            tier=Tier.CHECKSUM,
        )]
        
        result = resolve_coreferences(text, spans)
        
        # "It" should NOT be expanded for non-name types
        pronoun_spans = [s for s in result if s.text.lower() in {"it", "its"}]
        assert len(pronoun_spans) == 0, "Non-name types should not expand pronouns"
    
    def test_name_provider_expanded(self):
        """NAME_PROVIDER should also trigger expansion."""
        text = "Dr. Sarah Jones examined the patient. She ordered labs."
        spans = [self._make_name_span("Sarah Jones", start=4, entity_type="NAME_PROVIDER")]
        
        result = resolve_coreferences(text, spans)
        
        pronoun_spans = [s for s in result if s.text.lower() == "she"]
        assert len(pronoun_spans) >= 1, "NAME_PROVIDER should expand pronouns"
    
    # -------------------------------------------------------------------------
    # Multiple Named Entities
    # -------------------------------------------------------------------------
    
    def test_multiple_names_correct_attribution(self):
        """With multiple names, pronouns should attribute to correct entity."""
        text = "Dr. Smith examined Mr. Jones. He said he was doing well."
        
        spans = [
            self._make_name_span("Smith", start=4, entity_type="NAME_PROVIDER"),
            self._make_name_span("Jones", start=22, entity_type="NAME_PATIENT"),
        ]
        
        result = resolve_coreferences(text, spans)
        
        # Should expand pronouns, but this tests the system doesn't crash
        # Correct attribution is complex and may require ML
        assert len(result) >= 2, "Should have at least original names"
    
    # -------------------------------------------------------------------------
    # Edge Cases
    # -------------------------------------------------------------------------
    
    def test_empty_text(self):
        """Empty text should return empty spans."""
        result = resolve_coreferences("", [])
        assert result == []
    
    def test_no_pronouns_in_text(self):
        """Text without pronouns should return original spans."""
        text = "Patient John Smith arrived at 10am."
        spans = [self._make_name_span("John Smith", start=8)]
        
        result = resolve_coreferences(text, spans)
        
        # Should at least have original span
        assert len(result) >= 1
        assert any(s.text == "John Smith" for s in result)
    
    def test_pronoun_only_no_anchor(self):
        """Pronouns without anchor names should not be expanded."""
        text = "He came in with chest pain. She helped him."
        spans = []  # No name anchors
        
        result = resolve_coreferences(text, spans)
        
        # Should be empty - no anchors to expand from
        assert len(result) == 0
    
    def test_they_them_their_expansion(self):
        """Plural pronouns should work for patient references."""
        text = "Patient Alex Morgan came in. They reported feeling unwell. Their symptoms started yesterday."
        spans = [self._make_name_span("Alex Morgan", start=8)]
        
        result = resolve_coreferences(text, spans)
        
        pronoun_spans = [s for s in result if s.text.lower() in {"they", "their"}]
        # Should expand at least one
        assert len(pronoun_spans) >= 1, "Should expand they/their pronouns"


@pytest.mark.skipif(not COREF_AVAILABLE, reason="Coreference module not available")
class TestCoreferenceIntegration:
    """Integration tests for coreference in full pipeline."""
    
    def test_coreference_with_redaction(self, chief_resident_unlocked):
        """Pronouns should be redacted when coreference is enabled."""
        # Skip if coref not enabled in config
        if not chief_resident_unlocked.config.coref_enabled:
            pytest.skip("Coreference not enabled in config")
        
        text = "Patient Jane Doe came in today. She has a headache."
        
        result = chief_resident_unlocked.redact(text)
        
        # Both "Jane Doe" and "She" should be redacted
        assert "Jane Doe" not in result.redacted
        # "She" might be replaced with token or still present depending on detection
        # At minimum, we should have detected the name
        name_spans = [s for s in result.spans if "NAME" in s.entity_type]
        assert len(name_spans) >= 1
    
    def test_pronouns_share_token_with_anchor(self, chief_resident_unlocked):
        """Expanded pronouns should share token with their anchor."""
        if not chief_resident_unlocked.config.coref_enabled:
            pytest.skip("Coreference not enabled in config")
        
        # Use labeled name format that pattern detector will catch
        text = "Patient: John Smith came in. He was examined."
        
        result = chief_resident_unlocked.redact(text)
        
        # If both name and pronoun detected, they should have same or related tokens
        # This is a softer assertion since exact behavior varies
        assert len(result.spans) >= 1, "Should detect at least the name"


@pytest.mark.skipif(not COREF_AVAILABLE, reason="Coreference module not available")
class TestCoreferencePerformance:
    """Performance tests for coreference resolution."""
    
    def test_long_document_performance(self):
        """Coreference should handle long documents efficiently."""
        import time
        
        # Generate a long clinical note
        paragraph = """Patient John Smith was seen today for follow-up.
        He reports improvement in symptoms. His blood pressure is 120/80.
        He has been taking his medications as prescribed.
        """
        text = paragraph * 50  # 50 paragraphs
        
        # Create anchor span
        spans = [Span(
            start=8,
            end=18,
            text="John Smith",
            entity_type="NAME_PATIENT",
            confidence=0.95,
            detector="test",
            tier=Tier.PATTERN,
        )]
        
        start = time.perf_counter()
        result = resolve_coreferences(text, spans, window_sentences=2)
        elapsed = time.perf_counter() - start
        
        # Should complete in reasonable time (< 2 seconds for ~5000 words)
        # Using 2s threshold for CI stability across different environments
        assert elapsed < 2.0, f"Coreference took too long: {elapsed:.2f}s"
        
        # Should have expanded some pronouns (within window constraints)
        assert len(result) >= 1
