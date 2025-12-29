"""
Chief Resident - Allowlist Unit Tests
======================================

Tests for context-aware allowlist filtering to reduce false positives.
Validates that safe terms are suppressed while actual PHI is retained.
"""

import pytest
from chief_resident.types import Span, Tier


class TestSafeAllowlist:
    """Tests for safe allowlist terms that should always be suppressed."""
    
    @pytest.fixture
    def allowlist_module(self):
        """Import allowlist module."""
        from chief_resident.pipeline import allowlist
        return allowlist
    
    def test_relative_dates_suppressed(self, allowlist_module):
        """Relative date words should be suppressed."""
        text = "Patient seen today, will follow up tomorrow."
        
        # Create spans for relative dates detected as DATE
        spans = [
            Span(start=13, end=18, text="today", entity_type="DATE", 
                 confidence=0.8, detector="pattern", tier=Tier.PATTERN),
            Span(start=40, end=48, text="tomorrow", entity_type="DATE",
                 confidence=0.75, detector="ml", tier=Tier.ML),
        ]
        
        result = allowlist_module.apply_allowlist(text, spans)
        
        # These should be filtered out
        assert len(result) == 0, "Relative dates should be suppressed"
    
    def test_brand_names_suppressed(self, allowlist_module):
        """Brand names that look like personal names should be suppressed."""
        text = "Patient drinks Dr. Pepper and uses Mr. Clean."
        
        spans = [
            Span(start=15, end=25, text="Dr. Pepper", entity_type="NAME",
                 confidence=0.6, detector="ml", tier=Tier.ML),
            Span(start=35, end=44, text="Mr. Clean", entity_type="NAME",
                 confidence=0.55, detector="ml", tier=Tier.ML),
        ]
        
        result = allowlist_module.apply_allowlist(text, spans)
        
        assert len(result) == 0, "Brand names should be suppressed"


class TestCommonWords:
    """Tests for common words that should be suppressed when detected as names."""
    
    @pytest.fixture
    def allowlist_module(self):
        from chief_resident.pipeline import allowlist
        return allowlist
    
    @pytest.mark.parametrize("word", [
        "if", "the", "and", "or", "but", "is", "was", "are", "were",
        "he", "she", "they", "we", "you", "it",
        "can", "will", "would", "could", "should", "may", "might",
    ])
    def test_common_words_not_names(self, allowlist_module, word):
        """Common English words should not be flagged as names."""
        text = f"Patient {word} presenting with symptoms."
        start = 8
        
        spans = [
            Span(start=start, end=start+len(word), text=word, entity_type="NAME",
                 confidence=0.5, detector="ml", tier=Tier.ML),
        ]
        
        result = allowlist_module.apply_allowlist(text, spans)
        
        assert len(result) == 0, f"Common word '{word}' should be suppressed as NAME"
    
    def test_common_words_retained_for_other_types(self, allowlist_module):
        """Common words should only be suppressed for NAME type."""
        text = "The date is today."
        
        # "today" as DATE should be suppressed (relative date)
        # but "The" as other type might not be
        spans = [
            Span(start=0, end=3, text="The", entity_type="IDENTIFIER",
                 confidence=0.6, detector="ml", tier=Tier.ML),
        ]
        
        result = allowlist_module.apply_allowlist(text, spans)
        
        # Should NOT be suppressed because it's not detected as NAME
        assert len(result) == 1


class TestClinicalLabels:
    """Tests for clinical field labels that should not be detected as PHI."""
    
    @pytest.fixture
    def allowlist_module(self):
        from chief_resident.pipeline import allowlist
        return allowlist
    
    @pytest.mark.parametrize("label", [
        "ssn", "dob", "mrn", "npi", "dea", "phone", "fax", "email",
        "patient", "provider", "physician", "doctor", "nurse",
        "name", "age", "sex", "gender",
        "dx", "hx", "rx", "pmh", "cc", "hpi",
    ])
    def test_clinical_labels_not_names(self, allowlist_module, label):
        """Clinical field labels should not be flagged as names."""
        text = f"Field: {label}: John Smith"
        start = 7
        
        spans = [
            Span(start=start, end=start+len(label), text=label, entity_type="NAME",
                 confidence=0.6, detector="ml", tier=Tier.ML),
        ]
        
        result = allowlist_module.apply_allowlist(text, spans)
        
        assert len(result) == 0, f"Clinical label '{label}' should be suppressed as NAME"


class TestDrugNames:
    """Tests for drug name filtering based on medication context."""
    
    @pytest.fixture
    def allowlist_module(self):
        from chief_resident.pipeline import allowlist
        return allowlist
    
    def test_drug_with_dosage_suppressed(self, allowlist_module):
        """Drug names with dosage context should be suppressed."""
        text = "Patient taking Lisinopril 10mg daily for hypertension."
        
        spans = [
            Span(start=15, end=25, text="Lisinopril", entity_type="NAME",
                 confidence=0.7, detector="ml", tier=Tier.ML),
        ]
        
        result = allowlist_module.apply_allowlist(text, spans)
        
        assert len(result) == 0, "Drug with medication context should be suppressed"
    
    def test_drug_with_frequency_suppressed(self, allowlist_module):
        """Drug names with frequency context should be suppressed."""
        text = "Metformin BID with meals."
        
        spans = [
            Span(start=0, end=9, text="Metformin", entity_type="NAME",
                 confidence=0.65, detector="ml", tier=Tier.ML),
        ]
        
        result = allowlist_module.apply_allowlist(text, spans)
        
        assert len(result) == 0, "Drug with BID context should be suppressed"
    
    def test_drug_without_context_retained(self, allowlist_module):
        """Drug names without medication context might be personal names."""
        text = "I met Allegra at the conference yesterday."
        
        spans = [
            Span(start=6, end=13, text="Allegra", entity_type="NAME",
                 confidence=0.75, detector="ml", tier=Tier.ML),
        ]
        
        result = allowlist_module.apply_allowlist(text, spans)
        
        # Without medication context, "Allegra" could be a name
        assert len(result) == 1, "Drug name without context should be retained (could be name)"
    
    @pytest.mark.parametrize("context", [
        "10mg", "500mg", "daily", "twice daily", "BID", "TID", "QID", "PRN",
        "oral", "IV", "IM", "tablets", "capsules", "prescribed",
    ])
    def test_various_medication_contexts(self, allowlist_module, context):
        """Various medication context indicators should trigger suppression."""
        text = f"Amoxicillin {context} for infection."
        
        spans = [
            Span(start=0, end=11, text="Amoxicillin", entity_type="NAME",
                 confidence=0.6, detector="ml", tier=Tier.ML),
        ]
        
        result = allowlist_module.apply_allowlist(text, spans)
        
        assert len(result) == 0, f"Drug with '{context}' context should be suppressed"


class TestDateContext:
    """Tests for date context filtering."""
    
    @pytest.fixture
    def allowlist_module(self):
        from chief_resident.pipeline import allowlist
        return allowlist
    
    @pytest.mark.parametrize("prefix", [
        "published", "version", "copyright", "fda approved",
        "guideline from", "effective", "revision", "updated", "released",
    ])
    def test_publication_dates_downgraded(self, allowlist_module, prefix):
        """Dates after publication context should have confidence reduced."""
        text = f"{prefix} 01/15/2023"
        start = len(prefix) + 1
        
        spans = [
            Span(start=start, end=start+10, text="01/15/2023", entity_type="DATE",
                 confidence=0.9, detector="pattern", tier=Tier.PATTERN),
        ]
        
        result = allowlist_module.apply_allowlist(text, spans)
        
        assert len(result) == 1
        assert result[0].confidence < 0.9 * 0.5, "Publication date confidence should be reduced"


class TestNumberContext:
    """Tests for number context filtering (room numbers, etc.)."""
    
    @pytest.fixture
    def allowlist_module(self):
        from chief_resident.pipeline import allowlist
        return allowlist
    
    @pytest.mark.parametrize("prefix", [
        "room", "extension", "ext", "lab code",
        "reference", "ref", "lot", "batch",
        "invoice", "order", "case",
    ])
    def test_reference_numbers_downgraded(self, allowlist_module, prefix):
        """Numbers after reference context should have confidence reduced."""
        text = f"{prefix} 12345678"
        start = len(prefix) + 1
        
        spans = [
            Span(start=start, end=start+8, text="12345678", entity_type="MRN",
                 confidence=0.85, detector="pattern", tier=Tier.PATTERN),
        ]
        
        result = allowlist_module.apply_allowlist(text, spans)
        
        assert len(result) == 1
        assert result[0].confidence < 0.85 * 0.5, "Reference number confidence should be reduced"


class TestActualPHIRetained:
    """Tests that actual PHI is not incorrectly filtered."""
    
    @pytest.fixture
    def allowlist_module(self):
        from chief_resident.pipeline import allowlist
        return allowlist
    
    def test_real_names_retained(self, allowlist_module):
        """Real patient names should not be filtered."""
        text = "Patient: John Michael Smith presents with chest pain."
        
        spans = [
            Span(start=9, end=27, text="John Michael Smith", entity_type="NAME_PATIENT",
                 confidence=0.95, detector="pattern", tier=Tier.PATTERN),
        ]
        
        result = allowlist_module.apply_allowlist(text, spans)
        
        assert len(result) == 1
        assert result[0].text == "John Michael Smith"
    
    def test_real_ssn_retained(self, allowlist_module):
        """Real SSN should not be filtered."""
        text = "SSN: 123-45-6789"
        
        spans = [
            Span(start=5, end=16, text="123-45-6789", entity_type="SSN",
                 confidence=0.99, detector="checksum", tier=Tier.CHECKSUM),
        ]
        
        result = allowlist_module.apply_allowlist(text, spans)
        
        assert len(result) == 1
        assert result[0].text == "123-45-6789"
    
    def test_real_dob_retained(self, allowlist_module):
        """Real DOB should not be filtered."""
        text = "Patient DOB: 03/15/1985"
        
        spans = [
            Span(start=13, end=23, text="03/15/1985", entity_type="DATE_DOB",
                 confidence=0.95, detector="pattern", tier=Tier.PATTERN),
        ]
        
        result = allowlist_module.apply_allowlist(text, spans)
        
        assert len(result) == 1


class TestEdgeCases:
    """Edge case tests for allowlist filtering."""
    
    @pytest.fixture
    def allowlist_module(self):
        from chief_resident.pipeline import allowlist
        return allowlist
    
    def test_empty_spans(self, allowlist_module):
        """Empty span list should return empty."""
        result = allowlist_module.apply_allowlist("Some text", [])
        assert result == []
    
    def test_empty_text(self, allowlist_module):
        """Empty text with spans should handle gracefully."""
        spans = [
            Span(start=0, end=4, text="test", entity_type="NAME",
                 confidence=0.9, detector="ml", tier=Tier.ML),
        ]
        # This would be an inconsistent state but should not crash
        result = allowlist_module.apply_allowlist("", spans)
        # May filter or keep depending on implementation
        assert isinstance(result, list)
    
    def test_case_insensitivity(self, allowlist_module):
        """Allowlist matching should be case-insensitive."""
        text = "Patient taking LISINOPRIL 10mg."
        
        spans = [
            Span(start=15, end=25, text="LISINOPRIL", entity_type="NAME",
                 confidence=0.7, detector="ml", tier=Tier.ML),
        ]
        
        result = allowlist_module.apply_allowlist(text, spans)
        
        # Should still be filtered even with uppercase
        assert len(result) == 0, "Uppercase drug name should be filtered"
    
    def test_whitespace_in_span_text(self, allowlist_module):
        """Span text with leading/trailing whitespace should be handled."""
        text = "Patient: today seen"
        
        spans = [
            Span(start=9, end=14, text="today", entity_type="DATE",
                 confidence=0.7, detector="ml", tier=Tier.ML),
        ]
        
        result = allowlist_module.apply_allowlist(text, spans)
        assert len(result) == 0


class TestMedicationContextPatterns:
    """Tests for medication context pattern matching."""
    
    @pytest.fixture
    def allowlist_module(self):
        from chief_resident.pipeline import allowlist
        return allowlist
    
    def test_medication_context_function(self, allowlist_module):
        """Test the medication context detection function directly."""
        # Test with medication context
        text = "Taking Metformin 500mg daily"
        span = Span(start=7, end=16, text="Metformin", entity_type="NAME",
                    confidence=0.7, detector="ml", tier=Tier.ML)
        
        has_context = allowlist_module._has_medication_context(text, span)
        assert has_context, "Should detect medication context with dosage"
    
    def test_no_medication_context(self, allowlist_module):
        """Test when no medication context is present."""
        text = "Met with Allegra at the meeting"
        span = Span(start=9, end=16, text="Allegra", entity_type="NAME",
                    confidence=0.7, detector="ml", tier=Tier.ML)
        
        has_context = allowlist_module._has_medication_context(text, span)
        assert not has_context, "Should not detect medication context without indicators"
