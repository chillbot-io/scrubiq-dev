"""
Chief Resident - Merger Unit Tests
===================================

Tests for authority-based span merging.
Validates that overlapping spans are merged correctly based on tier priority.
"""

import pytest
from chief_resident.types import Span, Tier


class TestTypeNormalization:
    """Tests for entity type normalization."""
    
    @pytest.fixture
    def merger_module(self):
        from chief_resident.pipeline import merger
        return merger
    
    @pytest.mark.parametrize("input_type,expected_type", [
        # Names
        ("PERSON", "NAME"),
        ("PER", "NAME"),
        ("PATIENT", "NAME_PATIENT"),
        ("DOCTOR", "NAME_PROVIDER"),
        ("PHYSICIAN", "NAME_PROVIDER"),
        ("NURSE", "NAME_PROVIDER"),
        ("FIRSTNAME", "NAME"),
        ("LASTNAME", "NAME"),
        # Locations
        ("GPE", "ADDRESS"),
        ("LOC", "ADDRESS"),
        ("STREET_ADDRESS", "ADDRESS"),
        ("ZIPCODE", "ZIP"),
        ("LOCATION_ZIP", "ZIP"),
        # Identifiers
        ("US_SSN", "SSN"),
        ("SOCIAL_SECURITY", "SSN"),
        ("MEDICAL_RECORD", "MRN"),
        ("CREDIT_CARD_NUMBER", "CREDIT_CARD"),
        # Contact
        ("PHONE_NUMBER", "PHONE"),
        ("EMAIL_ADDRESS", "EMAIL"),
        ("FAX_NUMBER", "FAX"),
        # Dates
        ("BIRTHDAY", "DATE_DOB"),
        ("DOB", "DATE_DOB"),
        ("DATE_TIME", "DATE"),
        # Provider IDs
        ("NATIONAL_PROVIDER_IDENTIFIER", "NPI"),
        ("DEA_NUMBER", "DEA"),
    ])
    def test_type_normalization(self, merger_module, input_type, expected_type):
        """Entity types should be normalized to canonical forms."""
        result = merger_module.normalize_type(input_type)
        assert result == expected_type
    
    def test_unknown_type_unchanged(self, merger_module):
        """Unknown types should pass through unchanged."""
        result = merger_module.normalize_type("UNKNOWN_TYPE_XYZ")
        assert result == "UNKNOWN_TYPE_XYZ"


class TestHealthcareFacilityValidation:
    """Tests for healthcare facility name validation."""
    
    @pytest.fixture
    def merger_module(self):
        from chief_resident.pipeline import merger
        return merger
    
    @pytest.mark.parametrize("facility_name", [
        "Mayo Clinic",
        "Johns Hopkins Hospital",
        "Cleveland Clinic",
        "Memorial Hospital",
        "University Medical Center",
        "St. Mary's Hospital",
        "Kaiser Permanente",
        "Children's Hospital",
        "Veterans Administration",
        "Community Health Center",
    ])
    def test_valid_healthcare_facilities(self, merger_module, facility_name):
        """Known healthcare facilities should be recognized."""
        assert merger_module.is_valid_healthcare_facility(facility_name), \
            f"'{facility_name}' should be recognized as healthcare facility"
    
    @pytest.mark.parametrize("company_name", [
        "Apple Inc",
        "Microsoft Corporation",
        "Amazon Web Services",
        "Google LLC",
        "Acme Products",
    ])
    def test_non_healthcare_companies(self, merger_module, company_name):
        """Generic company names should not be recognized as healthcare facilities."""
        assert not merger_module.is_valid_healthcare_facility(company_name), \
            f"'{company_name}' should NOT be recognized as healthcare facility"


class TestSpanMerging:
    """Tests for span merging logic."""
    
    @pytest.fixture
    def merger_module(self):
        from chief_resident.pipeline import merger
        return merger
    
    def test_empty_spans(self, merger_module):
        """Empty span list should return empty."""
        result = merger_module.merge_spans([])
        assert result == []
    
    def test_single_span(self, merger_module):
        """Single span should pass through."""
        spans = [
            Span(start=0, end=10, text="John Smith", entity_type="NAME",
                 confidence=0.9, detector="pattern", tier=Tier.PATTERN),
        ]
        
        result = merger_module.merge_spans(spans)
        
        assert len(result) == 1
        assert result[0].text == "John Smith"
    
    def test_non_overlapping_spans_preserved(self, merger_module):
        """Non-overlapping spans should all be preserved."""
        spans = [
            Span(start=0, end=10, text="John Smith", entity_type="NAME",
                 confidence=0.9, detector="pattern", tier=Tier.PATTERN),
            Span(start=20, end=31, text="123-45-6789", entity_type="SSN",
                 confidence=0.95, detector="checksum", tier=Tier.CHECKSUM),
            Span(start=40, end=54, text="(555) 123-4567", entity_type="PHONE",
                 confidence=0.85, detector="pattern", tier=Tier.PATTERN),
        ]
        
        result = merger_module.merge_spans(spans)
        
        assert len(result) == 3
    
    def test_overlapping_spans_higher_tier_wins(self, merger_module):
        """Higher tier detector should win for overlapping spans."""
        # Same position, different detectors
        spans = [
            Span(start=0, end=16, text="4111111111111111", entity_type="CREDIT_CARD",
                 confidence=0.7, detector="ml", tier=Tier.ML),
            Span(start=0, end=16, text="4111111111111111", entity_type="CREDIT_CARD",
                 confidence=0.85, detector="pattern", tier=Tier.PATTERN),
            Span(start=0, end=16, text="4111111111111111", entity_type="CREDIT_CARD",
                 confidence=0.99, detector="checksum", tier=Tier.CHECKSUM),
        ]
        
        result = merger_module.merge_spans(spans)
        
        assert len(result) == 1
        assert result[0].tier == Tier.CHECKSUM, "Checksum (highest tier) should win"
        assert result[0].detector == "checksum"
    
    def test_same_tier_higher_confidence_wins(self, merger_module):
        """Within same tier, higher confidence should win."""
        spans = [
            Span(start=0, end=10, text="John Smith", entity_type="NAME",
                 confidence=0.7, detector="pattern", tier=Tier.PATTERN),
            Span(start=0, end=10, text="John Smith", entity_type="NAME",
                 confidence=0.95, detector="pattern", tier=Tier.PATTERN),
        ]
        
        result = merger_module.merge_spans(spans)
        
        assert len(result) == 1
        assert result[0].confidence == 0.95
    
    def test_partial_overlap_longer_higher_tier_wins(self, merger_module):
        """For partial overlaps, authority ranking determines winner."""
        spans = [
            # ML detector found shorter span
            Span(start=0, end=4, text="John", entity_type="NAME",
                 confidence=0.8, detector="ml", tier=Tier.ML),
            # Pattern detector found longer span (higher tier)
            Span(start=0, end=10, text="John Smith", entity_type="NAME",
                 confidence=0.85, detector="pattern", tier=Tier.PATTERN),
        ]
        
        result = merger_module.merge_spans(spans)
        
        # Pattern detector should win (higher tier)
        assert len(result) == 1
        assert result[0].text == "John Smith"
        assert result[0].tier == Tier.PATTERN
    
    def test_sorted_by_position(self, merger_module):
        """Result should be sorted by start position."""
        spans = [
            Span(start=50, end=60, text="later text", entity_type="NAME",
                 confidence=0.9, detector="pattern", tier=Tier.PATTERN),
            Span(start=0, end=10, text="first text", entity_type="NAME",
                 confidence=0.9, detector="pattern", tier=Tier.PATTERN),
            Span(start=25, end=35, text="middle txt", entity_type="NAME",
                 confidence=0.9, detector="pattern", tier=Tier.PATTERN),
        ]
        
        result = merger_module.merge_spans(spans)
        
        assert len(result) == 3
        assert result[0].start == 0
        assert result[1].start == 25
        assert result[2].start == 50


class TestConfidenceFiltering:
    """Tests for confidence threshold filtering."""
    
    @pytest.fixture
    def merger_module(self):
        from chief_resident.pipeline import merger
        return merger
    
    def test_low_confidence_filtered(self, merger_module):
        """Spans below confidence threshold should be filtered."""
        spans = [
            Span(start=0, end=10, text="John Smith", entity_type="NAME",
                 confidence=0.3, detector="ml", tier=Tier.ML),  # Below default 0.50
        ]
        
        result = merger_module.merge_spans(spans, min_confidence=0.50)
        
        assert len(result) == 0, "Low confidence span should be filtered"
    
    def test_at_threshold_retained(self, merger_module):
        """Spans at exactly the confidence threshold should be retained."""
        spans = [
            Span(start=0, end=10, text="John Smith", entity_type="NAME",
                 confidence=0.50, detector="ml", tier=Tier.ML),
        ]
        
        result = merger_module.merge_spans(spans, min_confidence=0.50)
        
        assert len(result) == 1, "Span at threshold should be retained"
    
    def test_custom_threshold(self, merger_module):
        """Custom confidence threshold should be respected."""
        spans = [
            Span(start=0, end=10, text="John Smith", entity_type="NAME",
                 confidence=0.6, detector="ml", tier=Tier.ML),
        ]
        
        result = merger_module.merge_spans(spans, min_confidence=0.7)
        
        assert len(result) == 0, "Span below custom threshold should be filtered"


class TestContextOnlyTypes:
    """Tests for context-only type filtering."""
    
    @pytest.fixture
    def merger_module(self):
        from chief_resident.pipeline import merger
        return merger
    
    @pytest.mark.parametrize("context_type", [
        "DRUG",
        "LAB_TEST",
        "DIAGNOSIS",
        "PROCEDURE",
        "PAYER",
        "PROFESSION",
    ])
    def test_context_only_types_filtered(self, merger_module, context_type):
        """Context-only types should be filtered from output."""
        spans = [
            Span(start=0, end=10, text="some value", entity_type=context_type,
                 confidence=0.9, detector="ml", tier=Tier.ML),
        ]
        
        result = merger_module.merge_spans(spans)
        
        assert len(result) == 0, f"Context-only type '{context_type}' should be filtered"


class TestFacilityFiltering:
    """Tests for facility name filtering."""
    
    @pytest.fixture
    def merger_module(self):
        from chief_resident.pipeline import merger
        return merger
    
    def test_healthcare_facility_retained(self, merger_module):
        """Healthcare facility names should be retained."""
        spans = [
            Span(start=0, end=11, text="Mayo Clinic", entity_type="FACILITY",
                 confidence=0.9, detector="ml", tier=Tier.ML),
        ]
        
        result = merger_module.merge_spans(spans)
        
        assert len(result) == 1, "Healthcare facility should be retained"
    
    def test_generic_company_filtered(self, merger_module):
        """Generic company names should be filtered when detected as FACILITY."""
        spans = [
            Span(start=0, end=9, text="Apple Inc", entity_type="FACILITY",
                 confidence=0.9, detector="ml", tier=Tier.ML),
        ]
        
        result = merger_module.merge_spans(spans)
        
        assert len(result) == 0, "Generic company should be filtered"


class TestNameTypeNormalization:
    """Tests for context-based NAME type normalization."""
    
    @pytest.fixture
    def merger_module(self):
        from chief_resident.pipeline import merger
        return merger
    
    def test_provider_name_with_dr_prefix(self, merger_module):
        """Names preceded by 'Dr.' should remain NAME_PROVIDER."""
        text = "Seen by Dr. Jane Wilson today."
        spans = [
            Span(start=11, end=22, text="Jane Wilson", entity_type="NAME_PROVIDER",
                 confidence=0.9, detector="ml", tier=Tier.ML),
        ]
        
        result = merger_module.normalize_name_types(spans, text)
        
        assert result[0].entity_type == "NAME_PROVIDER"
    
    def test_provider_name_with_md_suffix(self, merger_module):
        """Names followed by 'MD' should remain NAME_PROVIDER."""
        text = "Jane Wilson, MD evaluated the patient."
        spans = [
            Span(start=0, end=11, text="Jane Wilson", entity_type="NAME_PROVIDER",
                 confidence=0.9, detector="ml", tier=Tier.ML),
        ]
        
        result = merger_module.normalize_name_types(spans, text)
        
        assert result[0].entity_type == "NAME_PROVIDER"
    
    def test_patient_name_with_patient_prefix(self, merger_module):
        """Names preceded by 'Patient:' should remain NAME_PATIENT."""
        text = "Patient: John Smith presents with symptoms."
        spans = [
            Span(start=9, end=19, text="John Smith", entity_type="NAME_PATIENT",
                 confidence=0.9, detector="ml", tier=Tier.ML),
        ]
        
        result = merger_module.normalize_name_types(spans, text)
        
        assert result[0].entity_type == "NAME_PATIENT"
    
    def test_name_without_context_normalized(self, merger_module):
        """Names without context should be normalized to generic NAME."""
        text = "Contact John Smith for details."
        spans = [
            Span(start=8, end=18, text="John Smith", entity_type="NAME_PROVIDER",
                 confidence=0.9, detector="ml", tier=Tier.ML),
        ]
        
        result = merger_module.normalize_name_types(spans, text)
        
        # Without provider context, should fall back to NAME
        assert result[0].entity_type == "NAME"
    
    def test_relative_name_with_relationship(self, merger_module):
        """Names with family relationship context should remain NAME_RELATIVE."""
        text = "Emergency contact: Mother: Mary Smith"
        spans = [
            Span(start=27, end=37, text="Mary Smith", entity_type="NAME_RELATIVE",
                 confidence=0.9, detector="ml", tier=Tier.ML),
        ]
        
        result = merger_module.normalize_name_types(spans, text)
        
        assert result[0].entity_type == "NAME_RELATIVE"


class TestDeduplication:
    """Tests for exact deduplication logic."""
    
    @pytest.fixture
    def merger_module(self):
        from chief_resident.pipeline import merger
        return merger
    
    def test_exact_duplicates_deduplicated(self, merger_module):
        """Exact duplicate spans should be deduplicated."""
        spans = [
            Span(start=0, end=10, text="John Smith", entity_type="NAME",
                 confidence=0.8, detector="ml", tier=Tier.ML),
            Span(start=0, end=10, text="John Smith", entity_type="NAME",
                 confidence=0.9, detector="ml", tier=Tier.ML),
            Span(start=0, end=10, text="John Smith", entity_type="NAME",
                 confidence=0.7, detector="ml", tier=Tier.ML),
        ]
        
        result = merger_module.merge_spans(spans)
        
        assert len(result) == 1
        assert result[0].confidence == 0.9, "Highest confidence should be kept"
    
    def test_different_types_not_deduplicated(self, merger_module):
        """Same position but different types should not be deduplicated."""
        spans = [
            Span(start=0, end=10, text="1234567890", entity_type="PHONE",
                 confidence=0.8, detector="pattern", tier=Tier.PATTERN),
            Span(start=0, end=10, text="1234567890", entity_type="MRN",
                 confidence=0.7, detector="pattern", tier=Tier.PATTERN),
        ]
        
        result = merger_module.merge_spans(spans)
        
        # Both should be kept (but will compete for position)
        # Higher confidence wins for overlap resolution
        assert len(result) == 1  # Overlap resolution picks one
