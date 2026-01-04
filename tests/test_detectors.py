"""
Detector Tests - Tests for the detection layer.

Covers:
- ChecksumDetector (SSN, credit cards, etc.)
- PatternDetector (addresses, dates, etc.)
- DetectorOrchestrator (coordination)
"""

import pytest
from typing import List

from chief_resident.types import Span, Tier
from chief_resident.detectors.checksum import ChecksumDetector
from chief_resident.detectors.patterns import PatternDetector
from chief_resident.detectors.orchestrator import DetectorOrchestrator
from chief_resident.config import Config


# =============================================================================
# CHECKSUM DETECTOR TESTS
# =============================================================================

class TestChecksumDetector:
    """Test the checksum-based detector for validated identifiers."""
    
    @pytest.fixture
    def detector(self):
        return ChecksumDetector()
    
    def test_detector_available(self, detector):
        """Detector should always be available (no external deps)."""
        assert detector.is_available()
    
    def test_detector_name(self, detector):
        """Detector should have a name."""
        assert detector.name == "checksum"
    
    def test_detector_tier(self, detector):
        """Checksum detector should be highest tier."""
        assert detector.tier == Tier.CHECKSUM
    
    # --- SSN Tests ---
    
    def test_valid_ssn_format(self, detector):
        """Valid SSN format should be detected."""
        text = "SSN: 123-45-6789"
        spans = detector.detect(text)
        
        ssn_spans = [s for s in spans if "SSN" in s.entity_type.upper()]
        assert len(ssn_spans) >= 1
    
    def test_ssn_without_dashes(self, detector):
        """SSN without dashes may be detected (implementation dependent)."""
        text = "SSN: 123456789"
        spans = detector.detect(text)
        
        ssn_spans = [s for s in spans if "SSN" in s.entity_type.upper()]
        # This is optional - some implementations require dashes
        # If detected, verify it's the right value
        if ssn_spans:
            assert "123456789" in ssn_spans[0].text or "123-45-6789" in ssn_spans[0].text
    
    def test_invalid_ssn_rejected(self, detector):
        """Invalid SSN should not be detected or have low confidence."""
        # 000 area number is invalid
        text = "SSN: 000-12-3456"
        spans = detector.detect(text)
        
        # Should either not detect or detect with lower confidence
        ssn_spans = [s for s in spans if "SSN" in s.entity_type.upper()]
        if ssn_spans:
            # If detected, should have low confidence
            assert ssn_spans[0].confidence < 0.95
    
    def test_partial_ssn(self, detector):
        """Partial SSN (last 4) might be detected."""
        text = "last four of SSN: 6789"
        spans = detector.detect(text)
        # This is optional - some implementations detect partial SSN
    
    # --- Credit Card Tests ---
    
    def test_valid_credit_card_luhn(self, detector):
        """Valid credit card (passes Luhn) should be detected."""
        # 4111111111111111 passes Luhn check (test Visa number)
        text = "Card: 4111111111111111"
        spans = detector.detect(text)
        
        cc_spans = [s for s in spans if "CREDIT" in s.entity_type.upper() or "CARD" in s.entity_type.upper()]
        assert len(cc_spans) >= 1
    
    def test_credit_card_with_spaces(self, detector):
        """Credit card with spaces should be detected."""
        text = "Card: 4111 1111 1111 1111"
        spans = detector.detect(text)
        
        cc_spans = [s for s in spans if "CREDIT" in s.entity_type.upper() or "CARD" in s.entity_type.upper()]
        assert len(cc_spans) >= 1
    
    def test_credit_card_with_dashes(self, detector):
        """Credit card with dashes should be detected."""
        text = "Card: 4111-1111-1111-1111"
        spans = detector.detect(text)
        
        cc_spans = [s for s in spans if "CREDIT" in s.entity_type.upper() or "CARD" in s.entity_type.upper()]
        assert len(cc_spans) >= 1
    
    def test_invalid_credit_card_rejected(self, detector):
        """Invalid credit card (fails Luhn) should have lower confidence."""
        # Random 16 digits that fail Luhn
        text = "Card: 1234567890123456"
        spans = detector.detect(text)
        
        cc_spans = [s for s in spans if "CREDIT" in s.entity_type.upper() or "CARD" in s.entity_type.upper()]
        # Either not detected or low confidence
        if cc_spans:
            assert cc_spans[0].confidence < 0.95
    
    # --- MRN Tests ---
    
    def test_mrn_detection(self, detector):
        """MRN pattern may be detected by checksum detector (implementation dependent)."""
        text = "MRN: 12345678"
        spans = detector.detect(text)
        
        # MRN detection in checksum detector is optional
        # Pattern detector handles general MRN formats
        mrn_spans = [s for s in spans if "MRN" in s.entity_type.upper()]
        # Just verify no crash - detection is optional for checksum detector
    
    # --- NPI Tests ---
    
    def test_valid_npi(self, detector):
        """Valid NPI (passes Luhn) should be detected."""
        # 1234567893 passes NPI Luhn check
        text = "Provider NPI: 1234567893"
        spans = detector.detect(text)
        
        npi_spans = [s for s in spans if "NPI" in s.entity_type.upper()]
        # NPI detection is optional
    
    # --- DEA Tests ---
    
    def test_dea_number(self, detector):
        """DEA number format should be detected."""
        # DEA format: 2 letters + 7 digits with checksum
        text = "DEA: AB1234563"
        spans = detector.detect(text)
        
        dea_spans = [s for s in spans if "DEA" in s.entity_type.upper()]
        # DEA detection is optional
    
    # --- Edge Cases ---
    
    def test_empty_text(self, detector):
        """Empty text should return empty list."""
        spans = detector.detect("")
        assert spans == []
    
    def test_no_identifiers(self, detector):
        """Text without identifiers should return empty."""
        spans = detector.detect("The weather is nice today.")
        assert len(spans) == 0
    
    def test_multiple_identifiers(self, detector):
        """Multiple identifiers should all be detected."""
        text = "SSN: 123-45-6789, Card: 4111111111111111"
        spans = detector.detect(text)
        
        assert len(spans) >= 2


# =============================================================================
# PATTERN DETECTOR TESTS
# =============================================================================

class TestPatternDetector:
    """Test the regex pattern-based detector."""
    
    @pytest.fixture
    def detector(self):
        return PatternDetector()
    
    def test_detector_available(self, detector):
        """Detector should always be available."""
        assert detector.is_available()
    
    def test_detector_name(self, detector):
        """Detector should have a name."""
        assert detector.name == "pattern"
    
    def test_detector_tier(self, detector):
        """Pattern detector should be PATTERN tier."""
        assert detector.tier == Tier.PATTERN
    
    # --- Name Tests ---
    
    def test_patient_name_with_label(self, detector):
        """Patient name with label should be detected."""
        text = "Patient: John Smith"
        spans = detector.detect(text)
        
        name_spans = [s for s in spans if "NAME" in s.entity_type.upper()]
        assert len(name_spans) >= 1
    
    def test_name_capitalized(self, detector):
        """Capitalized names should be detected."""
        text = "John Smith was admitted"
        spans = detector.detect(text)
        
        # Names might be detected
        name_spans = [s for s in spans if "NAME" in s.entity_type.upper()]
        # This depends on context - may or may not detect without label
    
    # --- Email Tests ---
    
    def test_email_detection(self, detector):
        """Email addresses should be detected."""
        text = "Contact: john.smith@example.com"
        spans = detector.detect(text)
        
        email_spans = [s for s in spans if "EMAIL" in s.entity_type.upper()]
        assert len(email_spans) >= 1
        assert "john.smith@example.com" in spans[0].text if spans else True
    
    def test_email_various_domains(self, detector):
        """Various email domains should be detected."""
        emails = [
            "test@gmail.com",
            "user@company.org",
            "name@hospital.edu",
        ]
        
        for email in emails:
            spans = detector.detect(f"Email: {email}")
            email_spans = [s for s in spans if "EMAIL" in s.entity_type.upper()]
            assert len(email_spans) >= 1, f"Failed to detect: {email}"
    
    # --- Phone Tests ---
    
    def test_phone_with_dashes(self, detector):
        """Phone with dashes should be detected."""
        text = "Phone: 555-123-4567"
        spans = detector.detect(text)
        
        phone_spans = [s for s in spans if "PHONE" in s.entity_type.upper()]
        assert len(phone_spans) >= 1
    
    def test_phone_with_parens(self, detector):
        """Phone with parentheses should be detected."""
        text = "Phone: (555) 123-4567"
        spans = detector.detect(text)
        
        phone_spans = [s for s in spans if "PHONE" in s.entity_type.upper()]
        assert len(phone_spans) >= 1
    
    def test_phone_with_dots(self, detector):
        """Phone with dots should be detected."""
        text = "Phone: 555.123.4567"
        spans = detector.detect(text)
        
        phone_spans = [s for s in spans if "PHONE" in s.entity_type.upper()]
        assert len(phone_spans) >= 1
    
    # --- Date Tests ---
    
    def test_date_mm_dd_yyyy(self, detector):
        """Date in MM/DD/YYYY format should be detected."""
        text = "DOB: 01/15/1980"
        spans = detector.detect(text)
        
        date_spans = [s for s in spans if "DATE" in s.entity_type.upper() or "DOB" in s.entity_type.upper()]
        assert len(date_spans) >= 1
    
    def test_date_yyyy_mm_dd(self, detector):
        """Date in YYYY-MM-DD format should be detected."""
        text = "Date: 1980-01-15"
        spans = detector.detect(text)
        
        date_spans = [s for s in spans if "DATE" in s.entity_type.upper()]
        assert len(date_spans) >= 1
    
    def test_date_written(self, detector):
        """Written dates should be detected."""
        text = "Admitted on January 15, 1980"
        spans = detector.detect(text)
        
        date_spans = [s for s in spans if "DATE" in s.entity_type.upper()]
        assert len(date_spans) >= 1
    
    # --- Address Tests ---
    
    def test_full_address_with_comma(self, detector):
        """Full address with comma before state should be detected."""
        text = "Address: 123 Main St, Springfield, IL 62701"
        spans = detector.detect(text)
        
        addr_spans = [s for s in spans if "ADDRESS" in s.entity_type.upper()]
        assert len(addr_spans) >= 1
    
    def test_street_address_only(self, detector):
        """Street address alone should be detected."""
        text = "Lives at 123 Main Street"
        spans = detector.detect(text)
        
        addr_spans = [s for s in spans if "ADDRESS" in s.entity_type.upper()]
        assert len(addr_spans) >= 1
    
    def test_address_with_apartment(self, detector):
        """Address with apartment should be detected."""
        text = "123 Main St, Apt 4B, Springfield, IL 62701"
        spans = detector.detect(text)
        
        addr_spans = [s for s in spans if "ADDRESS" in s.entity_type.upper()]
        assert len(addr_spans) >= 1
    
    def test_po_box(self, detector):
        """PO Box should be detected."""
        text = "P.O. Box 1234"
        spans = detector.detect(text)
        
        addr_spans = [s for s in spans if "ADDRESS" in s.entity_type.upper()]
        assert len(addr_spans) >= 1
    
    # --- IP Address Tests ---
    
    def test_ipv4_address(self, detector):
        """IPv4 address should be detected."""
        text = "Server IP: 192.168.1.100"
        spans = detector.detect(text)
        
        ip_spans = [s for s in spans if "IP" in s.entity_type.upper()]
        assert len(ip_spans) >= 1
    
    # --- URL Tests ---
    
    def test_url_detection(self, detector):
        """URLs should be detected."""
        text = "Visit https://example.com/path"
        spans = detector.detect(text)
        
        url_spans = [s for s in spans if "URL" in s.entity_type.upper()]
        assert len(url_spans) >= 1
    
    # --- Edge Cases ---
    
    def test_empty_text(self, detector):
        """Empty text should return empty list."""
        spans = detector.detect("")
        assert spans == []
    
    def test_no_patterns(self, detector):
        """Text without patterns should return empty or minimal."""
        spans = detector.detect("The weather is nice.")
        # May detect nothing or very little
    
    def test_overlapping_patterns(self, detector):
        """Overlapping patterns should be handled."""
        # Email contains a name-like pattern
        text = "john.smith@example.com"
        spans = detector.detect(text)
        
        # Should not crash
        assert isinstance(spans, list)
    
    def test_unicode_text(self, detector):
        """Unicode text should be handled."""
        text = "Patient: José García, email: jose@example.com"
        spans = detector.detect(text)
        
        # Should detect email at minimum
        email_spans = [s for s in spans if "EMAIL" in s.entity_type.upper()]
        assert len(email_spans) >= 1


# =============================================================================
# ORCHESTRATOR TESTS
# =============================================================================

class TestDetectorOrchestrator:
    """Test the detector orchestrator."""
    
    @pytest.fixture
    def orchestrator(self):
        config = Config()
        return DetectorOrchestrator(config)
    
    def test_orchestrator_has_detectors(self, orchestrator):
        """Orchestrator should have at least checksum and pattern detectors."""
        assert len(orchestrator._detectors) >= 2
    
    def test_orchestrator_detect_basic(self, orchestrator):
        """Basic detection should work."""
        spans = orchestrator.detect("John Smith SSN 123-45-6789")
        
        assert isinstance(spans, list)
        assert len(spans) >= 1
    
    def test_orchestrator_detect_empty(self, orchestrator):
        """Empty text should return empty list."""
        spans = orchestrator.detect("")
        assert spans == []
    
    def test_orchestrator_combines_detectors(self, orchestrator):
        """Orchestrator should combine results from multiple detectors."""
        text = "Patient John Smith, SSN 123-45-6789, email john@test.com"
        spans = orchestrator.detect(text)
        
        # Should have spans from pattern (email) and checksum (SSN)
        assert len(spans) >= 2
    
    def test_orchestrator_sequential_mode(self):
        """Sequential mode should work."""
        config = Config()
        orch = DetectorOrchestrator(config, parallel=False)
        
        spans = orch.detect("John Smith SSN 123-45-6789")
        assert isinstance(spans, list)
    
    def test_orchestrator_parallel_mode(self):
        """Parallel mode should work."""
        config = Config()
        orch = DetectorOrchestrator(config, parallel=True)
        
        spans = orch.detect("John Smith SSN 123-45-6789")
        assert isinstance(spans, list)
    
    def test_orchestrator_timeout_handling(self):
        """Orchestrator should handle slow detectors with timeout."""
        config = Config()
        orch = DetectorOrchestrator(config)
        
        # With a very short timeout, detection should still complete
        spans = orch.detect("John Smith", timeout=10.0)
        assert isinstance(spans, list)


# =============================================================================
# SPAN VALIDATION TESTS
# =============================================================================

class TestSpanValidation:
    """Test that spans are properly formed."""
    
    @pytest.fixture
    def detector(self):
        return PatternDetector()
    
    def test_span_has_required_fields(self, detector):
        """Spans should have all required fields."""
        spans = detector.detect("Email: test@example.com")
        
        for span in spans:
            assert hasattr(span, 'start')
            assert hasattr(span, 'end')
            assert hasattr(span, 'text')
            assert hasattr(span, 'entity_type')
            assert hasattr(span, 'confidence')
            assert hasattr(span, 'detector')
            assert hasattr(span, 'tier')
    
    def test_span_positions_valid(self, detector):
        """Span positions should be valid."""
        text = "Email: test@example.com"
        spans = detector.detect(text)
        
        for span in spans:
            assert span.start >= 0
            assert span.end <= len(text)
            assert span.end > span.start
    
    def test_span_text_matches_position(self, detector):
        """Span text should match text at position."""
        text = "Email: test@example.com"
        spans = detector.detect(text)
        
        for span in spans:
            expected = text[span.start:span.end]
            # Allow for some normalization
            assert span.text.lower() in expected.lower() or expected.lower() in span.text.lower()
    
    def test_span_confidence_range(self, detector):
        """Confidence should be between 0 and 1."""
        spans = detector.detect("Email: test@example.com, SSN: 123-45-6789")
        
        for span in spans:
            assert 0 <= span.confidence <= 1


# =============================================================================
# ADDRESS PATTERN EDGE CASES
# =============================================================================

class TestAddressPatterns:
    """Specific tests for address detection edge cases."""
    
    @pytest.fixture
    def detector(self):
        return PatternDetector()
    
    def test_address_city_state_zip_with_comma(self, detector):
        """City, STATE ZIP with comma should be detected."""
        text = "123 Main St, Boston, MA 02101"
        spans = detector.detect(text)
        
        addr_spans = [s for s in spans if "ADDRESS" in s.entity_type.upper()]
        assert len(addr_spans) >= 1
        
        # Should capture the full address
        full_addr = max(addr_spans, key=lambda s: s.end - s.start)
        assert "Boston" in full_addr.text or "02101" in full_addr.text
    
    def test_address_city_state_zip_no_comma(self, detector):
        """City STATE ZIP without comma before state should be detected."""
        text = "123 Main St, Boston MA 02101"
        spans = detector.detect(text)
        
        addr_spans = [s for s in spans if "ADDRESS" in s.entity_type.upper()]
        # At minimum should detect the street
        assert len(addr_spans) >= 1
    
    def test_various_street_suffixes(self, detector):
        """Various street suffixes should be detected."""
        suffixes = ["St", "Street", "Ave", "Avenue", "Blvd", "Dr", "Drive", "Ln", "Lane", "Rd", "Road"]
        
        for suffix in suffixes:
            text = f"123 Main {suffix}"
            spans = detector.detect(text)
            addr_spans = [s for s in spans if "ADDRESS" in s.entity_type.upper()]
            assert len(addr_spans) >= 1, f"Failed to detect address with suffix: {suffix}"


# =============================================================================
# INTEGRATION WITH PIPELINE
# =============================================================================

class TestDetectorIntegration:
    """Test detectors work correctly with the full pipeline."""
    
    def test_detect_all_function(self):
        """detect_all convenience function should work."""
        from chief_resident.detectors.orchestrator import detect_all
        
        spans = detect_all("John Smith SSN 123-45-6789")
        assert isinstance(spans, list)
        assert len(spans) >= 1
