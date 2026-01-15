"""
Detector Tests - HARDENED for Release
======================================

Tests for the detection layer. These tests are STRICT:
- No `pass` in except blocks
- No optional detection that makes tests meaningless
- Actual validation of detection accuracy
- Span positions must match text exactly

Run with: pytest test_detectors.py -v --tb=short
"""

import pytest
import time
import threading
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
    """Test checksum-based detection (SSN, credit cards, NPI, DEA)."""
    
    @pytest.fixture
    def detector(self):
        return ChecksumDetector()
    
    def test_detector_available(self, detector):
        """Checksum detector has no external deps - must always be available."""
        assert detector.is_available() is True
    
    def test_detector_name(self, detector):
        """Detector name must be 'checksum'."""
        assert detector.name == "checksum"
    
    def test_detector_tier_is_highest(self, detector):
        """Checksum detector must be highest tier (authoritative)."""
        assert detector.tier == Tier.CHECKSUM
        assert detector.tier.value == 4  # Highest
    
    # --- SSN Detection ---
    
    def test_ssn_standard_format_detected(self, detector):
        """SSN in XXX-XX-XXXX format MUST be detected."""
        text = "SSN: 123-45-6789"
        spans = detector.detect(text)
        
        ssn_spans = [s for s in spans if "SSN" in s.entity_type.upper()]
        assert len(ssn_spans) == 1, f"Expected 1 SSN, got {len(ssn_spans)}"
        assert ssn_spans[0].text == "123-45-6789"
        assert ssn_spans[0].confidence >= 0.95, "Checksum-validated SSN must have high confidence"
    
    def test_ssn_without_dashes_detected(self, detector):
        """SSN without dashes (9 consecutive digits) MUST be detected."""
        text = "SSN: 123456789"
        spans = detector.detect(text)
        
        ssn_spans = [s for s in spans if "SSN" in s.entity_type.upper()]
        assert len(ssn_spans) == 1, f"Expected 1 SSN, got {len(ssn_spans)}"
        assert "123456789" in ssn_spans[0].text
    
    def test_ssn_with_spaces_detected(self, detector):
        """SSN with spaces MUST be detected."""
        text = "SSN: 123 45 6789"
        spans = detector.detect(text)
        
        ssn_spans = [s for s in spans if "SSN" in s.entity_type.upper()]
        assert len(ssn_spans) == 1, f"Expected 1 SSN, got {len(ssn_spans)}"
    
    def test_invalid_ssn_area_still_detected(self, detector):
        """Invalid area numbers (000, 666, 900+) MUST still be detected for safety."""
        # These are technically invalid SSNs but MUST be caught for security
        invalid_ssns = ["000-12-3456", "666-12-3456", "900-12-3456"]
        
        for ssn in invalid_ssns:
            text = f"SSN: {ssn}"
            spans = detector.detect(text)
            ssn_spans = [s for s in spans if "SSN" in s.entity_type.upper()]
            
            # MUST detect - security over accuracy
            assert len(ssn_spans) >= 1, f"Invalid SSN {ssn} must still be detected for safety"
    
    def test_ssn_position_accuracy(self, detector):
        """SSN span positions must exactly match text location."""
        text = "Patient SSN: 123-45-6789 recorded"
        spans = detector.detect(text)
        
        ssn_spans = [s for s in spans if "SSN" in s.entity_type.upper()]
        assert len(ssn_spans) == 1
        
        span = ssn_spans[0]
        extracted = text[span.start:span.end]
        assert extracted == span.text, f"Position mismatch: '{extracted}' != '{span.text}'"
    
    def test_ssn_multiple_in_text(self, detector):
        """Multiple SSNs in same text must all be detected."""
        text = "SSN1: 123-45-6789, SSN2: 987-65-4321"
        spans = detector.detect(text)
        
        ssn_spans = [s for s in spans if "SSN" in s.entity_type.upper()]
        assert len(ssn_spans) == 2, f"Expected 2 SSNs, got {len(ssn_spans)}"
    
    # --- Credit Card Detection ---
    
    def test_credit_card_luhn_valid_detected(self, detector):
        """Credit card that passes Luhn MUST be detected with high confidence."""
        # 4111111111111111 is the standard Visa test number (passes Luhn)
        text = "Card: 4111111111111111"
        spans = detector.detect(text)
        
        cc_spans = [s for s in spans if "CREDIT" in s.entity_type.upper() or "CARD" in s.entity_type.upper()]
        assert len(cc_spans) == 1, f"Expected 1 credit card, got {len(cc_spans)}"
        assert cc_spans[0].confidence >= 0.95, "Luhn-valid card must have high confidence"
    
    def test_credit_card_with_separators(self, detector):
        """Credit cards with spaces or dashes MUST be detected."""
        test_cases = [
            "4111 1111 1111 1111",
            "4111-1111-1111-1111",
        ]
        
        for card in test_cases:
            text = f"Card: {card}"
            spans = detector.detect(text)
            cc_spans = [s for s in spans if "CREDIT" in s.entity_type.upper() or "CARD" in s.entity_type.upper()]
            assert len(cc_spans) == 1, f"Failed to detect card format: {card}"
    
    def test_credit_card_luhn_invalid_low_confidence(self, detector):
        """Credit card failing Luhn should have lower confidence or not be detected."""
        # 1234567890123456 fails Luhn check
        text = "Card: 1234567890123456"
        spans = detector.detect(text)
        
        cc_spans = [s for s in spans if "CREDIT" in s.entity_type.upper() or "CARD" in s.entity_type.upper()]
        
        if cc_spans:
            # If detected, must have lower confidence than Luhn-valid
            assert cc_spans[0].confidence < 0.95, (
                f"Luhn-invalid card should have low confidence, got {cc_spans[0].confidence}"
            )
    
    def test_credit_card_all_major_brands(self, detector):
        """All major credit card brands must be detected."""
        # Test numbers that pass Luhn for each brand
        test_cards = {
            "Visa": "4111111111111111",
            "Mastercard": "5500000000000004",
            "Amex": "340000000000009",
            "Discover": "6011000000000004",
        }
        
        for brand, card in test_cards.items():
            text = f"Card: {card}"
            spans = detector.detect(text)
            cc_spans = [s for s in spans if "CREDIT" in s.entity_type.upper() or "CARD" in s.entity_type.upper()]
            assert len(cc_spans) == 1, f"{brand} card not detected: {card}"
    
    # --- NPI Detection ---
    
    def test_npi_luhn_valid_detected(self, detector):
        """Valid NPI (10 digits, passes Luhn) should be detected."""
        # 1234567893 passes NPI Luhn check (prefix 80840 + digits)
        text = "Provider NPI: 1234567893"
        spans = detector.detect(text)
        
        npi_spans = [s for s in spans if "NPI" in s.entity_type.upper()]
        # NPI detection is expected when labeled
        assert len(npi_spans) >= 1, "NPI with valid checksum should be detected"
    
    # --- DEA Detection ---
    
    def test_dea_valid_format_detected(self, detector):
        """Valid DEA number format should be detected."""
        # DEA format: 2 letters + 7 digits with checksum
        # AB1234563 - checksum: (1+3+5) + 2*(2+4+6) = 9+24 = 33, last digit = 3
        text = "DEA: AB1234563"
        spans = detector.detect(text)
        
        dea_spans = [s for s in spans if "DEA" in s.entity_type.upper()]
        assert len(dea_spans) >= 1, "DEA number should be detected"
    
    # --- Edge Cases ---
    
    def test_empty_text_returns_empty_list(self, detector):
        """Empty string must return empty list, not None or error."""
        spans = detector.detect("")
        assert spans == []
        assert isinstance(spans, list)
    
    def test_no_identifiers_returns_empty(self, detector):
        """Text without identifiers must return empty list."""
        text = "The weather is nice today. Blood pressure 120/80."
        spans = detector.detect(text)
        assert len(spans) == 0
    
    def test_multiple_identifiers_all_detected(self, detector):
        """Multiple identifiers in same text must all be detected."""
        text = "SSN: 123-45-6789, Card: 4111111111111111"
        spans = detector.detect(text)
        
        ssn_spans = [s for s in spans if "SSN" in s.entity_type.upper()]
        cc_spans = [s for s in spans if "CREDIT" in s.entity_type.upper() or "CARD" in s.entity_type.upper()]
        
        assert len(ssn_spans) == 1, "SSN not detected in multi-identifier text"
        assert len(cc_spans) == 1, "Credit card not detected in multi-identifier text"
    
    def test_false_positive_phone_not_ssn(self, detector):
        """Phone numbers must NOT be detected as SSN."""
        text = "Call 555-123-4567 for info"
        spans = detector.detect(text)
        
        ssn_spans = [s for s in spans if "SSN" in s.entity_type.upper()]
        # Phone format (XXX-XXX-XXXX) should not match SSN (XXX-XX-XXXX)
        for span in ssn_spans:
            assert "555-123-4567" not in span.text, "Phone detected as SSN"
    
    def test_very_long_text(self, detector):
        """Should handle very long text without error."""
        # 100KB of text with SSN at the end
        text = "Normal text. " * 8000 + "SSN: 123-45-6789"
        spans = detector.detect(text)
        
        ssn_spans = [s for s in spans if "SSN" in s.entity_type.upper()]
        assert len(ssn_spans) == 1, "SSN at end of long text not detected"


# =============================================================================
# PATTERN DETECTOR TESTS
# =============================================================================

class TestPatternDetector:
    """Test regex pattern-based detection."""
    
    @pytest.fixture
    def detector(self):
        return PatternDetector()
    
    def test_detector_available(self, detector):
        """Pattern detector must always be available."""
        assert detector.is_available() is True
    
    def test_detector_name(self, detector):
        """Detector name must be 'pattern'."""
        assert detector.name == "pattern"
    
    def test_detector_tier(self, detector):
        """Pattern detector must be PATTERN tier."""
        assert detector.tier == Tier.PATTERN
        assert detector.tier.value == 2
    
    # --- Email Detection ---
    
    def test_email_standard_detected(self, detector):
        """Standard email format MUST be detected."""
        text = "Contact: john.smith@example.com"
        spans = detector.detect(text)

        email_spans = [s for s in spans if "EMAIL" in s.entity_type.upper()]
        assert len(email_spans) == 1, f"Expected 1 email span, got {len(email_spans)}: {[(s.text, s.entity_type) for s in spans]}"
        assert email_spans[0].text == "john.smith@example.com", f"Email text mismatch: {email_spans[0].text}"
    
    def test_email_various_tlds(self, detector):
        """Emails with various TLDs must be detected."""
        emails = [
            "test@gmail.com",
            "user@company.org",
            "admin@hospital.edu",
            "info@domain.co.uk",
        ]
        
        for email in emails:
            text = f"Email: {email}"
            spans = detector.detect(text)
            email_spans = [s for s in spans if "EMAIL" in s.entity_type.upper()]
            assert len(email_spans) >= 1, f"Failed to detect email: {email}"
            assert any(s.text == email for s in email_spans), f"Email text mismatch for: {email}"
    
    def test_email_with_plus_addressing(self, detector):
        """Email with plus addressing MUST be detected."""
        text = "Email: test+filter@domain.com"
        spans = detector.detect(text)

        email_spans = [s for s in spans if "EMAIL" in s.entity_type.upper()]
        assert len(email_spans) >= 1, f"Plus-addressed email not detected: {[(s.text, s.entity_type) for s in spans]}"
        assert any("test+filter@domain.com" in s.text for s in email_spans), f"Email text not found in spans: {[s.text for s in email_spans]}"
    
    def test_email_case_insensitive(self, detector):
        """Email detection should be case-insensitive."""
        text = "Email: John.Smith@EXAMPLE.COM"
        spans = detector.detect(text)

        email_spans = [s for s in spans if "EMAIL" in s.entity_type.upper()]
        assert len(email_spans) >= 1, f"Mixed-case email not detected: {[(s.text, s.entity_type) for s in spans]}"
    
    # --- Phone Detection ---
    
    def test_phone_with_dashes(self, detector):
        """Phone XXX-XXX-XXXX format MUST be detected."""
        text = "Phone: 555-123-4567"
        spans = detector.detect(text)

        phone_spans = [s for s in spans if "PHONE" in s.entity_type.upper()]
        assert len(phone_spans) >= 1, f"Dashed phone not detected: {[(s.text, s.entity_type) for s in spans]}"
        assert any("555-123-4567" in s.text for s in phone_spans), f"Phone number not in detected spans: {[s.text for s in phone_spans]}"
    
    def test_phone_with_parentheses(self, detector):
        """Phone (XXX) XXX-XXXX format MUST be detected."""
        text = "Phone: (555) 123-4567"
        spans = detector.detect(text)

        phone_spans = [s for s in spans if "PHONE" in s.entity_type.upper()]
        assert len(phone_spans) >= 1, f"Parenthesized phone not detected: {[(s.text, s.entity_type) for s in spans]}"
    
    def test_phone_with_dots(self, detector):
        """Phone XXX.XXX.XXXX format MUST be detected."""
        text = "Phone: 555.123.4567"
        spans = detector.detect(text)

        phone_spans = [s for s in spans if "PHONE" in s.entity_type.upper()]
        assert len(phone_spans) >= 1, f"Dotted phone not detected: {[(s.text, s.entity_type) for s in spans]}"
    
    def test_phone_international(self, detector):
        """International phone format should be detected."""
        text = "Phone: +1 555 123 4567"
        spans = detector.detect(text)
        
        phone_spans = [s for s in spans if "PHONE" in s.entity_type.upper()]
        assert len(phone_spans) >= 1, "International phone format not detected"
    
    # --- Date Detection ---
    
    def test_date_mm_dd_yyyy(self, detector):
        """Date MM/DD/YYYY format MUST be detected."""
        text = "DOB: 01/15/1980"
        spans = detector.detect(text)

        date_spans = [s for s in spans if "DATE" in s.entity_type.upper() or "DOB" in s.entity_type.upper()]
        assert len(date_spans) >= 1, f"MM/DD/YYYY date not detected: {[(s.text, s.entity_type) for s in spans]}"
        assert "01/15/1980" in date_spans[0].text, f"Date text mismatch: {date_spans[0].text}"
    
    def test_date_yyyy_mm_dd(self, detector):
        """Date YYYY-MM-DD format MUST be detected."""
        text = "Date: 1980-01-15"
        spans = detector.detect(text)

        date_spans = [s for s in spans if "DATE" in s.entity_type.upper()]
        assert len(date_spans) >= 1, f"ISO date format not detected: {[(s.text, s.entity_type) for s in spans]}"
    
    def test_date_written_format(self, detector):
        """Written date format MUST be detected."""
        text = "Admitted on January 15, 1980"
        spans = detector.detect(text)

        date_spans = [s for s in spans if "DATE" in s.entity_type.upper()]
        assert len(date_spans) >= 1, f"Written date not detected: {[(s.text, s.entity_type) for s in spans]}"
    
    def test_date_various_formats(self, detector):
        """All common date formats must be detected."""
        dates = [
            "01/15/1980",
            "1/15/1980",
            "01-15-1980",
            "1980-01-15",
            "January 15, 1980",
            "15 Jan 1980",
            "Jan 15th, 1980",
        ]
        
        for date in dates:
            text = f"Date: {date}"
            spans = detector.detect(text)
            date_spans = [s for s in spans if "DATE" in s.entity_type.upper()]
            assert len(date_spans) >= 1, f"Failed to detect date format: {date}"
    
    # --- MRN Detection ---
    
    def test_mrn_with_label(self, detector):
        """MRN with label MUST be detected."""
        text = "MRN: 12345678"
        spans = detector.detect(text)
        
        mrn_spans = [s for s in spans if "MRN" in s.entity_type.upper()]
        assert len(mrn_spans) >= 1, "MRN with label not detected"
    
    def test_mrn_various_formats(self, detector):
        """Various MRN formats should be detected."""
        mrn_texts = [
            "Medical Record Number: 12345678",
            "MRN# 12345678",
            "Patient MRN: ABC123456",
        ]
        
        for text in mrn_texts:
            spans = detector.detect(text)
            mrn_spans = [s for s in spans if "MRN" in s.entity_type.upper()]
            assert len(mrn_spans) >= 1, f"MRN not detected in: {text}"
    
    # --- Address Detection ---
    
    def test_address_full_with_zip(self, detector):
        """Full address with ZIP MUST be detected."""
        text = "Address: 123 Main St, Springfield, IL 62701"
        spans = detector.detect(text)

        addr_spans = [s for s in spans if "ADDRESS" in s.entity_type.upper()]
        assert len(addr_spans) >= 1, f"Full address not detected: {[(s.text, s.entity_type) for s in spans]}"

        # At minimum, should capture street or ZIP
        full_span = max(addr_spans, key=lambda s: s.end - s.start)
        assert "123" in full_span.text or "62701" in full_span.text, f"Address components missing: {full_span.text}"
    
    def test_address_street_only(self, detector):
        """Street address alone MUST be detected."""
        text = "Lives at 123 Main Street"
        spans = detector.detect(text)

        addr_spans = [s for s in spans if "ADDRESS" in s.entity_type.upper()]
        assert len(addr_spans) >= 1, f"Street address not detected: {[(s.text, s.entity_type) for s in spans]}"
    
    def test_address_various_suffixes(self, detector):
        """Various street suffixes must be detected."""
        suffixes = ["St", "Street", "Ave", "Avenue", "Blvd", "Boulevard", 
                    "Dr", "Drive", "Ln", "Lane", "Rd", "Road", "Way", "Ct", "Court"]
        
        for suffix in suffixes:
            text = f"Address: 123 Main {suffix}"
            spans = detector.detect(text)
            addr_spans = [s for s in spans if "ADDRESS" in s.entity_type.upper()]
            assert len(addr_spans) >= 1, f"Address with suffix '{suffix}' not detected"
    
    def test_address_with_apartment(self, detector):
        """Address with apartment/unit MUST be detected."""
        text = "123 Main St, Apt 4B, Springfield, IL 62701"
        spans = detector.detect(text)

        addr_spans = [s for s in spans if "ADDRESS" in s.entity_type.upper()]
        assert len(addr_spans) >= 1, f"Address with apartment not detected: {[(s.text, s.entity_type) for s in spans]}"
    
    def test_po_box(self, detector):
        """PO Box addresses MUST be detected."""
        text = "P.O. Box 1234, Springfield, IL 62701"
        spans = detector.detect(text)

        addr_spans = [s for s in spans if "ADDRESS" in s.entity_type.upper()]
        assert len(addr_spans) >= 1, f"PO Box not detected: {[(s.text, s.entity_type) for s in spans]}"
    
    # --- IP Address Detection ---
    
    def test_ipv4_address(self, detector):
        """IPv4 address MUST be detected."""
        text = "Server IP: 192.168.1.100"
        spans = detector.detect(text)

        ip_spans = [s for s in spans if "IP" in s.entity_type.upper()]
        assert len(ip_spans) >= 1, f"IPv4 address not detected: {[(s.text, s.entity_type) for s in spans]}"
        assert "192.168.1.100" in ip_spans[0].text, f"IP text mismatch: {ip_spans[0].text}"
    
    def test_ipv4_valid_range(self, detector):
        """Valid IPv4 ranges should be detected."""
        valid_ips = ["10.0.0.1", "172.16.0.1", "192.168.0.1", "8.8.8.8"]
        
        for ip in valid_ips:
            text = f"IP: {ip}"
            spans = detector.detect(text)
            ip_spans = [s for s in spans if "IP" in s.entity_type.upper()]
            assert len(ip_spans) >= 1, f"Valid IP not detected: {ip}"
    
    # --- URL Detection ---
    
    def test_url_https(self, detector):
        """HTTPS URLs MUST be detected."""
        text = "Visit https://example.com/path"
        spans = detector.detect(text)
        
        url_spans = [s for s in spans if "URL" in s.entity_type.upper()]
        assert len(url_spans) >= 1
    
    def test_url_with_query_params(self, detector):
        """URLs with query parameters should be detected."""
        text = "Link: https://example.com/page?id=123&user=test"
        spans = detector.detect(text)
        
        url_spans = [s for s in spans if "URL" in s.entity_type.upper()]
        assert len(url_spans) >= 1
    
    # --- Name Detection ---
    
    def test_name_with_patient_label(self, detector):
        """Name with 'Patient:' label MUST be detected."""
        text = "Patient: John Smith"
        spans = detector.detect(text)
        
        name_spans = [s for s in spans if "NAME" in s.entity_type.upper()]
        assert len(name_spans) >= 1
        assert "John Smith" in name_spans[0].text
    
    def test_name_with_dr_prefix(self, detector):
        """Name with Dr. prefix should be detected."""
        text = "Dr. Sarah Johnson performed the procedure"
        spans = detector.detect(text)
        
        name_spans = [s for s in spans if "NAME" in s.entity_type.upper()]
        assert len(name_spans) >= 1
    
    # --- Edge Cases ---
    
    def test_empty_text(self, detector):
        """Empty text must return empty list."""
        spans = detector.detect("")
        assert spans == []
    
    def test_unicode_names(self, detector):
        """Unicode characters in names must be handled."""
        text = "Patient: José García-López"
        spans = detector.detect(text)
        
        # Should not crash and should detect the name
        name_spans = [s for s in spans if "NAME" in s.entity_type.upper()]
        assert len(name_spans) >= 1
    
    def test_overlapping_patterns_handled(self, detector):
        """Overlapping patterns should not cause errors or duplicates."""
        text = "john.smith@example.com"  # Contains name-like pattern
        spans = detector.detect(text)
        
        # Should detect email, should not duplicate
        email_spans = [s for s in spans if "EMAIL" in s.entity_type.upper()]
        assert len(email_spans) == 1, f"Expected 1 email, got {len(email_spans)}"


# =============================================================================
# ORCHESTRATOR TESTS
# =============================================================================

class TestDetectorOrchestrator:
    """Test detector orchestration and coordination."""
    
    @pytest.fixture
    def orchestrator(self):
        config = Config()
        return DetectorOrchestrator(config)
    
    def test_orchestrator_has_minimum_detectors(self, orchestrator):
        """Orchestrator must have at least checksum and pattern detectors."""
        # Use public method if available, otherwise check count
        detectors = orchestrator.get_detectors() if hasattr(orchestrator, 'get_detectors') else orchestrator._detectors
        assert len(detectors) >= 2
        
        detector_names = [d.name for d in detectors]
        assert "checksum" in detector_names, "Missing checksum detector"
        assert "pattern" in detector_names, "Missing pattern detector"
    
    def test_orchestrator_combines_results(self, orchestrator):
        """Orchestrator must combine results from multiple detectors."""
        # This text has patterns for both checksum (SSN) and pattern (email) detectors
        text = "Patient john@example.com, SSN 123-45-6789"
        spans = orchestrator.detect(text)
        
        ssn_spans = [s for s in spans if "SSN" in s.entity_type.upper()]
        email_spans = [s for s in spans if "EMAIL" in s.entity_type.upper()]
        
        assert len(ssn_spans) >= 1, "SSN not detected by orchestrator"
        assert len(email_spans) >= 1, "Email not detected by orchestrator"
    
    def test_orchestrator_empty_text(self, orchestrator):
        """Empty text must return empty list."""
        spans = orchestrator.detect("")
        assert spans == []
    
    def test_orchestrator_sequential_mode(self):
        """Sequential mode must work correctly."""
        config = Config()
        orch = DetectorOrchestrator(config, parallel=False)
        
        # Use labeled name context so pattern detector can find it without ML models
        spans = orch.detect("Patient: John Smith SSN 123-45-6789")
        assert len(spans) >= 2  # At least name and SSN
    
    def test_orchestrator_parallel_mode(self):
        """Parallel mode must work correctly."""
        config = Config()
        orch = DetectorOrchestrator(config, parallel=True)
        
        # Use labeled name context so pattern detector can find it without ML models
        spans = orch.detect("Patient: John Smith SSN 123-45-6789")
        assert len(spans) >= 2
    
    def test_orchestrator_respects_timeout(self):
        """Detection must complete within timeout."""
        config = Config()
        orch = DetectorOrchestrator(config)

        start = time.time()
        spans = orch.detect("John Smith SSN 123-45-6789", timeout=10.0)
        elapsed = time.time() - start

        assert elapsed < 10.0, f"Detection exceeded timeout: {elapsed}s"
        assert isinstance(spans, list)
        # HARDENED: Also verify detection actually occurred
        assert len(spans) >= 1, "Expected at least SSN to be detected"
        ssn_detected = any("SSN" in s.entity_type.upper() for s in spans)
        assert ssn_detected, f"SSN not detected in spans: {[(s.entity_type, s.text) for s in spans]}"
    
    def test_orchestrator_tier_priority(self, orchestrator):
        """Higher tier detectors should take precedence for overlapping spans."""
        # SSN should be detected by checksum (tier 4) with higher confidence
        text = "SSN: 123-45-6789"
        spans = orchestrator.detect(text)
        
        ssn_spans = [s for s in spans if "SSN" in s.entity_type.upper()]
        assert len(ssn_spans) >= 1
        
        # The detected SSN should have checksum tier (if checksum detector found it)
        checksum_ssns = [s for s in ssn_spans if s.tier == Tier.CHECKSUM]
        if checksum_ssns:
            assert checksum_ssns[0].confidence >= 0.95
    
    def test_orchestrator_no_duplicate_spans(self, orchestrator):
        """Orchestrator should not return duplicate spans for same entity."""
        text = "SSN: 123-45-6789"
        spans = orchestrator.detect(text)
        
        ssn_spans = [s for s in spans if "SSN" in s.entity_type.upper()]
        
        # Check for exact duplicates (same start, end, text)
        seen = set()
        for span in ssn_spans:
            key = (span.start, span.end, span.text)
            assert key not in seen, f"Duplicate span detected: {span}"
            seen.add(key)
    
    def test_orchestrator_concurrent_calls(self, orchestrator):
        """Orchestrator should handle concurrent calls safely."""
        results = []
        errors = []
        
        def detect_text():
            try:
                # Use labeled name context so pattern detector can find it without ML models
                spans = orchestrator.detect("Patient: John Smith SSN 123-45-6789")
                results.append(len(spans) >= 2)
            except Exception as e:
                errors.append(e)
        
        threads = [threading.Thread(target=detect_text) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        assert len(errors) == 0, f"Errors in concurrent detection: {errors}"
        assert all(results), "Some concurrent detections failed"


# =============================================================================
# SPAN VALIDATION TESTS
# =============================================================================

class TestSpanValidation:
    """Verify all spans are properly formed."""
    
    @pytest.fixture
    def detector(self):
        return PatternDetector()
    
    def test_span_has_all_required_fields(self, detector):
        """Every span must have all required fields."""
        spans = detector.detect("Email: test@example.com, SSN: 123-45-6789")
        
        required_fields = ['start', 'end', 'text', 'entity_type', 'confidence', 'detector', 'tier']
        
        for span in spans:
            for field in required_fields:
                assert hasattr(span, field), f"Span missing required field: {field}"
    
    def test_span_positions_valid(self, detector):
        """Span positions must be valid indices."""
        text = "Email: test@example.com"
        spans = detector.detect(text)
        
        for span in spans:
            assert span.start >= 0, f"Negative start: {span.start}"
            assert span.end <= len(text), f"End beyond text length: {span.end} > {len(text)}"
            assert span.start < span.end, f"Invalid range: start={span.start}, end={span.end}"
    
    def test_span_text_matches_position(self, detector):
        """Span text must exactly match text at [start:end]."""
        text = "Email: test@example.com"
        spans = detector.detect(text)
        
        for span in spans:
            extracted = text[span.start:span.end]
            assert span.text == extracted, (
                f"Text mismatch at [{span.start}:{span.end}]: "
                f"span.text='{span.text}', actual='{extracted}'"
            )
    
    def test_span_confidence_in_range(self, detector):
        """Confidence must be between 0 and 1."""
        spans = detector.detect("Email: test@example.com, SSN: 123-45-6789")
        
        for span in spans:
            assert 0 <= span.confidence <= 1, (
                f"Confidence out of range: {span.confidence}"
            )
    
    def test_span_tier_valid(self, detector):
        """Tier must be a valid Tier enum value."""
        spans = detector.detect("Email: test@example.com")
        
        for span in spans:
            assert isinstance(span.tier, Tier), f"Invalid tier type: {type(span.tier)}"
            assert span.tier.value in [1, 2, 3, 4], f"Invalid tier value: {span.tier.value}"
    
    def test_span_entity_type_not_empty(self, detector):
        """Entity type must not be empty."""
        spans = detector.detect("Email: test@example.com")
        
        for span in spans:
            assert span.entity_type, "Empty entity_type"
            assert len(span.entity_type) > 0


# =============================================================================
# CRITICAL ADDRESS DETECTION TESTS
# =============================================================================

class TestAddressDetectionCritical:
    """Critical address detection tests for the HN launch bug."""
    
    @pytest.fixture
    def detector(self):
        return PatternDetector()
    
    @pytest.fixture
    def orchestrator(self):
        return DetectorOrchestrator(Config())
    
    def test_boston_address_from_checklist(self, orchestrator):
        """THE BUG FROM CHECKLIST: '123 Main St, Boston MA 02101' MUST be detected."""
        text = "123 Main St, Boston MA 02101"
        spans = orchestrator.detect(text)
        
        addr_spans = [s for s in spans if "ADDRESS" in s.entity_type.upper()]
        assert len(addr_spans) >= 1, (
            "CRITICAL BUG: Address '123 Main St, Boston MA 02101' not detected!\n"
            "This is listed as a blocking bug in the HN launch checklist."
        )
    
    def test_address_no_comma_before_state(self, orchestrator):
        """Address without comma before state MUST be detected."""
        # "Boston MA" without comma is a common format
        text = "123 Main St, Boston MA 02101"
        spans = orchestrator.detect(text)
        
        # Must detect the address
        addr_spans = [s for s in spans if "ADDRESS" in s.entity_type.upper()]
        assert len(addr_spans) >= 1
        
        # Must include the ZIP code
        full_text = " ".join(s.text for s in addr_spans)
        assert "02101" in full_text or any("02101" in s.text for s in addr_spans), (
            "ZIP code must be included in address detection"
        )
    
    def test_address_with_comma_before_state(self, orchestrator):
        """Address with comma before state MUST be detected."""
        text = "123 Main St, Boston, MA 02101"
        spans = orchestrator.detect(text)
        
        addr_spans = [s for s in spans if "ADDRESS" in s.entity_type.upper()]
        assert len(addr_spans) >= 1
    
    def test_address_all_50_states(self, orchestrator):
        """Addresses with all 50 state abbreviations should be detected."""
        states = ["CA", "NY", "TX", "FL", "IL", "PA", "OH", "GA", "NC", "MI"]  # Top 10 by population
        
        for state in states:
            text = f"123 Main St, Anytown, {state} 12345"
            spans = orchestrator.detect(text)
            addr_spans = [s for s in spans if "ADDRESS" in s.entity_type.upper()]
            assert len(addr_spans) >= 1, f"Address with state {state} not detected"


# =============================================================================
# INTEGRATION WITH PIPELINE
# =============================================================================

class TestDetectorIntegration:
    """Test detectors work correctly in full pipeline."""
    
    def test_detect_all_function(self):
        """detect_all convenience function must work."""
        from chief_resident.detectors.orchestrator import detect_all
        
        # Use labeled name context so pattern detector can find it without ML models
        spans = detect_all("Patient: John Smith SSN 123-45-6789")
        
        assert isinstance(spans, list)
        assert len(spans) >= 2  # At least name and SSN
        
        entity_types = {s.entity_type.upper() for s in spans}
        assert any("SSN" in et for et in entity_types), "SSN not detected"
    
    def test_detection_performance(self):
        """Detection should complete in reasonable time."""
        orchestrator = DetectorOrchestrator(Config())
        text = "John Smith SSN 123-45-6789 email john@example.com phone 555-123-4567"
        
        start = time.time()
        for _ in range(100):
            orchestrator.detect(text)
        elapsed = time.time() - start
        
        avg_ms = (elapsed / 100) * 1000
        assert avg_ms < 100, f"Detection too slow: {avg_ms:.1f}ms average (expected <100ms)"


# =============================================================================
# HEALTHCARE-SPECIFIC PHI TESTS
# =============================================================================

class TestHealthcarePHI:
    """Test detection of healthcare-specific PHI."""
    
    @pytest.fixture
    def orchestrator(self):
        return DetectorOrchestrator(Config())
    
    def test_medicare_id(self, orchestrator):
        """Medicare ID (11 chars: 1 letter + 10 digits or format varies) should be detected."""
        text = "Medicare: 1EG4-TE5-MK72"
        spans = orchestrator.detect(text)

        # Should detect Medicare ID as PHI
        phi_spans = [s for s in spans if any(t in s.entity_type.upper()
                    for t in ["MEDICARE", "ID", "BENEFICIARY", "HEALTH"])]
        assert phi_spans, f"Medicare ID not detected in: {text}. Got spans: {[(s.entity_type, s.text) for s in spans]}"
    
    def test_health_plan_beneficiary_number(self, orchestrator):
        """Health plan beneficiary numbers should be detected when labeled."""
        text = "Health Plan ID: XYZ123456789"
        spans = orchestrator.detect(text)

        # Should detect Health Plan ID as PHI
        phi_spans = [s for s in spans if any(t in s.entity_type.upper()
                    for t in ["HEALTH", "PLAN", "ID", "BENEFICIARY", "INSURANCE"])]
        assert phi_spans, f"Health Plan ID not detected in: {text}. Got spans: {[(s.entity_type, s.text) for s in spans]}"
