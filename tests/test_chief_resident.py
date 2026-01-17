#!/usr/bin/env python3
"""
Chief Resident - Consolidated Test Suite
=========================================

Single test file for CI/CD. Run with pytest markers:

    pytest test_chief_resident.py                    # Everything
    pytest test_chief_resident.py -m security        # Security only (blocking)
    pytest test_chief_resident.py -m recall          # Recall only (blocking)  
    pytest test_chief_resident.py -m roundtrip       # Roundtrip only (blocking)
    pytest test_chief_resident.py -m unit            # Unit tests only
    pytest test_chief_resident.py -m "not slow"      # Skip slow tests
    
CI pipeline should run:
    pytest test_chief_resident.py -m "security or recall or roundtrip" --tb=short

Markers:
    security  - PHI never leaks (BLOCKING)
    recall    - PHI detected (BLOCKING)
    roundtrip - redact→restore integrity (BLOCKING)
    unit      - Component isolation tests
    slow      - Skip with -m "not slow"
    
NOTE: These tests require ML models to be available in the data directory.
Tests will skip if models are not present.
"""

import json
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import List, Dict, Any, Optional
from unittest.mock import patch

import pytest


# =============================================================================
# CONFIGURATION
# =============================================================================

TEST_PIN = "642864"  # Must be 6+ chars per config validation
INVALID_PIN = "123789"  # Known wrong PIN for testing (format-valid but incorrect)
MODELS_TIMEOUT = 120  # seconds

# Thresholds - used in corpus-based recall tests
RECALL_THRESHOLD = 0.99        # 99% overall recall required
CRITICAL_RECALL = 0.995        # 99.5% for SSN/DOB/MRN
PRECISION_THRESHOLD = 0.80     # 80% precision (tracked, not blocking)

# Critical PHI types that MUST be caught with highest recall
CRITICAL_PHI_TYPES = {"SSN", "DOB", "MRN", "NAME", "NAME_PATIENT"}


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture(scope="session")
def test_dir() -> Path:
    """Test directory path."""
    return Path(__file__).parent


@pytest.fixture(scope="session")
def corpus_path(test_dir) -> Path:
    """Ground truth corpus path."""
    return test_dir / "fixtures" / "ground_truth" / "corpus.json"


@pytest.fixture(scope="session")
def ground_truth_corpus(corpus_path) -> List[Dict]:
    """Load ground truth test corpus."""
    assert corpus_path.exists(), f"Corpus not found: {corpus_path}"

    with open(corpus_path) as f:
        data = json.load(f)

    return data.get("samples", [])


@pytest.fixture(scope="session")
def chief_resident_class():
    """Import ChiefResident class."""
    from chief_resident.core import ChiefResident
    return ChiefResident


@pytest.fixture(scope="function")
def temp_data_dir():
    """Create temporary data directory for ChiefResident."""
    temp_dir = tempfile.mkdtemp(prefix="cr_test_")
    data_path = Path(temp_dir)
    
    yield data_path
    
    # Cleanup
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture(scope="function")
def chief_resident(chief_resident_class, temp_data_dir):
    """Create unlocked ChiefResident instance.

    This fixture requires ML models to be available.
    Tests will fail if models aren't loaded within timeout.
    """
    from chief_resident.config import Config

    config = Config(data_dir=temp_data_dir)

    from chief_resident.core import ChiefResident

    cr = chief_resident_class(config=config, pin=TEST_PIN)

    # Wait for models to load
    start = time.time()
    while time.time() - start < MODELS_TIMEOUT:
        if cr.is_models_ready():
            break
        time.sleep(0.5)

    # If background thread didn't pick up preloaded detectors, assign directly
    # This handles race conditions between threads
    if not cr.is_models_ready() and ChiefResident._preloaded_detectors is not None:
        cr._detectors = ChiefResident._preloaded_detectors
        cr._models_loading = False

    assert cr.is_models_ready(), "ML models not available within timeout"

    yield cr
    
    # Cleanup
    try:
        cr.lock()
    except Exception:
        pass


@pytest.fixture(scope="function")
def locked_chief_resident(chief_resident_class, temp_data_dir):
    """Create a ChiefResident instance that starts locked."""
    from chief_resident.config import Config
    
    config = Config(data_dir=temp_data_dir)
    cr = chief_resident_class(config=config, pin=TEST_PIN)
    
    # Lock it
    cr.lock()
    
    yield cr


# =============================================================================
# SECURITY TESTS - PHI must never leak
# =============================================================================

@pytest.mark.security
class TestPHILeakage:
    """
    BLOCKING: PHI must never appear in logs, errors, stdout, or tokens.
    Any failure here is a potential HIPAA violation.
    """
    
    TEST_PHI = {
        "ssn": "123-45-6789",
        "name": "John Michael Smith", 
        "dob": "03/15/1985",
        "mrn": "12345678",
        "phone": "(555) 123-4567",
        "email": "patient@example.com",
    }
    
    @pytest.fixture
    def phi_text(self):
        return f"""
        PATIENT: {self.TEST_PHI['name']}
        DOB: {self.TEST_PHI['dob']}
        SSN: {self.TEST_PHI['ssn']}
        MRN: {self.TEST_PHI['mrn']}
        Phone: {self.TEST_PHI['phone']}
        """
    
    def test_phi_not_in_redacted_output(self, chief_resident, phi_text):
        """Redacted output must not contain original PHI."""
        result = chief_resident.redact(phi_text)
        
        for phi_type, phi_value in self.TEST_PHI.items():
            assert phi_value not in result.redacted, \
                f"PHI '{phi_type}' leaked in output: {phi_value}"
    
    def test_phi_not_in_logs(self, chief_resident, phi_text, caplog):
        """PHI must not appear in any log output."""
        import logging
        from chief_resident.types import PrivacyMode
        
        with caplog.at_level(logging.DEBUG):
            result = chief_resident.redact(phi_text)
            _ = chief_resident.restore(result.redacted, mode=PrivacyMode.RESEARCH)
        
        log_text = caplog.text
        for phi_type, phi_value in self.TEST_PHI.items():
            assert phi_value not in log_text, \
                f"PHI '{phi_type}' leaked in logs"
    
    def test_phi_not_in_stdout(self, chief_resident, phi_text):
        """PHI must not be printed to stdout."""
        from chief_resident.types import PrivacyMode
        
        captured = StringIO()
        
        with patch('sys.stdout', captured):
            result = chief_resident.redact(phi_text)
            _ = chief_resident.restore(result.redacted, mode=PrivacyMode.RESEARCH)
        
        stdout_text = captured.getvalue()
        for phi_type, phi_value in self.TEST_PHI.items():
            assert phi_value not in stdout_text, \
                f"PHI '{phi_type}' leaked to stdout"
    
    def test_phi_not_in_stderr(self, chief_resident, phi_text):
        """PHI must not be printed to stderr."""
        from chief_resident.types import PrivacyMode
        
        captured = StringIO()
        
        with patch('sys.stderr', captured):
            result = chief_resident.redact(phi_text)
            _ = chief_resident.restore(result.redacted, mode=PrivacyMode.RESEARCH)
        
        stderr_text = captured.getvalue()
        for phi_type, phi_value in self.TEST_PHI.items():
            assert phi_value not in stderr_text, \
                f"PHI '{phi_type}' leaked to stderr"
    
    def test_phi_not_in_validation_errors(self, chief_resident):
        """Validation error messages must not contain PHI."""
        from chief_resident.constants import MAX_TEXT_LENGTH
        
        # Create text that will fail validation (too long) but contains PHI
        phi = "Patient John Smith SSN 123-45-6789 "
        oversized = phi * (MAX_TEXT_LENGTH // len(phi) + 100)
        
        try:
            chief_resident.redact(oversized)
        except Exception as e:
            error_msg = str(e)
            assert "John Smith" not in error_msg, "Name leaked in error"
            assert "123-45-6789" not in error_msg, "SSN leaked in error"
    
    def test_tokens_do_not_reveal_phi(self, chief_resident, phi_text):
        """Token values should be opaque identifiers, not PHI."""
        result = chief_resident.redact(phi_text)
        
        for span in result.spans:
            token = getattr(span, 'token', None) or ""
            
            # Token should not contain original text
            for phi_value in self.TEST_PHI.values():
                assert phi_value not in token, \
                    f"Token reveals PHI: {token}"
    
    def test_token_format_is_safe(self, chief_resident, phi_text):
        """Token format should be [TYPE_N], not structured like PHI."""
        result = chief_resident.redact(phi_text)
        
        # Extract all tokens from redacted text
        tokens = re.findall(r'\[[A-Z_]+_\d+\]', result.redacted)
        
        for token in tokens:
            # Token should be format like [NAME_1], [SSN_2], etc.
            assert re.match(r'^\[[A-Z_]+_\d+\]$', token), \
                f"Token has unexpected format: {token}"
            
            # Inner content should not look like PHI
            inner = token[1:-1]  # Remove brackets
            assert not re.match(r'^\d{3}-\d{2}-\d{4}$', inner), \
                f"Token looks like SSN: {token}"
            assert not re.match(r'^\d{2}/\d{2}/\d{4}$', inner), \
                f"Token looks like date: {token}"
    
    def test_redaction_result_repr_hides_phi(self, chief_resident, phi_text):
        """RedactionResult repr should not expose PHI."""
        result = chief_resident.redact(phi_text)
        repr_str = repr(result)
        
        for phi_value in self.TEST_PHI.values():
            assert phi_value not in repr_str, \
                f"PHI exposed in repr: {phi_value}"
    
    def test_redaction_result_str_hides_phi(self, chief_resident, phi_text):
        """RedactionResult str should not expose PHI."""
        result = chief_resident.redact(phi_text)
        str_repr = str(result)
        
        for phi_value in self.TEST_PHI.values():
            assert phi_value not in str_repr, \
                f"PHI exposed in str: {phi_value}"


# =============================================================================
# RECALL TESTS - PHI must be detected
# =============================================================================

@pytest.mark.recall
class TestPHIRecall:
    """
    BLOCKING: PHI must be detected with high recall.
    Missing PHI is a compliance risk.
    """
    
    @pytest.mark.parametrize("phi_type,patterns", [
        ("SSN", ["123-45-6789", "987-65-4321", "111-22-3333"]),
        ("NAME", ["John Smith", "Maria Garcia", "James O'Brien", "José García-López"]),
        ("DOB", ["01/15/1980", "03/22/1967", "12/01/1955"]),
        ("MRN", ["12345678", "87654321", "MRN12345678"]),
        ("PHONE", ["(555) 123-4567", "555-987-6543", "555.123.4567"]),
        ("EMAIL", ["patient@hospital.org", "john.doe@example.com"]),
    ])
    def test_specific_phi_patterns_detected(self, chief_resident, phi_type, patterns):
        """Verify specific PHI patterns are caught."""
        failures = []
        
        for pattern in patterns:
            text = f"The patient information includes: {pattern}"
            result = chief_resident.redact(text)
            
            if pattern in result.redacted:
                failures.append(pattern)
        
        assert not failures, f"{phi_type} patterns not detected: {failures}"
    
    def test_address_detection(self, chief_resident):
        """Street addresses should be detected."""
        text = "Patient lives at 123 Main Street, Springfield, IL 62701"
        result = chief_resident.redact(text)
        
        # Check multiple components
        assert "62701" not in result.redacted, "ZIP code not redacted"
        assert "123 Main Street" not in result.redacted, "Street address not redacted"
    
    def test_credit_card_detection(self, chief_resident):
        """Credit card numbers should be detected (Luhn-valid)."""
        # Use test card numbers that pass Luhn check
        test_cards = [
            "4111-1111-1111-1111",  # Visa test
            "5500-0000-0000-0004",  # Mastercard test
        ]
        
        for card in test_cards:
            text = f"Payment card: {card}"
            result = chief_resident.redact(text)
            
            assert card not in result.redacted, f"Credit card not redacted: {card}"
    
    def test_multiple_phi_in_same_text(self, chief_resident):
        """Multiple PHI elements should all be detected."""
        text = "Patient John Smith, SSN 123-45-6789, DOB 01/15/1980, MRN 12345678"
        result = chief_resident.redact(text)
        
        assert "John Smith" not in result.redacted, "Name not redacted"
        assert "123-45-6789" not in result.redacted, "SSN not redacted"
        assert "01/15/1980" not in result.redacted, "DOB not redacted"
        assert "12345678" not in result.redacted, "MRN not redacted"
    
    def test_special_characters_in_names(self, chief_resident):
        """Names with special characters should be detected."""
        special_names = [
            "José García-López",
            "Mary O'Brien",
            "Jean-Pierre Müller",
        ]
        
        for name in special_names:
            text = f"Patient {name} was seen today."
            result = chief_resident.redact(text)
            
            assert name not in result.redacted, f"Name not redacted: {name}"
    
    def test_ssn_format_variations(self, chief_resident):
        """SSN should be detected in various formats."""
        ssn_formats = [
            "123-45-6789",      # Standard
            "123 45 6789",      # Spaces
            "123456789",        # No delimiters
            "SSN: 123-45-6789", # With label
        ]
        
        for ssn in ssn_formats:
            text = f"Social Security: {ssn}"
            result = chief_resident.redact(text)
            
            # Extract just digits for comparison
            digits = re.sub(r'\D', '', ssn)
            if len(digits) == 9:
                assert digits not in re.sub(r'\D', '', result.redacted), \
                    f"SSN format not redacted: {ssn}"
    
    def test_critical_phi_types_high_recall(self, chief_resident, ground_truth_corpus):
        """Critical PHI types must have >99.5% recall."""
        assert ground_truth_corpus, "Ground truth corpus not loaded"
        
        results = {phi_type: {"total": 0, "detected": 0} for phi_type in CRITICAL_PHI_TYPES}
        
        for sample in ground_truth_corpus[:100]:  # Test subset for speed
            text = sample.get("text", "")
            expected_entities = sample.get("entities", [])
            
            redacted = chief_resident.redact(text)
            
            for entity in expected_entities:
                entity_type = entity.get("type", "")
                entity_text = entity.get("text", "")
                
                if entity_type in CRITICAL_PHI_TYPES:
                    results[entity_type]["total"] += 1
                    if entity_text not in redacted.redacted:
                        results[entity_type]["detected"] += 1
        
        # Check recall for each critical type
        for phi_type, counts in results.items():
            if counts["total"] > 0:
                recall = counts["detected"] / counts["total"]
                assert recall >= CRITICAL_RECALL, \
                    f"{phi_type} recall {recall:.2%} below threshold {CRITICAL_RECALL:.2%}"


# =============================================================================
# ROUNDTRIP TESTS - redact → restore must work
# =============================================================================

@pytest.mark.roundtrip
class TestRoundtrip:
    """
    BLOCKING: Redact then restore must return original text.
    """
    
    def test_simple_roundtrip(self, chief_resident):
        """Basic redact→restore cycle."""
        from chief_resident.types import PrivacyMode
        
        original = "Patient John Smith, DOB 01/15/1985, SSN 123-45-6789"
        
        redacted = chief_resident.redact(original)
        restored = chief_resident.restore(redacted.redacted, mode=PrivacyMode.RESEARCH)
        
        assert restored.restored == original, \
            f"Roundtrip failed:\nOriginal: {original}\nRestored: {restored.restored}"
    
    def test_clinical_note_roundtrip(self, chief_resident):
        """Clinical note with multiple PHI types."""
        from chief_resident.types import PrivacyMode
        
        original = """PROGRESS NOTE
Patient: Maria Garcia, DOB 03/22/1967
MRN: 98765432
Phone: (555) 987-6543

Chief Complaint: Follow-up for diabetes management.
The patient reports good compliance with medications.

Dr. James Wilson, MD"""
        
        redacted = chief_resident.redact(original)
        restored = chief_resident.restore(redacted.redacted, mode=PrivacyMode.RESEARCH)
        
        assert restored.restored == original
    
    def test_multiple_roundtrips_same_text(self, chief_resident):
        """Multiple redact/restore cycles on same text should be consistent."""
        from chief_resident.types import PrivacyMode
        
        original = "Contact John Doe at john.doe@example.com or (555) 111-2222"
        
        for i in range(3):
            redacted = chief_resident.redact(original)
            restored = chief_resident.restore(redacted.redacted, mode=PrivacyMode.RESEARCH)
            assert restored.restored == original, f"Failed on roundtrip {i+1}"
    
    def test_empty_text_roundtrip(self, chief_resident):
        """Empty and whitespace text should roundtrip correctly."""
        from chief_resident.types import PrivacyMode
        
        for text in ["", "   ", "\n\n", "\t"]:
            redacted = chief_resident.redact(text)
            restored = chief_resident.restore(redacted.redacted, mode=PrivacyMode.RESEARCH)
            assert restored.restored == text
    
    def test_unicode_text_roundtrip(self, chief_resident):
        """Unicode text should roundtrip correctly."""
        from chief_resident.types import PrivacyMode
        
        original = "Patient 田中太郎, SSN 123-45-6789, seen by Dr. Müller"
        
        redacted = chief_resident.redact(original)
        restored = chief_resident.restore(redacted.redacted, mode=PrivacyMode.RESEARCH)
        
        assert restored.restored == original
    
    def test_no_phi_text_unchanged(self, chief_resident):
        """Text with no PHI should pass through unchanged."""
        original = "The patient reports feeling better. Continue current treatment plan."
        
        redacted = chief_resident.redact(original)
        
        # No PHI means redacted should equal original
        assert redacted.redacted == original, "Text changed despite no PHI"
        assert len(redacted.spans) == 0, "Spans detected in non-PHI text"
    
    def test_token_consistency_within_text(self, chief_resident):
        """Same PHI appearing multiple times should get same token."""
        from chief_resident.types import PrivacyMode

        original = "John Smith called. Later, John Smith called again."

        redacted = chief_resident.redact(original)

        # Both occurrences should have same token
        tokens = re.findall(r'\[NAME_\d+\]', redacted.redacted)
        assert len(tokens) >= 2, \
            f"Both 'John Smith' occurrences should be detected. Got tokens: {tokens} in '{redacted.redacted}'"
        assert tokens[0] == tokens[1], \
            f"Same name got different tokens: {tokens}"


# =============================================================================
# VAULT/AUTH TESTS
# =============================================================================

@pytest.mark.unit
class TestVaultBehavior:
    """Test vault locking and authentication."""
    
    def test_locked_vault_rejects_redact(self, locked_chief_resident):
        """Redact should fail when vault is locked.
        
        Note: _require_unlock() raises RuntimeError, not a custom exception.
        """
        with pytest.raises(RuntimeError) as exc_info:
            locked_chief_resident.redact("Patient John Smith")
        
        # Error message should not contain PHI
        assert "John Smith" not in str(exc_info.value)
        # Should mention unlock requirement
        assert "unlock" in str(exc_info.value).lower()
    
    def test_unlock_with_correct_pin(self, locked_chief_resident):
        """Unlock should succeed with correct PIN."""
        result = locked_chief_resident.unlock(TEST_PIN)

        # Both conditions must be true
        assert result is True, "unlock() should return True on success"
        assert locked_chief_resident.is_unlocked, "Should be unlocked after successful unlock()"
    
    def test_unlock_with_wrong_pin_fails(self, locked_chief_resident):
        """Unlock should fail with wrong PIN.
        
        unlock() returns False on wrong PIN (doesn't raise).
        """
        result = locked_chief_resident.unlock(INVALID_PIN)
        
        # unlock() returns False on failure, doesn't raise
        assert result is False


# =============================================================================
# UNIT TESTS - Component isolation
# =============================================================================

@pytest.mark.unit
class TestNormalization:
    """Text normalization before detection."""
    
    def test_whitespace_handling(self, chief_resident):
        """Extra whitespace shouldn't break detection."""
        text = "Patient   John    Smith   SSN:  123-45-6789"
        result = chief_resident.redact(text)
        
        assert "123-45-6789" not in result.redacted
        assert "John" not in result.redacted
        assert "Smith" not in result.redacted
    
    def test_newline_handling(self, chief_resident):
        """Newlines shouldn't break detection."""
        text = "Patient\nJohn\nSmith\nSSN:\n123-45-6789"
        result = chief_resident.redact(text)
        
        assert "123-45-6789" not in result.redacted


@pytest.mark.unit
class TestEdgeCases:
    """Edge cases and boundary conditions."""
    
    def test_very_long_text(self, chief_resident):
        """Long text should be handled without error."""
        base = "Patient John Smith was seen today. "
        text = base * 1000  # ~35KB
        
        result = chief_resident.redact(text)
        assert "John Smith" not in result.redacted
    
    @pytest.mark.slow
    def test_extremely_long_text(self, chief_resident):
        """Real long clinical document from fixture."""
        doc_path = Path(__file__).parent / "fixtures" / "synthetic_hospital_record.txt"

        assert doc_path.exists(), f"Fixture not found: {doc_path}"
        
        text = doc_path.read_text()
        print(f"\nDocument size: {len(text):,} chars ({len(text)//1024}KB)")
        
        start = time.time()
        result = chief_resident.redact(text)
        elapsed = time.time() - start
        
        print(f"Completed in {elapsed:.1f}s, found {len(result.spans)} spans, {len(result.tokens_created)} tokens")
        
        assert result.redacted, "Should return redacted text"
        assert elapsed < 120, f"Took {elapsed:.1f}s, expected <120s"
    
    def test_mixed_case_phi(self, chief_resident):
        """Mixed case PHI should be detected."""
        text = "PATIENT: JOHN SMITH, ssn: 123-45-6789"
        result = chief_resident.redact(text)
        
        assert "JOHN SMITH" not in result.redacted
        assert "123-45-6789" not in result.redacted
    
    def test_embedded_phi(self, chief_resident):
        """PHI embedded in other content should be detected."""
        text = "Reference:SSN123-45-6789End"
        result = chief_resident.redact(text)
        
        # SSN should still be detected
        assert "123-45-6789" not in result.redacted


@pytest.mark.unit  
class TestAPIContract:
    """Verify API returns expected structure."""
    
    def test_redact_returns_result_object(self, chief_resident):
        """redact() should return object with expected attributes."""
        result = chief_resident.redact("Patient John Smith")
        
        assert hasattr(result, 'redacted'), "Result missing .redacted"
        assert hasattr(result, 'spans'), "Result missing .spans"
        assert hasattr(result, 'tokens_created'), "Result missing .tokens_created"
        assert isinstance(result.redacted, str)
        assert isinstance(result.spans, (list, tuple))
    
    def test_restore_returns_result_object(self, chief_resident):
        """restore() should return object with expected attributes."""
        from chief_resident.types import PrivacyMode
        
        redacted = chief_resident.redact("Patient John Smith SSN 123-45-6789")
        restored = chief_resident.restore(redacted.redacted, mode=PrivacyMode.RESEARCH)
        
        assert hasattr(restored, 'restored'), "Result missing .restored"
        assert isinstance(restored.restored, str)
    
    def test_span_has_required_fields(self, chief_resident):
        """Detected spans should have required fields."""
        result = chief_resident.redact("John Smith, SSN 123-45-6789")
        
        assert len(result.spans) > 0, "No spans detected"
        
        for span in result.spans:
            assert hasattr(span, 'start'), "Span missing .start"
            assert hasattr(span, 'end'), "Span missing .end"
            assert hasattr(span, 'entity_type'), "Span missing .entity_type"
            assert hasattr(span, 'confidence'), "Span missing .confidence"
            assert span.start >= 0, "Span start should be non-negative"
            assert span.start < span.end, f"Invalid span range: {span.start}-{span.end}"
            assert 0 <= span.confidence <= 1, f"Confidence out of range: {span.confidence}"
    
    def test_spans_dont_overlap(self, chief_resident):
        """Detected spans should not overlap."""
        result = chief_resident.redact("John Smith, SSN 123-45-6789, DOB 01/15/1980")
        
        spans = sorted(result.spans, key=lambda s: s.start)
        
        for i in range(len(spans) - 1):
            assert spans[i].end <= spans[i+1].start, \
                f"Overlapping spans: {spans[i]} and {spans[i+1]}"


# =============================================================================
# PRIVACY MODE TESTS
# =============================================================================

@pytest.mark.unit
class TestPrivacyModes:
    """Test different privacy modes for restore."""
    
    def test_research_mode_returns_original(self, chief_resident):
        """RESEARCH mode should return original PHI."""
        from chief_resident.types import PrivacyMode
        
        original = "Patient John Smith, SSN 123-45-6789"
        redacted = chief_resident.redact(original)
        restored = chief_resident.restore(redacted.redacted, mode=PrivacyMode.RESEARCH)
        
        assert "John Smith" in restored.restored
        assert "123-45-6789" in restored.restored
    
    def test_safe_harbor_mode_returns_compliant_values(self, chief_resident):
        """SAFE_HARBOR mode should return HIPAA-compliant values.
        
        Per Safe Harbor implementation:
        - Dates → year only
        - Ages > 89 → "90+"
        - ZIPs → 3 digits (or "000" for low-population)
        - All other types → token string (e.g., [NAME_1]) which is compliant
          per §164.514(c) as re-identification codes are permitted.
        """
        from chief_resident.types import PrivacyMode
        
        original = "Patient John Smith, SSN 123-45-6789"
        redacted = chief_resident.redact(original)
        restored = chief_resident.restore(redacted.redacted, mode=PrivacyMode.SAFE_HARBOR)
        
        # Should NOT contain original PHI
        assert "John Smith" not in restored.restored
        assert "123-45-6789" not in restored.restored
        
        # For names/SSNs, safe harbor returns the token itself (e.g., [NAME_1], [SSN_1])
        # which is compliant. Check that tokens are present.
        assert re.search(r'\[[A-Z_]+_\d+\]', restored.restored), \
            "Safe harbor should contain token placeholders for names/SSNs"
    
    def test_safe_harbor_date_returns_year_only(self, chief_resident):
        """SAFE_HARBOR mode should transform dates to year only."""
        from chief_resident.types import PrivacyMode
        
        original = "Patient DOB: 03/15/1985"
        redacted = chief_resident.redact(original)
        restored = chief_resident.restore(redacted.redacted, mode=PrivacyMode.SAFE_HARBOR)
        
        # Original date should not be present
        assert "03/15/1985" not in restored.restored
        # Year should be present (Safe Harbor allows year)
        assert "1985" in restored.restored
    
    def test_redacted_mode_keeps_tokens(self, chief_resident):
        """REDACTED mode should keep tokens in place."""
        from chief_resident.types import PrivacyMode
        
        original = "Patient John Smith, SSN 123-45-6789"
        redacted = chief_resident.redact(original)
        restored = chief_resident.restore(redacted.redacted, mode=PrivacyMode.REDACTED)
        
        # Should still have original tokens like [NAME_1]
        assert restored.restored == redacted.redacted
        assert re.search(r'\[[A-Z_]+_\d+\]', restored.restored), \
            "No tokens found in REDACTED mode output"


# =============================================================================
# FALSE POSITIVE RESISTANCE TESTS
# =============================================================================

@pytest.mark.unit
class TestFalsePositiveResistance:
    """Test that non-PHI is not incorrectly flagged."""
    
    def test_product_codes_not_flagged(self, chief_resident):
        """Product codes with SSN-like patterns should not be flagged due to context."""
        text = "Order product SKU-123-45-6789 from warehouse."
        result = chief_resident.redact(text)

        # SKU prefix provides context - should not be flagged as SSN
        assert "SKU-123-45-6789" in result.redacted, \
            f"Product code incorrectly flagged as PHI. Got: {result.redacted}"
    
    def test_common_numbers_not_flagged(self, chief_resident):
        """Common number patterns should not be over-flagged."""
        texts = [
            "The year 1985 was significant.",
            "Chapter 12, Section 34, Page 567.",
            "Temperature reached 98.6 degrees.",
        ]
        
        for text in texts:
            result = chief_resident.redact(text)
            # These shouldn't be completely redacted
            assert len(result.redacted) > 10, f"Over-redacted: {text} -> {result.redacted}"


# =============================================================================
# PERFORMANCE TESTS
# =============================================================================

@pytest.mark.slow
class TestPerformance:
    """Performance benchmarks."""
    
    def test_redaction_throughput(self, chief_resident):
        """Measure redaction throughput."""
        text = "Patient John Smith, SSN 123-45-6789, was seen today."
        iterations = 100
        
        start = time.time()
        for _ in range(iterations):
            chief_resident.redact(text)
        elapsed = time.time() - start
        
        throughput = iterations / elapsed
        assert throughput > 10, f"Throughput {throughput:.1f}/s below minimum 10/s"


# =============================================================================
# PYTEST CONFIGURATION
# =============================================================================

def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line("markers", "security: PHI leakage tests (blocking)")
    config.addinivalue_line("markers", "recall: Detection recall tests (blocking)")
    config.addinivalue_line("markers", "roundtrip: Redact/restore integrity (blocking)")
    config.addinivalue_line("markers", "unit: Component unit tests")
    config.addinivalue_line("markers", "precision: False positive tracking (non-blocking)")
    config.addinivalue_line("markers", "slow: Long-running tests")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
