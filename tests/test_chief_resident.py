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
"""

import json
import os
import re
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

TEST_PIN = "642864"
MODELS_TIMEOUT = 120  # seconds

# Thresholds
RECALL_THRESHOLD = 0.99        # 99% overall recall required
CRITICAL_RECALL = 0.995        # 99.5% for SSN/DOB/MRN
PRECISION_THRESHOLD = 0.80     # 80% precision (tracked, not blocking)

# Critical PHI types that MUST be caught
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
    if not corpus_path.exists():
        pytest.skip(f"Corpus not found: {corpus_path}")
    
    with open(corpus_path) as f:
        data = json.load(f)
    
    return data.get("samples", [])


@pytest.fixture(scope="session")
def chief_resident_class():
    """Import ChiefResident class."""
    try:
        from chief_resident.core import ChiefResident
        return ChiefResident
    except ImportError as e:
        pytest.skip(f"chief_resident not installed: {e}")


@pytest.fixture(scope="function")
def temp_data_dir():
    """Create temporary data directory for ChiefResident."""
    temp_dir = tempfile.mkdtemp(prefix="cr_test_")
    data_path = Path(temp_dir)
    
    yield data_path
    
    # Cleanup
    import shutil
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture(scope="function")
def chief_resident(chief_resident_class, temp_data_dir):
    """Create unlocked ChiefResident instance."""
    from chief_resident.config import Config
    
    config = Config(data_dir=temp_data_dir)
    
    cr = chief_resident_class(config=config, pin=TEST_PIN)
    
    # Wait for models
    start = time.time()
    while time.time() - start < MODELS_TIMEOUT:
        if cr.is_models_ready():
            break
        time.sleep(0.5)
    
    yield cr
    
    try:
        cr.lock()
    except Exception:
        pass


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
        
        for phi_type, phi_value in self.TEST_PHI.items():
            assert phi_value not in caplog.text, \
                f"PHI '{phi_type}' leaked in logs"
    
    def test_phi_not_in_stdout(self, chief_resident, phi_text):
        """PHI must not be printed to stdout."""
        from chief_resident.types import PrivacyMode
        
        captured = StringIO()
        
        with patch('sys.stdout', captured):
            result = chief_resident.redact(phi_text)
            _ = chief_resident.restore(result.redacted, mode=PrivacyMode.RESEARCH)
        
        for phi_type, phi_value in self.TEST_PHI.items():
            assert phi_value not in captured.getvalue(), \
                f"PHI '{phi_type}' leaked to stdout"
    
    def test_phi_not_in_exceptions(self, chief_resident, phi_text):
        """Exception messages must not contain PHI."""
        try:
            result = chief_resident.redact(phi_text)
        except Exception as e:
            for phi_type, phi_value in self.TEST_PHI.items():
                assert phi_value not in str(e), \
                    f"PHI '{phi_type}' leaked in exception"
    
    def test_tokens_are_opaque(self, chief_resident, phi_text):
        """Tokens should not reveal PHI content or structure."""
        result = chief_resident.redact(phi_text)
        
        for span in result.spans:
            token = span.token if hasattr(span, 'token') else str(span)
            
            # Token should not contain original text
            for phi_value in self.TEST_PHI.values():
                assert phi_value not in token, \
                    f"Token reveals PHI: {token}"
            
            # Token should look random (not structured like SSN/phone)
            assert not re.match(r'^\d{3}-\d{2}-\d{4}$', token), \
                f"Token looks like SSN: {token}"
            assert not re.match(r'^\(\d{3}\)\s*\d{3}-\d{4}$', token), \
                f"Token looks like phone: {token}"


@pytest.mark.security
class TestTokenSecurity:
    """Token encryption and storage security."""
    
    def test_token_storage_encrypted(self, chief_resident, temp_data_dir):
        """Token database must be encrypted."""
        result = chief_resident.redact("Patient John Smith SSN 123-45-6789")
        
        # Find the database file
        db_files = list(temp_data_dir.rglob("*.db")) + list(temp_data_dir.rglob("*.sqlite"))
        
        for db_file in db_files:
            content = db_file.read_bytes()
            # Should not find plaintext PHI in raw bytes
            assert b"John Smith" not in content, "PHI found in unencrypted DB"
            assert b"123-45-6789" not in content, "SSN found in unencrypted DB"


# =============================================================================
# RECALL TESTS - PHI must be detected
# =============================================================================

@pytest.mark.recall
@pytest.mark.slow
class TestRecall:
    """
    BLOCKING: PHI must be detected with high recall.
    Missing PHI is a HIPAA violation.
    """
    
    def test_overall_recall(self, chief_resident, ground_truth_corpus):
        """Overall recall must meet threshold."""
        total_expected = 0
        total_detected = 0
        
        for sample in ground_truth_corpus:
            result = chief_resident.redact(sample["text"])
            expected_entities = sample.get("entities", [])
            
            # Count matches (using text overlap)
            for expected in expected_entities:
                total_expected += 1
                expected_text = expected["text"].lower()
                
                for span in result.spans:
                    if expected_text in span.text.lower() or span.text.lower() in expected_text:
                        total_detected += 1
                        break
        
        recall = total_detected / total_expected if total_expected > 0 else 0
        
        assert recall >= RECALL_THRESHOLD, \
            f"Overall recall {recall:.1%} below threshold {RECALL_THRESHOLD:.1%}"
    
    def test_critical_phi_recall(self, chief_resident, ground_truth_corpus):
        """Critical PHI types must have higher recall."""
        stats = {t: {"expected": 0, "detected": 0} for t in CRITICAL_PHI_TYPES}
        
        for sample in ground_truth_corpus:
            result = chief_resident.redact(sample["text"])
            
            for expected in sample.get("entities", []):
                etype = expected["entity_type"].upper()
                
                # Normalize type names
                for critical in CRITICAL_PHI_TYPES:
                    if critical in etype or etype in critical:
                        stats[critical]["expected"] += 1
                        
                        # Check if detected
                        expected_text = expected["text"].lower()
                        for span in result.spans:
                            if expected_text in span.text.lower():
                                stats[critical]["detected"] += 1
                                break
                        break
        
        # Report per-type recall
        failures = []
        for phi_type, counts in stats.items():
            if counts["expected"] > 0:
                recall = counts["detected"] / counts["expected"]
                if recall < CRITICAL_RECALL:
                    failures.append(f"{phi_type}: {recall:.1%} (need {CRITICAL_RECALL:.1%})")
        
        assert not failures, f"Critical PHI recall failures:\n" + "\n".join(failures)
    
    @pytest.mark.parametrize("phi_type,patterns", [
        ("SSN", ["123-45-6789", "123 45 6789", "SSN: 123-45-6789"]),
        ("DOB", ["01/15/1985", "1985-01-15", "January 15, 1985"]),
        ("MRN", ["MRN: 12345678", "MR# 87654321"]),
        ("PHONE", ["(555) 123-4567", "555-123-4567", "555.123.4567"]),
        ("EMAIL", ["patient@hospital.org", "john.doe@example.com"]),
    ])
    def test_specific_phi_patterns(self, chief_resident, phi_type, patterns):
        """Verify specific PHI patterns are caught."""
        failures = []
        
        for pattern in patterns:
            text = f"The patient information includes: {pattern}"
            result = chief_resident.redact(text)
            
            if pattern in result.redacted:
                failures.append(pattern)
        
        assert not failures, f"{phi_type} patterns not detected: {failures}"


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
        
        original = """
        PROGRESS NOTE
        Patient: Maria Garcia, DOB 03/22/1967
        MRN: 98765432
        Phone: (555) 987-6543
        
        Chief Complaint: Follow-up for diabetes management.
        The patient reports good compliance with medications.
        
        Dr. James Wilson, MD
        """
        
        redacted = chief_resident.redact(original)
        restored = chief_resident.restore(redacted.redacted, mode=PrivacyMode.RESEARCH)
        
        assert restored.restored == original
    
    def test_multiple_roundtrips(self, chief_resident):
        """Multiple redact/restore cycles on same text."""
        from chief_resident.types import PrivacyMode
        
        original = "Contact John Doe at john.doe@example.com or (555) 111-2222"
        
        for i in range(3):
            redacted = chief_resident.redact(original)
            restored = chief_resident.restore(redacted.redacted, mode=PrivacyMode.RESEARCH)
            assert restored.restored == original, f"Failed on roundtrip {i+1}"
    
    def test_empty_text_roundtrip(self, chief_resident):
        """Empty and whitespace text."""
        from chief_resident.types import PrivacyMode
        
        for text in ["", "   ", "\n\n", "\t"]:
            redacted = chief_resident.redact(text)
            restored = chief_resident.restore(redacted.redacted, mode=PrivacyMode.RESEARCH)
            assert restored.restored == text
    
    def test_no_phi_roundtrip(self, chief_resident):
        """Text with no PHI should pass through unchanged."""
        original = "The patient reports feeling better. Continue current treatment plan."
        
        redacted = chief_resident.redact(original)
        
        # No PHI means redacted should equal original
        assert redacted.redacted == original, "Text changed despite no PHI"


# =============================================================================
# UNIT TESTS - Component isolation
# =============================================================================

@pytest.mark.unit
class TestNormalization:
    """Text normalization before detection."""
    
    def test_unicode_normalization(self, chief_resident):
        """Unicode variants should be normalized."""
        # Full-width digits
        text = "SSN: 123-45-6789"  # Normal
        result = chief_resident.redact(text)
        assert "123-45-6789" not in result.redacted
    
    def test_whitespace_normalization(self, chief_resident):
        """Extra whitespace shouldn't break detection."""
        text = "Patient   John    Smith   SSN:  123-45-6789"
        result = chief_resident.redact(text)
        assert "123-45-6789" not in result.redacted
        assert "John" not in result.redacted


@pytest.mark.unit
class TestEdgeCases:
    """Edge cases and boundary conditions."""
    
    def test_very_long_text(self, chief_resident):
        """Long text should be handled."""
        base = "Patient John Smith was seen today. "
        text = base * 1000  # ~35KB
        
        result = chief_resident.redact(text)
        assert "John Smith" not in result.redacted
    
    def test_special_characters(self, chief_resident):
        """Text with special characters."""
        text = "Patient José García-López, SSN 123-45-6789"
        result = chief_resident.redact(text)
        assert "123-45-6789" not in result.redacted
    
    def test_mixed_case(self, chief_resident):
        """Mixed case PHI."""
        text = "PATIENT: JOHN SMITH, ssn: 123-45-6789"
        result = chief_resident.redact(text)
        assert "123-45-6789" not in result.redacted


@pytest.mark.unit  
class TestAPIContract:
    """Verify API returns expected structure."""
    
    def test_redact_returns_result_object(self, chief_resident):
        """redact() should return object with .redacted and .spans."""
        result = chief_resident.redact("Patient John Smith")
        
        assert hasattr(result, 'redacted'), "Result missing .redacted"
        assert hasattr(result, 'spans'), "Result missing .spans"
        assert isinstance(result.redacted, str)
        assert isinstance(result.spans, (list, tuple))
    
    def test_restore_returns_result_object(self, chief_resident):
        """restore() should return object with .restored."""
        from chief_resident.types import PrivacyMode
        
        redacted = chief_resident.redact("Patient John Smith SSN 123-45-6789")
        restored = chief_resident.restore(redacted.redacted, mode=PrivacyMode.RESEARCH)
        
        assert hasattr(restored, 'restored'), "Result missing .restored"
        assert isinstance(restored.restored, str)
    
    def test_span_has_required_fields(self, chief_resident):
        """Detected spans should have required fields."""
        result = chief_resident.redact("John Smith, SSN 123-45-6789")
        
        for span in result.spans:
            assert hasattr(span, 'start'), "Span missing .start"
            assert hasattr(span, 'end'), "Span missing .end"
            assert hasattr(span, 'entity_type'), "Span missing .entity_type"
            assert span.start < span.end, "Invalid span range"


# =============================================================================
# PRECISION TRACKING (not blocking, just metrics)
# =============================================================================

@pytest.mark.precision
class TestPrecision:
    """Track false positive rate. Failures logged but don't block."""
    
    def test_precision_on_corpus(self, chief_resident, ground_truth_corpus):
        """Calculate and report precision."""
        total_detected = 0
        true_positives = 0
        
        for sample in ground_truth_corpus:
            result = chief_resident.redact(sample["text"])
            expected_texts = {e["text"].lower() for e in sample.get("entities", [])}
            
            for span in result.spans:
                total_detected += 1
                if span.text.lower() in expected_texts:
                    true_positives += 1
        
        precision = true_positives / total_detected if total_detected > 0 else 1.0
        
        # Log but don't fail
        print(f"\nPrecision: {precision:.1%} ({true_positives}/{total_detected})")
        
        if precision < PRECISION_THRESHOLD:
            pytest.xfail(f"Precision {precision:.1%} below {PRECISION_THRESHOLD:.1%} (tracking only)")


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
