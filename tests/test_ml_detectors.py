"""
ML Detector Tests - HARDENED for Release
=========================================

HARDCORE TESTING PHILOSOPHY:
- No pytest.skip(). No soft assertions. No wiggle room.
- EVERY test either passes or exposes a real bug.
- If models are not available, tests FAIL (not skip).

Tests for machine learning detectors with ACTUAL detection validation.
NOT just "is not None" checks - we verify detection accuracy.

CRITICAL: Tests must fail if detectors don't detect PHI correctly.

Run with: pytest test_ml_detectors.py -v --tb=short
"""

import pytest
import tempfile
import threading
import time
from pathlib import Path
from typing import List

from chief_resident.types import Span, Tier
from chief_resident.config import Config
from chief_resident.detectors.ml_onnx import ONNXDetector, PHIBertONNXDetector, PIIBertONNXDetector
from chief_resident.detectors.ml import MLDetector, PHIBertDetector, PIIBertDetector
from chief_resident.detectors.dictionaries import DictionaryDetector
from chief_resident.detectors.labels import PHI_BERT_LABELS, PII_BERT_LABELS


# =============================================================================
# FIXTURES
# =============================================================================

# Import data directory from conftest (has models and dictionaries)
from conftest import DATA_DIR, MODELS_DIR


@pytest.fixture(scope="module")
def config():
    """Create test config using the actual data directory with models."""
    assert DATA_DIR and DATA_DIR.exists(), f"Data directory not found: {DATA_DIR}"
    yield Config(data_dir=DATA_DIR)


@pytest.fixture(scope="module")
def onnx_detector(config):
    """Create ONNX detector. FAILS if models not available."""
    # Use PHI-BERT as the concrete ONNX detector for testing base class behavior
    detector = PHIBertONNXDetector(config.models_dir)
    assert detector.is_available(), \
        f"ONNX detector not available (models not loaded from {config.models_dir})"
    return detector


@pytest.fixture(scope="module")
def phi_bert_detector(config):
    """Create PHI-BERT ONNX detector. FAILS if models not available."""
    detector = PHIBertONNXDetector(config.models_dir)
    assert detector.is_available(), \
        f"PHI-BERT ONNX detector not available (models not loaded from {config.models_dir})"
    return detector


@pytest.fixture(scope="module")
def pii_bert_detector(config):
    """Create PII-BERT ONNX detector. FAILS if models not available."""
    detector = PIIBertONNXDetector(config.models_dir)
    assert detector.is_available(), \
        f"PII-BERT ONNX detector not available (models not loaded from {config.models_dir})"
    return detector


@pytest.fixture(scope="module")
def dictionary_detector(config):
    """Create dictionary detector. FAILS if dictionaries not available."""
    detector = DictionaryDetector(config.dictionaries_dir)
    assert detector.is_available(), \
        f"Dictionary detector not available (dictionaries not loaded from {config.dictionaries_dir})"
    return detector


# =============================================================================
# ONNX DETECTOR TESTS - CORE FUNCTIONALITY
# =============================================================================

class TestONNXDetectorCore:
    """Test ONNX-based ML detector core functionality."""
    
    def test_detector_name_not_empty(self, config):
        """Detector name must be a non-empty string."""
        detector = ONNXDetector(config.models_dir)
        assert isinstance(detector.name, str)
        assert len(detector.name) > 0, "Detector name cannot be empty"
    
    def test_detector_tier_is_ml(self, config):
        """ONNX detector must be ML tier (not CHECKSUM or PATTERN)."""
        detector = ONNXDetector(config.models_dir)
        assert detector.tier == Tier.ML, f"Expected ML tier, got {detector.tier}"
        # ML tier should be lower priority than CHECKSUM
        assert detector.tier.value < Tier.CHECKSUM.value
    
    def test_is_available_returns_bool(self, config):
        """is_available must return boolean, not None or raise."""
        detector = ONNXDetector(config.models_dir)
        result = detector.is_available()
        assert isinstance(result, bool), f"Expected bool, got {type(result)}"
    
    def test_detect_empty_text_returns_empty_list(self, onnx_detector):
        """Empty string must return empty list, not None."""
        spans = onnx_detector.detect("")
        assert spans == [], f"Expected [], got {spans}"
        assert isinstance(spans, list)
    
    def test_detect_whitespace_only_returns_empty(self, onnx_detector):
        """Whitespace-only text should return empty list."""
        spans = onnx_detector.detect("   \n\t\n   ")
        assert spans == []
    
    def test_detect_returns_list_never_none(self, onnx_detector):
        """detect() must always return a list, never None."""
        result = onnx_detector.detect("Some text")
        assert result is not None, "detect() returned None"
        assert isinstance(result, list)


# =============================================================================
# PHI-BERT DETECTION ACCURACY TESTS
# =============================================================================

class TestPHIBertDetection:
    """Test PHI-BERT actually detects PHI - NOT just returns something."""
    
    def test_detects_patient_name(self, phi_bert_detector):
        """PHI-BERT MUST detect patient names."""
        text = "Patient John Smith was admitted today"
        spans = phi_bert_detector.detect(text)
        
        # Must detect at least one entity
        assert len(spans) > 0, f"PHI-BERT failed to detect any entities in: '{text}'"
        
        # The name should be detected
        detected_texts = [s.text.lower() for s in spans]
        name_found = any("john" in t or "smith" in t for t in detected_texts)
        assert name_found, f"Name not detected. Got spans: {[s.text for s in spans]}"
    
    def test_detects_doctor_name(self, phi_bert_detector):
        """PHI-BERT MUST detect doctor/provider names."""
        text = "Signed by Dr. Maria Garcia, MD"
        spans = phi_bert_detector.detect(text)
        
        assert len(spans) > 0, f"No entities detected in: '{text}'"
        detected_texts = [s.text.lower() for s in spans]
        name_found = any("maria" in t or "garcia" in t for t in detected_texts)
        assert name_found, f"Doctor name not detected. Got: {[s.text for s in spans]}"
    
    def test_detects_date_of_birth(self, phi_bert_detector):
        """PHI-BERT should detect dates that could be DOB."""
        text = "DOB: 03/15/1967"
        spans = phi_bert_detector.detect(text)
        
        # Should detect the date
        assert len(spans) > 0, f"DOB not detected in: '{text}'"
        
        # Verify the date value is in the detected spans
        date_found = any(
            "03/15/1967" in s.text or 
            "03" in s.text or
            "1967" in s.text
            for s in spans
        )
        assert date_found, f"Date value not in detected spans: {[s.text for s in spans]}"
    
    def test_detects_mrn(self, phi_bert_detector):
        """PHI-BERT should detect MRN (Medical Record Number)."""
        text = "MRN: 98765432"
        spans = phi_bert_detector.detect(text)
        
        # MRN should be detected
        assert len(spans) > 0, f"MRN not detected in: '{text}'"
        
        # Verify the MRN number is captured
        mrn_found = any("98765432" in s.text or "9876" in s.text for s in spans)
        assert mrn_found, f"MRN value not in spans: {[s.text for s in spans]}"
    
    def test_span_positions_accurate(self, phi_bert_detector):
        """Span positions must exactly match text location."""
        text = "Patient John Smith"
        spans = phi_bert_detector.detect(text)
        
        for span in spans:
            extracted = text[span.start:span.end]
            assert extracted == span.text, (
                f"Position mismatch: extracted '{extracted}' != span.text '{span.text}' "
                f"at [{span.start}:{span.end}]"
            )
    
    def test_detects_clinical_note_entities(self, phi_bert_detector):
        """PHI-BERT must detect entities in realistic clinical text."""
        text = """
        PROGRESS NOTE
        Patient: Maria Elena Garcia-Rodriguez
        DOB: 03/15/1967 | MRN: 98765432
        Provider: Dr. James Wilson
        """
        spans = phi_bert_detector.detect(text)
        
        # Should detect multiple entities
        assert len(spans) >= 2, (
            f"Clinical note should have multiple entities. Got {len(spans)}: "
            f"{[s.text for s in spans]}"
        )
    
    def test_detects_address(self, phi_bert_detector):
        """PHI-BERT should detect address patterns."""
        text = "Address: 123 Main Street, Springfield, IL 62701"
        spans = phi_bert_detector.detect(text)
        
        # Should detect at least part of the address
        assert len(spans) > 0, f"Address not detected in: '{text}'"
        
        address_found = any(
            "123" in s.text or 
            "Main" in s.text or 
            "Springfield" in s.text
            for s in spans
        )
        assert address_found, f"Address components not in spans: {[s.text for s in spans]}"
    
    def test_detects_ssn_pattern(self, phi_bert_detector):
        """PHI-BERT should detect SSN-like patterns."""
        text = "SSN: 123-45-6789"
        spans = phi_bert_detector.detect(text)
        
        # Should detect the SSN
        assert len(spans) > 0, f"SSN not detected in: '{text}'"
        
        ssn_found = any(
            "123-45-6789" in s.text or
            "123" in s.text
            for s in spans
        )
        assert ssn_found, f"SSN not in spans: {[s.text for s in spans]}"
    
    def test_detects_mixed_case_names(self, phi_bert_detector):
        """PHI-BERT should detect names regardless of case."""
        test_cases = [
            "Patient JOHN SMITH was seen",
            "Patient john smith was seen",
            "Patient JoHn SmItH was seen",
        ]
        
        for text in test_cases:
            spans = phi_bert_detector.detect(text)
            assert len(spans) > 0, f"Name not detected in mixed case: '{text}'"


# =============================================================================
# PII-BERT DETECTION ACCURACY TESTS
# =============================================================================

class TestPIIBertDetection:
    """Test PII-BERT actually detects PII."""
    
    def test_detects_person_name(self, pii_bert_detector):
        """PII-BERT MUST detect person names."""
        text = "Contact John Smith at the office"
        spans = pii_bert_detector.detect(text)
        
        assert len(spans) > 0, f"No PII detected in: '{text}'"
        detected_texts = [s.text.lower() for s in spans]
        name_found = any("john" in t or "smith" in t for t in detected_texts)
        assert name_found, f"Name not detected. Got: {[s.text for s in spans]}"
    
    def test_detects_email_address(self, pii_bert_detector):
        """PII-BERT MUST detect email addresses."""
        text = "Email: john.smith@example.com"
        spans = pii_bert_detector.detect(text)
        
        # Must detect something
        assert len(spans) > 0, f"No PII detected in: '{text}'"
        
        # Should specifically detect the email or contain @ symbol
        email_detected = any(
            "EMAIL" in s.entity_type.upper() or 
            "@" in s.text or
            "john.smith" in s.text.lower()
            for s in spans
        )
        assert email_detected, f"Email not properly detected. Got: {[s.text for s in spans]}"
    
    def test_detects_phone_number(self, pii_bert_detector):
        """PII-BERT should detect phone numbers."""
        text = "Phone: (555) 123-4567"
        spans = pii_bert_detector.detect(text)
        
        assert len(spans) > 0, f"Phone not detected in: '{text}'"
        
        # Verify the phone number or part of it is in the detected spans
        phone_detected = any(
            "PHONE" in s.entity_type.upper() or
            "555" in s.text or
            "123" in s.text or
            "4567" in s.text
            for s in spans
        )
        assert phone_detected, f"Phone number not in spans: {[s.text for s in spans]}"
    
    def test_confidence_scores_valid(self, pii_bert_detector):
        """All confidence scores must be in [0, 1] range."""
        text = "John Smith lives at 123 Main Street"
        spans = pii_bert_detector.detect(text)
        
        # Must have spans to validate
        assert len(spans) > 0, f"No spans to validate confidence for: '{text}'"
        
        for span in spans:
            assert hasattr(span, 'confidence'), f"Span missing confidence: {span}"
            assert 0 <= span.confidence <= 1, (
                f"Confidence {span.confidence} out of range for '{span.text}'"
            )
    
    def test_detect_empty_text_returns_empty_list(self, pii_bert_detector):
        """Empty string must return empty list."""
        spans = pii_bert_detector.detect("")
        assert spans == [], f"Expected [], got {spans}"
    
    def test_detects_credit_card_pattern(self, pii_bert_detector):
        """PII-BERT should detect credit card patterns."""
        text = "Card: 4111-1111-1111-1111"
        spans = pii_bert_detector.detect(text)
        
        # HARDCORE: Credit card pattern MUST be detected
        assert len(spans) > 0, f"Credit card not detected in: '{text}'"
    
    def test_detects_multiple_entities(self, pii_bert_detector):
        """PII-BERT should detect multiple entities in same text."""
        text = "John Smith's email is john@example.com and phone is 555-123-4567"
        spans = pii_bert_detector.detect(text)
        
        # Should detect multiple entities
        assert len(spans) >= 2, (
            f"Expected multiple entities. Got {len(spans)}: {[s.text for s in spans]}"
        )


# =============================================================================
# DICTIONARY DETECTOR TESTS
# =============================================================================

class TestDictionaryDetector:
    """Test dictionary-based detector with actual drug/diagnosis detection."""
    
    def test_detector_tier_is_ml(self, dictionary_detector):
        """Dictionary detector should be ML tier (lowest authority)."""
        assert dictionary_detector.tier == Tier.ML
    
    def test_detector_name_exists(self, dictionary_detector):
        """Detector must have a name."""
        assert dictionary_detector.name is not None
        assert len(dictionary_detector.name) > 0
    
    def test_detect_returns_list_not_none(self, dictionary_detector):
        """detect() must return list, never None."""
        result = dictionary_detector.detect("Test text")
        assert result is not None, "detect() returned None"
        assert isinstance(result, list)
    
    def test_detect_empty_text(self, dictionary_detector):
        """Empty text must return empty list."""
        spans = dictionary_detector.detect("")
        assert spans == []
    
    def test_detects_common_drug_names(self, dictionary_detector):
        """Should detect common drug names from dictionary."""
        # These are common drugs that should be in any medical dictionary
        drugs = ["metformin", "lisinopril", "atorvastatin", "omeprazole"]
        
        detected_drugs = []
        missed_drugs = []
        
        for drug in drugs:
            text = f"Patient is taking {drug} 10mg daily"
            spans = dictionary_detector.detect(text)
            
            drug_found = any(drug.lower() in s.text.lower() for s in spans)
            if drug_found:
                detected_drugs.append(drug)
            else:
                missed_drugs.append(drug)
        
        # Should detect at least some drugs
        assert len(detected_drugs) > 0, f"Dictionary doesn't include common drugs: {drugs}"

        # Verify reasonable coverage
        assert len(detected_drugs) >= len(drugs) // 2, (
            f"Only detected {detected_drugs}, missed {missed_drugs}"
        )
    
    def test_handles_none_input_gracefully(self, dictionary_detector):
        """Passing None should raise TypeError or return empty list."""
        raised_expected_error = False
        returned_empty = False
        
        try:
            result = dictionary_detector.detect(None)  # type: ignore
            # If it doesn't raise, must return empty list (not None)
            assert result is not None, "detect(None) returned None - should return [] or raise"
            returned_empty = result == []
        except (TypeError, AttributeError):
            raised_expected_error = True
        
        assert raised_expected_error or returned_empty, (
            "None input should either raise TypeError/AttributeError or return empty list"
        )


# =============================================================================
# LABEL MAPPING TESTS - VERIFY ACTUAL CONTENT
# =============================================================================

class TestLabelMappings:
    """Test entity label mappings have required content."""
    
    def test_phi_bert_labels_is_dict(self):
        """PHI_BERT_LABELS must be a non-empty dict."""
        assert isinstance(PHI_BERT_LABELS, dict)
        assert len(PHI_BERT_LABELS) > 0, "PHI_BERT_LABELS is empty"
    
    def test_pii_bert_labels_is_dict(self):
        """PII_BERT_LABELS must be a non-empty dict."""
        assert isinstance(PII_BERT_LABELS, dict)
        assert len(PII_BERT_LABELS) > 0, "PII_BERT_LABELS is empty"
    
    def test_phi_bert_has_patient_label(self):
        """PHI_BERT_LABELS MUST have PATIENT entity type."""
        # Check keys for PATIENT (labels are typically keys in label mappings)
        has_patient = any("PATIENT" in k.upper() for k in PHI_BERT_LABELS.keys())
        assert has_patient, f"PATIENT not found in labels: {list(PHI_BERT_LABELS.keys())[:10]}"
    
    def test_phi_bert_has_date_label(self):
        """PHI_BERT_LABELS should have DATE entity type."""
        has_date = any("DATE" in k.upper() for k in PHI_BERT_LABELS.keys())
        assert has_date, f"DATE not found in labels: {list(PHI_BERT_LABELS.keys())[:10]}"
    
    def test_pii_bert_has_bio_tags(self):
        """PII_BERT_LABELS MUST have BIO tags (B-/I- prefixes)."""
        has_b_tags = any(k.startswith("B-") for k in PII_BERT_LABELS.keys())
        has_i_tags = any(k.startswith("I-") for k in PII_BERT_LABELS.keys())
        
        assert has_b_tags, "No B- (begin) tags found in PII_BERT_LABELS"
        assert has_i_tags, "No I- (inside) tags found in PII_BERT_LABELS"
    
    def test_pii_bert_has_name_label(self):
        """PII_BERT should have NAME entity type (for detecting persons)."""
        has_name = any(
            "NAME" in k.upper() 
            for k in PII_BERT_LABELS.keys()
        )
        assert has_name, f"NAME not found: {list(PII_BERT_LABELS.keys())[:10]}"
    
    def test_label_values_are_strings(self):
        """Label values should be entity type strings."""
        for label, entity_type in PHI_BERT_LABELS.items():
            assert isinstance(entity_type, str), f"Label '{label}' has non-str value: {entity_type}"
            assert entity_type, f"Label '{label}' has empty entity type"
        
        for label, entity_type in PII_BERT_LABELS.items():
            assert isinstance(entity_type, str), f"Label '{label}' has non-str value: {entity_type}"
            assert entity_type, f"Label '{label}' has empty entity type"
    
    def test_bio_tags_consistent(self):
        """B- and I- versions of the same tag should map to the same entity type."""
        # For PII_BERT which uses BIO scheme
        b_tags = {k[2:]: v for k, v in PII_BERT_LABELS.items() if k.startswith("B-")}
        i_tags = {k[2:]: v for k, v in PII_BERT_LABELS.items() if k.startswith("I-")}
        
        for tag, entity_type in b_tags.items():
            if tag in i_tags:
                assert i_tags[tag] == entity_type, (
                    f"Inconsistent mapping: B-{tag} -> {entity_type}, I-{tag} -> {i_tags[tag]}"
                )


# =============================================================================
# SPAN VALIDATION TESTS
# =============================================================================

class TestSpanValidation:
    """Verify all spans are properly formed."""
    
    def test_span_has_all_required_fields(self, phi_bert_detector):
        """Every span must have all required fields."""
        spans = phi_bert_detector.detect("Patient John Smith DOB 01/15/1985")
        
        # Must have spans to validate
        assert len(spans) > 0, "No spans returned - cannot validate fields"
        
        required_fields = ['start', 'end', 'text', 'entity_type', 'confidence', 'detector', 'tier']
        
        for span in spans:
            for field in required_fields:
                assert hasattr(span, field), f"Span missing required field: {field}"
    
    def test_span_start_less_than_end(self, phi_bert_detector):
        """span.start must be < span.end."""
        text = "Patient John Smith"
        spans = phi_bert_detector.detect(text)
        
        # Must have spans to validate
        assert len(spans) > 0, "No spans returned - cannot validate positions"
        
        for span in spans:
            assert span.start < span.end, (
                f"Invalid span range: start={span.start} >= end={span.end}"
            )
    
    def test_span_positions_within_text(self, phi_bert_detector):
        """Span positions must be valid indices within text."""
        text = "Patient John Smith"
        spans = phi_bert_detector.detect(text)
        
        # Must have spans to validate
        assert len(spans) > 0, "No spans returned - cannot validate bounds"
        
        for span in spans:
            assert span.start >= 0, f"Negative start: {span.start}"
            assert span.end <= len(text), (
                f"End {span.end} beyond text length {len(text)}"
            )
    
    def test_span_entity_type_not_empty(self, phi_bert_detector):
        """entity_type must be a non-empty string."""
        spans = phi_bert_detector.detect("Patient John Smith")
        
        # Must have spans to validate
        assert len(spans) > 0, "No spans returned - cannot validate entity_type"
        
        for span in spans:
            assert isinstance(span.entity_type, str)
            assert len(span.entity_type) > 0, "Empty entity_type"
    
    def test_span_detector_attribution(self, phi_bert_detector):
        """Each span must identify which detector found it."""
        spans = phi_bert_detector.detect("Patient John Smith")
        
        # Must have spans to validate
        assert len(spans) > 0, "No spans returned - cannot validate detector"
        
        for span in spans:
            assert span.detector is not None
            assert len(span.detector) > 0
    
    def test_span_text_matches_position(self, phi_bert_detector):
        """Span text must match the extracted substring from positions."""
        text = "Patient John Smith DOB 01/15/1985"
        spans = phi_bert_detector.detect(text)
        
        assert len(spans) > 0, "No spans returned"
        
        for span in spans:
            extracted = text[span.start:span.end]
            assert extracted == span.text, (
                f"Text mismatch: '{extracted}' != '{span.text}'"
            )


# =============================================================================
# PYTORCH ML DETECTOR TESTS
# =============================================================================

class TestMLDetectorPyTorch:
    """Test PyTorch-based ML detector (non-ONNX)."""
    
    def test_detector_has_interface(self, config):
        """MLDetector must have required interface methods."""
        assert hasattr(MLDetector, 'detect'), "Missing detect method"
        assert hasattr(MLDetector, 'is_available'), "Missing is_available method"
        assert callable(getattr(MLDetector, 'detect', None))
        assert callable(getattr(MLDetector, 'is_available', None))
    
    def test_detector_creation_and_attributes(self, config):
        """Should create detector with proper attributes."""
        detector = MLDetector(config.models_dir)
        assert detector is not None
        # Must have name and tier
        assert hasattr(detector, 'name'), "Detector missing name attribute"
        assert hasattr(detector, 'tier'), "Detector missing tier attribute"
        assert detector.name is not None and len(detector.name) > 0
    
    def test_detector_tier_is_ml(self, config):
        """PyTorch detector must also be ML tier."""
        detector = MLDetector(config.models_dir)
        assert detector.tier == Tier.ML, f"Expected ML tier, got {detector.tier}"


class TestPHIBertPyTorch:
    """Test PHI-BERT PyTorch detector."""
    
    def test_detector_creation_with_attributes(self, config):
        """Should create PHIBertDetector with proper attributes."""
        detector = PHIBertDetector(config.phi_bert_path)
        assert detector is not None
        assert hasattr(detector, 'name')
        assert hasattr(detector, 'tier')
        assert hasattr(detector, 'detect')
        assert hasattr(detector, 'is_available')
    
    def test_is_available_returns_bool(self, config):
        """is_available must return boolean."""
        detector = PHIBertDetector(config.phi_bert_path)
        result = detector.is_available()
        assert isinstance(result, bool), f"Expected bool, got {type(result)}"


class TestPIIBertPyTorch:
    """Test PII-BERT PyTorch detector."""
    
    def test_detector_creation_with_attributes(self, config):
        """Should create PIIBertDetector with proper attributes."""
        detector = PIIBertDetector(config.pii_bert_path)
        assert detector is not None
        assert hasattr(detector, 'name')
        assert hasattr(detector, 'tier')
    
    def test_is_available_returns_bool(self, config):
        """is_available must return boolean."""
        detector = PIIBertDetector(config.pii_bert_path)
        result = detector.is_available()
        assert isinstance(result, bool)


# =============================================================================
# ERROR HANDLING TESTS
# =============================================================================

class TestDetectorErrorHandling:
    """Test error handling in detectors."""

    def test_onnx_handles_special_characters(self, onnx_detector):
        """ONNX detector must not crash on special characters."""
        weird_inputs = [
            "!@#$%^&*()",
            "🏥 Patient 👨‍⚕️",
            "<script>alert('xss')</script>",
            "NULL; DROP TABLE patients;--",
            "\x01\x02\x03",  # Control characters (not null - null tested separately)
        ]

        unicode_errors = 0
        for weird in weird_inputs:
            try:
                spans = onnx_detector.detect(weird)
                assert isinstance(spans, list), f"Expected list for input: {repr(weird)}"
            except UnicodeError:
                unicode_errors += 1

        # At most one or two inputs should cause unicode errors
        assert unicode_errors <= 2, f"Too many UnicodeErrors: {unicode_errors}/5"
    
    def test_onnx_handles_very_long_text(self, onnx_detector):
        """Detector should handle long text without OOM."""
        long_text = "Patient John Smith. " * 5000  # ~100KB
        
        spans = onnx_detector.detect(long_text)
        
        assert isinstance(spans, list)
        # Should detect at least some names
        assert len(spans) > 0, "Failed to detect any entities in long text"
    
    def test_detector_handles_unicode(self, onnx_detector):
        """Detector must handle Unicode names correctly."""
        text = "Patient: José García-López, 日本語 テスト"
        
        spans = onnx_detector.detect(text)
        
        # Should not crash and positions should still be valid
        for span in spans:
            # Verify we can extract the span
            extracted = text[span.start:span.end]
            assert extracted == span.text
    
    def test_detector_handles_null_bytes(self, onnx_detector):
        """Detector must reject text with null bytes."""
        text = "Patient John\x00Smith"

        # HARDCORE: Null bytes in text are invalid and MUST be rejected
        with pytest.raises((ValueError, UnicodeError)):
            onnx_detector.detect(text)


# =============================================================================
# CONCURRENT ACCESS TESTS
# =============================================================================

class TestDetectorConcurrency:
    """Test detectors handle concurrent access safely."""
    
    def test_concurrent_phi_bert_detection(self, phi_bert_detector):
        """PHI-BERT should handle concurrent calls safely."""
        results = []
        errors = []
        
        def detect_task(i):
            try:
                text = f"Patient John Smith #{i}"
                spans = phi_bert_detector.detect(text)
                results.append((i, spans))
            except Exception as e:
                errors.append((i, e))
        
        threads = [threading.Thread(target=detect_task, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        assert len(errors) == 0, f"Concurrent errors: {errors}"
        assert len(results) == 10
    
    def test_concurrent_pii_bert_detection(self, pii_bert_detector):
        """PII-BERT should handle concurrent calls safely."""
        results = []
        errors = []
        
        def detect_task(i):
            try:
                text = f"Email: user{i}@example.com"
                spans = pii_bert_detector.detect(text)
                results.append((i, spans))
            except Exception as e:
                errors.append((i, e))
        
        threads = [threading.Thread(target=detect_task, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        assert len(errors) == 0, f"Concurrent errors: {errors}"
        assert len(results) == 10


# =============================================================================
# PERFORMANCE TESTS
# =============================================================================

class TestDetectorPerformance:
    """Test detector performance meets requirements."""
    
    def test_phi_bert_detection_speed(self, phi_bert_detector):
        """PHI-BERT should complete detection in reasonable time."""
        text = "Patient John Smith DOB 01/15/1985 MRN 12345678"
        
        start = time.time()
        for _ in range(10):
            phi_bert_detector.detect(text)
        elapsed = time.time() - start
        
        avg_ms = (elapsed / 10) * 1000
        assert avg_ms < 500, f"Average detection time {avg_ms:.1f}ms exceeds 500ms threshold"
    
    def test_onnx_detection_speed(self, onnx_detector):
        """ONNX detector should be fast."""
        text = "Patient John Smith DOB 01/15/1985"
        
        start = time.time()
        for _ in range(10):
            onnx_detector.detect(text)
        elapsed = time.time() - start
        
        avg_ms = (elapsed / 10) * 1000
        assert avg_ms < 500, f"Average detection time {avg_ms:.1f}ms exceeds threshold"


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestDetectorIntegration:
    """Test detectors work together correctly."""
    
    def test_multiple_detectors_same_text(self, config):
        """Multiple detectors should produce consistent results."""
        text = "Patient John Smith SSN 123-45-6789"

        # Use specific subclasses that auto-load, or load explicitly
        onnx = PHIBertONNXDetector(config.models_dir)
        ml = PHIBertDetector(config.models_dir)

        # Try loading if not already loaded
        if not onnx.is_available():
            onnx.load()
        if not ml.is_available():
            ml.load()

        onnx_available = onnx.is_available()
        ml_available = ml.is_available()

        # HARDCORE: At least one ML detector must be available
        assert onnx_available or ml_available, \
            "No ML detectors available (models not found) - at least one is required"

        if onnx_available:
            onnx_spans = onnx.detect(text)
            assert all(s.tier == Tier.ML for s in onnx_spans), (
                f"ONNX spans should be ML tier: {[s.tier for s in onnx_spans]}"
            )
        
        if ml_available:
            ml_spans = ml.detect(text)
            assert all(s.tier == Tier.ML for s in ml_spans), (
                f"ML spans should be ML tier: {[s.tier for s in ml_spans]}"
            )
    
    def test_detector_results_are_immutable(self, phi_bert_detector):
        """Detector results should not change on repeated calls."""
        text = "Patient John Smith"
        
        spans1 = phi_bert_detector.detect(text)
        spans2 = phi_bert_detector.detect(text)
        
        # Must have spans to test immutability
        assert len(spans1) > 0, "No spans returned - cannot test immutability"
        
        # Same number of spans
        assert len(spans1) == len(spans2), (
            f"Different span counts: {len(spans1)} vs {len(spans2)}"
        )
        
        # Same positions and text
        for s1, s2 in zip(sorted(spans1, key=lambda x: x.start),
                         sorted(spans2, key=lambda x: x.start)):
            assert s1.start == s2.start, f"Start mismatch: {s1.start} vs {s2.start}"
            assert s1.end == s2.end, f"End mismatch: {s1.end} vs {s2.end}"
            assert s1.text == s2.text, f"Text mismatch: {s1.text} vs {s2.text}"
    
    def test_all_detectors_return_span_type(self, config):
        """All detectors should return list of Span objects."""
        text = "Patient John Smith"
        
        detectors = [
            ONNXDetector(config.models_dir),
            MLDetector(config.models_dir),
            PHIBertONNXDetector(config.models_dir),
            PIIBertONNXDetector(config.models_dir),
        ]
        
        for detector in detectors:
            if detector.is_available():
                spans = detector.detect(text)
                assert isinstance(spans, list)
                for span in spans:
                    assert isinstance(span, Span), (
                        f"{detector.name} returned non-Span: {type(span)}"
                    )
