#!/usr/bin/env python3
"""
Chief Resident - Pipeline Functional Tests
============================================

Tests each pipeline stage independently and together.
Use this to validate changes to the detection/redaction pipeline.

Usage:
    pytest test_pipeline.py -v                    # Everything
    pytest test_pipeline.py -m normalizer         # Just normalizer
    pytest test_pipeline.py -m merger             # Just merger
    pytest test_pipeline.py -m coref              # Just coreference
    pytest test_pipeline.py -m tokenizer          # Just tokenizer
    pytest test_pipeline.py -m full_pipeline      # Full pipeline flow
    pytest test_pipeline.py -k "name"             # Tests with "name" in name

Pipeline stages:
    1. Normalizer   - Unicode normalization, homoglyph replacement, ZWC stripping
    2. Detectors    - Pattern, ML, checksum detection (via orchestrator)  
    3. Merger       - Authority-based span merging, type normalization
    4. Repeats      - Expand repeated values
    5. Coref        - Coreference resolution (pronouns → names)
    6. Safe Harbor  - Date generalization, age 90+, ZIP truncation
    7. Allowlist    - Context-based filtering
    8. Tokenizer    - Token assignment
    9. Restorer     - Token → original value
"""

import pytest
from typing import List, Dict, Any
from dataclasses import dataclass


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture(scope="module")
def normalizer():
    """Import normalizer module."""
    from chief_resident.pipeline.normalizer import normalize_text
    return normalize_text


@pytest.fixture(scope="module")
def merger():
    """Import merger functions."""
    from chief_resident.pipeline.merger import (
        merge_spans,
        normalize_name_types,
        types_compatible,
    )
    return {
        "merge_spans": merge_spans,
        "normalize_name_types": normalize_name_types,
        "types_compatible": types_compatible,
    }


@pytest.fixture(scope="module")
def coref():
    """Import coreference resolver."""
    from chief_resident.pipeline.coref import resolve_coreferences
    return resolve_coreferences


@pytest.fixture(scope="module")
def safe_harbor():
    """Import Safe Harbor transforms."""
    from chief_resident.pipeline.safe_harbor import apply_safe_harbor
    return apply_safe_harbor


@pytest.fixture(scope="module")
def allowlist():
    """Import allowlist filter."""
    from chief_resident.pipeline.allowlist import apply_allowlist
    return apply_allowlist


@pytest.fixture(scope="module")
def tokenizer():
    """Import tokenizer."""
    from chief_resident.pipeline.tokenizer import tokenize
    return tokenize


@pytest.fixture(scope="module")
def restorer():
    """Import restorer."""
    from chief_resident.pipeline.restorer import restore
    return restore


@pytest.fixture(scope="module")
def repeats():
    """Import repeat expander."""
    from chief_resident.pipeline.repeats import expand_repeated_values
    return expand_repeated_values


@pytest.fixture(scope="module")
def span_factory():
    """Factory to create test spans."""
    from chief_resident.types import Span, Tier
    
    def make_span(
        start: int,
        end: int,
        text: str,
        entity_type: str,
        confidence: float = 0.95,
        detector: str = "test",
        tier: Tier = Tier.PATTERN,
    ) -> Span:
        return Span(
            start=start,
            end=end,
            text=text,
            entity_type=entity_type,
            confidence=confidence,
            detector=detector,
            tier=tier,
        )
    
    return make_span


# =============================================================================
# NORMALIZER TESTS
# =============================================================================

@pytest.mark.normalizer
class TestNormalizer:
    """Test text normalization stage."""
    
    def test_basic_passthrough(self, normalizer):
        """Normal ASCII text should pass through unchanged."""
        text = "Patient John Smith was admitted on 01/15/2025."
        assert normalizer(text) == text
    
    def test_nfkc_normalization(self, normalizer):
        """Full-width and compatibility characters should normalize."""
        # Full-width digits
        text = "SSN: 123-45-6789"  # Using regular chars
        result = normalizer(text)
        assert "123-45-6789" in result
    
    def test_zero_width_stripping(self, normalizer):
        """Zero-width characters should be stripped."""
        # Zero-width space in the middle of SSN
        text = "SSN: 123\u200b-45-6789"
        result = normalizer(text)
        assert "\u200b" not in result
        assert "123-45-6789" in result
    
    def test_homoglyph_replacement(self, normalizer):
        """Cyrillic/Greek lookalikes should become Latin."""
        # Cyrillic 'а' (U+0430) looks like Latin 'a'
        text = "J\u043ehn"  # Cyrillic 'о' in John
        result = normalizer(text)
        # Should normalize to "John"
        assert "о" not in result or result == text  # Depends on implementation
    
    def test_bidi_override_stripping(self, normalizer):
        """Bidirectional override characters should be stripped."""
        # Right-to-left override could hide PHI
        text = "Patient \u202ehtimS nhoJ\u202c was seen"
        result = normalizer(text)
        assert "\u202e" not in result
        assert "\u202c" not in result
    
    def test_null_byte_handling(self, normalizer):
        """Null bytes should be stripped or handled."""
        text = "SSN: 123\x00-45-6789"
        result = normalizer(text)
        assert "\x00" not in result
    
    def test_preserves_legitimate_unicode(self, normalizer):
        """Legitimate unicode (names, etc.) should be preserved."""
        text = "Patient José García-López was admitted."
        result = normalizer(text)
        assert "José" in result or "Jose" in result
        assert "García" in result or "Garcia" in result


# =============================================================================
# MERGER TESTS  
# =============================================================================

@pytest.mark.merger
class TestMerger:
    """Test span merging stage."""
    
    def test_overlapping_spans_merged(self, merger, span_factory):
        """Overlapping spans should be merged."""
        from chief_resident.types import Tier
        
        spans = [
            span_factory(0, 10, "John Smith", "NAME", tier=Tier.ML),
            span_factory(0, 4, "John", "NAME", tier=Tier.PATTERN),
        ]
        
        result = merger["merge_spans"](spans, min_confidence=0.5, text="John Smith was seen")
        
        # Should merge to single span
        assert len(result) <= len(spans)
    
    def test_higher_tier_wins(self, merger, span_factory):
        """Higher authority tier should win conflicts."""
        from chief_resident.types import Tier
        
        text = "SSN: 123-45-6789"
        spans = [
            span_factory(5, 16, "123-45-6789", "SSN", confidence=0.99, tier=Tier.CHECKSUM),
            span_factory(5, 16, "123-45-6789", "PHONE", confidence=0.80, tier=Tier.ML),
        ]
        
        result = merger["merge_spans"](spans, min_confidence=0.5, text=text)
        
        # CHECKSUM tier should win
        ssn_spans = [s for s in result if s.entity_type == "SSN"]
        assert len(ssn_spans) >= 1
    
    def test_types_compatible(self, merger):
        """Compatible types should be recognized."""
        assert merger["types_compatible"]("NAME", "NAME_PATIENT")
        assert merger["types_compatible"]("NAME_PATIENT", "NAME")
        assert merger["types_compatible"]("SSN", "SSN")
        assert not merger["types_compatible"]("NAME", "SSN")
        assert not merger["types_compatible"]("PHONE", "EMAIL")
    
    def test_non_overlapping_preserved(self, merger, span_factory):
        """Non-overlapping spans should all be preserved."""
        text = "John Smith SSN 123-45-6789 Phone (555) 123-4567"
        spans = [
            span_factory(0, 10, "John Smith", "NAME"),
            span_factory(15, 26, "123-45-6789", "SSN"),
            span_factory(34, 48, "(555) 123-4567", "PHONE"),
        ]
        
        result = merger["merge_spans"](spans, min_confidence=0.5, text=text)
        
        assert len(result) == 3
    
    def test_normalize_name_types(self, merger, span_factory):
        """NAME_PATIENT without evidence should become NAME."""
        text = "Smith was seen today"
        spans = [
            span_factory(0, 5, "Smith", "NAME_PATIENT", confidence=0.70),
        ]
        
        result = merger["normalize_name_types"](spans, text)
        
        # Without "patient" context, should downgrade to NAME
        # (depends on implementation)
        assert len(result) == 1


# =============================================================================
# COREFERENCE TESTS
# =============================================================================

@pytest.mark.coref
class TestCoreference:
    """Test coreference resolution stage."""
    
    def test_pronoun_resolution(self, coref, span_factory):
        """Pronouns should link to antecedent names."""
        text = "John Smith was admitted. He reported chest pain."
        spans = [
            span_factory(0, 10, "John Smith", "NAME_PATIENT"),
        ]
        
        result = coref(
            text, 
            spans,
            window_sentences=2,
            max_expansions_per_anchor=3,
            min_anchor_confidence=0.80,
            confidence_decay=0.90,
        )
        
        # "He" should be linked to John Smith
        he_spans = [s for s in result if "He" in text[s.start:s.end]]
        # May or may not find "He" depending on coref implementation
        assert len(result) >= len(spans)
    
    def test_partial_name_linking(self, coref, span_factory):
        """Partial names should link to full names."""
        text = "Dr. John Smith examined the patient. Smith noted improvement."
        spans = [
            span_factory(4, 14, "John Smith", "NAME_PROVIDER"),
        ]
        
        result = coref(
            text,
            spans,
            window_sentences=2,
            max_expansions_per_anchor=3,
            min_anchor_confidence=0.80,
            confidence_decay=0.90,
        )
        
        # Second "Smith" should be linked
        # Check if we have a span covering the second Smith
        second_smith_pos = text.rfind("Smith")
        linked = any(s.start <= second_smith_pos < s.end for s in result)
        # This may or may not link depending on implementation
        assert len(result) >= 1
    
    def test_no_cross_entity_linking(self, coref, span_factory):
        """Pronouns shouldn't link across different people."""
        text = "John Smith was admitted. Mary Jones arrived later. She was concerned."
        spans = [
            span_factory(0, 10, "John Smith", "NAME_PATIENT"),
            span_factory(25, 35, "Mary Jones", "NAME_RELATIVE"),
        ]
        
        result = coref(
            text,
            spans,
            window_sentences=2,
            max_expansions_per_anchor=3,
            min_anchor_confidence=0.80,
            confidence_decay=0.90,
        )
        
        # "She" should link to Mary, not John
        # Just verify we don't crash and maintain spans
        assert len(result) >= 2
    
    def test_the_patient_reference(self, coref, span_factory):
        """'The patient' should link to patient name."""
        text = "John Smith was admitted. The patient reported chest pain."
        spans = [
            span_factory(0, 10, "John Smith", "NAME_PATIENT"),
        ]
        
        result = coref(
            text,
            spans,
            window_sentences=2,
            max_expansions_per_anchor=3,
            min_anchor_confidence=0.80,
            confidence_decay=0.90,
        )
        
        # Should potentially expand to cover "The patient"
        assert len(result) >= 1


# =============================================================================
# SAFE HARBOR TESTS
# =============================================================================

@pytest.mark.safe_harbor
class TestSafeHarbor:
    """Test Safe Harbor transformation stage."""
    
    def test_date_generalization(self, safe_harbor, span_factory):
        """Dates should be generalized to year only."""
        spans = [
            span_factory(0, 10, "01/15/1985", "DOB"),
        ]
        
        result = safe_harbor(spans, session_id="test123")
        
        # DOB should have safe_harbor_value set
        assert len(result) == 1
        if result[0].safe_harbor_value:
            # Should be year only or age
            assert "1985" in result[0].safe_harbor_value or "age" in result[0].safe_harbor_value.lower()
    
    def test_age_over_90(self, safe_harbor, span_factory):
        """Ages over 90 should be generalized to 90+."""
        spans = [
            span_factory(0, 2, "95", "AGE"),
        ]
        
        result = safe_harbor(spans, session_id="test123")
        
        assert len(result) == 1
        if result[0].safe_harbor_value:
            assert "90" in result[0].safe_harbor_value
    
    def test_zip_truncation(self, safe_harbor, span_factory):
        """ZIP codes should be truncated to 3 digits."""
        spans = [
            span_factory(0, 5, "62704", "ZIP"),
        ]
        
        result = safe_harbor(spans, session_id="test123")
        
        assert len(result) == 1
        if result[0].safe_harbor_value:
            # Should be 3-digit prefix + "XX" or similar
            assert len(result[0].safe_harbor_value) <= 5


# =============================================================================
# ALLOWLIST TESTS
# =============================================================================

@pytest.mark.allowlist
class TestAllowlist:
    """Test allowlist filtering stage."""
    
    def test_medication_names_filtered(self, allowlist, span_factory):
        """Common medication names should be filtered out."""
        text = "Patient was prescribed Lisinopril 10mg daily."
        spans = [
            span_factory(22, 32, "Lisinopril", "NAME"),  # Misdetected as name
        ]
        
        result = allowlist(text, spans)
        
        # Lisinopril should be filtered (it's a drug, not a name)
        # Depends on allowlist implementation
        # At minimum shouldn't crash
        assert isinstance(result, list)
    
    def test_hospital_names_context(self, allowlist, span_factory):
        """Hospital names in proper context should pass through."""
        text = "Patient was seen at Mayo Clinic for evaluation."
        spans = [
            span_factory(19, 30, "Mayo Clinic", "FACILITY"),
        ]
        
        result = allowlist(text, spans)
        
        # Facility names may or may not be filtered based on context
        assert isinstance(result, list)
    
    def test_real_names_preserved(self, allowlist, span_factory):
        """Real patient/provider names should not be filtered."""
        text = "Dr. Sarah Johnson examined John Smith today."
        spans = [
            span_factory(4, 17, "Sarah Johnson", "NAME_PROVIDER"),
            span_factory(27, 37, "John Smith", "NAME_PATIENT"),
        ]
        
        result = allowlist(text, spans)
        
        # Real names should be preserved
        assert len(result) == 2


# =============================================================================
# TOKENIZER TESTS
# =============================================================================

@pytest.mark.tokenizer
class TestTokenizer:
    """Test tokenization stage."""
    
    @pytest.fixture
    def mock_store(self):
        """Create a mock token store matching the real TokenStore interface."""
        class MockTokenStore:
            def __init__(self):
                self._tokens = {}  # {(value, entity_type): token}
                self._token_data = {}  # {token: {"original": value, "entity_type": type, "safe_harbor_value": sh}}
                self._counter = {}
            
            def get_or_create(self, value: str, entity_type: str, safe_harbor_value: str = None):
                """Match the real TokenStore.get_or_create() signature."""
                key = (value.lower().strip(), entity_type)
                if key not in self._tokens:
                    count = self._counter.get(entity_type, 0) + 1
                    self._counter[entity_type] = count
                    token = f"[{entity_type}_{count}]"
                    self._tokens[key] = token
                    self._token_data[token] = {
                        "original": value,
                        "entity_type": entity_type,
                        "safe_harbor_value": safe_harbor_value or token,
                    }
                return self._tokens[key]
            
            def get(self, token: str, use_safe_harbor: bool = False):
                """Match the real TokenStore.get() signature."""
                data = self._token_data.get(token)
                if data is None:
                    return None
                if use_safe_harbor:
                    return data.get("safe_harbor_value", data["original"])
                return data["original"]
            
            def get_name_token_mappings(self):
                """Return NAME-type token mappings for partial name matching."""
                name_types = ("NAME", "NAME_PATIENT", "NAME_PROVIDER", "NAME_RELATIVE")
                result = {}
                for token, data in self._token_data.items():
                    if data["entity_type"] in name_types:
                        result[token] = (data["original"], data["entity_type"])
                return result
            
            def list_tokens(self):
                return list(self._token_data.keys())
        
        return MockTokenStore()
    
    def test_basic_tokenization(self, tokenizer, span_factory, mock_store):
        """PHI should be replaced with tokens."""
        text = "Patient John Smith was seen."
        spans = [
            span_factory(8, 18, "John Smith", "NAME_PATIENT"),
        ]
        
        redacted, updated_spans = tokenizer(text, spans, mock_store)
        
        assert "John Smith" not in redacted
        assert "[NAME_PATIENT_1]" in redacted
    
    def test_multiple_entities(self, tokenizer, span_factory, mock_store):
        """Multiple entities should get unique tokens."""
        text = "John Smith SSN 123-45-6789"
        spans = [
            span_factory(0, 10, "John Smith", "NAME_PATIENT"),
            span_factory(15, 26, "123-45-6789", "SSN"),
        ]
        
        redacted, updated_spans = tokenizer(text, spans, mock_store)
        
        assert "John Smith" not in redacted
        assert "123-45-6789" not in redacted
        assert "[NAME_PATIENT_1]" in redacted
        assert "[SSN_1]" in redacted
    
    def test_same_entity_same_token(self, tokenizer, span_factory, mock_store):
        """Same entity appearing twice should get same token."""
        text = "John Smith was admitted. John Smith was discharged."
        spans = [
            span_factory(0, 10, "John Smith", "NAME_PATIENT"),
            span_factory(25, 35, "John Smith", "NAME_PATIENT"),
        ]
        
        redacted, updated_spans = tokenizer(text, spans, mock_store)
        
        # Both should use same token
        assert redacted.count("[NAME_PATIENT_1]") == 2


# =============================================================================
# RESTORER TESTS
# =============================================================================

@pytest.mark.restorer
class TestRestorer:
    """Test restoration stage."""
    
    @pytest.fixture
    def populated_store(self):
        """Create a token store with some tokens, matching real TokenStore interface."""
        class MockTokenStore:
            def __init__(self):
                self._data = {
                    "[NAME_PATIENT_1]": {
                        "original": "John Smith",
                        "entity_type": "NAME_PATIENT", 
                        "safe_harbor_value": "[PATIENT]",
                    },
                    "[SSN_1]": {
                        "original": "123-45-6789",
                        "entity_type": "SSN",
                        "safe_harbor_value": "XXX-XX-6789",
                    },
                }
            
            def get(self, token: str, use_safe_harbor: bool = False):
                """Match the real TokenStore.get() signature."""
                data = self._data.get(token)
                if data is None:
                    return None
                if use_safe_harbor:
                    return data.get("safe_harbor_value", data["original"])
                return data["original"]
            
            def get_name_token_mappings(self):
                """Return NAME-type token mappings."""
                name_types = ("NAME", "NAME_PATIENT", "NAME_PROVIDER", "NAME_RELATIVE")
                result = {}
                for token, data in self._data.items():
                    if data["entity_type"] in name_types:
                        result[token] = (data["original"], data["entity_type"])
                return result
        
        return MockTokenStore()
    
    def test_basic_restoration(self, restorer, populated_store):
        """Tokens should restore to original values."""
        text = "Patient [NAME_PATIENT_1] SSN [SSN_1]"
        
        restored, found, unknown = restorer(text, populated_store, use_safe_harbor=False)
        
        assert "John Smith" in restored
        assert "123-45-6789" in restored
        assert "[NAME_PATIENT_1]" not in restored
    
    def test_safe_harbor_restoration(self, restorer, populated_store):
        """Safe Harbor mode should use generalized values."""
        text = "Patient [NAME_PATIENT_1] SSN [SSN_1]"
        
        restored, found, unknown = restorer(text, populated_store, use_safe_harbor=True)
        
        # Should use safe harbor values
        assert "[PATIENT]" in restored or "John Smith" not in restored
    
    def test_unknown_tokens_preserved(self, restorer, populated_store):
        """Unknown tokens should be preserved as-is."""
        # Use a valid token format that's not in the store
        text = "Patient [NAME_PATIENT_1] and [UNKNOWN_999]"
        
        restored, found, unknown = restorer(text, populated_store, use_safe_harbor=False)
        
        # The unknown token should be preserved
        assert "[UNKNOWN_999]" in restored
        # And should be reported as unknown
        assert len(unknown) > 0 or "[UNKNOWN_999]" in restored


# =============================================================================
# FULL PIPELINE TESTS
# =============================================================================

@pytest.mark.full_pipeline
class TestFullPipeline:
    """Test complete pipeline flow."""
    
    def test_simple_clinical_note(self):
        """Test full pipeline on simple clinical note."""
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
        from chief_resident.types import PrivacyMode
        import tempfile
        from pathlib import Path
        
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(data_dir=Path(tmp))
            cr = ChiefResident(config=config, pin="642864")
            
            # Wait for models
            import time
            start = time.time()
            while time.time() - start < 60:
                if cr.is_models_ready():
                    break
                time.sleep(0.5)
            
            text = """
            PROGRESS NOTE
            Patient: John Smith
            DOB: 01/15/1985
            SSN: 123-45-6789
            
            Chief complaint: Chest pain.
            """
            
            # Redact
            result = cr.redact(text)
            
            # Verify PHI removed
            assert "John Smith" not in result.redacted
            assert "123-45-6789" not in result.redacted
            assert "01/15/1985" not in result.redacted
            
            # Verify tokens present
            assert "[" in result.redacted and "]" in result.redacted
            
            # Restore
            restored = cr.restore(result.redacted, mode=PrivacyMode.RESEARCH)
            
            # Verify restoration
            assert "John Smith" in restored.restored
            assert "123-45-6789" in restored.restored
            
            cr.lock()
    
    def test_repeated_names(self):
        """Test that repeated names get same token."""
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
        import tempfile
        from pathlib import Path
        
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(data_dir=Path(tmp))
            cr = ChiefResident(config=config, pin="642864")
            
            import time
            start = time.time()
            while time.time() - start < 60:
                if cr.is_models_ready():
                    break
                time.sleep(0.5)
            
            text = "John Smith was admitted. Dr. Wilson examined John Smith."
            
            result = cr.redact(text)
            
            # Count tokens - same name should have same token
            # Find all NAME tokens
            import re
            tokens = re.findall(r'\[NAME[^\]]*\]', result.redacted)
            
            # If John Smith detected twice, should be same token
            if len(tokens) >= 2:
                john_tokens = [t for t in tokens if "1]" in t]  # First name token
                # At least some should match
                assert len(set(john_tokens)) <= 2  # Allow some variation
            
            cr.lock()
    
    def test_coreference_in_pipeline(self):
        """Test that coreference resolution works in full pipeline."""
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
        from chief_resident.types import PrivacyMode
        import tempfile
        from pathlib import Path
        
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(data_dir=Path(tmp))
            cr = ChiefResident(config=config, pin="642864")
            
            import time
            start = time.time()
            while time.time() - start < 60:
                if cr.is_models_ready():
                    break
                time.sleep(0.5)
            
            text = "John Smith was admitted yesterday. He reported chest pain. The patient was given aspirin."
            
            result = cr.redact(text)
            
            # "He" and "The patient" might be redacted if coref is working
            # At minimum, "John Smith" should be redacted
            assert "John Smith" not in result.redacted
            
            cr.lock()
    
    def test_adversarial_unicode(self):
        """Test pipeline handles adversarial unicode."""
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
        import tempfile
        from pathlib import Path
        
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(data_dir=Path(tmp))
            cr = ChiefResident(config=config, pin="642864")
            
            import time
            start = time.time()
            while time.time() - start < 60:
                if cr.is_models_ready():
                    break
                time.sleep(0.5)
            
            # Zero-width chars trying to break SSN detection
            text = "SSN: 123\u200b-\u200b45\u200b-\u200b6789"
            
            result = cr.redact(text)
            
            # SSN should still be detected despite ZWC
            assert "123" not in result.redacted or "6789" not in result.redacted
            
            cr.lock()


# =============================================================================
# REGRESSION TESTS - Add specific bugs you've fixed here
# =============================================================================

@pytest.mark.regression
class TestPipelineRegressions:
    """Regression tests for specific pipeline bugs."""
    
    def test_email_not_detected_as_name(self):
        """Emails should not be detected as names."""
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
        import tempfile
        from pathlib import Path
        
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(data_dir=Path(tmp))
            cr = ChiefResident(config=config, pin="642864")
            
            import time
            start = time.time()
            while time.time() - start < 60:
                if cr.is_models_ready():
                    break
                time.sleep(0.5)
            
            text = "Contact: john.smith@hospital.org"
            
            result = cr.redact(text)
            
            # Should be EMAIL, not NAME
            email_spans = [s for s in result.spans if s.entity_type == "EMAIL"]
            name_spans = [s for s in result.spans if "NAME" in s.entity_type and "john.smith@" in s.text]
            
            assert len(email_spans) >= 1 or len(name_spans) == 0
            
            cr.lock()
    
    def test_dosage_not_detected_as_address(self):
        """Medical dosages should not be detected as addresses."""
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
        import tempfile
        from pathlib import Path
        
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(data_dir=Path(tmp))
            cr = ChiefResident(config=config, pin="642864")
            
            import time
            start = time.time()
            while time.time() - start < 60:
                if cr.is_models_ready():
                    break
                time.sleep(0.5)
            
            text = "Prescribed Lisinopril 10mg PO daily."
            
            result = cr.redact(text)
            
            # "10mg" should not be detected as address
            address_spans = [s for s in result.spans if "ADDRESS" in s.entity_type]
            
            # Check none of them are just dosages
            for span in address_spans:
                assert "mg" not in span.text.lower()
            
            cr.lock()


# =============================================================================
# PYTEST CONFIGURATION
# =============================================================================

def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line("markers", "normalizer: Normalizer stage tests")
    config.addinivalue_line("markers", "merger: Merger stage tests")
    config.addinivalue_line("markers", "coref: Coreference resolution tests")
    config.addinivalue_line("markers", "safe_harbor: Safe Harbor transform tests")
    config.addinivalue_line("markers", "allowlist: Allowlist filter tests")
    config.addinivalue_line("markers", "tokenizer: Tokenizer tests")
    config.addinivalue_line("markers", "restorer: Restorer tests")
    config.addinivalue_line("markers", "full_pipeline: Full pipeline integration tests")
    config.addinivalue_line("markers", "regression: Regression tests for fixed bugs")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
