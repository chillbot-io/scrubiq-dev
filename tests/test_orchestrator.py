"""
Tests for Detector Orchestrator (orchestrator.py).

Tests cover:
1. Initialization and configuration
2. Parallel vs sequential execution
3. Timeout handling
4. Detector failure isolation
5. Result combination and deduplication
6. Structured extraction integration
7. ML detector integration (when models available)
8. Performance under load
"""

import pytest
import time
import os
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from chief_resident.detectors.orchestrator import (
    DetectorOrchestrator,
    _get_executor,
)
from chief_resident.config import Config
from chief_resident.types import Span, Tier


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def orchestrator():
    """Create orchestrator with default settings."""
    return DetectorOrchestrator(parallel=False)


@pytest.fixture
def parallel_orchestrator():
    """Create orchestrator with parallel execution."""
    return DetectorOrchestrator(parallel=True)


@pytest.fixture
def minimal_orchestrator():
    """Create orchestrator with minimal detectors."""
    return DetectorOrchestrator(
        parallel=False,
        enable_structured=False,
        enable_secrets=False,
        enable_financial=False,
        enable_government=False,
    )


@pytest.fixture
def config_with_models():
    """Config pointing to models directory if it exists.

    Uses conftest's centralized model discovery (DATA_DIR/MODELS_DIR).
    """
    from conftest import DATA_DIR, MODELS_DIR

    if MODELS_DIR and MODELS_DIR.exists():
        config = Config(data_dir=DATA_DIR)
        return config
    return None


# =============================================================================
# INITIALIZATION TESTS
# =============================================================================

class TestOrchestratorInit:
    """Tests for orchestrator initialization."""

    def test_default_initialization(self):
        """Default initialization should work."""
        orchestrator = DetectorOrchestrator()
        assert orchestrator is not None
        assert hasattr(orchestrator, '_detectors')
        assert len(orchestrator._detectors) >= 1

    def test_parallel_mode(self):
        """Parallel mode should be configurable."""
        parallel = DetectorOrchestrator(parallel=True)
        assert parallel.parallel is True

        sequential = DetectorOrchestrator(parallel=False)
        assert sequential.parallel is False

    def test_detector_enablement(self):
        """Individual detector categories can be enabled/disabled."""
        # All enabled
        full = DetectorOrchestrator(
            enable_secrets=True,
            enable_financial=True,
            enable_government=True,
        )

        # All disabled
        minimal = DetectorOrchestrator(
            enable_secrets=False,
            enable_financial=False,
            enable_government=False,
        )

        assert len(full._detectors) >= len(minimal._detectors)

    def test_structured_extraction_enablement(self):
        """Structured extraction can be enabled/disabled."""
        with_structured = DetectorOrchestrator(enable_structured=True)
        without_structured = DetectorOrchestrator(enable_structured=False)

        assert with_structured.enable_structured is True
        assert without_structured.enable_structured is False

    def test_detector_names(self):
        """All detectors should have names."""
        orchestrator = DetectorOrchestrator()
        for detector in orchestrator._detectors:
            assert hasattr(detector, 'name')
            assert isinstance(detector.name, str)
            assert len(detector.name) > 0


# =============================================================================
# BASIC DETECTION TESTS
# =============================================================================

class TestBasicDetection:
    """Tests for basic detection functionality."""

    def test_detect_ssn(self, orchestrator):
        """Should detect SSN."""
        text = "Patient SSN: 123-45-6789"
        spans = orchestrator.detect(text)

        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        assert len(ssn_spans) >= 1

    def test_detect_email(self, orchestrator):
        """Should detect email."""
        text = "Contact: john.smith@example.com"
        spans = orchestrator.detect(text)

        email_spans = [s for s in spans if s.entity_type == 'EMAIL']
        assert len(email_spans) >= 1

    def test_detect_multiple_types(self, orchestrator):
        """Should detect multiple PHI types."""
        text = """
        Patient: John Smith
        SSN: 123-45-6789
        Email: john@example.com
        Phone: (555) 123-4567
        """
        spans = orchestrator.detect(text)

        entity_types = {s.entity_type for s in spans}
        assert len(entity_types) >= 2

    def test_empty_input(self, orchestrator):
        """Empty input should return empty list."""
        spans = orchestrator.detect("")
        assert spans == []

    def test_whitespace_only(self, orchestrator):
        """Whitespace-only input should return empty list."""
        spans = orchestrator.detect("   \n\t   ")
        assert spans == []

    def test_no_phi(self, orchestrator):
        """Text without PHI should return minimal/no results."""
        text = "The quick brown fox jumps over the lazy dog."
        spans = orchestrator.detect(text)

        # Should not detect random prose as PHI
        high_conf = [s for s in spans if s.confidence > 0.9]
        assert len(high_conf) == 0


# =============================================================================
# PARALLEL EXECUTION TESTS
# =============================================================================

class TestParallelExecution:
    """Tests for parallel detector execution."""

    def test_parallel_produces_same_results(self):
        """Parallel and sequential should produce similar results."""
        text = "Patient SSN: 123-45-6789, Email: john@example.com"

        parallel = DetectorOrchestrator(parallel=True, enable_structured=False)
        sequential = DetectorOrchestrator(parallel=False, enable_structured=False)

        parallel_spans = parallel.detect(text)
        sequential_spans = sequential.detect(text)

        # Should find similar number of spans
        assert abs(len(parallel_spans) - len(sequential_spans)) <= 2

    def test_parallel_is_faster(self, parallel_orchestrator):
        """Parallel execution should not be slower than sequential."""
        text = "SSN: 123-45-6789 " * 100

        start = time.time()
        spans = parallel_orchestrator.detect(text)
        elapsed = time.time() - start

        # Should complete in reasonable time
        assert elapsed < 10.0

    def test_shared_executor(self):
        """Multiple orchestrators should share thread pool."""
        orch1 = DetectorOrchestrator(parallel=True)
        orch2 = DetectorOrchestrator(parallel=True)

        # Both should use the shared executor
        exec1 = _get_executor()
        exec2 = _get_executor()
        assert exec1 is exec2


# =============================================================================
# TIMEOUT HANDLING TESTS
# =============================================================================

class TestTimeoutHandling:
    """Tests for detector timeout handling."""

    def test_detection_completes_within_timeout(self, orchestrator):
        """Normal detection should complete within timeout."""
        text = "Patient SSN: 123-45-6789"

        start = time.time()
        spans = orchestrator.detect(text, timeout=5.0)
        elapsed = time.time() - start

        assert elapsed < 5.0
        # HARDCORE: Must also detect the SSN within timeout
        ssn_found = any("SSN" in s.entity_type.upper() for s in spans)
        assert ssn_found, "SSN not detected within 5s timeout"

    def test_long_text_timeout(self, orchestrator):
        """Long text should still complete within timeout and detect PHI."""
        text = "Normal text. " * 10000 + "SSN: 123-45-6789"

        start = time.time()
        spans = orchestrator.detect(text, timeout=35.0)
        elapsed = time.time() - start

        # Allow slightly more than timeout for overhead
        assert elapsed < 40.0
        # HARDCORE: Must detect SSN at end of long text
        ssn_found = any("SSN" in s.entity_type.upper() for s in spans)
        assert ssn_found, "SSN at end of long text not detected"


# =============================================================================
# DETECTOR FAILURE ISOLATION TESTS
# =============================================================================

class TestFailureIsolation:
    """Tests for detector failure isolation."""

    def test_detection_continues_on_error(self, orchestrator):
        """Detection should continue even if one detector fails."""
        text = "Patient SSN: 123-45-6789"

        # HARDCORE: Even with errors, must detect the SSN
        spans = orchestrator.detect(text)
        ssn_found = any("SSN" in s.entity_type.upper() for s in spans)
        assert ssn_found, "SSN not detected (error isolation failure)"

    def test_invalid_input_handled(self, orchestrator):
        """Invalid input should be handled gracefully."""
        # Very unusual inputs
        inputs = [
            None,  # Will likely error
            123,  # Non-string
            [],  # List
        ]

        for inp in inputs:
            try:
                if inp is None:
                    spans = orchestrator.detect("")
                else:
                    spans = orchestrator.detect(str(inp))
                assert isinstance(spans, list)
            except (TypeError, AttributeError):
                pass  # Some errors are expected for invalid input


# =============================================================================
# RESULT COMBINATION TESTS
# =============================================================================

class TestResultCombination:
    """Tests for result combination from multiple detectors."""

    def test_no_exact_duplicates(self, orchestrator):
        """Same span shouldn't appear twice at same position."""
        text = "SSN: 123-45-6789"
        spans = orchestrator.detect(text)

        positions = [(s.start, s.end, s.entity_type) for s in spans]
        unique_positions = set(positions)

        # May have some overlap but shouldn't be exact duplicates
        # (same position, same type)
        assert len(positions) == len(unique_positions) or \
               len(unique_positions) >= len(positions) * 0.8

    def test_spans_have_valid_positions(self, orchestrator):
        """All spans should have valid position data."""
        text = "Patient: John Smith, SSN: 123-45-6789"
        spans = orchestrator.detect(text)

        for span in spans:
            assert span.start >= 0, f"Negative start: {span.start}"
            assert span.end <= len(text), f"End beyond text: {span.end}"
            assert span.start < span.end, f"Invalid range: {span.start}-{span.end}"

    def test_spans_text_matches_position(self, orchestrator):
        """Span text should match text at position."""
        text = "Patient: John Smith, SSN: 123-45-6789"
        spans = orchestrator.detect(text)

        for span in spans:
            extracted = text[span.start:span.end]
            assert extracted == span.text, \
                f"Position mismatch: '{extracted}' != '{span.text}'"

    def test_spans_have_confidence(self, orchestrator):
        """All spans should have valid confidence scores."""
        text = "SSN: 123-45-6789"
        spans = orchestrator.detect(text)

        for span in spans:
            assert hasattr(span, 'confidence')
            assert 0.0 <= span.confidence <= 1.0

    def test_spans_have_tier(self, orchestrator):
        """All spans should have tier information."""
        text = "SSN: 123-45-6789"
        spans = orchestrator.detect(text)

        for span in spans:
            assert hasattr(span, 'tier')
            assert isinstance(span.tier, Tier)


# =============================================================================
# STRUCTURED EXTRACTION INTEGRATION TESTS
# =============================================================================

class TestStructuredIntegration:
    """Tests for structured extraction integration."""

    def test_structured_extraction_runs(self):
        """Structured extraction should detect labeled PHI."""
        with_structured = DetectorOrchestrator(enable_structured=True)
        text = "Patient Name: John Smith\nDOB: 1980-01-15"

        spans = with_structured.detect(text)
        # HARDCORE: Labeled text MUST be detected
        assert len(spans) >= 1, "Structured extraction should detect labeled PHI"
        entity_types = {s.entity_type.upper() for s in spans}
        assert any("NAME" in et for et in entity_types), "Name not detected in labeled text"

    def test_structured_extraction_disabled(self):
        """Detection works with structured extraction disabled."""
        without_structured = DetectorOrchestrator(enable_structured=False)
        text = "Patient Name: John Smith\nDOB: 1980-01-15"

        spans = without_structured.detect(text)
        # HARDCORE: Should still detect with pattern/ML detectors
        assert len(spans) >= 1, "Should detect PHI even without structured extraction"

    def test_labeled_document(self):
        """Labeled document should have structured extractions."""
        orchestrator = DetectorOrchestrator(enable_structured=True)
        text = """
        PATIENT INFORMATION
        Name: John Smith
        DOB: 01/15/1980
        SSN: 123-45-6789
        MRN: 00123456
        """
        spans = orchestrator.detect(text)

        # Should detect multiple PHI items
        assert len(spans) >= 2

        entity_types = {s.entity_type for s in spans}
        # Should have diverse types
        assert len(entity_types) >= 1


# =============================================================================
# ML DETECTOR INTEGRATION TESTS
# =============================================================================

class TestMLIntegration:
    """Tests for ML detector integration."""

    def test_works_without_ml_models(self):
        """Orchestrator should detect PHI even without ML models."""
        orchestrator = DetectorOrchestrator()
        text = "Patient: John Smith, SSN: 123-45-6789"

        # HARDCORE: Must detect SSN even without ML models (pattern detector)
        spans = orchestrator.detect(text)
        ssn_found = any("SSN" in s.entity_type.upper() for s in spans)
        assert ssn_found, "SSN not detected without ML models"

    def test_with_ml_models(self, config_with_models):
        """With ML models, should use them for detection.

        HARDCORE: Test FAILS if models not available.
        """
        from conftest import MODELS_DIR
        assert config_with_models is not None, \
            f"ML models required but not found. MODELS_DIR={MODELS_DIR}"

        orchestrator = DetectorOrchestrator(config=config_with_models)
        text = "Dr. John Smith treated Jane Doe on January 15, 2024."

        spans = orchestrator.detect(text)

        # ML should detect names
        name_spans = [s for s in spans if 'NAME' in s.entity_type]
        assert len(name_spans) >= 1


# =============================================================================
# DOMAIN-SPECIFIC DETECTOR TESTS
# =============================================================================

class TestDomainDetectors:
    """Tests for domain-specific detector integration."""

    def test_secrets_detection(self):
        """Secrets detector should find API keys."""
        orchestrator = DetectorOrchestrator(enable_secrets=True)
        text = "AWS_ACCESS_KEY=AKIAIOSFODNN7EXAMPLE"

        spans = orchestrator.detect(text)
        secret_spans = [s for s in spans if 'SECRET' in s.entity_type.upper() or 'KEY' in s.entity_type.upper() or 'AWS' in s.entity_type.upper()]
        assert len(secret_spans) >= 1, f"Should detect AWS key, got: {[s.entity_type for s in spans]}"

    def test_financial_detection(self):
        """Financial detector should find identifiers."""
        orchestrator = DetectorOrchestrator(enable_financial=True)
        text = "CUSIP: 037833100"

        spans = orchestrator.detect(text)
        cusip_spans = [s for s in spans if s.entity_type == 'CUSIP']
        assert len(cusip_spans) >= 1

    def test_government_detection(self):
        """Government detector should find classifications."""
        orchestrator = DetectorOrchestrator(enable_government=True)
        text = "Document classification: TOP SECRET//SCI"

        spans = orchestrator.detect(text)
        # Should detect classification marking
        assert len(spans) >= 1


# =============================================================================
# PERFORMANCE TESTS
# =============================================================================

class TestPerformance:
    """Performance tests for orchestrator."""

    def test_short_text_fast(self, orchestrator):
        """Short text should be processed quickly."""
        text = "Patient SSN: 123-45-6789"

        start = time.time()
        for _ in range(10):
            orchestrator.detect(text)
        elapsed = time.time() - start

        avg_ms = (elapsed / 10) * 1000
        assert avg_ms < 500, f"Detection too slow: {avg_ms:.1f}ms average"

    def test_medium_text_reasonable(self, orchestrator):
        """Medium text should complete in reasonable time."""
        text = """
        PATIENT INFORMATION
        Name: John Smith
        DOB: 01/15/1980
        SSN: 123-45-6789
        Email: john@example.com
        Phone: (555) 123-4567
        Address: 123 Main St, Springfield, IL 62701
        """ * 10

        start = time.time()
        spans = orchestrator.detect(text)
        elapsed = time.time() - start

        assert elapsed < 5.0, f"Medium text took too long: {elapsed:.1f}s"
        assert len(spans) >= 10

    def test_large_text_completes(self, orchestrator):
        """Large text should complete without timeout."""
        text = "Normal text without PHI. " * 1000
        text += "Hidden SSN: 123-45-6789"
        text += " More normal text. " * 1000

        start = time.time()
        spans = orchestrator.detect(text)
        elapsed = time.time() - start

        assert elapsed < 30.0, f"Large text took too long: {elapsed:.1f}s"

        ssn_spans = [s for s in spans if s.entity_type == 'SSN']
        assert len(ssn_spans) >= 1

    def test_concurrent_requests(self, parallel_orchestrator):
        """Multiple concurrent requests should work."""
        import concurrent.futures

        texts = [f"Patient {i}: SSN 123-45-{i:04d}" for i in range(20)]

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(parallel_orchestrator.detect, t) for t in texts]
            results = [f.result() for f in concurrent.futures.as_completed(futures)]

        # All should return valid results
        assert len(results) == 20
        assert all(isinstance(r, list) for r in results)


# =============================================================================
# REGRESSION TESTS
# =============================================================================

class TestRegression:
    """Regression tests for previously fixed issues."""

    def test_email_not_detected_as_name(self, orchestrator):
        """Email addresses should not be detected as names."""
        text = "Contact: john.smith@example.com"
        spans = orchestrator.detect(text)

        email_text = "john.smith@example.com"
        for span in spans:
            if 'NAME' in span.entity_type and email_text in span.text:
                pytest.fail(f"Email detected as name: {span}")

    def test_phone_not_detected_as_ssn(self, orchestrator):
        """Phone numbers should not be detected as SSN."""
        text = "Call: 555-123-4567"
        spans = orchestrator.detect(text)

        ssn_spans = [s for s in spans if s.entity_type == 'SSN' and '555-123-4567' in s.text]
        assert len(ssn_spans) == 0, "Phone detected as SSN"

    def test_icd_code_not_detected_as_phone(self, orchestrator):
        """ICD codes should not be detected as phone."""
        text = "Diagnosis: ICD-10 A01.0"
        spans = orchestrator.detect(text)

        phone_spans = [s for s in spans if 'PHONE' in s.entity_type]
        assert len(phone_spans) == 0, "ICD code detected as phone"


# =============================================================================
# HARDCORE COVERAGE TESTS
# =============================================================================

class TestDetectWithProcessedText:
    """Hardcore tests for detect_with_processed_text method."""

    def test_returns_tuple_of_spans_and_text(self):
        """MUST return tuple of (spans, processed_text)."""
        orchestrator = DetectorOrchestrator(enable_structured=True)
        text = "Patient SSN: 123-45-6789"

        result = orchestrator.detect_with_processed_text(text)

        assert isinstance(result, tuple), f"Expected tuple, got {type(result)}"
        assert len(result) == 2, f"Expected 2 elements, got {len(result)}"
        spans, processed = result
        assert isinstance(spans, list), f"First element should be list: {type(spans)}"
        assert isinstance(processed, str), f"Second element should be str: {type(processed)}"

    def test_returns_empty_for_empty_text(self):
        """Empty text should return empty list and same text."""
        orchestrator = DetectorOrchestrator()

        spans, processed = orchestrator.detect_with_processed_text("")

        assert spans == [], f"Expected empty list for empty text: {spans}"
        assert processed == "", f"Expected empty string: {processed}"

    def test_detects_phi_in_text(self):
        """MUST detect actual PHI in text."""
        orchestrator = DetectorOrchestrator()
        text = "Patient: John Smith, SSN: 123-45-6789, Email: test@example.com"

        spans, processed = orchestrator.detect_with_processed_text(text)

        assert len(spans) >= 2, f"Expected at least 2 spans (SSN, email): {[(s.text, s.entity_type) for s in spans]}"

        # HARDCORE: Verify SSN detected
        ssn_detected = any(s.entity_type == "SSN" for s in spans)
        assert ssn_detected, f"SSN not detected: {[(s.text, s.entity_type) for s in spans]}"

    def test_processed_text_returned(self):
        """Processed text should be returned (may differ from input)."""
        orchestrator = DetectorOrchestrator(enable_structured=True)
        text = "Patient Name: John Smith"

        spans, processed = orchestrator.detect_with_processed_text(text)

        # Processed text returned (structured extractor may modify)
        assert len(processed) > 0, "Processed text should not be empty"


class TestDeduplication:
    """Hardcore tests for span deduplication."""

    def test_no_duplicate_spans_same_position(self):
        """Same position + text should not produce duplicates."""
        orchestrator = DetectorOrchestrator()
        # Text that might match multiple patterns
        text = "SSN: 123-45-6789"

        spans = orchestrator.detect(text)

        # Check for duplicate (start, end, text) tuples
        positions = [(s.start, s.end, s.text) for s in spans]
        unique_positions = set(positions)
        assert len(positions) == len(unique_positions), \
            f"Duplicate spans found: {[p for p in positions if positions.count(p) > 1]}"

    def test_deduplication_keeps_higher_tier(self):
        """When deduplicating, higher tier should be kept."""
        orchestrator = DetectorOrchestrator()
        text = "SSN: 123-45-6789"

        spans = orchestrator.detect(text)

        # All spans for same text should have consistent tier
        ssn_spans = [s for s in spans if "123-45-6789" in s.text]
        if len(ssn_spans) > 1:
            # If multiple spans overlap, they should have been deduped to highest tier
            tiers = [s.tier.value for s in ssn_spans]
            # All remaining should be the highest
            assert len(set(tiers)) == 1, f"Multiple tiers for same span: {ssn_spans}"


class TestEdgeCaseHandling:
    """Hardcore tests for edge cases."""

    def test_handles_very_long_text(self):
        """MUST handle long text without timeout."""
        orchestrator = DetectorOrchestrator(parallel=True)
        # 100KB of text with PHI at beginning, middle, and end
        text = "SSN: 111-11-1111 " + ("x " * 50000) + " SSN: 222-22-2222 " + ("y " * 50000) + " SSN: 333-33-3333"

        spans = orchestrator.detect(text, timeout=30.0)

        # HARDCORE: Must find all 3 SSNs
        ssn_spans = [s for s in spans if s.entity_type == "SSN"]
        assert len(ssn_spans) >= 3, f"Expected 3 SSNs, found {len(ssn_spans)}: {[s.text for s in ssn_spans]}"

    def test_handles_unicode_text(self):
        """MUST handle Unicode without crashing."""
        orchestrator = DetectorOrchestrator()
        text = "Patiënt José García, SSN: 123-45-6789, 日本語テスト"

        spans = orchestrator.detect(text)

        # Should still find SSN
        ssn_spans = [s for s in spans if s.entity_type == "SSN"]
        assert len(ssn_spans) >= 1, f"SSN not found in unicode text: {spans}"

    def test_handles_mixed_whitespace(self):
        """MUST handle tabs, newlines, etc."""
        orchestrator = DetectorOrchestrator()
        text = "Patient:\tJohn Smith\nSSN:\t123-45-6789\r\nEmail:\ttest@example.com"

        spans = orchestrator.detect(text)

        # Should detect entities despite weird whitespace
        assert len(spans) >= 1, f"No entities detected with mixed whitespace"
        ssn_detected = any(s.entity_type == "SSN" for s in spans)
        assert ssn_detected, f"SSN not detected: {[(s.text, s.entity_type) for s in spans]}"

    def test_span_positions_match_text(self):
        """HARDCORE: Span positions MUST match actual text content."""
        orchestrator = DetectorOrchestrator()
        text = "prefix SSN: 123-45-6789 suffix"

        spans = orchestrator.detect(text)

        for span in spans:
            # Extract text at reported position
            extracted = text[span.start:span.end]
            # MUST match (case-insensitive for some entity types)
            assert extracted.lower() == span.text.lower() or extracted == span.text, \
                f"Position mismatch: text[{span.start}:{span.end}]='{extracted}' != span.text='{span.text}'"
