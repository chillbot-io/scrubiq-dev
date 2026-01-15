"""
Test pipeline accuracy against synthetic PHI/PII samples.

HARDCORE TESTING PHILOSOPHY:
- No pytest.skip(). No soft assertions. No wiggle room.
- EVERY test either passes or exposes a real bug.
- If fixtures are missing, the test FAILS (not skips).
- Tests FAIL if accuracy drops below thresholds.

Run:
    pytest tests/test_synthetic_accuracy.py -v
    pytest tests/test_synthetic_accuracy.py -v -k "recall"
    pytest tests/test_synthetic_accuracy.py -v --tb=short

Generate fixtures with: python scripts/generate_synthetic_phi.py -n 100
"""

import json
import pytest
from pathlib import Path

# Use absolute path relative to this file for reliability
FIXTURES_PATH = Path(__file__).parent / "fixtures" / "synthetic_phi.json"
REPORTS_PATH = Path(__file__).parent / "reports"

# HARDCORE: Fixtures MUST exist. Fail at import time if not.
if not FIXTURES_PATH.exists():
    raise FileNotFoundError(
        f"HARDCORE FAILURE: Synthetic fixtures not found at {FIXTURES_PATH}. "
        f"Generate with: python scripts/generate_synthetic_phi.py -n 100"
    )


@pytest.fixture(scope="module")
def samples():
    """Load synthetic test samples.

    HARDCORE: Fixtures file MUST contain data. Empty file = test FAILS.
    """
    with open(FIXTURES_PATH) as f:
        data = json.load(f)

    assert data, (
        f"HARDCORE FAILURE: Fixtures file is empty at {FIXTURES_PATH}. "
        f"Regenerate with: python scripts/generate_synthetic_phi.py -n 100"
    )

    print(f"\nLoaded {len(data)} samples from {FIXTURES_PATH}")
    return data


@pytest.fixture(scope="module")
def redactor(samples):
    """Initialize pipeline once for all tests.

    Depends on samples fixture to ensure fixtures are available before
    attempting expensive model loading.
    """
    import tempfile
    import time
    from chief_resident import ChiefResident
    from chief_resident.config import Config

    # Use temp directory to avoid environment pollution
    with tempfile.TemporaryDirectory() as td:
        config = Config(data_dir=Path(td))
        cr = ChiefResident(config, pin="283746")

        # Wait for models to be ready
        start = time.time()
        while not cr.is_ready and time.time() - start < 60:
            time.sleep(0.1)

        assert cr.is_ready, "Pipeline not ready after 60s timeout"

        yield cr


# =============================================================================
# RECALL TESTS - Do we detect all PHI?
# =============================================================================

class TestRecall:
    """Test detection recall (sensitivity)."""

    def test_overall_recall(self, samples, redactor):
        """Overall recall should meet minimum threshold."""
        total = 0
        detected = 0

        for sample in samples:
            text = sample["text"]
            expected = sample.get("entities", [])

            result = redactor.redact(text)

            for entity in expected:
                total += 1
                entity_text = entity["text"]
                # Check if detected (in spans or redacted)
                if any(entity_text in s.text for s in result.spans):
                    detected += 1
                elif entity_text not in result.redacted:
                    detected += 1

        recall = detected / total if total > 0 else 0
        # HARDCORE: 80% minimum recall
        assert recall >= 0.8, f"Recall {recall:.1%} below 80% threshold"

    def test_ssn_recall(self, samples, redactor):
        """SSN recall should be very high."""
        total = 0
        detected = 0

        for sample in samples:
            text = sample["text"]
            for entity in sample.get("entities", []):
                if entity.get("type") == "SSN":
                    total += 1
                    result = redactor.redact(text)
                    if any("SSN" in s.entity_type for s in result.spans):
                        detected += 1

        if total > 0:
            recall = detected / total
            # HARDCORE: 95% minimum for SSN
            assert recall >= 0.95, f"SSN recall {recall:.1%} below 95%"

    def test_name_recall(self, samples, redactor):
        """Name recall should meet threshold."""
        total = 0
        detected = 0

        for sample in samples:
            text = sample["text"]
            for entity in sample.get("entities", []):
                if entity.get("type") in ("NAME", "PATIENT_NAME", "PROVIDER_NAME"):
                    total += 1
                    result = redactor.redact(text)
                    if any("NAME" in s.entity_type for s in result.spans):
                        detected += 1

        if total > 0:
            recall = detected / total
            # HARDCORE: 75% minimum for names
            assert recall >= 0.75, f"Name recall {recall:.1%} below 75%"


# =============================================================================
# PRECISION TESTS - Are our detections accurate?
# =============================================================================

class TestPrecision:
    """Test detection precision (positive predictive value)."""

    def test_low_false_positive_rate(self, samples, redactor):
        """False positive rate should be acceptably low."""
        total_detections = 0
        false_positives = 0

        for sample in samples:
            text = sample["text"]
            expected_texts = {e["text"] for e in sample.get("entities", [])}

            result = redactor.redact(text)

            for span in result.spans:
                total_detections += 1
                if span.text not in expected_texts:
                    # Check for partial matches
                    if not any(span.text in et or et in span.text for et in expected_texts):
                        false_positives += 1

        if total_detections > 0:
            fp_rate = false_positives / total_detections
            # HARDCORE: Less than 20% false positives
            assert fp_rate < 0.20, f"False positive rate {fp_rate:.1%} exceeds 20%"
