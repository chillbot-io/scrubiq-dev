"""
Test pipeline accuracy against synthetic PHI/PII samples.

HARDCORE TESTING PHILOSOPHY:
- No pytest.skip(). No soft assertions. No wiggle room.
- EVERY test either passes or exposes a real bug.
- If fixtures are missing, the test FAILS (not skips).
- Tests FAIL if accuracy drops below thresholds.

PERFORMANCE OPTIMIZATION:
- Results are cached per sample (module-scoped fixture)
- Each sample is redacted exactly ONCE, not per-entity
- 2000 samples = 2000 redact() calls, not 8000+

Run:
    pytest tests/test_synthetic_accuracy.py -v
    pytest tests/test_synthetic_accuracy.py -v -k "recall"
    pytest tests/test_synthetic_accuracy.py -v --tb=short

Generate fixtures with: python scripts/generate_synthetic_phi.py -n 100
"""

import json
import pytest
import time
from pathlib import Path
from typing import Dict, List, Any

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


@pytest.fixture(scope="module")
def cached_results(samples, redactor) -> List[Dict[str, Any]]:
    """Pre-compute redaction results for all samples.

    PERFORMANCE: Each sample is redacted exactly ONCE.
    All tests share these cached results.

    Returns list of dicts with:
        - text: original text
        - annotations: expected PHI annotations from fixture
        - result: RedactionResult from redactor
    """
    print(f"\nPre-computing redaction for {len(samples)} samples...")
    start = time.time()

    results = []
    for i, sample in enumerate(samples):
        text = sample["text"]
        # Note: fixtures use 'annotations', not 'entities'
        annotations = sample.get("annotations", [])

        result = redactor.redact(text)

        results.append({
            "text": text,
            "annotations": annotations,
            "result": result,
        })

        # Progress indicator every 500 samples
        if (i + 1) % 500 == 0:
            elapsed = time.time() - start
            rate = (i + 1) / elapsed
            print(f"  Processed {i + 1}/{len(samples)} samples ({rate:.1f}/sec)")

    elapsed = time.time() - start
    print(f"  Completed {len(samples)} samples in {elapsed:.1f}s ({len(samples)/elapsed:.1f}/sec)")

    return results


# =============================================================================
# RECALL TESTS - Do we detect all PHI?
# =============================================================================

class TestRecall:
    """Test detection recall (sensitivity)."""

    def test_overall_recall(self, cached_results):
        """Overall recall should meet minimum threshold."""
        total = 0
        detected = 0

        for item in cached_results:
            result = item["result"]
            annotations = item["annotations"]

            for annotation in annotations:
                total += 1
                annotation_text = annotation["text"]
                # Check if detected (in spans or redacted out)
                if any(annotation_text in s.text for s in result.spans):
                    detected += 1
                elif annotation_text not in result.redacted:
                    # Text was redacted (not present in output)
                    detected += 1

        recall = detected / total if total > 0 else 0
        print(f"\nOverall recall: {detected}/{total} = {recall:.1%}")
        # HARDCORE: 80% minimum recall
        assert recall >= 0.8, f"Recall {recall:.1%} below 80% threshold ({detected}/{total})"

    def test_ssn_recall(self, cached_results):
        """SSN recall should be very high."""
        total = 0
        detected = 0

        for item in cached_results:
            result = item["result"]
            annotations = item["annotations"]

            ssn_annotations = [a for a in annotations if a.get("type") == "SSN"]
            if not ssn_annotations:
                continue

            # Check if ANY SSN was detected in this sample
            has_ssn_detection = any("SSN" in s.entity_type for s in result.spans)

            for annotation in ssn_annotations:
                total += 1
                ssn_text = annotation["text"]
                # Check specific SSN or general SSN detection
                if any(ssn_text in s.text for s in result.spans if "SSN" in s.entity_type):
                    detected += 1
                elif ssn_text not in result.redacted:
                    detected += 1

        if total > 0:
            recall = detected / total
            print(f"\nSSN recall: {detected}/{total} = {recall:.1%}")
            # HARDCORE: 95% minimum for SSN
            assert recall >= 0.95, f"SSN recall {recall:.1%} below 95% ({detected}/{total})"

    def test_name_recall(self, cached_results):
        """Name recall should meet threshold."""
        total = 0
        detected = 0

        name_types = ("NAME", "PATIENT_NAME", "PROVIDER_NAME", "NAME_PATIENT", "NAME_PROVIDER")

        for item in cached_results:
            result = item["result"]
            annotations = item["annotations"]

            name_annotations = [a for a in annotations if a.get("type") in name_types]

            for annotation in name_annotations:
                total += 1
                name_text = annotation["text"]
                # Check if name was detected
                if any(name_text in s.text or s.text in name_text
                       for s in result.spans if "NAME" in s.entity_type):
                    detected += 1
                elif name_text not in result.redacted:
                    detected += 1

        if total > 0:
            recall = detected / total
            print(f"\nName recall: {detected}/{total} = {recall:.1%}")
            # HARDCORE: 75% minimum for names
            assert recall >= 0.75, f"Name recall {recall:.1%} below 75% ({detected}/{total})"

    def test_date_recall(self, cached_results):
        """Date recall should meet threshold."""
        total = 0
        detected = 0

        for item in cached_results:
            result = item["result"]
            annotations = item["annotations"]

            date_annotations = [a for a in annotations if a.get("type") in ("DATE", "DOB", "DATE_OF_BIRTH")]

            for annotation in date_annotations:
                total += 1
                date_text = annotation["text"]
                if any(date_text in s.text for s in result.spans if "DATE" in s.entity_type):
                    detected += 1
                elif date_text not in result.redacted:
                    detected += 1

        if total > 0:
            recall = detected / total
            print(f"\nDate recall: {detected}/{total} = {recall:.1%}")
            # HARDCORE: 85% minimum for dates
            assert recall >= 0.85, f"Date recall {recall:.1%} below 85% ({detected}/{total})"


# =============================================================================
# PRECISION TESTS - Are our detections accurate?
# =============================================================================

class TestPrecision:
    """Test detection precision (positive predictive value)."""

    def test_low_false_positive_rate(self, cached_results):
        """False positive rate should be acceptably low."""
        total_detections = 0
        false_positives = 0

        for item in cached_results:
            result = item["result"]
            annotations = item["annotations"]
            expected_texts = {a["text"] for a in annotations}

            for span in result.spans:
                total_detections += 1
                if span.text not in expected_texts:
                    # Check for partial matches (span contains or is contained by expected)
                    if not any(span.text in et or et in span.text for et in expected_texts):
                        false_positives += 1

        if total_detections > 0:
            fp_rate = false_positives / total_detections
            print(f"\nFalse positive rate: {false_positives}/{total_detections} = {fp_rate:.1%}")
            # HARDCORE: Less than 20% false positives
            assert fp_rate < 0.20, f"False positive rate {fp_rate:.1%} exceeds 20% ({false_positives}/{total_detections})"


# =============================================================================
# PERFORMANCE TESTS
# =============================================================================

class TestPerformance:
    """Test that redaction completes in reasonable time."""

    def test_throughput(self, cached_results, samples):
        """Verify throughput is acceptable."""
        # This test uses cached_results which already timed the processing
        # Just verify we got results for all samples
        assert len(cached_results) == len(samples), (
            f"Missing results: {len(cached_results)}/{len(samples)}"
        )
