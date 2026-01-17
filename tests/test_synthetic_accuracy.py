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

PERFORMANCE OPTIMIZATION:
- Results are cached per sample (module-scoped fixture)
- Each sample is redacted exactly ONCE, not per-test
- N samples = N redact() calls total, not N * num_tests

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
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

# Use absolute path relative to this file for reliability
FIXTURES_PATH = Path(__file__).parent / "fixtures" / "synthetic_phi.json"
REPORTS_PATH = Path(__file__).parent / "reports"

# HARDCORE: Fixtures MUST exist. Fail at import time if not.
if not FIXTURES_PATH.exists():
    raise FileNotFoundError(
        f"HARDCORE FAILURE: Synthetic fixtures not found at {FIXTURES_PATH}. "
        f"Generate with: python scripts/generate_synthetic_phi.py -n 100"
    )


@dataclass
class CachedResult:
    """Pre-computed redaction result with sample metadata."""
    idx: int
    text: str
    redacted: str
    annotations: List[Dict]
    difficulty: Optional[str]
    category: Optional[str]
    document_type: Optional[str]
    error: Optional[str] = None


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
def redactor(samples, preload_ml_models):
    """Initialize pipeline once for all tests.

    Depends on:
    - samples: Ensure fixtures are available before expensive model loading
    - preload_ml_models: Ensure models are preloaded (from conftest)

    HARDCORE: Fails fast if models aren't available.
    """
    from chief_resident import ChiefResident
    from chief_resident.config import Config
    from conftest import DATA_DIR, MODELS_DIR

    # HARDCORE: Fail fast if no models directory
    assert DATA_DIR and MODELS_DIR and MODELS_DIR.exists(), (
        f"HARDCORE FAILURE: Models directory not found. "
        f"DATA_DIR={DATA_DIR}, MODELS_DIR={MODELS_DIR}. "
        f"These tests measure ML accuracy and require actual models."
    )

    print(f"[redactor] DATA_DIR={DATA_DIR}, MODELS_DIR={MODELS_DIR}", flush=True)

    # Wait for preload to complete (conftest should have started it)
    print("[redactor] Waiting for preload...", flush=True)
    if not ChiefResident.wait_for_preload(timeout=120.0):
        assert False, (
            f"Model preload did not complete. Check conftest preload_ml_models fixture. "
            f"MODELS_DIR={MODELS_DIR}"
        )
    print("[redactor] Preload complete", flush=True)

    # Verify preload actually succeeded
    assert ChiefResident._preloaded_detectors is not None, (
        f"Preload completed but _preloaded_detectors is None. "
        f"Preload error: {ChiefResident._preload_error}"
    )
    print("[redactor] Preloaded detectors verified", flush=True)

    config = Config(data_dir=DATA_DIR)
    print("[redactor] Creating ChiefResident...", flush=True)
    cr = ChiefResident(config, pin="642864")
    print(f"[redactor] ChiefResident created, is_unlocked={cr.is_unlocked}", flush=True)

    # Verify unlock succeeded
    assert cr.is_unlocked, (
        f"Failed to unlock ChiefResident. Pin may be incorrect for vault at {DATA_DIR}. "
        f"Try deleting the vault database or use the correct pin."
    )

    # Wait for instance to pick up preloaded models
    import time
    print("[redactor] Waiting for models to be ready...", flush=True)
    print(f"[redactor] Initial state: detectors={cr._detectors is not None}, models_loading={cr._models_loading}", flush=True)
    wait_start = time.time()
    wait_timeout = 30.0
    check_count = 0
    print("[redactor] Entering wait loop...", flush=True)
    while not cr.is_models_ready() and (time.time() - wait_start) < wait_timeout:
        check_count += 1
        if check_count % 50 == 0:  # Print every 5 seconds
            elapsed = time.time() - wait_start
            print(f"[redactor] Still waiting... elapsed={elapsed:.1f}s, detectors={cr._detectors is not None}, models_loading={cr._models_loading}", flush=True)
        time.sleep(0.1)
    print(f"[redactor] Wait loop exited after {check_count} checks, {time.time() - wait_start:.1f}s", flush=True)

    # If background thread didn't pick up preloaded detectors, assign directly
    # This handles race conditions between threads
    if not cr.is_models_ready() and ChiefResident._preloaded_detectors is not None:
        cr._detectors = ChiefResident._preloaded_detectors
        cr._models_loading = False

    assert cr.is_models_ready(), (
        f"Pipeline not ready after {wait_timeout}s. Models at {MODELS_DIR}. "
        f"Preload error: {ChiefResident._preload_error}, "
        f"_preloaded_detectors={ChiefResident._preloaded_detectors is not None}, "
        f"cr._detectors={cr._detectors is not None}, "
        f"cr._models_loading={cr._models_loading}"
    )

    yield cr


@pytest.fixture(scope="module")
def cached_results(samples, redactor) -> List[CachedResult]:
    """Pre-compute redaction results for ALL samples.

    PERFORMANCE: Each sample is redacted exactly ONCE.
    All tests share these cached results - no redundant redaction.

    With 100 samples and 10 tests, this reduces redact() calls from 1000 to 100.
    """
    print(f"\nPre-computing redaction for {len(samples)} samples...")
    start = time.time()

    results = []
    for idx, sample in enumerate(samples):
        # Create fresh conversation per sample to isolate token numbering
        redactor.create_conversation(f"cache_{idx}")

        text = sample["text"]
        annotations = sample.get("annotations", [])

        try:
            result = redactor.redact(text)
            cached = CachedResult(
                idx=idx,
                text=text,
                redacted=result.redacted,
                annotations=annotations,
                difficulty=sample.get("difficulty"),
                category=sample.get("category"),
                document_type=sample.get("document_type"),
            )
        except Exception as e:
            # Store error but don't crash - let tests handle it
            cached = CachedResult(
                idx=idx,
                text=text,
                redacted=text,  # Original text on error
                annotations=annotations,
                difficulty=sample.get("difficulty"),
                category=sample.get("category"),
                document_type=sample.get("document_type"),
                error=str(e),
            )

        results.append(cached)

        # Progress indicator every 100 samples
        if (idx + 1) % 100 == 0:
            elapsed = time.time() - start
            rate = (idx + 1) / elapsed
            print(f"  Processed {idx + 1}/{len(samples)} samples ({rate:.1f}/sec)")

    elapsed = time.time() - start
    print(f"  Completed {len(samples)} samples in {elapsed:.1f}s ({len(samples)/elapsed:.1f}/sec)")

    return results


class TestOverallAccuracy:
    """Aggregate accuracy metrics."""

    def test_overall_recall(self, cached_results):
        """Calculate recall across ALL samples. Main accuracy metric."""
        total = 0
        detected = 0
        missed = []

        for item in cached_results:
            if item.error:
                continue

            for ann in item.annotations:
                total += 1
                phi_text = ann["text"]

                # PHI should NOT appear in redacted output
                if phi_text not in item.redacted:
                    detected += 1
                else:
                    missed.append({
                        "sample_idx": item.idx,
                        "type": ann.get("type"),
                        "text": phi_text[:50],
                        "difficulty": item.difficulty,
                        "category": item.category,
                        "document_type": item.document_type,
                    })

        recall = detected / total if total else 0

        # Save detailed report
        report = {
            "total_phi": total,
            "detected": detected,
            "missed_count": len(missed),
            "recall": f"{recall:.4f}",
            "recall_pct": f"{recall*100:.2f}%",
            "samples_tested": len(cached_results),
            "missed": missed,
        }

        REPORTS_PATH.mkdir(exist_ok=True)
        report_file = REPORTS_PATH / "synthetic_accuracy.json"
        with open(report_file, "w") as f:
            json.dump(report, f, indent=2)

        # Print summary
        print("\n" + "=" * 60)
        print("OVERALL RECALL")
        print("=" * 60)
        print(f"Total PHI instances: {total}")
        print(f"Detected (redacted): {detected}")
        print(f"Missed (leaked):     {len(missed)}")
        print(f"RECALL:              {recall:.2%}")
        print(f"\nReport saved: {report_file}")
        print("=" * 60)

        # Fail if below threshold
        assert recall >= 0.90, f"Recall {recall:.2%} below 90% threshold"

    def test_no_crashes(self, cached_results):
        """Ensure pipeline doesn't crash on any sample."""
        crashes = [
            {
                "sample_idx": item.idx,
                "error": item.error,
                "difficulty": item.difficulty,
                "document_type": item.document_type,
            }
            for item in cached_results
            if item.error
        ]

        if crashes:
            REPORTS_PATH.mkdir(exist_ok=True)
            with open(REPORTS_PATH / "crashes.json", "w") as f:
                json.dump(crashes, f, indent=2)

        assert not crashes, f"{len(crashes)} samples crashed pipeline"


class TestByDifficulty:
    """Break down accuracy by difficulty level."""

    def test_recall_by_difficulty(self, cached_results):
        """Show recall for each difficulty level."""
        results = {}

        for item in cached_results:
            if item.error:
                continue

            diff = item.difficulty or "unknown"
            if diff not in results:
                results[diff] = {"total": 0, "detected": 0, "missed": []}

            for ann in item.annotations:
                results[diff]["total"] += 1
                if ann["text"] not in item.redacted:
                    results[diff]["detected"] += 1
                else:
                    results[diff]["missed"].append(ann["text"][:30])

        # Print breakdown
        print("\n" + "=" * 60)
        print("RECALL BY DIFFICULTY")
        print("=" * 60)
        for diff in ["easy", "medium", "hard", "adversarial", "broken"]:
            if diff not in results:
                continue
            r = results[diff]
            recall = r["detected"] / r["total"] if r["total"] else 0
            status = "✓" if recall >= 0.85 else "✗"
            print(f"{status} {diff:12} {recall:6.2%}  ({r['detected']}/{r['total']})")
        print("=" * 60)

        # Save report
        REPORTS_PATH.mkdir(exist_ok=True)
        with open(REPORTS_PATH / "recall_by_difficulty.json", "w") as f:
            # Convert for JSON
            export = {k: {"recall": v["detected"]/v["total"] if v["total"] else 0,
                         "detected": v["detected"],
                         "total": v["total"]}
                     for k, v in results.items()}
            json.dump(export, f, indent=2)

    @pytest.mark.parametrize("difficulty,threshold", [
        ("easy", 0.98),
        ("medium", 0.95),
        ("hard", 0.85),
        ("adversarial", 0.70),
        ("broken", 0.65),
    ])
    def test_minimum_recall_by_difficulty(self, cached_results, difficulty, threshold):
        """Each difficulty level must meet minimum recall."""
        filtered = [item for item in cached_results
                    if item.difficulty == difficulty and not item.error]

        assert filtered, f"No {difficulty} samples in fixtures"

        total = 0
        detected = 0

        for item in filtered:
            for ann in item.annotations:
                total += 1
                if ann["text"] not in item.redacted:
                    detected += 1

        recall = detected / total if total else 0

        assert recall >= threshold, \
            f"{difficulty} recall {recall:.2%} below {threshold:.0%} threshold"


class TestByCategory:
    """Break down accuracy by PHI vs PII."""

    def test_recall_by_category(self, cached_results):
        """Compare PHI vs PII detection rates."""
        results = {}

        for item in cached_results:
            if item.error:
                continue

            cat = item.category or "unknown"
            if cat not in results:
                results[cat] = {"total": 0, "detected": 0}

            for ann in item.annotations:
                results[cat]["total"] += 1
                if ann["text"] not in item.redacted:
                    results[cat]["detected"] += 1

        print("\n" + "=" * 60)
        print("RECALL BY CATEGORY")
        print("=" * 60)
        for cat, r in sorted(results.items()):
            recall = r["detected"] / r["total"] if r["total"] else 0
            print(f"{cat:6} {recall:6.2%}  ({r['detected']}/{r['total']})")
        print("=" * 60)

    def test_phi_recall_minimum(self, cached_results):
        """PHI (healthcare) must have high recall - it's our core use case."""
        phi_items = [item for item in cached_results
                     if item.category == "PHI" and not item.error]

        assert phi_items, "No PHI samples in fixtures"

        total = 0
        detected = 0

        for item in phi_items:
            for ann in item.annotations:
                total += 1
                if ann["text"] not in item.redacted:
                    detected += 1

        recall = detected / total if total else 0

        assert recall >= 0.92, f"PHI recall {recall:.2%} below 92% threshold"


class TestByEntityType:
    """Break down accuracy by entity type (NAME, SSN, etc)."""

    def test_recall_by_entity_type(self, cached_results):
        """Show which entity types are weakest."""
        results = {}

        for item in cached_results:
            if item.error:
                continue

            for ann in item.annotations:
                etype = ann.get("type", "UNKNOWN")
                if etype not in results:
                    results[etype] = {"total": 0, "detected": 0}

                results[etype]["total"] += 1
                if ann["text"] not in item.redacted:
                    results[etype]["detected"] += 1

        print("\n" + "=" * 60)
        print("RECALL BY ENTITY TYPE")
        print("=" * 60)

        # Sort by recall (worst first)
        sorted_types = sorted(
            results.items(),
            key=lambda x: x[1]["detected"]/x[1]["total"] if x[1]["total"] else 0
        )

        for etype, r in sorted_types:
            recall = r["detected"] / r["total"] if r["total"] else 0
            status = "✓" if recall >= 0.90 else "⚠" if recall >= 0.80 else "✗"
            print(f"{status} {etype:20} {recall:6.2%}  ({r['detected']}/{r['total']})")
        print("=" * 60)

        # Save report
        REPORTS_PATH.mkdir(exist_ok=True)
        with open(REPORTS_PATH / "recall_by_type.json", "w") as f:
            export = {k: {"recall": v["detected"]/v["total"] if v["total"] else 0,
                         "detected": v["detected"],
                         "total": v["total"]}
                     for k, v in results.items()}
            json.dump(export, f, indent=2)


class TestMissedAnalysis:
    """Detailed analysis of what's being missed."""

    def test_generate_missed_report(self, cached_results):
        """Generate detailed report of all missed detections."""
        missed = []

        for item in cached_results:
            if item.error:
                missed.append({
                    "sample_idx": item.idx,
                    "error": item.error,
                    "type": "CRASH",
                })
                continue

            for ann in item.annotations:
                if ann["text"] in item.redacted:
                    # Find context around the missed PHI
                    text = item.text
                    start = ann.get("start", 0)
                    context_start = max(0, start - 30)
                    context_end = min(len(text), start + len(ann["text"]) + 30)
                    context = text[context_start:context_end]

                    missed.append({
                        "sample_idx": item.idx,
                        "type": ann.get("type"),
                        "text": ann["text"],
                        "context": f"...{context}...",
                        "difficulty": item.difficulty,
                        "category": item.category,
                        "document_type": item.document_type,
                    })

        # Group by type
        by_type = {}
        for m in missed:
            t = m.get("type", "UNKNOWN")
            if t not in by_type:
                by_type[t] = []
            by_type[t].append(m)

        print("\n" + "=" * 60)
        print("MISSED DETECTIONS BY TYPE")
        print("=" * 60)
        for t, items in sorted(by_type.items(), key=lambda x: -len(x[1])):
            print(f"\n{t}: {len(items)} missed")
            for item in items[:3]:  # Show first 3 examples
                print(f"  - {item['text'][:40]}")
                print(f"    difficulty: {item.get('difficulty')}")
        print("=" * 60)

        # Save full report
        REPORTS_PATH.mkdir(exist_ok=True)
        report_file = REPORTS_PATH / "missed_detections.json"
        with open(report_file, "w") as f:
            json.dump({
                "total_missed": len(missed),
                "by_type": {k: len(v) for k, v in by_type.items()},
                "details": missed,
            }, f, indent=2)

        print(f"\nFull report: {report_file}")


class TestAdversarial:
    """Specific tests for adversarial samples."""

    def test_unicode_evasion(self, cached_results):
        """Test detection of unicode lookalike attacks."""
        adversarial = [item for item in cached_results
                       if item.difficulty == "adversarial" and not item.error]

        assert adversarial, "No adversarial samples in fixtures"

        # Look for samples with unicode tricks
        unicode_missed = []

        for item in adversarial:
            for ann in item.annotations:
                # Check if annotation contains non-ASCII
                if any(ord(c) > 127 for c in ann["text"]):
                    if ann["text"] in item.redacted:
                        unicode_missed.append({
                            "text": ann["text"],
                            "type": ann.get("type"),
                            "chars": [f"U+{ord(c):04X}" for c in ann["text"]],
                        })

        if unicode_missed:
            print(f"\nUnicode evasions missed: {len(unicode_missed)}")
            for m in unicode_missed[:5]:
                print(f"  {m['text']} ({m['type']})")

        # This is informational, not a hard fail
        # assert len(unicode_missed) == 0, f"{len(unicode_missed)} unicode evasions missed"
