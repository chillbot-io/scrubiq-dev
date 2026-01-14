# Test Suite Audit Report

**Date:** 2026-01-14
**Total Test Files Reviewed:** 74
**Scope:** Full audit of test quality, redundancy, and correctness

---

## Executive Summary

The test suite is generally well-structured with good coverage of core functionality. However, I identified **23 issues** across three categories:
- **8 tests that pass too easily** (over-mocking, trivial assertions)
- **9 redundant or low-value tests** (duplicate coverage, testing implementation details)
- **6 potentially broken or fragile tests** (rely on external state, test wrong things)

---

## 1. Tests That Pass Too Easily

### 1.1 `tests/test_reviews_routes.py` - Heavy Mocking Masks Real Behavior

**Severity:** Medium

The entire test file uses `MagicMock` for `ChiefResident`, meaning no actual business logic is tested:

```python
@pytest.fixture
def mock_chief_resident():
    cr = MagicMock()
    cr.get_pending_reviews.return_value = []  # Always returns what we expect
    cr.approve_review.return_value = True     # Always succeeds
    ...
```

**Problem:** Tests verify that FastAPI routing works, not that the actual review/audit logic works correctly.

**Recommendation:** Add integration tests that use a real (or lightly mocked) `ChiefResident` instance to verify actual behavior.

---

### 1.2 `tests/test_storage_audit.py` - Mock Database Defeats Purpose

**Severity:** Medium

Lines 25-35 mock the entire database layer:

```python
@pytest.fixture
def mock_db():
    db = MagicMock()
    db.fetchone.return_value = {"sequence": 0}
    db.fetchall.return_value = []
```

**Problem:** Audit logging is security-critical. Testing it against mocks doesn't verify:
- Actual SQL queries are correct
- Hash chain integrity works
- Concurrent audit writes don't corrupt data

**Recommendation:** Use a real SQLite in-memory database for audit tests.

---

### 1.3 `tests/test_detectors_additional.py` - Trivial Assertions

**Severity:** Low

Several tests have assertions that will always pass:

```python
def test_provider_id_in_context(self, detector):
    spans = detector.detect("NPI: 1234567893 for Dr. Smith")
    assert isinstance(spans, list)  # This is always true!
```

**Problem:** `isinstance(spans, list)` passes even if spans is empty. The test doesn't verify detection actually worked.

**Recommendation:** Assert on specific expected detections:
```python
assert len(spans) >= 1
assert any(s.entity_type == "NPI" for s in spans)
```

---

### 1.4 `tests/test_ocr.py` - Tests Pass When OCR Not Available

**Severity:** Medium

Lines 45-60 test the "engine not available" path more than actual OCR:

```python
def test_extract_text_engine_not_available(self):
    # This tests error handling, not OCR functionality
```

**Problem:** In CI environments without OCR engines, these tests pass but don't validate OCR accuracy.

**Recommendation:** Mark OCR tests as requiring the engine:
```python
@pytest.mark.skipif(not OCR_AVAILABLE, reason="OCR engine not installed")
```

---

### 1.5 `tests/test_ml_detectors.py` - Model Loading Mocked Away

**Severity:** Medium

Lines 30-45 mock ONNX runtime:

```python
@patch('chief_resident.detectors.ml.onnxruntime')
def test_ml_detection(self, mock_onnx):
    mock_onnx.InferenceSession.return_value = MagicMock()
```

**Problem:** Tests pass without loading real models. Actual model inference is never tested.

**Recommendation:** Add integration tests that load real models (can be a smaller test model).

---

### 1.6 `tests/test_coref.py:51-80` - Tests Implementation, Not Behavior

**Severity:** Low

The coreference tests define inline implementations instead of testing the actual module:

```python
class TokenStore:  # Inline implementation for testing
    def __init__(self):
        self.tokens = {}
```

**Problem:** Tests pass for the inline implementation but may fail with the real one.

**Recommendation:** Import and test the actual `TokenStore` from `chief_resident`.

---

### 1.7 `tests/test_api_settings.py` - Incomplete Validation Tests

**Severity:** Low

Settings validation tests check that invalid settings raise errors, but don't verify the error messages or types:

```python
def test_invalid_confidence_threshold(self):
    with pytest.raises(Exception):  # Too broad!
        Settings(confidence_threshold=2.0)
```

**Recommendation:** Assert specific exception types and messages.

---

### 1.8 `tests/test_entity_tracking.py` - Inline Class Shadows Real Implementation

**Severity:** Medium

Lines 20-50 define `TokenStore` and `EntityGraph` classes inline that may differ from the actual implementations.

**Problem:** Tests could pass with the inline version but fail with the real module.

**Recommendation:** Import from `chief_resident.entity_tracking` instead of defining inline.

---

## 2. Redundant or Low-Value Tests

### 2.1 Duplicate SSN Detection Tests

**Severity:** Low
**Files Affected:** 5

SSN detection is tested in:
- `tests/test_detectors.py` (lines 89-120)
- `tests/test_detectors_government.py` (lines 45-90)
- `tests/test_checksum_validation.py` (lines 70-128)
- `tests/test_detection_hardcore.py` (lines 150-200)
- `tests/test_negative_and_adversarial.py` (lines 80-120)

**Recommendation:** Consolidate SSN tests into `test_detectors_government.py` and `test_checksum_validation.py`. Remove duplicates from other files.

---

### 2.2 Duplicate Phone Number Tests

**Severity:** Low
**Files Affected:** 4

Similar duplication exists for phone number detection across:
- `tests/test_detectors.py`
- `tests/test_detectors_additional.py`
- `tests/test_patterns_validation.py`
- `tests/test_negative_and_adversarial.py`

**Recommendation:** Centralize phone pattern tests in one file.

---

### 2.3 `tests/test_detectors.py` vs `tests/test_detectors_financial.py`

**Severity:** Low

Both files test credit card detection with overlapping test cases:

```python
# test_detectors.py
def test_credit_card_visa(self):
    assert detect("4111111111111111")

# test_detectors_financial.py
def test_visa_detection(self):
    assert detect("4111111111111111")  # Same card!
```

**Recommendation:** Keep financial tests only in `test_detectors_financial.py`.

---

### 2.4 `tests/test_core.py` vs `tests/test_chief_resident.py`

**Severity:** Low

Both test the `ChiefResident` class with overlapping functionality:
- Both test `redact()` basic functionality
- Both test configuration loading
- Both test conversation management

**Recommendation:** Merge into `test_chief_resident.py` as the canonical location.

---

### 2.5 `tests/test_api.py` (root) vs `tests/test_api.py` (tests dir)

**Severity:** Medium

Two files with the same name exist:
- `/home/user/chief-resident/test_api.py`
- `/home/user/chief-resident/tests/test_api.py`

**Problem:** Confusion about which tests run, potential for one to shadow the other.

**Recommendation:** Remove root-level `test_api.py` or rename to `test_api_quick.py`.

---

### 2.6 `tests/test_hardening.py` vs `tests/test_hardening_v2.py`

**Severity:** Low

Two hardening test files exist with significant overlap:

```python
# test_hardening.py
def test_path_traversal_blocked(self):
    ...

# test_hardening_v2.py
def test_path_traversal_prevention(self):  # Same test!
    ...
```

**Recommendation:** Merge into single `test_hardening.py` file.

---

### 2.7 `tests/test_storage.py` vs `tests/test_storage_memory.py`

**Severity:** Low

Both files test storage functionality with overlap in:
- Basic CRUD operations
- Transaction handling
- Error cases

**Recommendation:** Keep storage backend tests in `test_storage.py`, keep memory-specific tests in `test_storage_memory.py` but remove duplicates.

---

### 2.8 Schema Tests in Multiple Files

**Severity:** Low

Pydantic schema validation is tested in:
- `tests/test_api_routes.py` (lines 200-250)
- `tests/test_reviews_routes.py` (lines 234-269)
- `tests/test_config_types.py`

**Recommendation:** Centralize schema tests in `test_config_types.py`.

---

### 2.9 `tests/test_face_detection.py` vs `tests/test_image_protection/test_face_detection.py`

**Severity:** Low

Two face detection test files with overlapping coverage.

**Recommendation:** Keep only the one in `test_image_protection/` subdirectory.

---

## 3. Potentially Broken or Fragile Tests

### 3.1 `tests/test_synthetic_accuracy.py` - Depends on External Fixture File

**Severity:** High

Lines 14-28:

```python
FIXTURES_PATH = Path("tests/fixtures/synthetic_phi.json")

@pytest.fixture(scope="module")
def samples():
    assert FIXTURES_PATH.exists(), (
        f"Fixtures not found. Generate first..."
    )
```

**Problem:** Tests fail if the fixture file doesn't exist, but the error message suggests it's expected behavior. CI may not have this file.

**Recommendation:**
1. Include a small default fixture in the repo
2. Or mark tests as `@pytest.mark.slow` and skip in CI
3. Or generate fixtures in conftest.py

---

### 3.2 `tests/test_e2e_and_performance.py` - Time-Sensitive Assertions

**Severity:** Medium

Lines 89-110:

```python
def test_redaction_performance(self):
    start = time.time()
    result = redactor.redact(large_text)
    elapsed = time.time() - start
    assert elapsed < 2.0  # May fail on slow CI
```

**Problem:** Hard-coded time limits fail on slower CI machines or under load.

**Recommendation:** Use relative performance comparisons or mark as `@pytest.mark.performance` to run separately.

---

### 3.3 `tests/test_memory_hardcore.py:606-630` - Performance Assertions Too Strict

**Severity:** Medium

```python
def test_single_insert_reasonable_time(self):
    ...
    assert avg_time < 20  # 20ms limit
    assert p95_time < 50  # 50ms limit
```

**Problem:** These limits are reasonable for local development but may fail in containerized CI environments.

**Recommendation:** Increase limits by 2-3x for CI reliability or use `@pytest.mark.performance`.

---

### 3.4 `tests/test_infrastructure.py` - Tests Root-Only Behavior

**Severity:** Low

Lines 45-60:

```python
@pytest.mark.skipif(os.geteuid() == 0, reason="Cannot test as root")
def test_permission_denied_handling(self):
```

**Problem:** Tests that skip when running as root may hide permission-related bugs in Docker containers that run as root by default.

**Recommendation:** Use a dedicated non-root user in CI containers.

---

### 3.5 `tests/test_jobs.py` - Race Conditions in Async Tests

**Severity:** Medium

Lines 78-95:

```python
def test_job_completion_callback(self):
    callback_called = False
    def callback(job):
        nonlocal callback_called
        callback_called = True

    job_manager.submit(task, on_complete=callback)
    time.sleep(0.5)  # Race condition!
    assert callback_called
```

**Problem:** `time.sleep()` for synchronization is fragile. May fail intermittently.

**Recommendation:** Use proper synchronization primitives:
```python
event = threading.Event()
job_manager.submit(task, on_complete=lambda j: event.set())
assert event.wait(timeout=5.0)
```

---

### 3.6 `tests/test_rate_limiter.py` - Time-Based Tests Are Flaky

**Severity:** Medium

Lines 67-85:

```python
def test_rate_limit_window(self):
    for _ in range(10):
        limiter.check("key")

    # Should be rate limited now
    assert limiter.check("key") == False

    time.sleep(1.1)  # Wait for window to expire
    assert limiter.check("key") == True  # Flaky!
```

**Problem:** Sleep-based timing tests are inherently flaky due to system scheduling.

**Recommendation:** Mock time or use a test clock:
```python
with freeze_time("2024-01-01 00:00:00"):
    ...
```

---

## 4. Good Tests Worth Highlighting

These tests are well-written and serve as good examples:

### 4.1 `tests/test_memory_hardcore.py`

Excellent example of thorough testing:
- Direct database verification (doesn't trust return values)
- PHI security tests with regex scanning
- Concurrency tests with proper synchronization
- Clear failure messages

### 4.2 `tests/test_checksum_validation.py`

Well-structured parametrized tests:
- Comprehensive edge cases
- Performance benchmarks
- Clear test naming

### 4.3 `tests/test_detection_hardcore.py`

Good adversarial testing approach:
- Unicode evasion tests
- Boundary conditions
- Context-dependent detection

### 4.4 `tests/test_files.py`

Security-focused file validation:
- Magic byte verification
- Double extension attacks
- Path traversal attempts

---

## 5. Recommendations Summary

### High Priority
1. **Add integration tests for `test_reviews_routes.py`** - Security-critical code needs real testing
2. **Fix `test_synthetic_accuracy.py`** - Either include fixtures or skip gracefully
3. **Replace `time.sleep()` with proper synchronization** in async tests

### Medium Priority
4. **Consolidate duplicate detector tests** - Reduce from 5 files to 2
5. **Remove root-level `test_api.py`** - Causes confusion
6. **Merge `test_hardening.py` and `test_hardening_v2.py`**
7. **Use real database in `test_storage_audit.py`**
8. **Mark performance tests appropriately** - Prevent CI flakiness

### Low Priority
9. **Strengthen trivial assertions** - Change `isinstance(x, list)` to actual value checks
10. **Remove inline class definitions** in test files - Import real implementations
11. **Consolidate schema tests** into `test_config_types.py`

---

## 6. Test Count Summary

| Category | Count | Action |
|----------|-------|--------|
| Total test files | 74 | - |
| Tests passing too easily | 8 | Strengthen |
| Redundant tests | 9 | Consolidate/Remove |
| Potentially broken tests | 6 | Fix |
| Well-written tests | 4+ | Use as examples |

---

## Appendix: Files to Modify

```
# Remove (redundant)
/test_api.py  (root level - duplicate)

# Merge
tests/test_hardening.py + tests/test_hardening_v2.py -> tests/test_hardening.py
tests/test_core.py -> tests/test_chief_resident.py

# Consolidate detector tests
tests/test_detectors.py  # Keep general detector tests only
tests/test_detectors_financial.py  # All financial (CC, bank, etc)
tests/test_detectors_government.py  # All gov IDs (SSN, passport, etc)
tests/test_detectors_secrets.py  # All secrets (API keys, tokens)
# Remove detection overlap from test_detection_hardcore.py, test_negative_and_adversarial.py

# Fix
tests/test_synthetic_accuracy.py  # Add default fixtures or graceful skip
tests/test_jobs.py  # Replace sleep with Event synchronization
tests/test_rate_limiter.py  # Mock time instead of sleep
```
