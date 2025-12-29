# Chief Resident Test Suite

Production-grade test suite for PHI/PII detection. ~200 tests covering security, accuracy, and reliability.

## Quick Start

```bash
# 1. Install dependencies
pip install -r tests/requirements-test.txt

# 2. Generate test corpus (10,000 samples)
python tests/fixtures/synthetic/generator.py --samples 10000

# 3. Run all tests
pytest tests/ -v

# 4. Run just the critical tests (security + accuracy)
pytest tests/security tests/accuracy -v
```

## Test Categories

| Category | Command | What It Tests | Blocking? |
|----------|---------|---------------|-----------|
| **Security** | `pytest tests/security/ -v` | PHI leakage, encryption, auth | ✅ YES |
| **Accuracy** | `pytest tests/accuracy/ -v` | Recall (99%+), precision (85%+) | ✅ YES |
| **Unit** | `pytest tests/unit/ -v` | Detectors, pipeline, crypto | No |
| **Integration** | `pytest tests/integration/ -v` | API, tokens, concurrency | No |
| **E2E** | `pytest tests/e2e/ -v` | Full user flows | No |
| **Performance** | `pytest tests/performance/ -v` | Latency, throughput | No |
| **Chaos** | `pytest tests/chaos/ -v` | Error recovery | No |

## Directory Structure

```
tests/
├── conftest.py              # Shared fixtures
├── pytest.ini               # Pytest configuration
├── requirements-test.txt    # Test dependencies
│
├── security/                # 🔴 BLOCKING - Must pass
│   └── test_security.py     # PHI leakage, encryption, injection
│
├── accuracy/                # 🔴 BLOCKING - Must pass
│   ├── test_recall.py       # No false negatives (99%+ target)
│   ├── test_precision.py    # No false positives (85%+ target)
│   └── test_clinical_scenarios.py
│
├── unit/
│   ├── crypto/              # AES-256-GCM, KDF tests
│   ├── auth/                # PIN, session, lockout tests
│   ├── detectors/           # Pattern, checksum, ML tests
│   ├── pipeline/            # Normalizer, merger, coref tests
│   └── storage/             # Token store tests
│
├── integration/
│   ├── test_api_contract.py # REST API schemas
│   ├── test_token_lifecycle.py
│   ├── test_concurrency.py
│   └── test_file_processing.py
│
├── e2e/
│   ├── test_e2e.py          # Happy path flows
│   └── test_e2e_hardcore.py # Adversarial inputs
│
├── performance/
│   └── test_performance.py  # Latency (<300ms), throughput
│
├── chaos/
│   └── test_resilience.py   # Error recovery, fault injection
│
├── soak/
│   └── soak_runner.py       # 8-24 hour stability
│
└── fixtures/
    ├── synthetic/generator.py    # Corpus generator
    ├── ground_truth/corpus.json  # Labeled test data
    └── adversarial/              # Edge cases
```

## Running Tests

### Pre-Release Checklist

```bash
# 1. Security tests (MUST PASS)
pytest tests/security/ -v --tb=long

# 2. Accuracy tests (MUST PASS)
pytest tests/accuracy/ -v --tb=long

# 3. Everything else
pytest tests/ -v -m "not slow"
```

### Specific Test Runs

```bash
# Just crypto tests
pytest tests/unit/crypto/ -v

# Just API tests
pytest tests/integration/test_api_contract.py -v

# Skip slow tests
pytest tests/ -m "not slow"

# Run with coverage
pytest tests/ --cov=chief_resident --cov-report=html
```

### Performance Benchmarks

```bash
# Run performance tests
pytest tests/performance/ -v

# Run baseline comparison
python tests/benchmark.py
```

### Soak Test (Long Running)

```bash
# Quick (6 minutes)
python tests/soak/soak_runner.py --duration 0.1

# Overnight (8 hours)
python tests/soak/soak_runner.py --duration 8
```

## Test Thresholds

### Accuracy (in conftest.py)

| Metric | Target | Critical? |
|--------|--------|-----------|
| Overall Recall | ≥99% | Yes |
| SSN Recall | ≥99.5% | Yes |
| DOB Recall | ≥99.5% | Yes |
| MRN Recall | ≥99.5% | Yes |
| Name Recall | ≥95% | Yes |
| Overall Precision | ≥85% | No |

### Performance

| Metric | Target |
|--------|--------|
| 1KB text p50 | <50ms |
| 1KB text p95 | <150ms |
| 1KB text p99 | <300ms |
| Throughput | >100 texts/sec |
| Memory | <2GB |

## Generating Test Data

Before running accuracy tests:

```bash
# Generate 10,000 samples (recommended for production)
python tests/fixtures/synthetic/generator.py --samples 10000

# Quick test (1,000 samples)
python tests/fixtures/synthetic/generator.py --samples 1000
```

This creates:
- `fixtures/ground_truth/corpus.json` - Labeled samples
- `fixtures/ground_truth/stats.json` - Statistics
- Updates adversarial fixtures

## Troubleshooting

### "Models did not load"
- Increase timeout in conftest.py (`MODEL_LOAD_TIMEOUT`)
- Check ONNX models exist

### "Failed to unlock"
- PIN is `642864` (in conftest.py)
- Delete test vault and retry

### Tests are slow
- Skip slow tests: `pytest -m "not slow"`
- Use module fixtures: `chief_resident_module`

### Out of memory
- Reduce corpus size
- Run categories separately

## CI/CD Integration

```yaml
# GitHub Actions example
- name: Run Security Tests
  run: pytest tests/security/ -v --tb=short
  
- name: Run Accuracy Tests
  run: pytest tests/accuracy/ -v --tb=short

- name: Run Unit Tests
  run: pytest tests/unit/ -v --tb=short
```

## Adding Tests

### Regression Test

```python
# tests/regression/test_regression.py

def test_bug_123_description(chief_resident_unlocked):
    """Bug: [description]. Fixed in commit [sha]."""
    text = "problematic input"
    result = chief_resident_unlocked.redact(text)
    assert "expected behavior"
```

### Adversarial Case

Add to `fixtures/adversarial/evasion_positives.json`:

```json
{
  "text": "SSN: 1 2 3 - 4 5 - 6 7 8 9",
  "expected_type": "SSN",
  "variant": "extra spaces",
  "difficulty": "hard"
}
```
