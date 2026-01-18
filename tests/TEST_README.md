# ScrubIQ Test Suite

## HARDCORE Testing Philosophy

This test suite follows a **HARDCORE** testing philosophy:

- **No `pytest.skip()`** - Every test either passes or exposes a real bug
- **No soft assertions** - If something fails, we want to know immediately
- **Missing dependencies = FAILURE** - If a required module isn't installed, the test fails (not skips)
- **Security-first** - PHI protection is verified with adversarial testing

## Test Organization

```
tests/
├── conftest.py                          # Shared fixtures
├── fixtures/                            # Test data
│   ├── images/                          # Image test fixtures
│   │   ├── barcodes/                    # QR codes, barcodes
│   │   ├── faces/                       # Face detection test images
│   │   └── signatures/                  # Signature detection images
│   └── metadata/                        # Metadata stripping fixtures
│       ├── jpeg/                        # JPEG with EXIF, GPS, etc.
│       └── png/                         # PNG with metadata
│
├── test_e2e_and_performance.py          # End-to-end & perf tests
├── test_property_based.py               # Hypothesis property tests
├── test_gateway.py                      # Gateway client tests
├── test_mixins.py                       # Mixin security tests
├── test_document_templates.py           # Document parser tests
│
├── test_auth_pin.py                     # PIN authentication tests
├── test_auth_timeout.py                 # Session timeout tests
│
├── test_image_protection/               # Image protection tests
│   ├── test_barcode_detection.py        # Barcode detection
│   ├── test_face_detection.py           # Face detection
│   ├── test_signature_detection.py      # Signature detection
│   ├── test_metadata_stripper.py        # Metadata stripping
│   ├── test_image_phi_processor.py      # Image PHI processor
│   └── test_security_verification.py    # Security verification
│
├── test_detectors/                      # PHI detector tests
│   ├── test_pattern_detector.py         # Regex patterns
│   ├── test_ner_detector.py             # NER model tests
│   └── test_medical_detector.py         # Medical entity tests
│
└── ...                                  # Additional test modules
```

## Running Tests

### Run All Tests
```bash
pytest
```

### Run with Coverage
```bash
pytest --cov=scrubiq --cov-report=html --cov-report=term-missing
```

### Run Specific Test Categories

```bash
# Security tests only
pytest -m security

# Adversarial input tests
pytest -m adversarial

# API integration tests
pytest -m api

# Skip slow tests
pytest -m "not slow"

# Unit tests only
pytest -m unit

# Async tests
pytest -m asyncio
```

### Run Property-Based Tests
```bash
# Run hypothesis tests
pytest tests/test_property_based.py -v

# With more examples (slower, more thorough)
pytest tests/test_property_based.py --hypothesis-seed=0 -v
```

### Run E2E Tests
```bash
pytest tests/test_e2e_and_performance.py -v
```

## Coverage Requirements

The test suite has an **80% coverage threshold** configured in `pyproject.toml`:

```toml
[tool.coverage.report]
fail_under = 80
```

To check coverage:
```bash
pytest --cov=scrubiq --cov-fail-under=80
```

### Coverage Exclusions

The following are excluded from coverage:
- Test files (`*/tests/*`)
- CLI entry points (`*/cli.py`)
- Abstract methods (`@abstractmethod`)
- Import guards (`except ImportError`)
- Type checking blocks (`if TYPE_CHECKING:`)
- Debug code (`if __name__ == "__main__":`)

## Test Categories

### Unit Tests (`@pytest.mark.unit`)
Fast, isolated tests for individual functions/classes.

### Integration Tests (`@pytest.mark.api`)
Tests that involve multiple components working together.

### Security Tests (`@pytest.mark.security`)
Tests that verify security properties:
- PHI never leaks through redaction
- Tokens never contain original values
- Brute-force protection works
- Session timeouts are enforced

### Adversarial Tests (`@pytest.mark.adversarial`)
Tests with malicious/unusual inputs:
- Injection attempts (SQL, XSS, command)
- Unicode edge cases
- Extremely long inputs
- Null bytes and control characters

### Performance Tests (`@pytest.mark.slow`)
Tests that measure performance characteristics:
- Throughput benchmarks
- Memory stability
- Large document handling

### Property-Based Tests
Tests using Hypothesis to verify invariants:
- Validators are deterministic
- Luhn check digit detects all single-digit errors
- Tokens never contain original PHI (critical security property)

## Key Test Files

### `test_e2e_and_performance.py`
- Full redaction → restoration pipeline
- Performance benchmarks
- Stress tests (long lines, many PHI items, rapid calls)
- Memory stability verification
- Concurrent access / thread safety

### `test_property_based.py`
- Luhn algorithm properties
- MBI validation properties
- SSN validation properties
- NPI validation properties
- DEA validation properties
- Token security properties (critical)
- Pipeline robustness with arbitrary input

### `test_gateway.py`
- SSRF protection verification
- URL validation (private IP blocking)
- Message content validation
- Retry logic with exponential backoff
- Rate limiting behavior
- Thread safety

### `test_mixins.py`
- PHI protection in all mixins
- Token exposure prevention
- Conversation isolation
- Audit logging verification

### `test_image_protection/test_security_verification.py`
- Redacted barcodes cannot be decoded
- Metadata stripping removes ALL sensitive fields
- Face/signature redaction is irreversible
- Recovery attack resistance

### `test_document_templates.py`
- All 14 document parsers
- Validation functions (Luhn, MBI, SSN, NPI, DEA)
- PHI field extraction accuracy
- Edge cases for each document type

## Writing New Tests

### Follow HARDCORE Philosophy
```python
# BAD - skipping tests
@pytest.mark.skip("Model not installed")
def test_ner_detection():
    ...

# GOOD - fail if dependency missing
def test_ner_detection():
    from scrubiq.detectors.ner import NERDetector  # Fails if not installed
    ...
```

### Use Appropriate Markers
```python
@pytest.mark.security
def test_phi_never_leaks():
    """PHI must never appear in redacted output."""
    ...

@pytest.mark.adversarial
def test_handles_sql_injection_attempt():
    """Malicious input should not crash or leak data."""
    ...

@pytest.mark.slow
def test_large_document_performance():
    """Processing 100K document should complete in under 30s."""
    ...
```

### Property-Based Tests for Invariants
```python
from hypothesis import given, strategies as st

@given(st.text(min_size=1, max_size=100))
def test_token_never_contains_phi(phi_value: str):
    """CRITICAL: Token must never contain original PHI."""
    token = store.get_or_create(phi_value, "NAME")
    assert phi_value not in token, "SECURITY VIOLATION: PHI leaked!"
```

### Security Tests Must Be Explicit
```python
def test_redacted_barcode_cannot_be_decoded():
    """Security: Redacted barcode must not be recoverable."""
    # Detect barcode
    result = detector.detect(image_with_barcode)
    assert result.barcodes_detected >= 1

    # Redact
    redacted = redact_barcodes(image_with_barcode, result.detections)

    # VERIFY: Cannot decode after redaction
    recheck = detector.detect(redacted)
    assert recheck.barcodes_detected == 0, "SECURITY FAILURE: Barcode still readable!"
```

## Fixtures

### Image Fixtures
Located in `tests/fixtures/images/`:
- `barcodes/`: QR codes, Code128, Code39, etc.
- `faces/`: Test faces for detection
- `signatures/`: Handwritten signatures

### Metadata Fixtures
Located in `tests/fixtures/metadata/`:
- `jpeg/with_exif_gps_thumbnail.jpg`: JPEG with full EXIF, GPS, thumbnail
- `png/with_text_chunks.png`: PNG with text metadata

### Document Fixtures
Sample healthcare documents for parser testing.

## CI Integration

The test suite is designed for CI:

```yaml
# Example GitHub Actions
- name: Run Tests
  run: |
    pip install -e ".[dev]"
    pytest --cov=scrubiq --cov-fail-under=80 --cov-report=xml

- name: Upload Coverage
  uses: codecov/codecov-action@v3
  with:
    files: ./coverage.xml
```

## Debugging Failed Tests

### Verbose Output
```bash
pytest -v --tb=long tests/test_file.py::TestClass::test_method
```

### With Logging
```bash
pytest --log-cli-level=DEBUG tests/test_file.py
```

### Hypothesis Reproduce
When a property test fails, Hypothesis provides a seed:
```bash
pytest tests/test_property_based.py --hypothesis-seed=12345
```

## Performance Baselines

Expected performance characteristics:
- Small text (~50 chars): < 50ms per redaction
- Medium text (~500 chars): < 200ms per redaction
- Large text (~5000 chars): < 1s per redaction
- Throughput: > 900 chars/second
- Barcode detection: > 5 images/second
- Memory growth: < 50MB for 100 iterations

## Security Test Checklist

When adding new features, ensure these security properties:

- [ ] PHI never appears in logs
- [ ] PHI never appears in error messages
- [ ] PHI never appears in tokens
- [ ] Redaction is irreversible (cannot recover original)
- [ ] Rate limiting prevents brute force
- [ ] Session timeouts are enforced
- [ ] Input validation prevents injection
- [ ] SSRF protection blocks private IPs
