# Chief Resident Test Suite

## Structure

```
tests/
├── test_unit.py           # Unit tests (no server needed, fast)
├── test_e2e_hardcore.py   # HTTP API tests (needs backend on :8741)
├── test_ui_e2e.py         # Browser tests (needs frontend + backend)
└── requirements-test.txt  # Test dependencies

run_tests.py               # Test runner (root level)
pytest.ini                 # Pytest configuration
```

## Quick Start

```bash
# Install test dependencies
pip install -r tests/requirements-test.txt

# Run unit tests (fast, no server needed)
python run_tests.py unit

# Run API tests (need backend running)
python -m chief_resident.run_api &  # Start backend
python run_tests.py api

# Run browser tests (need frontend + backend)
python -m chief_resident.run_api &  # Start backend
cd ui && npm run dev &              # Start frontend
python run_tests.py ui
```

## Test Suites

| Suite | Description | Prerequisites |
|-------|-------------|---------------|
| `unit` | Direct module tests | None (fast) |
| `api` | HTTP API integration tests | Backend on :8741 |
| `ui` | Browser UI tests | Backend + Frontend |
| `adversarial` | PHI evasion technique tests | Backend |
| `security` | Security control tests | Backend |
| `roundtrip` | Redact → restore integrity | Backend |
| `performance` | Latency and throughput | Backend |
| `quick` | Quick smoke test | None |
| `all` | Everything | Backend |

## Running Specific Tests

```bash
# Run tests matching a pattern
python run_tests.py api -k "ssn"
python run_tests.py unit -k "checksum"

# Run with extra pytest args
python run_tests.py api --tb=long -x
```

## Test Categories

### Unit Tests (test_unit.py)
- Pattern detector validation
- Checksum detector validation
- Pipeline integration
- Type normalization
- Safe Harbor transforms
- Edge cases (Unicode, special chars, etc.)

### API Tests (test_e2e_hardcore.py)
- PHI leak prevention
- Adversarial evasion techniques (zero-width, homoglyphs, RTL, etc.)
- Round-trip integrity (redact → restore)
- Token isolation per conversation
- Authority hierarchy (Tier 3 > Tier 2 > Tier 1)
- API contract validation
- Security controls (SQL injection, PIN lockout)
- Performance benchmarks

### UI Tests (test_ui_e2e.py)
- Vault lock/unlock flow
- Sidebar functionality
- Chat message flow
- Privacy mode toggle
- Redaction panel display
- Dark mode

## PIN for Testing

Default test PIN: `642864`

## Changes Made (Dec 23, 2025)

### Consolidated
- Merged scattered root-level test files into `tests/` directory
- Created `test_unit.py` for fast module tests
- Updated `run_tests.py` with cleaner interface

### Deleted (redundant files)
- `test_comprehensive.py` (merged into test_unit.py)
- `test_hardcore.py` (duplicate of test_e2e_hardcore.py)
- `test_pipeline.py` (redundant)
- `test_models.py` (redundant)
- `e2e_test.py` (redundant)

### Fixed
- Added `mode` parameter to restore client method
- Fixed lockout test to handle cooldown period properly
- Verified UI test selectors match actual component classes
