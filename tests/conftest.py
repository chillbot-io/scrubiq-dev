"""
Chief Resident Test Suite - Core Fixtures
==========================================

This conftest.py provides shared fixtures for all test modules.
Each test gets a fresh, isolated vault to prevent test interference.

Usage:
    pytest tests/ -v                    # Run all tests
    pytest tests/accuracy/ -v           # Run accuracy tests only
    pytest tests/ -m "not slow" -v      # Skip slow tests
    pytest tests/ -m security -v        # Security tests only
"""

import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Generator, Optional, List
from dataclasses import dataclass

import pytest

# =============================================================================
# TEST CONFIGURATION
# =============================================================================

# Default PIN for test vaults
TEST_PIN = "642864"

# Timeout for model loading (seconds)
MODEL_LOAD_TIMEOUT = 120

# Performance thresholds
PERF_THRESHOLDS = {
    "redaction_1kb_p50_ms": 50,
    "redaction_1kb_p95_ms": 150,
    "redaction_1kb_p99_ms": 300,
    "redaction_10kb_p99_ms": 1000,
    "throughput_min_per_sec": 100,
    "memory_max_mb": 2048,
}

# Accuracy thresholds
ACCURACY_THRESHOLDS = {
    "overall_recall_min": 0.99,
    "overall_precision_min": 0.85,
    "ssn_recall_min": 0.995,
    "dob_recall_min": 0.995,
    "mrn_recall_min": 0.995,
    "name_recall_min": 0.95,
    "phone_recall_min": 0.98,
    "email_recall_min": 0.99,
    "address_recall_min": 0.95,
}


# =============================================================================
# PYTEST CONFIGURATION
# =============================================================================

def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line("markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')")
    config.addinivalue_line("markers", "security: security-related tests")
    config.addinivalue_line("markers", "accuracy: detection accuracy tests")
    config.addinivalue_line("markers", "integration: integration tests requiring full system")
    config.addinivalue_line("markers", "e2e: end-to-end browser tests (Playwright)")
    config.addinivalue_line("markers", "benchmark: performance benchmark tests")
    config.addinivalue_line("markers", "soak: long-running soak tests")
    config.addinivalue_line("markers", "chaos: chaos/failure injection tests")
    config.addinivalue_line("markers", "regression: regression tests for fixed bugs")


def pytest_sessionstart(session):
    """Verify ChiefResident interface at session start."""
    import warnings
    
    try:
        from chief_resident.core import ChiefResident
    except ImportError as e:
        warnings.warn(f"Cannot import ChiefResident: {e}")
        return
    
    # Required methods that must exist
    required_methods = [
        "unlock", "lock", "redact", "restore", "is_unlocked",
    ]
    
    # Optional methods that tests may use
    optional_methods = [
        "is_models_ready", "process_file", "process_file_async",
        "create_conversation", "delete_conversation", "list_conversations",
        "set_current_conversation", "verify_audit_chain", "get_audit_entries",
        "list_tokens", "close",
    ]
    
    missing_required = []
    missing_optional = []
    
    for method in required_methods:
        if not hasattr(ChiefResident, method):
            missing_required.append(method)
    
    for method in optional_methods:
        if not hasattr(ChiefResident, method):
            missing_optional.append(method)
    
    if missing_required:
        warnings.warn(
            f"ChiefResident missing REQUIRED methods: {missing_required}. "
            "Many tests will fail."
        )
    
    if missing_optional:
        warnings.warn(
            f"ChiefResident missing optional methods: {missing_optional}. "
            "Some tests may be skipped."
        )


def pytest_collection_modifyitems(config, items):
    """Auto-mark tests based on their location."""
    for item in items:
        # Add markers based on test file location
        if "/accuracy/" in str(item.fspath):
            item.add_marker(pytest.mark.accuracy)
        elif "/security/" in str(item.fspath):
            item.add_marker(pytest.mark.security)
        elif "/integration/" in str(item.fspath):
            item.add_marker(pytest.mark.integration)
        elif "/e2e/" in str(item.fspath):
            item.add_marker(pytest.mark.e2e)
        elif "/performance/" in str(item.fspath):
            item.add_marker(pytest.mark.benchmark)
        elif "/soak/" in str(item.fspath):
            item.add_marker(pytest.mark.soak)
            item.add_marker(pytest.mark.slow)
        elif "/chaos/" in str(item.fspath):
            item.add_marker(pytest.mark.chaos)
        elif "/regression/" in str(item.fspath):
            item.add_marker(pytest.mark.regression)


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class TestVault:
    """Represents an isolated test vault."""
    path: Path
    config_path: Path
    pin: str
    
    def cleanup(self):
        """Remove the vault directory."""
        if self.path.exists():
            shutil.rmtree(self.path)


@dataclass  
class EntitySpan:
    """Ground truth entity annotation."""
    start: int
    end: int
    text: str
    entity_type: str
    category: str  # name, date, identifier, contact, geographic


@dataclass
class LabeledSample:
    """A text sample with ground truth PHI labels."""
    id: str
    text: str
    entities: List[EntitySpan]
    template: str
    specialty: str
    difficulty: str  # easy, medium, hard, adversarial


# =============================================================================
# CORE FIXTURES
# =============================================================================

@pytest.fixture(scope="session")
def project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).parent.parent


@pytest.fixture(scope="session")
def test_data_dir(project_root) -> Path:
    """Get the test fixtures directory."""
    return project_root / "tests" / "fixtures"


@pytest.fixture(scope="function")
def temp_vault() -> Generator[TestVault, None, None]:
    """
    Create a temporary, isolated vault for testing.
    
    Each test gets its own vault directory that is cleaned up after.
    This prevents tests from interfering with each other.
    """
    # Create temp directory
    temp_dir = tempfile.mkdtemp(prefix="cr_test_vault_")
    vault_path = Path(temp_dir) / "vault"
    vault_path.mkdir(parents=True)
    
    # Create config directory
    config_path = Path(temp_dir) / "config"
    config_path.mkdir(parents=True)
    
    vault = TestVault(
        path=vault_path,
        config_path=config_path,
        pin=TEST_PIN,
    )
    
    yield vault
    
    # Cleanup
    vault.cleanup()
    if Path(temp_dir).exists():
        shutil.rmtree(temp_dir)


@pytest.fixture(scope="session")
def models_dir():
    """
    Get the models directory - uses real models from ~/.chief_resident/models.
    
    The models are large and shouldn't be copied per-test. We use the user's
    installed models for accuracy testing. Set CHIEF_RESIDENT_MODELS env var
    to override.
    """
    import os
    import warnings
    from pathlib import Path
    
    # Check env var first
    env_models = os.environ.get("CHIEF_RESIDENT_MODELS")
    if env_models:
        models_path = Path(env_models)
        if models_path.exists():
            return models_path
        warnings.warn(f"CHIEF_RESIDENT_MODELS={env_models} does not exist")
    
    # Default to user's installed models
    default_path = Path.home() / ".chief_resident" / "models"
    if default_path.exists():
        # Check for actual model files
        has_phi = (default_path / "phi_bert.onnx").exists() or (default_path / "phi_bert").exists()
        has_pii = (default_path / "pii_bert.onnx").exists() or (default_path / "pii_bert").exists()
        if has_phi or has_pii:
            return default_path
        warnings.warn(f"Models directory exists but no models found: {default_path}")
    
    # Fallback: check if running from project with local models
    project_models = Path(__file__).parent.parent / ".chief_resident" / "models"
    if project_models.exists():
        return project_models
    
    # No models - warn loudly
    warnings.warn(
        "\n" + "=" * 70 + "\n"
        "⚠️  NO ML MODELS FOUND - DETECTION ACCURACY WILL BE REDUCED\n"
        "=" * 70 + "\n"
        "Tests will run with pattern detection only (no PHI-BERT, PII-BERT).\n"
        "This means names without labels, addresses, and complex PHI will be missed.\n\n"
        "To fix, either:\n"
        "  1. Set CHIEF_RESIDENT_MODELS=/path/to/models\n"
        "  2. Place models in ~/.chief_resident/models/\n"
        "     - phi_bert.onnx + phi_bert.tokenizer.json\n"
        "     - pii_bert.onnx + pii_bert.tokenizer.json\n"
        + "=" * 70
    )
    return None  # No models available


@pytest.fixture(scope="function")
def chief_resident_config(temp_vault: TestVault, models_dir):
    """
    Create a Config instance pointing to the temp vault for DB,
    but using real models for detection.
    """
    from chief_resident.config import Config
    
    # Create config with temp vault for database isolation
    config = Config(
        data_dir=temp_vault.path,
        _models_dir_override=models_dir,  # Use real models if available
    )
    
    return config


@pytest.fixture(scope="function")
def chief_resident_unlocked(chief_resident_config) -> Generator:
    """
    Create and unlock a ChiefResident instance for testing.
    
    This fixture:
    1. Creates a fresh CR instance with isolated vault
    2. Unlocks it (creating new vault if needed)
    3. Waits for models to load
    4. Yields the instance
    5. Locks and closes on cleanup
    """
    from chief_resident.core import ChiefResident
    
    cr = ChiefResident(chief_resident_config)
    
    # Unlock (will create new vault on first use)
    result = cr.unlock(TEST_PIN)
    if not result:
        pytest.fail(f"Failed to unlock ChiefResident with PIN {TEST_PIN}")
    
    # Wait for models to load using the actual app interface
    # The app uses _background_threads list and is_models_loading()/is_models_ready()
    start_time = time.time()
    while cr.is_models_loading() and (time.time() - start_time) < MODEL_LOAD_TIMEOUT:
        time.sleep(0.5)
    
    # Also wait for background threads if accessible
    if hasattr(cr, '_background_threads'):
        for thread in cr._background_threads:
            if thread.is_alive():
                thread.join(timeout=max(1, MODEL_LOAD_TIMEOUT - (time.time() - start_time)))
    
    if not cr.is_models_ready():
        pytest.skip(f"Models did not load within {MODEL_LOAD_TIMEOUT} seconds")
    
    yield cr
    
    # Cleanup
    try:
        cr.lock()
        cr.close()
    except Exception:
        pass


@pytest.fixture(scope="function")
def redaction_pipeline(chief_resident_unlocked):
    """
    Alias for chief_resident_unlocked - provides redaction pipeline for compliance tests.
    
    This fixture exists for compatibility with compliance test suites that expect
    a 'redaction_pipeline' fixture name. It is functionally identical to
    chief_resident_unlocked.
    """
    return chief_resident_unlocked


@pytest.fixture(scope="module")
def chief_resident_module(tmp_path_factory, models_dir) -> Generator:
    """
    Module-scoped ChiefResident for tests that don't need isolation.
    
    Use this for read-only tests that don't modify state.
    Faster than function-scoped since vault is reused.
    """
    from chief_resident.config import Config
    from chief_resident.core import ChiefResident
    
    # Create module-specific temp directory
    temp_dir = tmp_path_factory.mktemp("cr_module_vault")
    vault_path = temp_dir / "vault"
    vault_path.mkdir(parents=True, exist_ok=True)
    
    # Use real models if available
    config = Config(
        data_dir=vault_path,
        _models_dir_override=models_dir,
    )
    
    cr = ChiefResident(config)
    result = cr.unlock(TEST_PIN)
    
    if not result:
        pytest.fail(f"Failed to unlock module ChiefResident")
    
    # Wait for models using actual app interface
    start_time = time.time()
    while cr.is_models_loading() and (time.time() - start_time) < MODEL_LOAD_TIMEOUT:
        time.sleep(0.5)
    
    if hasattr(cr, '_background_threads'):
        for thread in cr._background_threads:
            if thread.is_alive():
                thread.join(timeout=max(1, MODEL_LOAD_TIMEOUT - (time.time() - start_time)))
    
    if not cr.is_models_ready():
        pytest.skip("Models did not load")
    
    yield cr
    
    try:
        cr.lock()
        cr.close()
    except Exception:
        pass


# =============================================================================
# DETECTOR FIXTURES
# =============================================================================

@pytest.fixture(scope="module")
def pattern_detector():
    """Pattern detector instance (no external dependencies)."""
    from chief_resident.detectors.patterns import PatternDetector
    return PatternDetector()


@pytest.fixture(scope="module")
def checksum_detector():
    """Checksum detector instance (no external dependencies)."""
    from chief_resident.detectors.checksum import ChecksumDetector
    return ChecksumDetector()


@pytest.fixture(scope="module")
def dictionary_detector():
    """Dictionary detector instance."""
    from chief_resident.detectors.dictionaries import DictionaryDetector
    return DictionaryDetector()


# =============================================================================
# TEST DATA FIXTURES
# =============================================================================

@pytest.fixture(scope="session")
def ground_truth_corpus(test_data_dir) -> List[LabeledSample]:
    """
    Load the ground truth corpus for accuracy testing.
    
    Returns a list of LabeledSample objects with text and expected entities.
    """
    corpus_file = test_data_dir / "ground_truth" / "corpus.json"
    
    if not corpus_file.exists():
        pytest.skip("Ground truth corpus not generated. Run: python tests/fixtures/synthetic/generator.py")
    
    with open(corpus_file) as f:
        data = json.load(f)
    
    samples = []
    for item in data["samples"]:
        entities = [
            EntitySpan(
                start=e["start"],
                end=e["end"],
                text=e["text"],
                entity_type=e["entity_type"],
                category=e.get("category", "unknown"),
            )
            for e in item["entities"]
        ]
        samples.append(LabeledSample(
            id=item["id"],
            text=item["text"],
            entities=entities,
            template=item.get("template", "unknown"),
            specialty=item.get("specialty", "general"),
            difficulty=item.get("difficulty", "medium"),
        ))
    
    return samples


@pytest.fixture(scope="session")
def adversarial_positives(test_data_dir) -> List[dict]:
    """
    Load adversarial positive samples (PHI that must be detected despite obfuscation).
    """
    file_path = test_data_dir / "adversarial" / "evasion_positives.json"
    
    if not file_path.exists():
        pytest.skip("Adversarial positives not generated")
    
    with open(file_path) as f:
        return json.load(f)


@pytest.fixture(scope="session")
def adversarial_negatives(test_data_dir) -> List[dict]:
    """
    Load adversarial negative samples (non-PHI that must NOT be detected).
    """
    file_path = test_data_dir / "adversarial" / "false_positive_traps.json"
    
    if not file_path.exists():
        pytest.skip("Adversarial negatives not generated")
    
    with open(file_path) as f:
        return json.load(f)


# =============================================================================
# PERFORMANCE FIXTURES
# =============================================================================

@pytest.fixture(scope="session")
def performance_thresholds() -> dict:
    """Get performance thresholds for benchmark tests."""
    return PERF_THRESHOLDS.copy()


@pytest.fixture(scope="session")
def accuracy_thresholds() -> dict:
    """Get accuracy thresholds for detection tests."""
    return ACCURACY_THRESHOLDS.copy()


# =============================================================================
# HELPER FIXTURES
# =============================================================================

@pytest.fixture
def sample_soap_note() -> str:
    """A simple SOAP note for basic testing."""
    return """SUBJECTIVE:
45-year-old male John Smith (DOB 03/15/1979, MRN 12345678) presents with 
chest pain for 2 days. Patient reports the pain is substernal, non-radiating.
No associated shortness of breath or diaphoresis.

PMH: Hypertension, Type 2 DM
Medications: Lisinopril 10mg daily, Metformin 500mg BID
Allergies: NKDA

Social History: Former smoker, quit 5 years ago. Occasional alcohol use.
Patient lives at 123 Oak Street, Springfield, IL 62701.
Emergency contact: Wife Mary Smith (555) 123-4567

OBJECTIVE:
Vitals: BP 142/88, HR 78, Temp 98.6F, RR 16, SpO2 98% RA
General: Alert, oriented, no acute distress
Cardiovascular: Regular rate and rhythm, no murmurs
Lungs: Clear to auscultation bilaterally
Abdomen: Soft, non-tender

ASSESSMENT:
1. Chest pain - likely musculoskeletal given reproducibility with palpation
2. Hypertension - not at goal
3. Type 2 DM - controlled

PLAN:
1. EKG to rule out cardiac etiology
2. Increase Lisinopril to 20mg daily
3. Continue current diabetes regimen
4. Follow up in 2 weeks
5. Return precautions given for chest pain

Electronically signed by: Dr. Jane Wilson, MD
NPI: 1234567893
Date: 12/27/2025"""


@pytest.fixture
def sample_ssns() -> List[str]:
    """Sample SSN formats for testing."""
    return [
        "123-45-6789",
        "123 45 6789",
        "123456789",
        "SSN: 123-45-6789",
        "Social Security: 123-45-6789",
    ]


@pytest.fixture
def sample_phones() -> List[str]:
    """Sample phone number formats for testing."""
    return [
        "(555) 123-4567",
        "555-123-4567",
        "555.123.4567",
        "5551234567",
        "+1 555-123-4567",
        "1-800-555-1234",
    ]


@pytest.fixture
def sample_dates() -> List[str]:
    """Sample date formats for testing."""
    return [
        "01/15/1985",
        "1/15/1985",
        "01-15-1985",
        "1985-01-15",
        "January 15, 1985",
        "Jan 15, 1985",
        "15 Jan 1985",
    ]


@pytest.fixture
def sample_emails() -> List[str]:
    """Sample email formats for testing."""
    return [
        "john.doe@example.com",
        "john_doe@hospital.org",
        "jdoe+test@medical.edu",
        "firstname.lastname@subdomain.domain.com",
    ]


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

# Entity type compatibility groups - types within same group are considered equivalent
# FIXED: Merged ADDRESS and LOCATION groups so ADDRESS matches CITY/STATE/ZIP
TYPE_COMPATIBILITY = {
    "NAME": ["NAME", "NAME_PATIENT", "NAME_PROVIDER", "NAME_FAMILY", "NAME_RELATIVE", "PATIENT", "PROVIDER"],
    "PHONE": ["PHONE", "FAX", "PHONE_MOBILE", "PHONE_HOME", "PHONE_WORK", "CONTACT_PHONE"],
    # Merged geographic types - ADDRESS detection covers CITY/STATE/ZIP
    "GEOGRAPHIC": [
        "ADDRESS", "STREET", "STREET_ADDRESS", 
        "CITY", "STATE", "ZIP", "ZIP_CODE", 
        "COUNTRY", "LOCATION", "GEOGRAPHIC"
    ],
    "DATE": ["DATE", "DOB", "DATE_ADMISSION", "DATE_DISCHARGE", "DATE_SERVICE", "BIRTHDATE"],
    "ID": ["SSN", "MRN", "ACCOUNT", "BENEFICIARY", "LICENSE", "IDENTIFIER", "PATIENT_ID", "MEDICAL_RECORD"],
    "PROVIDER_ID": ["NPI", "DEA", "PROVIDER_ID"],
    "FINANCIAL": ["CREDIT_CARD", "ACCOUNT_NUMBER", "BANK_ACCOUNT"],
}


def types_compatible(type1: str, type2: str) -> bool:
    """
    Check if two entity types are compatible (should count as match).
    
    Types are compatible if:
    1. They are exactly equal
    2. One starts with the other (NAME matches NAME_PATIENT)
    3. They are in the same compatibility group
    """
    if type1 == type2:
        return True
    
    # Check prefix matching (NAME matches NAME_PATIENT)
    if type1.startswith(type2) or type2.startswith(type1):
        return True
    
    # Check compatibility groups
    for group in TYPE_COMPATIBILITY.values():
        if type1 in group and type2 in group:
            return True
    
    return False


def span_iou(span1_start: int, span1_end: int, span2_start: int, span2_end: int) -> float:
    """
    Calculate Intersection over Union for two spans.
    
    Returns value between 0 (no overlap) and 1 (exact match).
    """
    intersection_start = max(span1_start, span2_start)
    intersection_end = min(span1_end, span2_end)
    intersection = max(0, intersection_end - intersection_start)
    
    union = (span1_end - span1_start) + (span2_end - span2_start) - intersection
    
    return intersection / union if union > 0 else 0.0


def span_contains(outer_start: int, outer_end: int, inner_start: int, inner_end: int) -> bool:
    """Check if outer span fully contains inner span."""
    return outer_start <= inner_start and outer_end >= inner_end


# Types where containment matching should be allowed
# (detected span fully contains expected = still a match)
CONTAINMENT_MATCH_TYPES = frozenset([
    "ADDRESS", "STREET", "STREET_ADDRESS", "CITY", "STATE", "ZIP", "ZIP_CODE",
    "LOCATION", "GEOGRAPHIC",
])


def calculate_metrics(detected: list, expected: list, text: str, iou_threshold: float = 0.5) -> dict:
    """
    Calculate precision, recall, F1 for a single sample using IoU-based matching.
    
    For ADDRESS types, also allows containment matching (detected fully contains expected).
    This handles cases where detector finds full address but ground truth is split.
    
    Args:
        detected: List of detected spans (with start, end, entity_type)
        expected: List of expected EntitySpan objects
        text: Original text
        iou_threshold: Minimum IoU to consider spans as matching (default 0.5)
        
    Returns:
        Dict with TP, FP, FN, precision, recall, F1, and match details
    """
    tp = 0
    fp = 0
    fn = 0
    partial_tp = 0  # Correct span but wrong type
    
    matched_expected = set()
    matched_detected = set()
    
    # First pass: IoU-based matching (standard)
    for d_idx, detected_span in enumerate(detected):
        best_match_idx = None
        best_iou = 0
        best_type_match = False
        
        for e_idx, expected_span in enumerate(expected):
            if e_idx in matched_expected:
                continue
            
            iou = span_iou(
                detected_span.start, detected_span.end,
                expected_span.start, expected_span.end
            )
            
            # Standard IoU matching
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_match_idx = e_idx
                best_type_match = types_compatible(
                    detected_span.entity_type, 
                    expected_span.entity_type
                )
        
        if best_match_idx is not None:
            matched_expected.add(best_match_idx)
            matched_detected.add(d_idx)
            
            if best_type_match:
                tp += 1
            else:
                partial_tp += 1
                tp += 1
    
    # Second pass: Containment matching for geographic types
    # A single detected span can match MULTIPLE expected spans it contains
    for d_idx, detected_span in enumerate(detected):
        if detected_span.entity_type not in CONTAINMENT_MATCH_TYPES:
            continue
            
        for e_idx, expected_span in enumerate(expected):
            if e_idx in matched_expected:
                continue
            
            # Check if detected span fully contains expected span
            if (expected_span.entity_type in CONTAINMENT_MATCH_TYPES and
                types_compatible(detected_span.entity_type, expected_span.entity_type) and
                span_contains(detected_span.start, detected_span.end,
                             expected_span.start, expected_span.end)):
                
                matched_expected.add(e_idx)
                matched_detected.add(d_idx)
                tp += 1
    
    # Count unmatched detected as false positives
    fp = len(detected) - len(matched_detected)
    
    # Count unmatched expected as false negatives
    fn = len(expected) - len(matched_expected)
    
    # Calculate metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "partial_tp": partial_tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "matched_expected": len(matched_expected),
        "total_expected": len(expected),
        "total_detected": len(detected),
    }


def get_memory_usage_mb() -> float:
    """Get current process memory usage in MB."""
    try:
        import psutil
        process = psutil.Process()
        return process.memory_info().rss / (1024 * 1024)
    except ImportError:
        return 0.0
