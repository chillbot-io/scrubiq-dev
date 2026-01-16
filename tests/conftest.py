"""
Pytest configuration for Chief Resident tests.

Ensures ML models and dictionaries are available during tests.
"""

import os
import pytest
from pathlib import Path

# Enable testing mode to allow /tmp directories
os.environ["CHIEF_RESIDENT_TESTING"] = "1"


# =============================================================================
# DATA DIRECTORY CONFIGURATION
# =============================================================================

def _has_models(models_dir: Path) -> bool:
    """Check if directory contains required ML models (regular or INT8 quantized)."""
    return (
        (models_dir / "phi_bert.onnx").exists() or
        (models_dir / "phi_bert_int8.onnx").exists()
    )


def _find_data_dir() -> Path:
    """Find the .chief_resident data directory with models and dictionaries."""

    # 1. Explicit env var (highest priority)
    if env_home := os.environ.get("CHIEF_RESIDENT_HOME"):
        path = Path(env_home)
        if path.exists() and _has_models(path / "models"):
            return path

    # 2. Check relative to this file (repo/.chief_resident)
    repo_dir = Path(__file__).parent.parent / ".chief_resident"
    if repo_dir.exists() and _has_models(repo_dir / "models"):
        return repo_dir

    # 3. Check local project directory (cwd/.chief_resident)
    local_dir = Path.cwd() / ".chief_resident"
    if local_dir.exists() and _has_models(local_dir / "models"):
        return local_dir

    # 4. Check home directory (~/.chief_resident)
    home_dir = Path.home() / ".chief_resident"
    if home_dir.exists() and _has_models(home_dir / "models"):
        return home_dir

    # 5. Check common development locations
    dev_locations = [
        Path("/root/chief_resident/.chief_resident"),
        Path("/root/chief-resident/.chief_resident"),
        Path("/home/user/chief_resident/.chief_resident"),
        Path("/home/user/chief-resident/.chief_resident"),
        Path.home() / "chief_resident" / ".chief_resident",
        Path.home() / "chief-resident" / ".chief_resident",
    ]
    for loc in dev_locations:
        if loc.exists() and _has_models(loc / "models"):
            return loc

    return None


DATA_DIR = _find_data_dir()
MODELS_DIR = DATA_DIR / "models" if DATA_DIR else None


@pytest.fixture(scope="session", autouse=True)
def setup_paths():
    """
    Configure paths so tests can find ML models and dictionaries.

    This runs once at the start of the test session.
    Sets CHIEF_RESIDENT_HOME to enable access to models, dictionaries, etc.
    """
    if DATA_DIR:
        os.environ["CHIEF_RESIDENT_HOME"] = str(DATA_DIR)
        os.environ["CHIEF_RESIDENT_MODELS_DIR"] = str(MODELS_DIR)
        print(f"\n[conftest] Using data directory: {DATA_DIR}")
        print(f"[conftest] Using models from: {MODELS_DIR}")
    else:
        print("\n[conftest] WARNING: No .chief_resident directory found")
        print("[conftest] ML detectors and dictionaries will be unavailable")


@pytest.fixture(scope="session", autouse=True)
def preload_ml_models(setup_paths):
    """
    Preload ML models once for the entire test session.

    This dramatically reduces memory usage by sharing model instances
    across all tests instead of loading fresh models for each test.
    Models are cached in ChiefResident._preloaded_detectors class variable.
    """
    if not DATA_DIR or not MODELS_DIR or not MODELS_DIR.exists():
        print("[conftest] Skipping model preload - no models directory")
        yield
        return

    from chief_resident.core import ChiefResident
    from chief_resident.config import Config

    print("[conftest] Preloading ML models (session-scoped)...")
    import time
    start = time.time()

    # Create config pointing to actual models
    config = Config(data_dir=DATA_DIR)

    # Start async preload
    ChiefResident.preload_models_async(config)

    # Wait for preload to complete (up to 120 seconds for slow machines)
    if ChiefResident.wait_for_preload(timeout=120.0):
        elapsed = time.time() - start
        print(f"[conftest] ML models preloaded successfully in {elapsed:.1f}s")
    else:
        elapsed = time.time() - start
        print(f"[conftest] WARNING: Model preload timed out after {elapsed:.1f}s")

    yield

    # Models stay cached for entire session - no cleanup needed
    # ChiefResident._preloaded_detectors persists


# =============================================================================
# COMMON FIXTURES
# =============================================================================

@pytest.fixture
def temp_data_dir(tmp_path):
    """Provide a temporary data directory for test isolation."""
    data_dir = tmp_path / ".chief_resident"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


@pytest.fixture(autouse=True)
def reset_sdk_singleton(tmp_path):
    """
    Reset the SDK's global _default_redactor before each test.

    This ensures test isolation by:
    1. Resetting any existing singleton
    2. Setting up a unique temp directory for this test
    3. Cleaning up after the test
    """
    from chief_resident.sdk import _reset_default

    # Reset before test
    _reset_default()

    # Create unique temp data dir for this test
    test_data_dir = tmp_path / ".chief_resident"
    test_data_dir.mkdir(parents=True, exist_ok=True)

    # Copy models if available (symlink for speed)
    if MODELS_DIR and MODELS_DIR.exists():
        test_models_dir = test_data_dir / "models"
        test_models_dir.mkdir(parents=True, exist_ok=True)
        for model_file in MODELS_DIR.glob("*"):
            dest = test_models_dir / model_file.name
            if not dest.exists():
                try:
                    dest.symlink_to(model_file)
                except OSError:
                    # Fallback if symlinks not supported
                    import shutil
                    shutil.copy2(model_file, dest)

    # Copy dictionaries if available
    if DATA_DIR:
        src_dict_dir = DATA_DIR / "dictionaries"
        if src_dict_dir.exists():
            test_dict_dir = test_data_dir / "dictionaries"
            test_dict_dir.mkdir(parents=True, exist_ok=True)
            for dict_file in src_dict_dir.rglob("*"):
                if dict_file.is_file():
                    rel_path = dict_file.relative_to(src_dict_dir)
                    dest = test_dict_dir / rel_path
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if not dest.exists():
                        try:
                            dest.symlink_to(dict_file)
                        except OSError:
                            import shutil
                            shutil.copy2(dict_file, dest)

    # Set env var to use this test's data directory
    old_home = os.environ.get("CHIEF_RESIDENT_HOME")
    os.environ["CHIEF_RESIDENT_HOME"] = str(test_data_dir)

    yield test_data_dir

    # Cleanup after test
    _reset_default()

    # Restore original env var
    if old_home:
        os.environ["CHIEF_RESIDENT_HOME"] = old_home
    elif "CHIEF_RESIDENT_HOME" in os.environ:
        del os.environ["CHIEF_RESIDENT_HOME"]


@pytest.fixture(autouse=True)
def reset_rate_limiter():
    """
    Reset the rate limiter state before each test.

    This ensures test isolation - tests don't fail because previous
    tests consumed rate limit quota.
    """
    from chief_resident.api.limiter import limiter, SLOWAPI_AVAILABLE

    if SLOWAPI_AVAILABLE and limiter:
        limiter.reset()

    yield

    # Also reset after test to clean up
    if SLOWAPI_AVAILABLE and limiter:
        limiter.reset()
