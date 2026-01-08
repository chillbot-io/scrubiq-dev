"""
Pytest configuration for Chief Resident tests.

Ensures ML models and dictionaries are available during tests.
"""

import os
import pytest
from pathlib import Path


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
        if path.exists():
            return path

    # 2. Check local project directory
    local_dir = Path.cwd() / ".chief_resident"
    if local_dir.exists() and _has_models(local_dir / "models"):
        return local_dir

    # 3. Check home directory
    home_dir = Path.home() / ".chief_resident"
    if home_dir.exists() and _has_models(home_dir / "models"):
        return home_dir

    # 4. Check relative to this file (for CI/CD)
    repo_dir = Path(__file__).parent.parent / ".chief_resident"
    if repo_dir.exists() and _has_models(repo_dir / "models"):
        return repo_dir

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


# =============================================================================
# COMMON FIXTURES
# =============================================================================

@pytest.fixture
def temp_data_dir(tmp_path):
    """Provide a temporary data directory for test isolation."""
    data_dir = tmp_path / ".chief_resident"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir
