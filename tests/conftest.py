"""
Pytest configuration for Chief Resident tests.

Ensures ML models are available during tests while keeping data isolated.
"""

import os
import pytest
from pathlib import Path


# =============================================================================
# MODEL PATH CONFIGURATION
# =============================================================================

# Find the real models directory (not in temp dirs)
# Priority: CHIEF_RESIDENT_MODELS_DIR env var > local .chief_resident/models > home dir
def _has_models(models_dir: Path) -> bool:
    """Check if directory contains required ML models (regular or INT8 quantized)."""
    return (
        (models_dir / "phi_bert.onnx").exists() or
        (models_dir / "phi_bert_int8.onnx").exists()
    )


def _find_models_dir() -> Path:
    """Find the models directory with trained ML models."""

    # 1. Explicit env var for models (highest priority)
    if env_models := os.environ.get("CHIEF_RESIDENT_MODELS_DIR"):
        path = Path(env_models)
        if path.exists():
            return path

    # 2. Check local project directory
    local_models = Path.cwd() / ".chief_resident" / "models"
    if local_models.exists() and _has_models(local_models):
        return local_models

    # 3. Check home directory
    home_models = Path.home() / ".chief_resident" / "models"
    if home_models.exists() and _has_models(home_models):
        return home_models

    # 4. Check relative to this file (for CI/CD)
    repo_models = Path(__file__).parent.parent / ".chief_resident" / "models"
    if repo_models.exists() and _has_models(repo_models):
        return repo_models

    return None


MODELS_DIR = _find_models_dir()


@pytest.fixture(scope="session", autouse=True)
def setup_models_path():
    """
    Ensure CHIEF_RESIDENT_MODELS_DIR is set so tests can find ML models.
    
    This runs once at the start of the test session.
    Tests still use temp directories for data (isolation), but ML models
    are loaded from the real models directory (read-only, shared).
    """
    if MODELS_DIR:
        os.environ["CHIEF_RESIDENT_MODELS_DIR"] = str(MODELS_DIR)
        print(f"\n[conftest] Using models from: {MODELS_DIR}")
    else:
        print("\n[conftest] WARNING: No models directory found - ML detectors will be unavailable")


# =============================================================================
# COMMON FIXTURES
# =============================================================================

@pytest.fixture
def temp_data_dir(tmp_path):
    """Provide a temporary data directory for test isolation."""
    data_dir = tmp_path / ".chief_resident"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir
