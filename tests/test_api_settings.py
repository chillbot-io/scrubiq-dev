"""
API Settings Tests - Comprehensive Coverage
===========================================

Tests for chief_resident/api/settings.py - settings API endpoints.

Key functionality tested:
- GET/PUT settings endpoints
- Entity types categorization
- LLM providers listing
- Allowlist management
- Threshold management
- Validation and error handling

Run with: pytest tests/test_api_settings.py -v
"""

import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from chief_resident.api.settings import (
    router,
    SettingsResponse,
    SettingsUpdateRequest,
    EntityTypesResponse,
    ProvidersResponse,
    AllowlistUpdateRequest,
    _categorize_entity_types,
)


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def mock_cr():
    """Create a mock ChiefResident instance."""
    cr = MagicMock()
    cr.is_unlocked = True
    cr.config = MagicMock()
    cr.config.confidence_threshold = 0.85
    cr.config.safe_harbor_enabled = True
    cr.config.coref_enabled = True
    cr.config.entity_types = None
    cr.config.exclude_types = None
    cr.config.allowlist = set()
    cr.config.review_threshold = 0.7
    cr.config.device = "auto"
    cr.config.llm_provider = "anthropic"
    cr.config.llm_model = "claude-sonnet-4"
    return cr


@pytest.fixture
def client(mock_cr):
    """Create test client with mocked dependency."""
    from fastapi import FastAPI
    from chief_resident.api.settings import router
    from chief_resident.api.dependencies import get_chief_resident

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_chief_resident] = lambda: mock_cr

    return TestClient(app)


# =============================================================================
# SETTINGS RESPONSE MODEL TESTS
# =============================================================================

class TestSettingsResponseModel:
    """Test SettingsResponse model."""

    def test_default_values(self):
        """Should have sensible defaults."""
        response = SettingsResponse()

        assert response.confidence_threshold == 0.85
        assert response.safe_harbor is True
        assert response.coreference is True
        assert response.review_threshold == 0.7

    def test_threshold_bounds(self):
        """Thresholds should be bounded 0-1."""
        response = SettingsResponse(
            confidence_threshold=0.5,
            review_threshold=0.3,
        )

        assert 0 <= response.confidence_threshold <= 1
        assert 0 <= response.review_threshold <= 1


# =============================================================================
# ENTITY TYPES CATEGORIZATION TESTS
# =============================================================================

class TestEntityTypesCategorization:
    """Test entity type categorization logic."""

    def test_categorize_returns_dict(self):
        """Should return dict of categories."""
        categories = _categorize_entity_types()

        assert isinstance(categories, dict)
        assert len(categories) > 0

    def test_includes_common_categories(self):
        """Should include expected categories."""
        categories = _categorize_entity_types()

        # Should have common categories
        expected_categories = ["names", "dates", "locations", "contact"]
        for cat in expected_categories:
            assert cat in categories, f"Missing category: {cat}"

    def test_values_are_sorted_lists(self):
        """Category values should be sorted lists."""
        categories = _categorize_entity_types()

        for cat, types in categories.items():
            assert isinstance(types, list), f"Category {cat} is not a list"
            assert types == sorted(types), f"Category {cat} is not sorted"

    def test_no_empty_categories(self):
        """Should not have empty categories."""
        categories = _categorize_entity_types()

        for cat, types in categories.items():
            assert len(types) > 0, f"Category {cat} is empty"


# =============================================================================
# GET SETTINGS ENDPOINT TESTS
# =============================================================================

class TestGetSettings:
    """Test GET /settings endpoint."""

    def test_returns_settings(self, client, mock_cr):
        """Should return current settings."""
        response = client.get("/settings")

        assert response.status_code == 200
        data = response.json()
        assert "confidence_threshold" in data
        assert "safe_harbor" in data

    def test_requires_unlocked_session(self, client, mock_cr):
        """Should require unlocked session."""
        mock_cr.is_unlocked = False

        response = client.get("/settings")

        assert response.status_code == 401

    def test_returns_correct_values(self, client, mock_cr):
        """Should return correct config values."""
        mock_cr.config.confidence_threshold = 0.9
        mock_cr.config.llm_model = "claude-opus-4-5-20251101"

        response = client.get("/settings")

        assert response.status_code == 200
        data = response.json()
        assert data["confidence_threshold"] == 0.9
        assert data["llm_model"] == "claude-opus-4-5-20251101"


# =============================================================================
# UPDATE SETTINGS ENDPOINT TESTS
# =============================================================================

class TestUpdateSettings:
    """Test PUT /settings endpoint."""

    def test_updates_confidence_threshold(self, client, mock_cr):
        """Should update confidence threshold."""
        response = client.put(
            "/settings",
            json={"confidence_threshold": 0.75}
        )

        assert response.status_code == 200
        assert mock_cr.config.confidence_threshold == 0.75

    def test_updates_multiple_fields(self, client, mock_cr):
        """Should update multiple fields at once."""
        response = client.put(
            "/settings",
            json={
                "confidence_threshold": 0.8,
                "safe_harbor": False,
                "coreference": False,
            }
        )

        assert response.status_code == 200
        assert mock_cr.config.confidence_threshold == 0.8
        assert mock_cr.config.safe_harbor_enabled is False
        assert mock_cr.config.coref_enabled is False

    def test_requires_unlocked_session(self, client, mock_cr):
        """Should require unlocked session."""
        mock_cr.is_unlocked = False

        response = client.put(
            "/settings",
            json={"confidence_threshold": 0.5}
        )

        assert response.status_code == 401

    def test_validates_threshold_range(self, client, mock_cr):
        """Should validate threshold range."""
        # Greater than 1
        response = client.put(
            "/settings",
            json={"confidence_threshold": 1.5}
        )
        assert response.status_code == 422

        # Less than 0
        response = client.put(
            "/settings",
            json={"confidence_threshold": -0.1}
        )
        assert response.status_code == 422

    def test_validates_device(self, client, mock_cr):
        """Should validate device value."""
        response = client.put(
            "/settings",
            json={"device": "invalid_device"}
        )

        assert response.status_code == 400
        assert "invalid device" in response.json()["detail"].lower()

    def test_validates_llm_provider(self, client, mock_cr):
        """Should validate LLM provider."""
        response = client.put(
            "/settings",
            json={"llm_provider": "invalid_provider"}
        )

        assert response.status_code == 400
        assert "invalid provider" in response.json()["detail"].lower()


# =============================================================================
# GET ENTITY TYPES ENDPOINT TESTS
# =============================================================================

class TestGetEntityTypes:
    """Test GET /settings/entity-types endpoint."""

    def test_returns_entity_types(self, client):
        """Should return entity types."""
        response = client.get("/settings/entity-types")

        assert response.status_code == 200
        data = response.json()
        assert "types" in data
        assert "categories" in data

    def test_types_is_sorted_list(self, client):
        """types should be sorted list."""
        response = client.get("/settings/entity-types")
        data = response.json()

        types = data["types"]
        assert isinstance(types, list)
        assert types == sorted(types)

    def test_categories_has_content(self, client):
        """categories should have content."""
        response = client.get("/settings/entity-types")
        data = response.json()

        categories = data["categories"]
        assert len(categories) > 0


# =============================================================================
# GET PROVIDERS ENDPOINT TESTS
# =============================================================================

class TestGetProviders:
    """Test GET /settings/providers endpoint."""

    @patch('chief_resident.api.settings.AnthropicClient')
    @patch('chief_resident.api.settings.OpenAIClient')
    def test_returns_providers(self, mock_openai_cls, mock_anthropic_cls, client):
        """Should return provider info."""
        mock_anthropic = MagicMock()
        mock_anthropic.list_models.return_value = ["claude-sonnet-4"]
        mock_anthropic.is_available.return_value = True
        mock_anthropic_cls.return_value = mock_anthropic

        mock_openai = MagicMock()
        mock_openai.list_models.return_value = ["gpt-4o"]
        mock_openai.is_available.return_value = False
        mock_openai_cls.return_value = mock_openai

        response = client.get("/settings/providers")

        assert response.status_code == 200
        data = response.json()
        assert "providers" in data
        assert "anthropic" in data["providers"]
        assert "openai" in data["providers"]

    @patch('chief_resident.api.settings.AnthropicClient')
    @patch('chief_resident.api.settings.OpenAIClient')
    def test_includes_provider_details(self, mock_openai_cls, mock_anthropic_cls, client):
        """Should include provider details."""
        mock_anthropic = MagicMock()
        mock_anthropic.list_models.return_value = ["claude-sonnet-4"]
        mock_anthropic.is_available.return_value = True
        mock_anthropic_cls.return_value = mock_anthropic

        mock_openai = MagicMock()
        mock_openai.list_models.return_value = ["gpt-4o"]
        mock_openai.is_available.return_value = False
        mock_openai_cls.return_value = mock_openai

        response = client.get("/settings/providers")
        data = response.json()

        anthropic = data["providers"]["anthropic"]
        assert "name" in anthropic
        assert "models" in anthropic
        assert "default_model" in anthropic
        assert "available" in anthropic


# =============================================================================
# GET ALLOWLIST ENDPOINT TESTS
# =============================================================================

class TestGetAllowlist:
    """Test GET /settings/allowlist endpoint."""

    def test_returns_allowlist(self, client, mock_cr):
        """Should return allowlist."""
        mock_cr.config.allowlist = {"John Doe", "Acme Corp"}

        response = client.get("/settings/allowlist")

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert "Acme Corp" in data
        assert "John Doe" in data

    def test_returns_sorted_list(self, client, mock_cr):
        """Should return sorted list."""
        mock_cr.config.allowlist = {"Zoe", "Amy", "Mike"}

        response = client.get("/settings/allowlist")

        data = response.json()
        assert data == sorted(data)

    def test_requires_unlocked_session(self, client, mock_cr):
        """Should require unlocked session."""
        mock_cr.is_unlocked = False

        response = client.get("/settings/allowlist")

        assert response.status_code == 401


# =============================================================================
# UPDATE ALLOWLIST ENDPOINT TESTS
# =============================================================================

class TestUpdateAllowlist:
    """Test POST /settings/allowlist endpoint."""

    def test_add_action(self, client, mock_cr):
        """Should add to allowlist."""
        mock_cr.config.allowlist = set()

        response = client.post(
            "/settings/allowlist",
            json={"action": "add", "values": ["John Doe", "Jane Doe"]}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["count"] == 2

    def test_remove_action(self, client, mock_cr):
        """Should remove from allowlist."""
        mock_cr.config.allowlist = {"John Doe", "Jane Doe", "Bob"}

        response = client.post(
            "/settings/allowlist",
            json={"action": "remove", "values": ["John Doe"]}
        )

        assert response.status_code == 200
        data = response.json()
        assert "John Doe" not in data["allowlist"]
        assert "Jane Doe" in data["allowlist"]

    def test_set_action(self, client, mock_cr):
        """Should replace entire allowlist."""
        mock_cr.config.allowlist = {"Old Value"}

        response = client.post(
            "/settings/allowlist",
            json={"action": "set", "values": ["New Value 1", "New Value 2"]}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["count"] == 2
        assert "Old Value" not in data["allowlist"]

    def test_requires_unlocked_session(self, client, mock_cr):
        """Should require unlocked session."""
        mock_cr.is_unlocked = False

        response = client.post(
            "/settings/allowlist",
            json={"action": "add", "values": ["Test"]}
        )

        assert response.status_code == 401


# =============================================================================
# GET THRESHOLDS ENDPOINT TESTS
# =============================================================================

class TestGetThresholds:
    """Test GET /settings/thresholds endpoint."""

    def test_returns_thresholds(self, client, mock_cr):
        """Should return threshold info."""
        mock_cr.config.confidence_threshold = 0.85
        mock_cr.config.review_threshold = 0.7
        mock_cr.config.type_thresholds = {"SSN": 0.9}

        response = client.get("/settings/thresholds")

        assert response.status_code == 200
        data = response.json()
        assert "global" in data
        assert "review" in data
        assert "per_type" in data

    def test_requires_unlocked_session(self, client, mock_cr):
        """Should require unlocked session."""
        mock_cr.is_unlocked = False

        response = client.get("/settings/thresholds")

        assert response.status_code == 401


# =============================================================================
# UPDATE THRESHOLDS ENDPOINT TESTS
# =============================================================================

class TestUpdateThresholds:
    """Test PUT /settings/thresholds endpoint."""

    def test_updates_global_threshold(self, client, mock_cr):
        """Should update global threshold."""
        response = client.put(
            "/settings/thresholds",
            json={"global": 0.9}
        )

        assert response.status_code == 200
        assert mock_cr.config.confidence_threshold == 0.9

    def test_updates_review_threshold(self, client, mock_cr):
        """Should update review threshold."""
        response = client.put(
            "/settings/thresholds",
            json={"review": 0.6}
        )

        assert response.status_code == 200
        assert mock_cr.config.review_threshold == 0.6

    def test_updates_per_type_threshold(self, client, mock_cr):
        """Should update per-type thresholds."""
        mock_cr.config.type_thresholds = {}

        response = client.put(
            "/settings/thresholds",
            json={"per_type": {"SSN": 0.95}}
        )

        assert response.status_code == 200
        assert mock_cr.config.type_thresholds["SSN"] == 0.95

    def test_validates_threshold_range(self, client, mock_cr):
        """Should validate threshold range."""
        response = client.put(
            "/settings/thresholds",
            json={"global": 1.5}
        )

        assert response.status_code == 400

    def test_requires_unlocked_session(self, client, mock_cr):
        """Should require unlocked session."""
        mock_cr.is_unlocked = False

        response = client.put(
            "/settings/thresholds",
            json={"global": 0.9}
        )

        assert response.status_code == 401
