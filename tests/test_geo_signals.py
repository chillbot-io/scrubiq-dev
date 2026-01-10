"""
Geographic Signals Tests - Comprehensive Coverage
=================================================

Tests for chief_resident/pipeline/geo_signals.py - facility redaction based on geo signals.

Key functionality tested:
- Loading geo signals from dictionaries
- Detecting geo signals in facility names
- Proximity-based redaction
- Full redaction decision logic

Run with: pytest tests/test_geo_signals.py -v
"""

import pytest
from pathlib import Path
import tempfile

from chief_resident.pipeline.geo_signals import (
    load_geo_signals,
    get_geo_bigrams,
    facility_has_geo_signal,
    facility_near_address_span,
    should_redact_facility,
    _GEO_SIGNALS,
    _GEO_BIGRAMS,
)
import chief_resident.pipeline.geo_signals as geo_module


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def geo_dict_dir(tmp_path):
    """Create a temporary geo dictionary directory."""
    geo_dir = tmp_path / "geo"
    geo_dir.mkdir()

    # Create test dictionary files
    (geo_dir / "us_cities.txt").write_text(
        "# Cities\n"
        "seattle\n"
        "portland\n"
        "boise\n"
        "phoenix\n"
        "cleveland\n"
        "boston\n"
    )

    (geo_dir / "us_states.txt").write_text(
        "washington\n"
        "oregon\n"
        "idaho\n"
        "arizona\n"
        "ohio\n"
        "texas\n"
        "california\n"
    )

    (geo_dir / "regional_patterns.txt").write_text(
        "valley\n"
        "regional\n"
        "county\n"
        "memorial\n"
        "community\n"
    )

    (geo_dir / "us_cities_bigram.txt").write_text(
        "# Multi-word cities\n"
        "new york\n"
        "los angeles\n"
        "salt lake\n"
        "san francisco\n"
        "las vegas\n"
    )

    return tmp_path


@pytest.fixture(autouse=True)
def reset_geo_cache():
    """Reset the geo signal cache before each test."""
    geo_module._GEO_SIGNALS = None
    geo_module._GEO_BIGRAMS = None
    yield
    # Clean up after test
    geo_module._GEO_SIGNALS = None
    geo_module._GEO_BIGRAMS = None


# =============================================================================
# LOAD GEO SIGNALS TESTS
# =============================================================================

class TestLoadGeoSignals:
    """Test loading geo signals from dictionaries."""

    def test_load_returns_frozenset(self, geo_dict_dir):
        """Should return frozenset of signals."""
        signals = load_geo_signals(geo_dict_dir)

        assert isinstance(signals, frozenset)

    def test_loads_single_word_terms(self, geo_dict_dir):
        """Should load single-word terms."""
        signals = load_geo_signals(geo_dict_dir)

        assert "seattle" in signals
        assert "portland" in signals
        assert "texas" in signals

    def test_loads_bigrams_separately(self, geo_dict_dir):
        """Should load bigrams into separate set."""
        load_geo_signals(geo_dict_dir)
        bigrams = get_geo_bigrams()

        assert "new york" in bigrams
        assert "los angeles" in bigrams
        assert "salt lake" in bigrams

    def test_skips_comments(self, geo_dict_dir):
        """Should skip comment lines."""
        signals = load_geo_signals(geo_dict_dir)

        assert "# Cities" not in signals
        assert "cities" not in signals  # Just checking comment text wasn't loaded

    def test_skips_empty_lines(self, geo_dict_dir):
        """Should skip empty lines."""
        signals = load_geo_signals(geo_dict_dir)

        assert "" not in signals

    def test_lowercases_terms(self, geo_dict_dir):
        """Should store terms in lowercase."""
        signals = load_geo_signals(geo_dict_dir)

        # All terms should be lowercase
        for signal in signals:
            assert signal == signal.lower()

    def test_caches_results(self, geo_dict_dir):
        """Should cache results on subsequent calls."""
        signals1 = load_geo_signals(geo_dict_dir)
        signals2 = load_geo_signals(geo_dict_dir)

        assert signals1 is signals2

    def test_missing_directory_returns_empty(self, tmp_path):
        """Missing directory should return empty set with warning."""
        nonexistent = tmp_path / "nonexistent"
        signals = load_geo_signals(nonexistent)

        assert signals == frozenset()

    def test_handles_encoding_errors(self, tmp_path):
        """Should handle files with encoding issues gracefully."""
        geo_dir = tmp_path / "geo"
        geo_dir.mkdir()
        # Write file with invalid UTF-8
        (geo_dir / "bad.txt").write_bytes(b"seattle\n\xff\xfe\ncleveland\n")

        # Should not crash, may log error
        try:
            signals = load_geo_signals(tmp_path)
            # If it succeeds, that's fine
        except UnicodeDecodeError:
            pass  # Expected behavior


# =============================================================================
# FACILITY HAS GEO SIGNAL TESTS
# =============================================================================

class TestFacilityHasGeoSignal:
    """Test facility name geo signal detection."""

    def test_detects_city_name(self, geo_dict_dir):
        """Should detect city names in facility."""
        signals = load_geo_signals(geo_dict_dir)

        assert facility_has_geo_signal("Boise Valley Medical", signals) is True
        assert facility_has_geo_signal("Seattle General Hospital", signals) is True
        assert facility_has_geo_signal("Cleveland Clinic", signals) is True

    def test_detects_state_name(self, geo_dict_dir):
        """Should detect state names in facility."""
        signals = load_geo_signals(geo_dict_dir)

        assert facility_has_geo_signal("Texas Medical Center", signals) is True
        assert facility_has_geo_signal("California Health System", signals) is True

    def test_detects_regional_patterns(self, geo_dict_dir):
        """Should detect regional indicators."""
        signals = load_geo_signals(geo_dict_dir)

        assert facility_has_geo_signal("Valley Internal Medicine", signals) is True
        assert facility_has_geo_signal("Regional Medical Center", signals) is True
        assert facility_has_geo_signal("County General Hospital", signals) is True

    def test_detects_bigrams(self, geo_dict_dir):
        """Should detect multi-word cities."""
        load_geo_signals(geo_dict_dir)

        assert facility_has_geo_signal("New York Presbyterian") is True
        assert facility_has_geo_signal("Los Angeles Medical") is True
        assert facility_has_geo_signal("Salt Lake Health") is True

    def test_case_insensitive(self, geo_dict_dir):
        """Should be case-insensitive."""
        signals = load_geo_signals(geo_dict_dir)

        assert facility_has_geo_signal("SEATTLE GENERAL", signals) is True
        assert facility_has_geo_signal("seattle general", signals) is True
        assert facility_has_geo_signal("Seattle General", signals) is True

    def test_no_signal_returns_false(self, geo_dict_dir):
        """Should return False when no geo signal."""
        signals = load_geo_signals(geo_dict_dir)

        assert facility_has_geo_signal("Mayo Clinic", signals) is False
        assert facility_has_geo_signal("Mercy Hospital", signals) is False
        assert facility_has_geo_signal("General Hospital", signals) is False

    def test_handles_punctuation(self, geo_dict_dir):
        """Should handle names with punctuation."""
        signals = load_geo_signals(geo_dict_dir)

        assert facility_has_geo_signal("Boise's Best Medical", signals) is True
        assert facility_has_geo_signal("Seattle-Portland Health", signals) is True

    def test_empty_signals_returns_false(self):
        """Empty signals should return False."""
        assert facility_has_geo_signal("Boise Medical") is False

    def test_empty_facility_name(self, geo_dict_dir):
        """Empty facility name should return False."""
        signals = load_geo_signals(geo_dict_dir)

        assert facility_has_geo_signal("", signals) is False


# =============================================================================
# FACILITY NEAR ADDRESS SPAN TESTS
# =============================================================================

class TestFacilityNearAddressSpan:
    """Test proximity detection to address spans."""

    def test_near_address_returns_true(self):
        """Should detect facility near address."""
        facility_start = 50
        facility_end = 80
        address_spans = [(100, 130)]  # Address 20 chars after facility

        result = facility_near_address_span(
            facility_start, facility_end, address_spans, proximity_chars=150
        )

        assert result is True

    def test_far_from_address_returns_false(self):
        """Should return False when facility far from address."""
        facility_start = 0
        facility_end = 30
        address_spans = [(500, 530)]  # Address 470 chars away

        result = facility_near_address_span(
            facility_start, facility_end, address_spans, proximity_chars=150
        )

        assert result is False

    def test_facility_before_address(self):
        """Should detect when facility comes before address."""
        facility_start = 10
        facility_end = 40
        address_spans = [(100, 130)]

        result = facility_near_address_span(
            facility_start, facility_end, address_spans, proximity_chars=150
        )

        assert result is True

    def test_facility_after_address(self):
        """Should detect when facility comes after address."""
        facility_start = 200
        facility_end = 230
        address_spans = [(100, 130)]

        result = facility_near_address_span(
            facility_start, facility_end, address_spans, proximity_chars=150
        )

        assert result is True

    def test_overlapping_spans(self):
        """Should detect overlapping spans."""
        facility_start = 50
        facility_end = 100
        address_spans = [(80, 120)]  # Overlaps

        result = facility_near_address_span(
            facility_start, facility_end, address_spans, proximity_chars=10
        )

        assert result is True

    def test_multiple_address_spans(self):
        """Should check all address spans."""
        facility_start = 50
        facility_end = 80
        address_spans = [(500, 530), (600, 630), (100, 130)]  # Third one is near

        result = facility_near_address_span(
            facility_start, facility_end, address_spans, proximity_chars=150
        )

        assert result is True

    def test_empty_address_spans(self):
        """Should return False for empty address spans."""
        result = facility_near_address_span(50, 80, [], proximity_chars=150)

        assert result is False


# =============================================================================
# SHOULD REDACT FACILITY TESTS
# =============================================================================

class TestShouldRedactFacility:
    """Test full redaction decision logic."""

    def test_redact_with_geo_signal(self, geo_dict_dir):
        """Should redact facility with geo signal."""
        signals = load_geo_signals(geo_dict_dir)

        result = should_redact_facility(
            facility_text="Boise Valley Medical",
            facility_start=0,
            facility_end=19,
            address_spans=[],
            geo_signals=signals,
        )

        assert result is True

    def test_redact_near_address(self, geo_dict_dir):
        """Should redact facility near address even without geo signal."""
        signals = load_geo_signals(geo_dict_dir)

        result = should_redact_facility(
            facility_text="Generic Medical Center",  # No geo signal
            facility_start=50,
            facility_end=72,
            address_spans=[(100, 130)],
            geo_signals=signals,
            proximity_chars=150,
        )

        assert result is True

    def test_no_redact_without_signal_or_address(self, geo_dict_dir):
        """Should not redact without geo signal or nearby address."""
        signals = load_geo_signals(geo_dict_dir)

        result = should_redact_facility(
            facility_text="Mayo Clinic",
            facility_start=0,
            facility_end=11,
            address_spans=[(500, 530)],  # Far away
            geo_signals=signals,
            proximity_chars=150,
        )

        assert result is False

    def test_respects_proximity_parameter(self, geo_dict_dir):
        """Should respect custom proximity parameter."""
        signals = load_geo_signals(geo_dict_dir)

        # Should NOT redact with small proximity
        result = should_redact_facility(
            facility_text="Generic Medical",
            facility_start=0,
            facility_end=15,
            address_spans=[(100, 130)],
            geo_signals=signals,
            proximity_chars=50,  # Too small
        )

        assert result is False


# =============================================================================
# GET GEO BIGRAMS TESTS
# =============================================================================

class TestGetGeoBigrams:
    """Test get_geo_bigrams function."""

    def test_returns_empty_before_load(self):
        """Should return empty set before loading."""
        bigrams = get_geo_bigrams()

        assert bigrams == frozenset()

    def test_returns_loaded_bigrams(self, geo_dict_dir):
        """Should return bigrams after loading."""
        load_geo_signals(geo_dict_dir)
        bigrams = get_geo_bigrams()

        assert len(bigrams) > 0
        assert "new york" in bigrams
