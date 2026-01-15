"""
Tests for pipeline/geo_signals.py - Geographic signal detection.

Tests cover:
- Loading geo signals from files
- Getting cached bigrams
- Facility geo signal detection
- Facility proximity to address spans
- Full redaction decision logic
"""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
import tempfile
import os

from chief_resident.pipeline.geo_signals import (
    load_geo_signals,
    get_geo_bigrams,
    facility_has_geo_signal,
    facility_near_address_span,
    should_redact_facility,
)


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def temp_geo_dir():
    """Create a temporary directory with geo signal files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        geo_dir = Path(tmpdir) / "geo"
        geo_dir.mkdir()

        # Create us_cities.txt
        cities = geo_dir / "us_cities.txt"
        cities.write_text("""# US Cities
boise
phoenix
cleveland
seattle
portland
""")

        # Create us_states.txt
        states = geo_dir / "us_states.txt"
        states.write_text("""# US States
california
texas
florida
""")

        # Create bigrams and trigrams (cities with spaces)
        bigrams = geo_dir / "us_cities_multi.txt"
        bigrams.write_text("""# Multi-word cities
new york
los angeles
salt lake
san francisco
salt lake city
palm beach gardens
""")

        yield Path(tmpdir)


@pytest.fixture(autouse=True)
def reset_geo_cache():
    """Reset the global geo signal cache before each test."""
    import chief_resident.pipeline.geo_signals as geo_module
    geo_module._GEO_SIGNALS = None
    geo_module._GEO_BIGRAMS = None
    yield
    # Reset after test too
    geo_module._GEO_SIGNALS = None
    geo_module._GEO_BIGRAMS = None


# =============================================================================
# LOAD GEO SIGNALS TESTS
# =============================================================================

class TestLoadGeoSignals:
    """Tests for load_geo_signals function."""

    def test_loads_signals_from_directory(self, temp_geo_dir):
        """Should load signals from geo directory."""
        signals = load_geo_signals(temp_geo_dir)

        assert isinstance(signals, frozenset)
        assert "boise" in signals
        assert "phoenix" in signals
        assert "california" in signals

    def test_loads_bigrams_separately(self, temp_geo_dir):
        """Should load multi-word entries as bigrams."""
        load_geo_signals(temp_geo_dir)
        bigrams = get_geo_bigrams()

        assert "new york" in bigrams
        assert "los angeles" in bigrams
        assert "salt lake" in bigrams

    def test_skips_comments(self, temp_geo_dir):
        """Should skip comment lines starting with #."""
        signals = load_geo_signals(temp_geo_dir)

        # Comments should not be in signals
        assert "# US Cities" not in signals
        assert "#" not in signals

    def test_skips_empty_lines(self, temp_geo_dir):
        """Should skip empty lines."""
        signals = load_geo_signals(temp_geo_dir)

        assert "" not in signals

    def test_returns_empty_when_dir_not_found(self, temp_geo_dir):
        """Should return empty set when geo dir doesn't exist."""
        nonexistent = temp_geo_dir / "nonexistent"

        signals = load_geo_signals(nonexistent)

        assert signals == frozenset()

    def test_caches_results(self, temp_geo_dir):
        """Should cache results on subsequent calls."""
        signals1 = load_geo_signals(temp_geo_dir)
        signals2 = load_geo_signals(temp_geo_dir)

        # Should be the exact same object (cached)
        assert signals1 is signals2

    def test_handles_file_read_error(self, temp_geo_dir):
        """Should handle file read errors gracefully."""
        # Create a directory where we expect a file (will cause error)
        bad_file = temp_geo_dir / "geo" / "bad.txt"
        bad_file.mkdir()  # Directory, not file - will cause read error

        # Should not raise, should skip the bad file
        signals = load_geo_signals(temp_geo_dir)

        # Should still load other files
        assert "boise" in signals


# =============================================================================
# GET GEO BIGRAMS TESTS
# =============================================================================

class TestGetGeoBigrams:
    """Tests for get_geo_bigrams function."""

    def test_returns_empty_before_load(self):
        """Should return empty frozenset if signals not loaded."""
        bigrams = get_geo_bigrams()

        assert bigrams == frozenset()

    def test_returns_bigrams_after_load(self, temp_geo_dir):
        """Should return bigrams after loading signals."""
        load_geo_signals(temp_geo_dir)
        bigrams = get_geo_bigrams()

        assert "new york" in bigrams
        assert "los angeles" in bigrams


# =============================================================================
# FACILITY HAS GEO SIGNAL TESTS
# =============================================================================

class TestFacilityHasGeoSignal:
    """Tests for facility_has_geo_signal function."""

    def test_detects_city_in_facility_name(self, temp_geo_dir):
        """Should detect city name in facility."""
        signals = load_geo_signals(temp_geo_dir)

        assert facility_has_geo_signal("Boise Valley Medical Center", signals) is True
        assert facility_has_geo_signal("Phoenix Internal Medicine", signals) is True

    def test_detects_state_in_facility_name(self, temp_geo_dir):
        """Should detect state name in facility."""
        signals = load_geo_signals(temp_geo_dir)

        assert facility_has_geo_signal("California Medical Group", signals) is True
        assert facility_has_geo_signal("Texas Health Associates", signals) is True

    def test_no_match_for_generic_facility(self, temp_geo_dir):
        """Should not match generic facility names."""
        signals = load_geo_signals(temp_geo_dir)

        assert facility_has_geo_signal("Mayo Clinic", signals) is False
        assert facility_has_geo_signal("Internal Medicine Associates", signals) is False

    def test_case_insensitive(self, temp_geo_dir):
        """Should match regardless of case."""
        signals = load_geo_signals(temp_geo_dir)

        assert facility_has_geo_signal("BOISE MEDICAL", signals) is True
        assert facility_has_geo_signal("boise medical", signals) is True
        assert facility_has_geo_signal("Boise Medical", signals) is True

    def test_detects_bigram_cities(self, temp_geo_dir):
        """Should detect multi-word city names."""
        load_geo_signals(temp_geo_dir)

        assert facility_has_geo_signal("New York Medical Center") is True
        assert facility_has_geo_signal("Los Angeles Health") is True
        assert facility_has_geo_signal("Salt Lake Clinic") is True

    def test_detects_trigram_cities(self, temp_geo_dir):
        """Should detect three-word city names like Salt Lake City."""
        load_geo_signals(temp_geo_dir)

        # Salt Lake City also matches "Salt Lake" bigram first
        assert facility_has_geo_signal("Salt Lake City Hospital") is True

        # Palm Beach Gardens is a trigram with no matching bigram substrings
        # (neither "palm beach" nor "beach gardens" is in our bigrams)
        # This ensures the trigram code path (lines 158-162) is exercised
        assert facility_has_geo_signal("Palm Beach Gardens Medical") is True
        assert facility_has_geo_signal("The Palm Beach Gardens Clinic") is True

    def test_returns_false_when_no_signals_loaded(self):
        """Should return False when no signals are loaded."""
        result = facility_has_geo_signal("Boise Medical")

        assert result is False

    def test_handles_punctuation(self, temp_geo_dir):
        """Should handle punctuation in facility names."""
        signals = load_geo_signals(temp_geo_dir)

        assert facility_has_geo_signal("Boise-Valley Medical", signals) is True
        assert facility_has_geo_signal("Boise, Valley Medical", signals) is True

    def test_handles_empty_string(self, temp_geo_dir):
        """Should handle empty facility name."""
        signals = load_geo_signals(temp_geo_dir)

        assert facility_has_geo_signal("", signals) is False


# =============================================================================
# FACILITY NEAR ADDRESS SPAN TESTS
# =============================================================================

class TestFacilityNearAddressSpan:
    """Tests for facility_near_address_span function."""

    def test_detects_adjacent_spans(self):
        """Should detect facility immediately before address."""
        # Facility ends at 50, address starts at 55
        result = facility_near_address_span(
            facility_start=30,
            facility_end=50,
            address_spans=[(55, 80)],
            proximity_chars=150
        )

        assert result is True

    def test_detects_address_before_facility(self):
        """Should detect address before facility."""
        # Address ends at 30, facility starts at 50
        result = facility_near_address_span(
            facility_start=50,
            facility_end=70,
            address_spans=[(10, 30)],
            proximity_chars=150
        )

        assert result is True

    def test_no_match_when_far_apart(self):
        """Should not match when spans are far apart."""
        # Facility ends at 50, address starts at 300
        result = facility_near_address_span(
            facility_start=30,
            facility_end=50,
            address_spans=[(300, 350)],
            proximity_chars=150
        )

        assert result is False

    def test_empty_address_spans(self):
        """Should return False for empty address spans."""
        result = facility_near_address_span(
            facility_start=30,
            facility_end=50,
            address_spans=[],
            proximity_chars=150
        )

        assert result is False

    def test_custom_proximity(self):
        """Should respect custom proximity threshold."""
        # Distance is 55-50 = 5 chars
        result_small = facility_near_address_span(
            facility_start=30,
            facility_end=50,
            address_spans=[(55, 80)],
            proximity_chars=3  # Too small
        )

        result_large = facility_near_address_span(
            facility_start=30,
            facility_end=50,
            address_spans=[(55, 80)],
            proximity_chars=10  # Large enough
        )

        assert result_small is False
        assert result_large is True

    def test_multiple_address_spans(self):
        """Should check against all address spans."""
        result = facility_near_address_span(
            facility_start=100,
            facility_end=120,
            address_spans=[(10, 30), (200, 230), (125, 150)],  # Last one is close
            proximity_chars=10
        )

        assert result is True


# =============================================================================
# SHOULD REDACT FACILITY TESTS
# =============================================================================

class TestShouldRedactFacility:
    """Tests for should_redact_facility function."""

    def test_redacts_facility_with_geo_signal(self, temp_geo_dir):
        """Should redact facility with geographic signal."""
        signals = load_geo_signals(temp_geo_dir)

        result = should_redact_facility(
            facility_text="Boise Valley Medical",
            facility_start=0,
            facility_end=20,
            address_spans=[],
            geo_signals=signals
        )

        assert result is True

    def test_redacts_facility_near_address(self, temp_geo_dir):
        """Should redact generic facility near address."""
        signals = load_geo_signals(temp_geo_dir)

        result = should_redact_facility(
            facility_text="Internal Medicine Associates",  # No geo signal
            facility_start=0,
            facility_end=28,
            address_spans=[(30, 60)],  # Close address
            geo_signals=signals
        )

        assert result is True

    def test_no_redaction_generic_no_address(self, temp_geo_dir):
        """Should not redact generic facility without nearby address."""
        signals = load_geo_signals(temp_geo_dir)

        result = should_redact_facility(
            facility_text="Mayo Clinic",  # No geo signal
            facility_start=0,
            facility_end=11,
            address_spans=[],  # No addresses
            geo_signals=signals
        )

        assert result is False

    def test_no_redaction_far_from_address(self, temp_geo_dir):
        """Should not redact when facility is far from address."""
        signals = load_geo_signals(temp_geo_dir)

        result = should_redact_facility(
            facility_text="Internal Medicine Associates",
            facility_start=0,
            facility_end=28,
            address_spans=[(500, 550)],  # Far address
            geo_signals=signals,
            proximity_chars=100
        )

        assert result is False

    def test_uses_cached_signals_when_none_provided(self, temp_geo_dir):
        """Should use cached signals when not explicitly provided."""
        # Load signals to cache
        load_geo_signals(temp_geo_dir)

        # Call without passing signals
        result = should_redact_facility(
            facility_text="Boise Medical Center",
            facility_start=0,
            facility_end=20,
            address_spans=[],
            geo_signals=None  # Use cached
        )

        assert result is True


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestGeoSignalsIntegration:
    """Integration tests for geo signals module."""

    def test_full_workflow(self, temp_geo_dir):
        """Test complete workflow from loading to detection."""
        # Load signals
        signals = load_geo_signals(temp_geo_dir)

        # Test various facilities
        facilities = [
            ("Boise Valley Medical Center", True),  # City match
            ("California Health System", True),     # State match
            ("New York Presbyterian", True),        # Bigram match
            ("Mayo Clinic", False),                 # Generic
            ("Cleveland Clinic", True),             # City match
        ]

        for facility, expected in facilities:
            result = facility_has_geo_signal(facility, signals)
            assert result == expected, f"Expected {expected} for '{facility}', got {result}"

    def test_realistic_clinical_scenario(self, temp_geo_dir):
        """Test with realistic clinical document structure."""
        signals = load_geo_signals(temp_geo_dir)

        # Simulate extracted entities from a clinical note
        facilities = [
            ("Boise Regional Medical Center", 10, 38),
            ("Internal Medicine Associates", 100, 128),
            ("Phoenix Cardiology", 200, 218),
        ]

        # Address near "Internal Medicine Associates"
        address_spans = [(130, 160)]

        results = []
        for name, start, end in facilities:
            should_redact = should_redact_facility(
                name, start, end, address_spans, signals
            )
            results.append((name, should_redact))

        # Boise Regional: Yes (geo signal)
        # Internal Medicine: Yes (near address)
        # Phoenix Cardiology: Yes (geo signal)
        assert results[0][1] is True, "Boise should be redacted"
        assert results[1][1] is True, "Internal Medicine should be redacted (near address)"
        assert results[2][1] is True, "Phoenix should be redacted"
