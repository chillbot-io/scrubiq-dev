"""
Chief Resident - Geographic Signals Unit Tests
===============================================

Tests for geographic signal detection in facility names.
HIPAA compliance: Facilities with geographic signals that reveal
sub-state location should be redacted.
"""

import tempfile
import pytest
from pathlib import Path
from unittest.mock import patch


class TestLoadGeoSignals:
    """Tests for loading geographic signal dictionaries."""
    
    def test_load_from_directory(self):
        """Should load signals from dictionary files."""
        from chief_resident.pipeline import geo_signals
        
        # Reset cached state
        geo_signals._GEO_SIGNALS = None
        geo_signals._GEO_BIGRAMS = None
        
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create geo directory
            geo_dir = Path(tmpdir) / "geo"
            geo_dir.mkdir()
            
            # Create test files
            (geo_dir / "cities.txt").write_text("phoenix\nboise\nseattle\n")
            (geo_dir / "states.txt").write_text("arizona\nidaho\nwashington\n")
            (geo_dir / "bigrams.txt").write_text("salt lake\nlos angeles\n")
            
            signals = geo_signals.load_geo_signals(Path(tmpdir))
            
            assert "phoenix" in signals
            assert "boise" in signals
            assert "arizona" in signals
        
        # Reset for other tests
        geo_signals._GEO_SIGNALS = None
        geo_signals._GEO_BIGRAMS = None
    
    def test_missing_directory(self):
        """Should handle missing directory gracefully."""
        from chief_resident.pipeline import geo_signals
        
        # Reset cached state
        geo_signals._GEO_SIGNALS = None
        geo_signals._GEO_BIGRAMS = None
        
        signals = geo_signals.load_geo_signals(Path("/nonexistent/path"))
        
        assert signals == frozenset()
        
        # Reset
        geo_signals._GEO_SIGNALS = None
        geo_signals._GEO_BIGRAMS = None
    
    def test_skip_comments_and_empty_lines(self):
        """Should skip comments and empty lines."""
        from chief_resident.pipeline import geo_signals
        
        geo_signals._GEO_SIGNALS = None
        geo_signals._GEO_BIGRAMS = None
        
        with tempfile.TemporaryDirectory() as tmpdir:
            geo_dir = Path(tmpdir) / "geo"
            geo_dir.mkdir()
            
            (geo_dir / "test.txt").write_text("""# This is a comment
phoenix
# Another comment

boise

seattle
""")
            
            signals = geo_signals.load_geo_signals(Path(tmpdir))
            
            assert "phoenix" in signals
            assert "boise" in signals
            assert "# this is a comment" not in signals
            assert "" not in signals
        
        geo_signals._GEO_SIGNALS = None
        geo_signals._GEO_BIGRAMS = None
    
    def test_caching(self):
        """Should cache loaded signals."""
        from chief_resident.pipeline import geo_signals
        
        geo_signals._GEO_SIGNALS = None
        geo_signals._GEO_BIGRAMS = None
        
        with tempfile.TemporaryDirectory() as tmpdir:
            geo_dir = Path(tmpdir) / "geo"
            geo_dir.mkdir()
            (geo_dir / "test.txt").write_text("phoenix\n")
            
            signals1 = geo_signals.load_geo_signals(Path(tmpdir))
            signals2 = geo_signals.load_geo_signals(Path("/different/path"))
            
            # Should return cached version
            assert signals1 is signals2
        
        geo_signals._GEO_SIGNALS = None
        geo_signals._GEO_BIGRAMS = None


class TestFacilityHasGeoSignal:
    """Tests for geographic signal detection in facility names."""
    
    @pytest.fixture
    def geo_signals_set(self):
        """Create test geo signals set."""
        return frozenset([
            "phoenix", "boise", "seattle", "cleveland",
            "arizona", "idaho", "texas", "california",
            "valley", "regional", "metro",
        ])
    
    @pytest.fixture
    def geo_bigrams_set(self):
        """Create test geo bigrams set."""
        return frozenset([
            "salt lake", "los angeles", "new york",
            "san francisco", "san diego",
        ])
    
    def test_city_in_name(self, geo_signals_set):
        """Should detect city names in facility."""
        from chief_resident.pipeline import geo_signals
        
        assert geo_signals.facility_has_geo_signal(
            "Phoenix Medical Center", geo_signals_set
        )
        assert geo_signals.facility_has_geo_signal(
            "Boise Valley Hospital", geo_signals_set
        )
    
    def test_state_in_name(self, geo_signals_set):
        """Should detect state names in facility."""
        from chief_resident.pipeline import geo_signals
        
        assert geo_signals.facility_has_geo_signal(
            "Texas Health Resources", geo_signals_set
        )
        assert geo_signals.facility_has_geo_signal(
            "California Medical Group", geo_signals_set
        )
    
    def test_regional_indicator(self, geo_signals_set):
        """Should detect regional indicators."""
        from chief_resident.pipeline import geo_signals
        
        assert geo_signals.facility_has_geo_signal(
            "Valley Internal Medicine", geo_signals_set
        )
        assert geo_signals.facility_has_geo_signal(
            "Regional Medical Center", geo_signals_set
        )
        assert geo_signals.facility_has_geo_signal(
            "Metro Health Services", geo_signals_set
        )
    
    def test_no_geo_signal(self, geo_signals_set):
        """Should return False for generic facility names."""
        from chief_resident.pipeline import geo_signals
        
        assert not geo_signals.facility_has_geo_signal(
            "Mayo Clinic", geo_signals_set
        )
        assert not geo_signals.facility_has_geo_signal(
            "Johns Hopkins Hospital", geo_signals_set
        )
        assert not geo_signals.facility_has_geo_signal(
            "Internal Medicine Associates", geo_signals_set
        )
    
    def test_case_insensitive(self, geo_signals_set):
        """Should be case-insensitive."""
        from chief_resident.pipeline import geo_signals
        
        assert geo_signals.facility_has_geo_signal(
            "PHOENIX Medical Center", geo_signals_set
        )
        assert geo_signals.facility_has_geo_signal(
            "Phoenix MEDICAL CENTER", geo_signals_set
        )
        assert geo_signals.facility_has_geo_signal(
            "phoenix medical center", geo_signals_set
        )
    
    def test_bigram_detection(self):
        """Should detect bigrams like 'Salt Lake'."""
        from chief_resident.pipeline import geo_signals
        
        # Set up bigrams
        geo_signals._GEO_SIGNALS = frozenset()
        geo_signals._GEO_BIGRAMS = frozenset(["salt lake", "los angeles"])
        
        assert geo_signals.facility_has_geo_signal(
            "Salt Lake City Hospital", frozenset()
        )
        assert geo_signals.facility_has_geo_signal(
            "Los Angeles Medical", frozenset()
        )
        
        # Cleanup
        geo_signals._GEO_SIGNALS = None
        geo_signals._GEO_BIGRAMS = None
    
    def test_empty_signals(self):
        """Should return False with empty signals."""
        from chief_resident.pipeline import geo_signals
        
        geo_signals._GEO_SIGNALS = frozenset()
        geo_signals._GEO_BIGRAMS = frozenset()
        
        assert not geo_signals.facility_has_geo_signal(
            "Phoenix Medical", frozenset()
        )
        
        geo_signals._GEO_SIGNALS = None
        geo_signals._GEO_BIGRAMS = None


class TestFacilityNearAddressSpan:
    """Tests for facility proximity to address spans."""
    
    def test_facility_before_address(self):
        """Facility just before address should be near."""
        from chief_resident.pipeline.geo_signals import facility_near_address_span
        
        # Facility ends at 50, address starts at 100
        # 50 + 150 = 200 >= 100 -> near
        assert facility_near_address_span(
            facility_start=30,
            facility_end=50,
            address_spans=[(100, 120)],
            proximity_chars=150
        )
    
    def test_facility_after_address(self):
        """Facility just after address should be near."""
        from chief_resident.pipeline.geo_signals import facility_near_address_span
        
        # Facility starts at 150, address ends at 100
        # 150 - 150 = 0 <= 100 -> near
        assert facility_near_address_span(
            facility_start=150,
            facility_end=180,
            address_spans=[(80, 100)],
            proximity_chars=150
        )
    
    def test_facility_far_from_address(self):
        """Facility far from address should not be near."""
        from chief_resident.pipeline.geo_signals import facility_near_address_span
        
        # Facility ends at 50, address starts at 500
        # 50 + 150 = 200 < 500 -> not near
        assert not facility_near_address_span(
            facility_start=30,
            facility_end=50,
            address_spans=[(500, 520)],
            proximity_chars=150
        )
    
    def test_facility_overlapping_address(self):
        """Overlapping spans should be near."""
        from chief_resident.pipeline.geo_signals import facility_near_address_span
        
        assert facility_near_address_span(
            facility_start=30,
            facility_end=100,
            address_spans=[(80, 150)],
            proximity_chars=150
        )
    
    def test_multiple_addresses(self):
        """Should check against multiple address spans."""
        from chief_resident.pipeline.geo_signals import facility_near_address_span
        
        # Near the second address
        assert facility_near_address_span(
            facility_start=300,
            facility_end=350,
            address_spans=[(50, 80), (400, 450)],
            proximity_chars=150
        )
        
        # Not near any
        assert not facility_near_address_span(
            facility_start=200,
            facility_end=220,
            address_spans=[(50, 80), (500, 550)],
            proximity_chars=50
        )
    
    def test_empty_address_spans(self):
        """Empty address list should return False."""
        from chief_resident.pipeline.geo_signals import facility_near_address_span
        
        assert not facility_near_address_span(
            facility_start=30,
            facility_end=50,
            address_spans=[],
            proximity_chars=150
        )


class TestShouldRedactFacility:
    """Tests for the combined redaction decision."""
    
    @pytest.fixture
    def geo_signals_set(self):
        return frozenset(["phoenix", "boise", "valley"])
    
    def test_redact_for_geo_signal(self, geo_signals_set):
        """Should redact if geo signal in name."""
        from chief_resident.pipeline.geo_signals import should_redact_facility
        
        assert should_redact_facility(
            facility_text="Phoenix Medical",
            facility_start=0,
            facility_end=15,
            address_spans=[],
            geo_signals=geo_signals_set
        )
    
    def test_redact_for_address_proximity(self, geo_signals_set):
        """Should redact if near address span."""
        from chief_resident.pipeline.geo_signals import should_redact_facility
        
        assert should_redact_facility(
            facility_text="Generic Medical Group",  # No geo signal
            facility_start=0,
            facility_end=20,
            address_spans=[(50, 100)],
            geo_signals=geo_signals_set,
            proximity_chars=150
        )
    
    def test_no_redact_generic_isolated(self, geo_signals_set):
        """Should not redact generic facility far from addresses."""
        from chief_resident.pipeline.geo_signals import should_redact_facility
        
        assert not should_redact_facility(
            facility_text="Internal Medicine Associates",
            facility_start=0,
            facility_end=25,
            address_spans=[(500, 550)],
            geo_signals=geo_signals_set,
            proximity_chars=150
        )
    
    def test_proximity_threshold(self, geo_signals_set):
        """Custom proximity threshold should be respected."""
        from chief_resident.pipeline.geo_signals import should_redact_facility
        
        # With default 150 chars, should be near
        assert should_redact_facility(
            facility_text="Medical Group",
            facility_start=0,
            facility_end=13,
            address_spans=[(100, 120)],
            geo_signals=geo_signals_set,
            proximity_chars=150
        )
        
        # With smaller threshold, should not be near
        assert not should_redact_facility(
            facility_text="Medical Group",
            facility_start=0,
            facility_end=13,
            address_spans=[(100, 120)],
            geo_signals=geo_signals_set,
            proximity_chars=50
        )


class TestGetGeoBigrams:
    """Tests for bigram access."""
    
    def test_get_before_load(self):
        """Should return empty set if not loaded."""
        from chief_resident.pipeline import geo_signals
        
        geo_signals._GEO_BIGRAMS = None
        
        result = geo_signals.get_geo_bigrams()
        assert result == frozenset()
    
    def test_get_after_load(self):
        """Should return bigrams after load."""
        from chief_resident.pipeline import geo_signals
        
        geo_signals._GEO_BIGRAMS = frozenset(["salt lake", "los angeles"])
        
        result = geo_signals.get_geo_bigrams()
        assert "salt lake" in result
        
        geo_signals._GEO_BIGRAMS = None


class TestEdgeCases:
    """Edge case tests."""
    
    def test_empty_facility_name(self):
        """Empty facility name should return False."""
        from chief_resident.pipeline.geo_signals import facility_has_geo_signal
        
        assert not facility_has_geo_signal("", frozenset(["phoenix"]))
    
    def test_single_word_facility(self):
        """Single word facility should work."""
        from chief_resident.pipeline.geo_signals import facility_has_geo_signal
        
        assert facility_has_geo_signal("Phoenix", frozenset(["phoenix"]))
        assert not facility_has_geo_signal("Hospital", frozenset(["phoenix"]))
    
    def test_punctuation_handling(self):
        """Punctuation should be handled properly."""
        from chief_resident.pipeline.geo_signals import facility_has_geo_signal
        
        signals = frozenset(["phoenix", "st"])
        
        assert facility_has_geo_signal("Phoenix, AZ", signals)
        assert facility_has_geo_signal("St. Mary's Hospital", signals)
        assert facility_has_geo_signal("Phoenix - Medical", signals)
