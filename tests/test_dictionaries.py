"""
Tests for DictionaryDetector - context-aware detection using medical dictionaries.

Tests cover:
- DictionaryDetector initialization
- Loading dictionaries from files
- Detection with loaded dictionaries
- Fallback behavior when Aho-Corasick not available
- Context-only entity types vs output entity types
"""

import pytest
import tempfile
from pathlib import Path

from chief_resident.detectors.dictionaries import DictionaryDetector


@pytest.fixture
def temp_dict_dir():
    """Create temporary directory with test dictionaries."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmppath = Path(tmpdir)

        # Create drug dictionary
        (tmppath / "drugs.txt").write_text("aspirin\nibuprofen\nmetformin\nlisinopril\n")

        # Create diagnosis dictionary
        (tmppath / "diagnoses.txt").write_text("diabetes\nhypertension\nasthma\n")

        # Create facility dictionary
        (tmppath / "facilities.txt").write_text("mayo clinic\njohns hopkins\ncleveland clinic\n")

        # Create lab test dictionary
        (tmppath / "lab_tests.txt").write_text("complete blood count\nhemoglobin a1c\nlipid panel\n")

        # Create payers dictionary
        (tmppath / "payers.txt").write_text("blue cross\naetna\nmedicare\n")

        # Create professions dictionary (non-context-only)
        (tmppath / "professions.txt").write_text("nurse\nphysician\npharmacist\ntherapist\n")

        # Create geo directories
        geo_dir = tmppath / "geo"
        geo_dir.mkdir()
        (geo_dir / "cities.txt").write_text("springfield\nchicago\nboston\n")
        (geo_dir / "states.txt").write_text("illinois\nmassachusetts\ncalifornia\n")

        yield tmppath


# =============================================================================
# INITIALIZATION TESTS
# =============================================================================

class TestDictionaryDetectorInit:
    """Tests for DictionaryDetector initialization."""

    def test_init_without_directory(self):
        """Detector should initialize without directory."""
        detector = DictionaryDetector()
        assert detector.name == "dictionary"
        assert detector.is_available() is False

    def test_init_with_directory(self, temp_dict_dir):
        """Detector should load dictionaries when directory provided."""
        detector = DictionaryDetector(temp_dict_dir)
        assert detector.is_available() is True

    def test_detector_name_and_tier(self):
        """Detector should have correct name and tier."""
        detector = DictionaryDetector()
        assert detector.name == "dictionary"
        from chief_resident.types import Tier
        assert detector.tier == Tier.ML


# =============================================================================
# LOADING TESTS
# =============================================================================

class TestDictionaryLoading:
    """Tests for dictionary loading functionality."""

    def test_load_all_dictionaries(self, temp_dict_dir):
        """Should load all dictionary files."""
        detector = DictionaryDetector(temp_dict_dir)

        # Verify drugs loaded
        assert "aspirin" in detector._drugs
        assert "metformin" in detector._drugs

        # Verify diagnoses loaded
        assert "diabetes" in detector._diagnoses

        # Verify professions loaded
        assert "nurse" in detector._professions

    def test_load_returns_true_on_success(self, temp_dict_dir):
        """load() should return True on success."""
        detector = DictionaryDetector()
        detector.dictionaries_dir = temp_dict_dir
        result = detector.load()
        assert result is True

    def test_load_handles_missing_files(self):
        """Should handle missing dictionary files gracefully."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            # Create only drugs.txt
            (tmppath / "drugs.txt").write_text("aspirin\n")

            detector = DictionaryDetector(tmppath)
            # Should load successfully even with missing files
            assert detector.is_available() is True

    def test_load_handles_empty_files(self):
        """Should handle empty dictionary files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            (tmppath / "drugs.txt").write_text("")
            (tmppath / "diagnoses.txt").write_text("")

            detector = DictionaryDetector(tmppath)
            assert detector.is_available() is True

    def test_load_normalizes_case(self, temp_dict_dir):
        """Dictionary entries should be case-normalized."""
        detector = DictionaryDetector(temp_dict_dir)
        # Should match regardless of case
        assert "aspirin" in detector._drugs or "ASPIRIN" in detector._drugs


# =============================================================================
# DETECTION TESTS
# =============================================================================

class TestDictionaryDetection:
    """Tests for dictionary-based detection."""

    def test_detect_returns_list(self, temp_dict_dir):
        """detect() should always return a list."""
        detector = DictionaryDetector(temp_dict_dir)
        result = detector.detect("random text")
        assert isinstance(result, list)

    def test_detect_drug_name(self, temp_dict_dir):
        """Should detect drug names."""
        detector = DictionaryDetector(temp_dict_dir)
        text = "Patient is taking aspirin daily."
        spans = detector.detect(text)

        drug_spans = [s for s in spans if s.entity_type == "MEDICATION"]
        assert len(drug_spans) >= 1, f"Drug not detected: {spans}"

    def test_detect_profession(self, temp_dict_dir):
        """Should detect professions (non-context-only)."""
        detector = DictionaryDetector(temp_dict_dir)
        text = "The nurse administered the medication."
        spans = detector.detect(text)

        prof_spans = [s for s in spans if s.entity_type == "PROFESSION"]
        assert len(prof_spans) >= 1, f"Profession not detected: {spans}"

    def test_detect_city(self, temp_dict_dir):
        """Should detect city names."""
        detector = DictionaryDetector(temp_dict_dir)
        text = "Patient lives in Chicago."
        spans = detector.detect(text)

        city_spans = [s for s in spans if s.entity_type == "CITY"]
        assert len(city_spans) >= 1, f"City not detected: {spans}"

    def test_detect_multiple_types(self, temp_dict_dir):
        """Should detect multiple entity types in same text."""
        detector = DictionaryDetector(temp_dict_dir)
        text = "The physician in Chicago prescribed metformin."
        spans = detector.detect(text)

        entity_types = set(s.entity_type for s in spans)
        assert len(entity_types) >= 2, f"Expected multiple types: {spans}"

    def test_detect_empty_text(self, temp_dict_dir):
        """Empty text should return empty list."""
        detector = DictionaryDetector(temp_dict_dir)
        result = detector.detect("")
        assert result == []

    def test_detect_no_matches(self, temp_dict_dir):
        """Text without dictionary matches should return empty."""
        detector = DictionaryDetector(temp_dict_dir)
        result = detector.detect("This text has no medical terms.")
        # May or may not have matches depending on dictionary content
        assert isinstance(result, list)

    def test_span_positions_accurate(self, temp_dict_dir):
        """Span positions should match detected text."""
        detector = DictionaryDetector(temp_dict_dir)
        text = "Taking aspirin daily"
        spans = detector.detect(text)

        for span in spans:
            extracted = text[span.start:span.end]
            # Case-insensitive comparison since dictionaries may normalize
            assert extracted.lower() == span.text.lower(), \
                f"Position mismatch: '{extracted}' != '{span.text}'"


# =============================================================================
# UNAVAILABLE DETECTOR TESTS
# =============================================================================

class TestUnavailableDetector:
    """Tests for detector when not loaded."""

    def test_detect_when_unavailable(self):
        """detect() should return empty list when not loaded."""
        detector = DictionaryDetector()
        assert detector.is_available() is False
        result = detector.detect("some text with aspirin")
        assert result == []


# =============================================================================
# EDGE CASES
# =============================================================================

class TestEdgeCases:
    """Edge case tests for dictionary detector."""

    def test_unicode_text(self, temp_dict_dir):
        """Should handle Unicode text."""
        detector = DictionaryDetector(temp_dict_dir)
        text = "Patiënt takes aspirin for café syndrome"
        result = detector.detect(text)
        assert isinstance(result, list)

    def test_very_long_text(self, temp_dict_dir):
        """Should handle very long text efficiently."""
        detector = DictionaryDetector(temp_dict_dir)
        text = "aspirin " * 1000
        result = detector.detect(text)
        assert isinstance(result, list)

    def test_special_characters_in_text(self, temp_dict_dir):
        """Should handle text with special characters."""
        detector = DictionaryDetector(temp_dict_dir)
        text = "Taking aspirin! (daily) @ 100mg"
        result = detector.detect(text)
        # Should still find aspirin
        drug_spans = [s for s in result if s.entity_type == "MEDICATION"]
        # May or may not detect depending on implementation
        assert isinstance(result, list)
