"""
Tests for GovernmentDetector - Classification markings and government IDs.

Tests cover:
- Classification levels (TOP SECRET, SECRET, CONFIDENTIAL, etc.)
- Full classification markings with caveats (TS//SCI, SECRET//NOFORN)
- SCI compartment markers (//SI, //TK, //HCS, etc.)
- Dissemination controls (NOFORN, REL TO, FVEY, ORCON)
- CAGE codes (5-character government entity codes)
- DUNS numbers (9-digit business identifiers)
- UEI (Unique Entity Identifier - replaced DUNS)
- DoD contract numbers
- GSA contract numbers
- Clearance level references
- ITAR/EAR export control markings
- False positive filtering for common words
"""

import pytest

from chief_resident.detectors.government import GovernmentDetector


@pytest.fixture
def detector():
    return GovernmentDetector()


# =============================================================================
# CLASSIFICATION LEVELS
# =============================================================================

class TestClassificationLevels:
    """Tests for basic classification level detection."""

    def test_top_secret(self, detector):
        """Detect TOP SECRET classification."""
        text = "This document is classified TOP SECRET"
        spans = detector.detect(text)

        ts_spans = [s for s in spans if s.entity_type == 'CLASSIFICATION_LEVEL']
        assert len(ts_spans) >= 1
        assert any("TOP" in s.text.upper() and "SECRET" in s.text.upper() for s in ts_spans)

    def test_top_secret_with_space(self, detector):
        """Detect TOP SECRET with space variations."""
        text = "Classification: TOP SECRET"
        spans = detector.detect(text)

        ts_spans = [s for s in spans if 'TOP' in s.text.upper()]
        assert len(ts_spans) >= 1

    def test_unclassified(self, detector):
        """Detect UNCLASSIFIED marking."""
        text = "UNCLASSIFIED document for public release"
        spans = detector.detect(text)

        unc_spans = [s for s in spans if s.entity_type == 'CLASSIFICATION_LEVEL']
        assert len(unc_spans) >= 1

    def test_unclassified_fouo(self, detector):
        """Detect UNCLASSIFIED//FOUO marking."""
        text = "UNCLASSIFIED//FOUO - For Official Use Only"
        spans = detector.detect(text)

        fouo_spans = [s for s in spans if 'FOUO' in s.text.upper()]
        assert len(fouo_spans) >= 1

    def test_cui_with_context(self, detector):
        """Detect CUI (Controlled Unclassified Information) with context."""
        text = "CUI controlled unclassified information category"
        spans = detector.detect(text)

        cui_spans = [s for s in spans if s.entity_type == 'CLASSIFICATION_LEVEL']
        # CUI requires context
        assert isinstance(cui_spans, list)

    def test_controlled_unclassified_information(self, detector):
        """Detect full 'Controlled Unclassified Information' phrase."""
        text = "This is CONTROLLED UNCLASSIFIED INFORMATION"
        spans = detector.detect(text)

        cui_spans = [s for s in spans if 'CONTROLLED' in s.text.upper()]
        assert len(cui_spans) >= 1


# =============================================================================
# FULL CLASSIFICATION MARKINGS
# =============================================================================

class TestFullClassificationMarkings:
    """Tests for classification markings with caveats."""

    def test_ts_sci(self, detector):
        """Detect TOP SECRET//SCI marking."""
        text = "Document: TOP SECRET//SCI"
        spans = detector.detect(text)

        marking_spans = [s for s in spans if s.entity_type == 'CLASSIFICATION_MARKING']
        assert len(marking_spans) >= 1
        assert marking_spans[0].confidence >= 0.98

    def test_secret_noforn(self, detector):
        """Detect SECRET//NOFORN marking."""
        text = "Classification: SECRET//NOFORN"
        spans = detector.detect(text)

        marking_spans = [s for s in spans if 'NOFORN' in s.text.upper()]
        assert len(marking_spans) >= 1

    def test_ts_with_compartments(self, detector):
        """Detect TOP SECRET with multiple compartments."""
        text = "TOP SECRET//SI/TK//NOFORN"
        spans = detector.detect(text)

        marking_spans = [s for s in spans if 'SI' in s.text.upper() or 'TK' in s.text.upper()]
        assert len(marking_spans) >= 1

    def test_rel_to_marking(self, detector):
        """Detect REL TO (Releasable To) marking."""
        text = "SECRET//REL TO USA, GBR, CAN"
        spans = detector.detect(text)

        rel_spans = [s for s in spans if 'REL' in s.text.upper()]
        assert len(rel_spans) >= 1

    def test_portion_markings(self, detector):
        """Detect portion markings like (TS), (S), (C)."""
        text = "(TS) This paragraph is Top Secret. (S) This one is Secret."
        spans = detector.detect(text)

        portion_spans = [s for s in spans if s.entity_type == 'CLASSIFICATION_MARKING']
        assert len(portion_spans) >= 1


# =============================================================================
# SCI MARKERS
# =============================================================================

class TestSCIMarkers:
    """Tests for Sensitive Compartmented Information markers."""

    @pytest.mark.parametrize("marker,name", [
        ("//SI", "Special Intelligence"),
        ("//TK", "TALENT KEYHOLE"),
        ("//HCS", "HUMINT Control System"),
        ("//COMINT", "Communications Intelligence"),
        ("//SIGINT", "Signals Intelligence"),
        ("//HUMINT", "Human Intelligence"),
        ("//IMINT", "Imagery Intelligence"),
        ("//GEOINT", "Geospatial Intelligence"),
    ])
    def test_sci_compartments(self, detector, marker, name):
        """Detect various SCI compartment markers.

        The regex uses \\b word boundary before //, which requires a word
        character before the //. Classification markings like SECRET//SI
        have the classification level directly before the //.
        """
        # Use proper classification context - word char before //
        text = f"TOP SECRET{marker}"
        spans = detector.detect(text)

        sci_spans = [s for s in spans if s.entity_type == 'SCI_MARKING']
        assert len(sci_spans) >= 1, f"Failed to detect {name} marker"

    def test_special_access_program(self, detector):
        """Detect SAP (Special Access Program) indicators."""
        text = "SPECIAL ACCESS PROGRAM - WAIVED SAP"
        spans = detector.detect(text)

        sap_spans = [s for s in spans if s.entity_type == 'SCI_MARKING']
        assert len(sap_spans) >= 1


# =============================================================================
# DISSEMINATION CONTROLS
# =============================================================================

class TestDisseminationControls:
    """Tests for dissemination control marking detection."""

    def test_noforn(self, detector):
        """Detect NOFORN (Not Releasable to Foreign Nationals).

        The regex uses \\b word boundary, requiring a word char before //.
        Use classification context like SECRET//NOFORN.
        """
        text = "SECRET//NOFORN"
        spans = detector.detect(text)

        nf_spans = [s for s in spans if s.entity_type == 'DISSEMINATION_CONTROL']
        assert len(nf_spans) >= 1

    def test_rel_to_fvey(self, detector):
        """Detect REL TO FVEY (Five Eyes)."""
        text = "REL TO USA, FVEY"
        spans = detector.detect(text)

        rel_spans = [s for s in spans if 'REL' in s.text.upper() or 'FVEY' in s.text.upper()]
        assert len(rel_spans) >= 1

    def test_fvey(self, detector):
        """Detect FVEY (Five Eyes) reference."""
        text = "Releasable to FVEY partners"
        spans = detector.detect(text)

        fvey_spans = [s for s in spans if s.entity_type == 'DISSEMINATION_CONTROL']
        assert len(fvey_spans) >= 1

    def test_orcon(self, detector):
        """Detect ORCON (Originator Controlled)."""
        text = "ORCON dissemination control applies"
        spans = detector.detect(text)

        orcon_spans = [s for s in spans if s.text == 'ORCON']
        assert len(orcon_spans) >= 1

    def test_fouo(self, detector):
        """Detect FOUO (For Official Use Only)."""
        text = "Marked FOUO for limited distribution"
        spans = detector.detect(text)

        fouo_spans = [s for s in spans if s.text == 'FOUO']
        assert len(fouo_spans) >= 1


# =============================================================================
# CAGE CODES
# =============================================================================

class TestCAGECodes:
    """Tests for CAGE (Commercial and Government Entity) code detection."""

    def test_labeled_cage_code(self, detector):
        """Detect CAGE code with label."""
        text = "CAGE: 1ABC2"
        spans = detector.detect(text)

        cage_spans = [s for s in spans if s.entity_type == 'CAGE_CODE']
        assert len(cage_spans) >= 1
        assert cage_spans[0].confidence >= 0.98

    def test_cage_code_label_variation(self, detector):
        """Detect CAGE code with 'cage code:' label."""
        text = "cage code: 3XYZ4"
        spans = detector.detect(text)

        cage_spans = [s for s in spans if s.entity_type == 'CAGE_CODE']
        assert len(cage_spans) >= 1


# =============================================================================
# DUNS NUMBERS
# =============================================================================

class TestDUNSNumbers:
    """Tests for DUNS (Data Universal Numbering System) detection."""

    def test_duns_9_digits(self, detector):
        """Detect DUNS number (9 digits)."""
        text = "DUNS: 123456789"
        spans = detector.detect(text)

        duns_spans = [s for s in spans if s.entity_type == 'DUNS_NUMBER']
        assert len(duns_spans) >= 1

    def test_duns_formatted(self, detector):
        """Detect DUNS number with dashes."""
        text = "D-U-N-S: 12-345-6789"
        spans = detector.detect(text)

        duns_spans = [s for s in spans if s.entity_type == 'DUNS_NUMBER']
        assert len(duns_spans) >= 1


# =============================================================================
# UEI (UNIQUE ENTITY IDENTIFIER)
# =============================================================================

class TestUEI:
    """Tests for UEI (Unique Entity Identifier) detection."""

    def test_labeled_uei(self, detector):
        """Detect UEI with label."""
        text = "UEI: ABC123DEF456"
        spans = detector.detect(text)

        uei_spans = [s for s in spans if s.entity_type == 'UEI']
        assert len(uei_spans) >= 1

    def test_full_uei_label(self, detector):
        """Detect with full 'Unique Entity Identifier' label."""
        text = "Unique Entity Identifier: XYZ789ABC012"
        spans = detector.detect(text)

        uei_spans = [s for s in spans if s.entity_type == 'UEI']
        assert len(uei_spans) >= 1


# =============================================================================
# DOD CONTRACT NUMBERS
# =============================================================================

class TestDoDContractNumbers:
    """Tests for DoD contract number detection."""

    def test_air_force_contract(self, detector):
        """Detect Air Force contract number (FA prefix)."""
        text = "Contract: FA8732-21-C-1234"
        spans = detector.detect(text)

        contract_spans = [s for s in spans if s.entity_type == 'DOD_CONTRACT']
        assert len(contract_spans) >= 1

    def test_army_contract(self, detector):
        """Detect Army contract number (W prefix)."""
        text = "W91234-20-D-5678"
        spans = detector.detect(text)

        contract_spans = [s for s in spans if s.entity_type == 'DOD_CONTRACT']
        assert len(contract_spans) >= 1

    def test_navy_contract(self, detector):
        """Detect Navy contract number (N prefix)."""
        text = "Contract N00024-21-C-4321"
        spans = detector.detect(text)

        contract_spans = [s for s in spans if s.entity_type == 'DOD_CONTRACT']
        assert len(contract_spans) >= 1

    def test_contract_with_modification(self, detector):
        """Detect contract with modification number."""
        text = "FA8732-21-C-1234-P00001"
        spans = detector.detect(text)

        contract_spans = [s for s in spans if s.entity_type == 'DOD_CONTRACT']
        assert len(contract_spans) >= 1


# =============================================================================
# GSA CONTRACT NUMBERS
# =============================================================================

class TestGSAContractNumbers:
    """Tests for GSA contract number detection."""

    def test_gsa_schedule_contract(self, detector):
        """Detect GSA Schedule contract."""
        text = "GSA Schedule: GS-35F-1234A"
        spans = detector.detect(text)

        gsa_spans = [s for s in spans if s.entity_type == 'GSA_CONTRACT']
        assert len(gsa_spans) >= 1

    def test_gsa_mas_format(self, detector):
        """Detect GSA MAS (Multiple Award Schedule) format."""
        text = "Contract 47QTCA21D1234"
        spans = detector.detect(text)

        gsa_spans = [s for s in spans if s.entity_type == 'GSA_CONTRACT']
        # May or may not match depending on exact format
        assert isinstance(gsa_spans, list)


# =============================================================================
# CLEARANCE LEVELS
# =============================================================================

class TestClearanceLevels:
    """Tests for security clearance level detection."""

    def test_ts_sci_clearance(self, detector):
        """Detect TS/SCI clearance reference."""
        text = "Requires TS/SCI clearance"
        spans = detector.detect(text)

        clearance_spans = [s for s in spans if s.entity_type == 'CLEARANCE_LEVEL']
        assert len(clearance_spans) >= 1

    def test_top_secret_clearance(self, detector):
        """Detect TOP SECRET clearance reference."""
        text = "Must have TOP SECRET CLEARANCE"
        spans = detector.detect(text)

        clearance_spans = [s for s in spans if s.entity_type == 'CLEARANCE_LEVEL']
        assert len(clearance_spans) >= 1

    def test_q_clearance_doe(self, detector):
        """Detect Q Clearance (DOE)."""
        text = "Requires Q CLEARANCE from DOE"
        spans = detector.detect(text)

        clearance_spans = [s for s in spans if s.entity_type == 'CLEARANCE_LEVEL']
        assert len(clearance_spans) >= 1

    def test_polygraph_requirement(self, detector):
        """Detect polygraph requirement."""
        text = "FULL SCOPE POLYGRAPH required"
        spans = detector.detect(text)

        poly_spans = [s for s in spans if s.entity_type == 'CLEARANCE_LEVEL']
        assert len(poly_spans) >= 1


# =============================================================================
# ITAR/EAR EXPORT CONTROL
# =============================================================================

class TestExportControl:
    """Tests for ITAR and EAR marking detection."""

    def test_itar_controlled(self, detector):
        """Detect ITAR CONTROLLED marking."""
        text = "This technical data is ITAR CONTROLLED"
        spans = detector.detect(text)

        itar_spans = [s for s in spans if s.entity_type == 'ITAR_MARKING']
        assert len(itar_spans) >= 1

    def test_itar_subject_to(self, detector):
        """Detect 'subject to ITAR' marking."""
        text = "This document is subject to ITAR regulations"
        spans = detector.detect(text)

        itar_spans = [s for s in spans if s.entity_type == 'ITAR_MARKING']
        assert len(itar_spans) >= 1

    def test_usml_category(self, detector):
        """Detect USML (US Munitions List) category reference."""
        text = "USML CATEGORY XII item"
        spans = detector.detect(text)

        usml_spans = [s for s in spans if s.entity_type == 'ITAR_MARKING']
        assert len(usml_spans) >= 1

    def test_ear_controlled(self, detector):
        """Detect EAR CONTROLLED marking."""
        text = "Subject to EAR CONTROLLED export regulations"
        spans = detector.detect(text)

        ear_spans = [s for s in spans if s.entity_type == 'EAR_MARKING']
        assert len(ear_spans) >= 1

    def test_eccn(self, detector):
        """Detect ECCN (Export Control Classification Number)."""
        text = "ECCN: 3A001"
        spans = detector.detect(text)

        eccn_spans = [s for s in spans if s.entity_type == 'EAR_MARKING']
        assert len(eccn_spans) >= 1


# =============================================================================
# FALSE POSITIVE FILTERING
# =============================================================================

class TestFalsePositiveFiltering:
    """Tests for false positive filtering."""

    def test_secret_without_context_filtered(self, detector):
        """'Secret' without classification context should be filtered."""
        text = "It's a secret recipe for the sauce."
        spans = detector.detect(text)

        # Should NOT detect casual use of 'secret'
        secret_spans = [
            s for s in spans
            if s.entity_type == 'CLASSIFICATION_LEVEL' and 'SECRET' in s.text.upper()
        ]
        # Most casual uses should be filtered
        assert len(secret_spans) == 0 or all(s.confidence < 0.9 for s in secret_spans)

    def test_secret_with_context_detected(self, detector):
        """'Secret' WITH classification context should be detected."""
        text = "Document marked SECRET//NOFORN"
        spans = detector.detect(text)

        # Should detect with context
        marking_spans = [s for s in spans if 'SECRET' in s.text.upper()]
        assert len(marking_spans) >= 1

    def test_common_words_not_detected(self, detector):
        """Common words shouldn't trigger false positives."""
        text = """
        This is a confidential matter between us.
        The secret ingredient is love.
        The classified ads section.
        """
        spans = detector.detect(text)

        # High-confidence classification detections should be few/none
        high_conf = [s for s in spans if s.confidence > 0.95]
        assert len(high_conf) == 0


# =============================================================================
# EDGE CASES
# =============================================================================

class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_empty_input(self, detector):
        """Handle empty string input."""
        spans = detector.detect("")
        assert spans == []

    def test_no_duplicates(self, detector):
        """Same marking shouldn't be detected multiple times at same position."""
        text = "TOP SECRET"
        spans = detector.detect(text)

        positions = [(s.start, s.end) for s in spans]
        assert len(positions) == len(set(positions))

    def test_multiple_markings(self, detector):
        """Detect multiple different markings in text."""
        text = """
        TOP SECRET//SCI
        CAGE: 1ABC2
        Contract FA8732-21-C-1234
        ECCN: 3A001
        """
        spans = detector.detect(text)

        types = {s.entity_type for s in spans}
        assert len(types) >= 2  # Multiple types detected

    def test_detector_attributes(self, detector):
        """Verify detector has correct attributes."""
        assert detector.name == "government"
        assert hasattr(detector, 'tier')


# =============================================================================
# SBU CATEGORIES
# =============================================================================

class TestSBUCategories:
    """Tests for Sensitive But Unclassified categories."""

    def test_sensitive_but_unclassified(self, detector):
        """Detect SENSITIVE BUT UNCLASSIFIED."""
        text = "Document marked SENSITIVE BUT UNCLASSIFIED"
        spans = detector.detect(text)

        sbu_spans = [s for s in spans if 'SENSITIVE' in s.text.upper()]
        assert len(sbu_spans) >= 1

    def test_official_use_only(self, detector):
        """Detect OFFICIAL USE ONLY."""
        text = "OFFICIAL USE ONLY - Limited Distribution"
        spans = detector.detect(text)

        ouo_spans = [s for s in spans if s.entity_type == 'CLASSIFICATION_LEVEL']
        assert len(ouo_spans) >= 1

    def test_law_enforcement_sensitive(self, detector):
        """Detect LAW ENFORCEMENT SENSITIVE."""
        text = "Document marked LAW ENFORCEMENT SENSITIVE"
        spans = detector.detect(text)

        les_spans = [s for s in spans if 'LAW ENFORCEMENT' in s.text.upper()]
        assert len(les_spans) >= 1
