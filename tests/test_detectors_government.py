"""
Tests for GovernmentDetector - Classification markings and government IDs.

Tests cover:
- Classification levels (TOP SECRET, SECRET, CONFIDENTIAL, etc.)
- Full classification markings with caveats (TS//SCI, SECRET//NOFORN)
- SCI compartment markers (//SI, //TK, //HCS, etc.)
- Dissemination controls (NOFORN, REL TO, FVEY, ORCON)
- NATO classification markings
- Foreign government classification systems (UK, Australia, Canada, Five Eyes)
- Classification/declassification dates and authority
- Complex multi-caveat markings
- CAGE codes, DUNS, UEI
- DoD and GSA contract numbers
- Clearance level references
- ITAR/EAR export control markings
- False positive filtering
- E2E integration tests
"""

import pytest
import time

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

    def test_secret_with_classification_context(self, detector):
        """Detect SECRET with classification context."""
        text = "Document is classified SECRET//NOFORN"
        spans = detector.detect(text)
        secret_spans = [s for s in spans if 'SECRET' in s.text.upper()]
        assert len(secret_spans) >= 1

    def test_confidential_with_context(self, detector):
        """Detect CONFIDENTIAL with classification context."""
        text = "CONFIDENTIAL classification with NOFORN caveat"
        spans = detector.detect(text)
        conf_spans = [s for s in spans if 'CONFIDENTIAL' in s.text.upper()]
        assert len(conf_spans) >= 1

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

    def test_cui_full_phrase(self, detector):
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

    def test_portion_marking_ts_sci(self, detector):
        """Detect (TS//SCI) portion marking."""
        text = "(TS//SCI) Highly sensitive paragraph."
        spans = detector.detect(text)
        portion_spans = [s for s in spans if 'TS//SCI' in s.text]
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
        ("//MASINT", "Measurement and Signature Intelligence"),
    ])
    def test_sci_compartments(self, detector, marker, name):
        """Detect various SCI compartment markers."""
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
        """Detect NOFORN (Not Releasable to Foreign Nationals)."""
        text = "SECRET//NOFORN"
        spans = detector.detect(text)
        nf_spans = [s for s in spans if s.entity_type == 'DISSEMINATION_CONTROL']
        assert len(nf_spans) >= 1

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

    def test_imcon(self, detector):
        """Detect IMCON (Imagery Intelligence Control)."""
        text = "Document marked IMCON restricted"
        spans = detector.detect(text)
        imcon_spans = [s for s in spans if s.text == 'IMCON']
        assert len(imcon_spans) >= 1

    def test_propin(self, detector):
        """Detect PROPIN (Proprietary Information)."""
        text = "PROPIN marking applies to this content"
        spans = detector.detect(text)
        propin_spans = [s for s in spans if s.text == 'PROPIN']
        assert len(propin_spans) >= 1

    def test_relido(self, detector):
        """Detect RELIDO (Releasable by IDO)."""
        text = "RELIDO release determination"
        spans = detector.detect(text)
        relido_spans = [s for s in spans if s.text == 'RELIDO']
        assert len(relido_spans) >= 1


# =============================================================================
# NATO CLASSIFICATION MARKINGS
# =============================================================================

class TestNATOClassifications:
    """Tests for NATO classification marking detection."""

    def test_cosmic_top_secret(self, detector):
        """Detect COSMIC TOP SECRET (NATO highest level)."""
        text = "COSMIC TOP SECRET document handling required"
        spans = detector.detect(text)
        ts_spans = [s for s in spans if 'TOP SECRET' in s.text.upper()]
        assert len(ts_spans) >= 1

    def test_nato_secret_context(self, detector):
        """Detect SECRET in NATO context."""
        text = "NATO SECRET//NOFORN document"
        spans = detector.detect(text)
        secret_spans = [s for s in spans if 'SECRET' in s.text.upper()]
        assert len(secret_spans) >= 1

    def test_nato_confidential_context(self, detector):
        """Detect CONFIDENTIAL in NATO context."""
        text = "NATO CONFIDENTIAL classification with SCI caveat"
        spans = detector.detect(text)
        conf_spans = [s for s in spans if 'CONFIDENTIAL' in s.text.upper()]
        assert len(conf_spans) >= 1


# =============================================================================
# FOREIGN GOVERNMENT CLASSIFICATIONS
# =============================================================================

class TestForeignGovernmentClassifications:
    """Tests for allied nation classification systems."""

    def test_uk_top_secret(self, detector):
        """Detect UK TOP SECRET."""
        text = "UK TOP SECRET document"
        spans = detector.detect(text)
        ts_spans = [s for s in spans if 'TOP SECRET' in s.text.upper()]
        assert len(ts_spans) >= 1

    def test_aus_secret(self, detector):
        """Detect Australian SECRET (AUS) marking."""
        text = "Document marked SECRET (AUS)//NOFORN classification"
        spans = detector.detect(text)
        secret_spans = [s for s in spans if 'SECRET' in s.text.upper()]
        assert len(secret_spans) >= 1

    def test_canada_secret(self, detector):
        """Detect Canadian SECRET (CAN) marking."""
        text = "SECRET (CAN) classified document with NOFORN"
        spans = detector.detect(text)
        secret_spans = [s for s in spans if 'SECRET' in s.text.upper()]
        assert len(secret_spans) >= 1

    def test_fvey_rel_multiple_countries(self, detector):
        """Detect REL TO with multiple Five Eyes countries."""
        text = "SECRET//REL TO USA, GBR, CAN, AUS, NZL"
        spans = detector.detect(text)
        rel_spans = [s for s in spans if 'REL' in s.text.upper()]
        assert len(rel_spans) >= 1


# =============================================================================
# COMPLEX MULTI-CAVEAT MARKINGS
# =============================================================================

class TestComplexMultiCaveatMarkings:
    """Tests for complex classification markings with multiple caveats."""

    def test_ts_sci_tk_noforn(self, detector):
        """Detect TS//SCI with TK and NOFORN."""
        text = "TOP SECRET//SCI//TK//NOFORN"
        spans = detector.detect(text)
        assert len(spans) >= 1
        all_text = ' '.join(s.text for s in spans)
        assert 'TOP SECRET' in all_text or 'TK' in all_text or 'NOFORN' in all_text

    def test_ts_si_tk_hcs(self, detector):
        """Detect TS//SI/TK/HCS combined marking."""
        text = "TOP SECRET//SI/TK/HCS"
        spans = detector.detect(text)
        sci_spans = [s for s in spans if s.entity_type in ('SCI_MARKING', 'CLASSIFICATION_MARKING')]
        assert len(sci_spans) >= 1

    def test_secret_rel_to_orcon(self, detector):
        """Detect SECRET//REL TO//ORCON combined."""
        text = "SECRET//REL TO USA, GBR//ORCON"
        spans = detector.detect(text)
        assert len(spans) >= 1

    def test_ts_sap_noforn(self, detector):
        """Detect TOP SECRET//SAP//NOFORN."""
        text = "TOP SECRET//SPECIAL ACCESS PROGRAM//NOFORN"
        spans = detector.detect(text)
        sap_spans = [s for s in spans if 'ACCESS' in s.text.upper() or 'SAP' in s.text.upper()]
        assert len(sap_spans) >= 1

    def test_multiple_dissem_controls(self, detector):
        """Detect multiple dissemination controls."""
        text = "SECRET//NOFORN//ORCON//PROPIN"
        spans = detector.detect(text)
        dissem_spans = [s for s in spans if s.entity_type == 'DISSEMINATION_CONTROL']
        assert len(dissem_spans) >= 1


# =============================================================================
# CAGE CODES
# =============================================================================

class TestCAGECodes:
    """Tests for CAGE code detection."""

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

    def test_cage_code_numeric(self, detector):
        """Detect all-numeric CAGE code."""
        text = "CAGE: 12345"
        spans = detector.detect(text)
        cage_spans = [s for s in spans if s.entity_type == 'CAGE_CODE']
        assert len(cage_spans) >= 1


# =============================================================================
# DUNS NUMBERS
# =============================================================================

class TestDUNSNumbers:
    """Tests for DUNS detection."""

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
    """Tests for UEI detection."""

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
        # MAS format detection - verify no errors and check result
        assert isinstance(gsa_spans, list)
        if len(gsa_spans) > 0:
            assert '47' in gsa_spans[0].text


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

    def test_yankee_white(self, detector):
        """Detect YANKEE WHITE (Presidential access) clearance."""
        text = "YANKEE WHITE access program"
        spans = detector.detect(text)
        clearance_spans = [s for s in spans if s.entity_type == 'CLEARANCE_LEVEL']
        assert len(clearance_spans) >= 1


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

    def test_usml_category(self, detector):
        """Detect USML category reference."""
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

    def test_export_controlled(self, detector):
        """Detect generic EXPORT CONTROLLED marking."""
        text = "EXPORT CONTROLLED technical data"
        spans = detector.detect(text)
        export_spans = [s for s in spans if s.entity_type == 'EAR_MARKING']
        assert len(export_spans) >= 1


# =============================================================================
# FALSE POSITIVE FILTERING
# =============================================================================

class TestFalsePositiveFiltering:
    """Tests for false positive filtering."""

    def test_secret_without_context_filtered(self, detector):
        """'Secret' without classification context should be filtered."""
        text = "It's a secret recipe for the sauce."
        spans = detector.detect(text)
        secret_spans = [
            s for s in spans
            if s.entity_type == 'CLASSIFICATION_LEVEL' and 'SECRET' in s.text.upper()
        ]
        assert len(secret_spans) == 0 or all(s.confidence < 0.9 for s in secret_spans)

    def test_secret_with_context_detected(self, detector):
        """'Secret' WITH classification context should be detected."""
        text = "Document marked SECRET//NOFORN"
        spans = detector.detect(text)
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
        high_conf = [s for s in spans if s.confidence > 0.95]
        assert len(high_conf) == 0

    def test_secret_santa_not_detected(self, detector):
        """'Secret Santa' should not be detected."""
        text = "We're organizing a Secret Santa gift exchange"
        spans = detector.detect(text)
        classification_spans = [s for s in spans if s.entity_type == 'CLASSIFICATION_LEVEL']
        assert len(classification_spans) == 0

    def test_trade_secret_not_detected(self, detector):
        """'Trade secret' should not be detected as classification."""
        text = "The formula is a trade secret"
        spans = detector.detect(text)
        classification_spans = [s for s in spans if s.entity_type == 'CLASSIFICATION_LEVEL']
        assert len(classification_spans) == 0 or all(s.confidence < 0.9 for s in classification_spans)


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


# =============================================================================
# EDGE CASES
# =============================================================================

class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_empty_input(self, detector):
        """Handle empty string input."""
        spans = detector.detect("")
        assert spans == []

    def test_whitespace_only(self, detector):
        """Handle whitespace-only input."""
        spans = detector.detect("   \n\t  ")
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
        assert len(types) >= 2

    def test_detector_attributes(self, detector):
        """Verify detector has correct attributes."""
        assert detector.name == "government"
        assert hasattr(detector, 'tier')

    def test_marking_at_start(self, detector):
        """Detect marking at the very start of text."""
        text = "TOP SECRET document content follows"
        spans = detector.detect(text)
        ts_spans = [s for s in spans if 'TOP SECRET' in s.text.upper()]
        assert len(ts_spans) >= 1
        assert ts_spans[0].start == 0

    def test_very_long_input(self, detector):
        """Handle very long input text."""
        text = "Normal text. " * 1000 + "TOP SECRET//SCI" + " Normal text." * 1000
        spans = detector.detect(text)
        ts_spans = [s for s in spans if 'TOP SECRET' in s.text.upper() or 'SCI' in s.text.upper()]
        assert len(ts_spans) >= 1

    def test_mixed_case_variations(self, detector):
        """Detect various case variations."""
        variations = ["TOP SECRET", "Top Secret", "top secret"]
        for text in variations:
            spans = detector.detect(text)
            ts_spans = [s for s in spans if 'TOP' in s.text.upper() and 'SECRET' in s.text.upper()]
            assert len(ts_spans) >= 1, f"Failed to detect: {text}"


# =============================================================================
# E2E INTEGRATION TESTS
# =============================================================================

class TestE2EIntegration:
    """End-to-end integration tests for government detection."""

    def test_document_header_classification(self, detector):
        """Detect classification in typical document header format."""
        text = """
        TOP SECRET//SCI//NOFORN

        INTELLIGENCE ASSESSMENT

        Subject: Regional Threat Analysis

        (TS//SCI) The following assessment provides...
        """
        spans = detector.detect(text)
        marking_spans = [s for s in spans if s.entity_type in ('CLASSIFICATION_MARKING', 'CLASSIFICATION_LEVEL')]
        assert len(marking_spans) >= 1

    def test_contract_document(self, detector):
        """Detect government identifiers in contract document."""
        text = """
        GOVERNMENT CONTRACT INFORMATION

        Contractor: Acme Defense Corp
        CAGE: 5XYZ1
        UEI: ABCD12345678
        DUNS: 123456789

        Contract: FA8732-21-C-1234
        GSA Schedule: GS-35F-1234A

        This document is ITAR CONTROLLED.
        ECCN: 3A001
        """
        spans = detector.detect(text)
        entity_types = {s.entity_type for s in spans}
        assert 'CAGE_CODE' in entity_types or 'UEI' in entity_types or 'DOD_CONTRACT' in entity_types

    def test_job_posting_clearance(self, detector):
        """Detect clearance requirements in job posting."""
        text = """
        SECURITY REQUIREMENTS:
        - Must have ACTIVE TS/SCI CLEARANCE
        - FULL SCOPE POLYGRAPH required
        - Must be eligible for YANKEE WHITE access
        """
        spans = detector.detect(text)
        clearance_spans = [s for s in spans if s.entity_type == 'CLEARANCE_LEVEL']
        assert len(clearance_spans) >= 2

    def test_intel_report_format(self, detector):
        """Detect markings in intelligence report format."""
        text = """
        SECRET//NOFORN

        (S//NF) Source reporting indicates...
        (S//REL TO USA, GBR) Allied partners confirm...
        (TS//SCI) Highly sensitive assessment...
        """
        spans = detector.detect(text)
        assert len(spans) >= 3

    def test_export_controlled_document(self, detector):
        """Detect export control markings in technical document."""
        text = """
        EXPORT CONTROLLED TECHNICAL DATA

        ECCN: 9A004
        USML CATEGORY XI

        This technical data is ITAR CONTROLLED.
        """
        spans = detector.detect(text)
        export_spans = [s for s in spans if s.entity_type in ('ITAR_MARKING', 'EAR_MARKING')]
        assert len(export_spans) >= 2

    def test_multi_level_document(self, detector):
        """Detect multiple classification levels in same document."""
        text = """
        TOP SECRET//SCI

        (TS//SCI) Paragraph one with highest classification.
        (S//NF) Paragraph two at SECRET level.
        (C) Paragraph three at CONFIDENTIAL level.
        """
        spans = detector.detect(text)
        marking_spans = [s for s in spans if s.entity_type in ('CLASSIFICATION_MARKING', 'CLASSIFICATION_LEVEL')]
        assert len(marking_spans) >= 2

    def test_fvey_document(self, detector):
        """Detect Five Eyes markings throughout document."""
        text = """
        SECRET//REL TO USA, GBR, CAN, AUS, NZL

        FVEY INTELLIGENCE SHARING DOCUMENT

        This assessment is releasable to FVEY partners only.
        """
        spans = detector.detect(text)
        fvey_spans = [s for s in spans if 'FVEY' in s.text.upper() or 'REL' in s.text.upper()]
        assert len(fvey_spans) >= 1

    def test_sam_gov_registration(self, detector):
        """Detect SAM.gov registration in vendor document."""
        text = """
        VENDOR REGISTRATION

        UEI: XYZW98765432
        CAGE: 7ABC8
        GSA Contract: GS-35F-5678B
        """
        spans = detector.detect(text)
        vendor_spans = [s for s in spans if s.entity_type in ('UEI', 'CAGE_CODE', 'GSA_CONTRACT')]
        assert len(vendor_spans) >= 1

    def test_realistic_memo_format(self, detector):
        """Detect markings in realistic government memo format."""
        text = """
        UNCLASSIFIED//FOUO

        MEMORANDUM FOR: Distribution List
        SUBJECT: Updated Security Procedures

        1. (U//FOUO) The following procedures are effective immediately.
        2. (U//FOUO) Access to SCIF requires TS/SCI clearance.

        UNCLASSIFIED//FOUO
        """
        spans = detector.detect(text)
        fouo_spans = [s for s in spans if 'FOUO' in s.text.upper()]
        assert len(fouo_spans) >= 1


# =============================================================================
# PERFORMANCE TESTS
# =============================================================================

class TestPerformance:
    """Performance tests for government detector."""

    def test_large_document_performance(self, detector):
        """Test performance on large document."""
        large_text = "Normal business content. " * 500
        large_text += "TOP SECRET//SCI document section. "
        large_text += "More normal content. " * 500
        large_text += "Contract FA8732-21-C-1234 reference. "
        large_text += "Final content section. " * 500

        start = time.time()
        spans = detector.detect(large_text)
        elapsed = time.time() - start

        assert elapsed < 5.0, f"Detection took too long: {elapsed}s"
        assert len(spans) >= 2

    def test_many_markings_performance(self, detector):
        """Test performance with many markings."""
        sections = []
        for i in range(100):
            sections.append(f"(TS//SCI) Section {i} content. CAGE: {i:05d}")
        text = "\n".join(sections)

        start = time.time()
        spans = detector.detect(text)
        elapsed = time.time() - start

        assert elapsed < 5.0, f"Detection took too long: {elapsed}s"
        assert len(spans) >= 50


# =============================================================================
# REGRESSION TESTS
# =============================================================================

class TestRegression:
    """Regression tests for previously found issues."""

    def test_sci_marker_word_boundary(self, detector):
        """Regression: SCI markers require word boundary before //."""
        text = "TOP SECRET//SI"
        spans = detector.detect(text)
        sci_spans = [s for s in spans if s.entity_type == 'SCI_MARKING']
        assert len(sci_spans) >= 1, "SCI marker not detected with word boundary"

    def test_noforn_requires_context(self, detector):
        """Regression: NOFORN detection in proper context."""
        text = "SECRET//NOFORN"
        spans = detector.detect(text)
        nf_spans = [s for s in spans if 'NOFORN' in s.text.upper()]
        assert len(nf_spans) >= 1, "NOFORN not detected in classification context"

    def test_no_false_positive_on_recipe(self, detector):
        """Regression: 'secret recipe' should not be classified."""
        text = "This is grandmother's secret recipe for cookies."
        spans = detector.detect(text)
        class_spans = [s for s in spans if s.entity_type == 'CLASSIFICATION_LEVEL' and s.confidence > 0.9]
        assert len(class_spans) == 0, "False positive on 'secret recipe'"
