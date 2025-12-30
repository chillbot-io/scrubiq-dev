"""Tests for structured document extractor."""

import pytest
from chief_resident.detectors.structured import (
    extract_structured_phi,
    post_process_ocr,
    detect_labels,
    normalize_label,
    LABEL_TO_PHI_TYPE,
)


class TestOCRPostProcessing:
    """Test OCR post-processing fixes."""
    
    def test_split_concatenated_address(self):
        """Test splitting addresses like 8123MAINSTREET."""
        text = "8123MAINSTREET APT 4"
        result, _ = post_process_ocr(text)
        assert "8123 MAIN STREET" in result
    
    def test_split_city_state_zip(self):
        """Test splitting CITY,STZIP format."""
        text = "HARRISBURG,PA17101"
        result, _ = post_process_ocr(text)
        assert "HARRISBURG, PA 17101" in result
    
    def test_split_numeric_label(self):
        """Test splitting 18EYES:BRO format."""
        text = "18EYES:BRO"
        result, _ = post_process_ocr(text)
        assert "18 EYES: BRO" in result
    
    def test_split_field_code(self):
        """Test splitting 4aISS: format."""
        text = "4aISS:01/01/2020"
        result, _ = post_process_ocr(text)
        assert "4a ISS:" in result
    
    def test_space_after_colon(self):
        """Test adding space after label colon."""
        text = "DOB:01/01/2000"
        result, _ = post_process_ocr(text)
        assert "DOB: 01" in result
    
    def test_normalize_dln(self):
        """Test normalizing driver's license number format."""
        text = "4dDLN:99 999999"
        result, _ = post_process_ocr(text)
        assert "DLN:" in result


class TestLabelDetection:
    """Test field label detection."""
    
    def test_detect_dob_label(self):
        """Test detecting DOB: label."""
        text = "DOB: 01/07/1973"
        labels = detect_labels(text)
        assert len(labels) == 1
        assert labels[0].label == "DOB"
        assert labels[0].phi_type == "DATE_DOB"
    
    def test_detect_multiple_labels(self):
        """Test detecting multiple labels."""
        text = "DOB: 01/01/2000 EXP: 01/01/2025 CLASS: C"
        labels = detect_labels(text)
        label_names = [l.label for l in labels]
        assert "DOB" in label_names
        assert "EXP" in label_names
        assert "CLASS" in label_names
    
    def test_field_code_labels(self):
        """Test detecting labels with field code prefixes."""
        text = "15 SEX: M 18 EYES: BRO"
        labels = detect_labels(text)
        label_names = [l.label for l in labels]
        assert "SEX" in label_names
        assert "EYES" in label_names


class TestDriverLicenseExtraction:
    """Test extraction from driver's license OCR."""
    
    def test_driver_license_key_fields(self):
        """Test extraction of key fields from DL."""
        text = """
        4dDLN:99 999999 DOB:01/07/1973 4bEXP:01/08/2026 15SEX:M
        18EYES:BRO 16HGT:5'-11" 5DD:1234567890123
        """
        
        result = extract_structured_phi(text)
        phi_types = {s.entity_type for s in result.spans}
        
        # Should find key fields
        assert "DRIVER_LICENSE" in phi_types
        assert "DATE_DOB" in phi_types
        assert "DATE" in phi_types
        assert "PHYSICAL_DESC" in phi_types
        assert "DOCUMENT_ID" in phi_types
    
    def test_address_extraction(self):
        """Test extraction of addresses."""
        text = "8123MAINSTREET APT 4 HARRISBURG,PA17101"
        
        result = extract_structured_phi(text)
        address_spans = [s for s in result.spans if s.entity_type == "ADDRESS"]
        
        # Should find street and city/state/zip
        assert len(address_spans) >= 1


class TestInsuranceCardExtraction:
    """Test extraction from insurance card OCR."""
    
    def test_insurance_card_fields(self):
        """Test extraction from insurance card."""
        text = """
        MEMBER NAME: John Q Smith
        MEMBER ID: XYZ123456789
        GROUP: 98765
        DOB: 03/15/1985
        EFFECTIVE DATE: 01/01/2024
        """
        
        result = extract_structured_phi(text)
        phi_types = {s.entity_type for s in result.spans}
        
        assert "NAME" in phi_types
        assert "HEALTH_PLAN_ID" in phi_types
        assert "DATE_DOB" in phi_types
        assert "DATE" in phi_types


class TestLabResultExtraction:
    """Test extraction from lab result documents."""
    
    def test_lab_result_fields(self):
        """Test extraction from lab result."""
        text = """
        Patient: SMITH, JOHN Q
        MRN: 12345678
        DOB: 03/15/1985
        Accession: LAB-2024-001234
        Provider: Dr. Jane Wilson
        """
        
        result = extract_structured_phi(text)
        phi_types = {s.entity_type for s in result.spans}
        
        assert "NAME_PATIENT" in phi_types
        assert "MRN" in phi_types
        assert "DATE_DOB" in phi_types
        assert "ACCESSION_ID" in phi_types
        assert "NAME_PROVIDER" in phi_types
    
    def test_provider_with_title(self):
        """Test that Dr. prefix is included in provider name."""
        text = "Provider: Dr. Jane Wilson"
        
        result = extract_structured_phi(text)
        provider_spans = [s for s in result.spans if s.entity_type == "NAME_PROVIDER"]
        
        assert len(provider_spans) == 1
        assert "Dr." in provider_spans[0].text
        assert "Jane Wilson" in provider_spans[0].text


class TestLabelTaxonomy:
    """Test the label taxonomy coverage."""
    
    def test_name_labels_exist(self):
        """Test that common name labels are defined."""
        name_labels = ["NAME", "PATIENT", "MEMBER", "SUBSCRIBER", "PROVIDER"]
        for label in name_labels:
            assert label in LABEL_TO_PHI_TYPE
    
    def test_date_labels_exist(self):
        """Test that common date labels are defined."""
        date_labels = ["DOB", "EXP", "ISS", "EFFECTIVE", "ADMIT", "DISCHARGE"]
        for label in date_labels:
            assert label in LABEL_TO_PHI_TYPE
    
    def test_physical_labels_map_to_physical_desc(self):
        """Test that physical descriptor labels map correctly."""
        phys_labels = ["HGT", "HEIGHT", "WGT", "EYES", "SEX", "HAIR"]
        for label in phys_labels:
            assert label in LABEL_TO_PHI_TYPE
            assert LABEL_TO_PHI_TYPE[label] == "PHYSICAL_DESC"
    
    def test_non_phi_labels_are_none(self):
        """Test that non-PHI labels map to None."""
        non_phi = ["CLASS", "RESTR", "RESTRICTIONS", "ORGAN DONOR", "DUPS"]
        for label in non_phi:
            assert label in LABEL_TO_PHI_TYPE
            assert LABEL_TO_PHI_TYPE[label] is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
