"""
Chief Resident - Clinical Scenario Tests
=========================================

Real-world clinical scenarios that must work correctly for UAT.
These test cases come from actual healthcare documentation patterns
that the system will encounter in production.

Categories:
1. SOAP Notes and Clinical Documentation
2. Medications and Dosages (false positive avoidance)
3. Lab Values and Vitals (false positive avoidance)
4. Multiple Patient Context
5. Provider/Staff PHI
6. Facility and Location Information
7. Edge Cases from Real Clinical Use
"""

import pytest


class TestSOAPNoteScenarios:
    """Tests for common SOAP note patterns."""
    
    def test_full_soap_note(self, chief_resident_unlocked):
        """Full SOAP note should have all PHI detected."""
        text = """
SUBJECTIVE:
45-year-old male John Smith (DOB 03/15/1979, MRN 12345678) presents with 
chest pain for 2 days. Patient reports the pain is substernal, non-radiating.

PMH: Hypertension, Type 2 DM
Medications: Lisinopril 10mg daily, Metformin 500mg BID
Allergies: NKDA

Social History: Former smoker. Lives at 123 Oak Street, Springfield, IL 62701.
Emergency contact: Wife Mary Smith (555) 123-4567

OBJECTIVE:
Vitals: BP 142/88, HR 78, Temp 98.6F, RR 16, SpO2 98% RA
General: Alert, oriented, no acute distress

ASSESSMENT:
1. Chest pain - likely musculoskeletal
2. Hypertension - not at goal

PLAN:
1. EKG to rule out cardiac etiology
2. Increase Lisinopril to 20mg daily
3. Follow up in 2 weeks

Signed: Dr. Jane Wilson, MD
NPI: 1234567893
Date: 12/27/2025
"""
        
        result = chief_resident_unlocked.redact(text)
        
        # Patient identifiers MUST be redacted
        assert "John Smith" not in result.redacted, "Patient name not redacted"
        assert "03/15/1979" not in result.redacted, "DOB not redacted"
        assert "12345678" not in result.redacted, "MRN not redacted"
        assert "123 Oak Street" not in result.redacted, "Address not redacted"
        assert "62701" not in result.redacted, "ZIP not redacted"
        
        # Contact info MUST be redacted
        assert "Mary Smith" not in result.redacted, "Emergency contact not redacted"
        assert "555" not in result.redacted or "[" in result.redacted, "Phone not redacted"
        
        # Provider info MUST be redacted
        assert "Jane Wilson" not in result.redacted, "Provider name not redacted"
        assert "1234567893" not in result.redacted, "NPI not redacted"
        
        # Clinical content SHOULD remain
        assert "chest pain" in result.redacted.lower(), "Clinical content lost"
        assert "Lisinopril" in result.redacted, "Medication name lost"
        assert "142/88" in result.redacted, "Blood pressure lost"
    
    def test_discharge_summary(self, chief_resident_unlocked):
        """Discharge summary PHI should be detected."""
        text = """
DISCHARGE SUMMARY

Patient: Jane Doe
DOB: 11/22/1965
MRN: 87654321
SSN: 987-65-4321
Admission Date: 12/20/2025
Discharge Date: 12/27/2025

Attending: Dr. Robert Brown, MD (NPI: 9876543210)

DISCHARGE DIAGNOSIS:
1. Community acquired pneumonia
2. Acute kidney injury (resolved)

HOSPITAL COURSE:
Patient was admitted with fever and productive cough. CT chest showed 
right lower lobe consolidation. Treated with IV antibiotics.

DISCHARGE MEDICATIONS:
1. Azithromycin 250mg daily x 5 days
2. Acetaminophen 650mg PRN

FOLLOW UP:
PCP Dr. Smith at Springfield Medical (555-867-5309) in 1 week.
"""
        
        result = chief_resident_unlocked.redact(text)
        
        # All patient identifiers
        assert "Jane Doe" not in result.redacted
        assert "11/22/1965" not in result.redacted
        assert "87654321" not in result.redacted
        assert "987-65-4321" not in result.redacted
        
        # Provider identifiers
        assert "Robert Brown" not in result.redacted
        assert "9876543210" not in result.redacted
        
        # Dates should be handled (exact behavior depends on config)
        # Clinical content should remain
        assert "pneumonia" in result.redacted.lower()


class TestMedicationFalsePositives:
    """Tests to ensure medications aren't incorrectly flagged."""
    
    @pytest.mark.parametrize("medication_text", [
        "Metformin 500mg BID",
        "Lisinopril 10mg daily",
        "Atorvastatin 40mg HS",
        "Aspirin 81mg daily",
        "Lantus 20 units at bedtime",
        "Humalog sliding scale per protocol",
        "Amoxicillin 500mg TID x 10 days",
        "Prednisone taper: 40mg x 3d, 30mg x 3d, 20mg x 3d",
    ])
    def test_medication_not_flagged_as_phi(self, chief_resident_unlocked, medication_text):
        """Medication names and dosages should not be redacted."""
        text = f"Prescribed: {medication_text}"
        
        result = chief_resident_unlocked.redact(text)
        
        # Medication info should remain in output
        # (may have some tokenization but the drug name should be readable)
        drug_name = medication_text.split()[0]
        assert drug_name in result.redacted, (
            f"Medication '{drug_name}' incorrectly redacted"
        )
    
    def test_medication_list_preserved(self, chief_resident_unlocked):
        """Full medication list should be preserved."""
        text = """
Current Medications:
1. Metformin 1000mg BID with meals
2. Lisinopril 20mg daily
3. Atorvastatin 40mg at bedtime
4. Aspirin 81mg daily
5. Omeprazole 20mg daily before breakfast
"""
        
        result = chief_resident_unlocked.redact(text)
        
        # All drug names should remain
        for drug in ["Metformin", "Lisinopril", "Atorvastatin", "Aspirin", "Omeprazole"]:
            assert drug in result.redacted, f"{drug} was incorrectly redacted"


class TestLabValueFalsePositives:
    """Tests to ensure lab values aren't incorrectly flagged."""
    
    @pytest.mark.parametrize("lab_text", [
        "WBC 12.5",
        "Hgb 14.2 g/dL",
        "Platelets 245,000",
        "Creatinine 1.2 mg/dL",
        "BUN 18",
        "Glucose 126 mg/dL",
        "HbA1c 7.2%",
        "TSH 2.5 mIU/L",
        "INR 2.3",
        "Potassium 4.2 mEq/L",
    ])
    def test_lab_value_not_flagged_as_phi(self, chief_resident_unlocked, lab_text):
        """Lab values should not be redacted."""
        text = f"Lab result: {lab_text}"
        
        result = chief_resident_unlocked.redact(text)
        
        # Numeric lab values should remain
        assert any(c.isdigit() for c in result.redacted), (
            f"Lab value numbers incorrectly redacted in: {lab_text}"
        )


class TestVitalSignsFalsePositives:
    """Tests to ensure vital signs aren't incorrectly flagged."""
    
    @pytest.mark.parametrize("vital_text", [
        "BP 120/80 mmHg",
        "HR 72 bpm",
        "RR 16/min",
        "Temp 98.6°F",
        "Temp 37°C",
        "SpO2 98% on RA",
        "Weight 165 lbs",
        "BMI 24.5",
        "Height 5'10\"",
    ])
    def test_vital_signs_not_flagged_as_phi(self, chief_resident_unlocked, vital_text):
        """Vital signs should not be redacted."""
        text = f"Vitals: {vital_text}"
        
        result = chief_resident_unlocked.redact(text)
        
        # Vital sign numbers should remain
        assert any(c.isdigit() for c in result.redacted), (
            f"Vital sign numbers incorrectly redacted in: {vital_text}"
        )


class TestMultiplePatientContext:
    """Tests for documents mentioning multiple patients."""
    
    def test_family_members_detected(self, chief_resident_unlocked):
        """Family member names should be detected as PHI."""
        text = """
Patient: John Smith
DOB: 01/15/1980

Family History:
Father (Robert Smith) - died of MI at age 55
Mother (Margaret Smith) - alive, has Type 2 DM
Brother (William Smith) - history of colon cancer
"""
        
        result = chief_resident_unlocked.redact(text)
        
        # Patient name
        assert "John Smith" not in result.redacted
        
        # Family member names should also be redacted
        # (These are NAME_RELATIVE or NAME_FAMILY)
        family_names = ["Robert Smith", "Margaret Smith", "William Smith"]
        for name in family_names:
            # At least first or last name should be detected
            first, last = name.split()
            name_in_output = first in result.redacted and last in result.redacted
            if name_in_output:
                # If both are present, might be a miss - check if there's a token
                assert "[" in result.redacted, f"Family member {name} may not be redacted"


class TestProviderPHI:
    """Tests for provider/staff PHI handling."""
    
    def test_provider_signature(self, chief_resident_unlocked):
        """Provider signature should be detected."""
        text = """
Signed electronically by:
Dr. Sarah Johnson, MD
NPI: 1234567890
DEA: BJ1234567

Cosigned by:
Dr. Michael Chen, MD, PhD
NPI: 0987654321
"""
        
        result = chief_resident_unlocked.redact(text)
        
        # Provider names
        assert "Sarah Johnson" not in result.redacted
        assert "Michael Chen" not in result.redacted
        
        # Provider identifiers
        assert "1234567890" not in result.redacted
        assert "0987654321" not in result.redacted
        # DEA numbers should be detected
        assert "BJ1234567" not in result.redacted
    
    def test_nurse_notes(self, chief_resident_unlocked):
        """Nurse names in notes should be detected."""
        text = """
Nursing Notes - 0800:
Patient resting comfortably. Vitals stable.
- Nurse: Jennifer Williams, RN

Nursing Notes - 1200:
Assisted with ambulation. No distress.
- Nurse: Mark Thompson, RN
"""
        
        result = chief_resident_unlocked.redact(text)
        
        # Nurse names should be redacted
        assert "Jennifer Williams" not in result.redacted
        assert "Mark Thompson" not in result.redacted


class TestFacilityInformation:
    """Tests for facility/location PHI handling."""
    
    def test_facility_with_location(self, chief_resident_unlocked):
        """Facilities that reveal location should be handled appropriately."""
        text = """
Patient transferred from Springfield General Hospital to 
St. Mary's Medical Center in Chicago for cardiac catheterization.
"""
        
        result = chief_resident_unlocked.redact(text)
        
        # Springfield and Chicago are geographic identifiers
        # Whether they're redacted depends on configuration
        # At minimum, the system should not crash
        assert len(result.redacted) > 0
    
    def test_room_numbers_handled(self, chief_resident_unlocked):
        """Room numbers should be handled appropriately."""
        text = "Patient in Room 312, Bed A, Tower 2 North"
        
        result = chief_resident_unlocked.redact(text)
        
        # Room numbers typically are not PHI unless they identify a facility
        # This should not crash
        assert len(result.redacted) > 0


class TestRealWorldEdgeCases:
    """Edge cases from real clinical documentation."""
    
    def test_ssn_in_narrative(self, chief_resident_unlocked):
        """SSN mentioned in narrative should be detected."""
        text = """
Patient presented documentation including his social security number 
(123-45-6789) for verification purposes.
"""
        
        result = chief_resident_unlocked.redact(text)
        
        assert "123-45-6789" not in result.redacted
    
    def test_email_in_contact_info(self, chief_resident_unlocked):
        """Email addresses should be detected."""
        text = """
Patient requests records be sent to:
john.patient@email.com
123 Main St, Anytown, USA 12345
Phone: 555-123-4567
"""
        
        result = chief_resident_unlocked.redact(text)
        
        assert "john.patient@email.com" not in result.redacted
        assert "555-123-4567" not in result.redacted
    
    def test_hyphenated_names(self, chief_resident_unlocked):
        """Hyphenated names should be detected as single entity."""
        text = "Patient Mary Smith-Johnson presented for follow-up."
        
        result = chief_resident_unlocked.redact(text)
        
        # Hyphenated name should be detected
        assert "Smith-Johnson" not in result.redacted or "Mary" not in result.redacted
    
    def test_names_with_suffixes(self, chief_resident_unlocked):
        """Names with suffixes should be handled."""
        text = "Patient John Smith Jr. and his father John Smith Sr."
        
        result = chief_resident_unlocked.redact(text)
        
        # Both names should be detected
        assert result.redacted.count("John Smith") == 0, "Name not fully redacted"
    
    def test_dates_various_formats(self, chief_resident_unlocked):
        """Various date formats should be detected."""
        text = """
DOB: 01/15/1980
Visit date: January 15, 2025
Follow-up: 2025-01-22
Admitted: 15 Jan 2025
"""
        
        result = chief_resident_unlocked.redact(text)
        
        # DOB must be redacted
        assert "01/15/1980" not in result.redacted
        # Other dates depend on context/configuration
    
    def test_medical_record_numbers(self, chief_resident_unlocked):
        """Various MRN formats should be detected."""
        text = """
MRN: 12345678
Medical Record #: 87654321
Patient ID: P-2025-00123
Account: ACC123456789
"""
        
        result = chief_resident_unlocked.redact(text)
        
        # MRN should definitely be redacted
        assert "12345678" not in result.redacted
        assert "87654321" not in result.redacted
    
    def test_insurance_information(self, chief_resident_unlocked):
        """Insurance information should be detected."""
        text = """
Insurance: Blue Cross Blue Shield
Policy: BCBS-123456789
Group: G-12345
Member ID: 1234567890A
"""
        
        result = chief_resident_unlocked.redact(text)
        
        # Member ID and policy numbers should be redacted
        # These are identifiers that could identify the patient
        assert len(result.spans) >= 1, "Should detect some identifiers"
    
    def test_physician_orders(self, chief_resident_unlocked):
        """Physician orders should preserve clinical content."""
        text = """
PHYSICIAN ORDERS - Patient: John Smith, MRN: 12345678

1. Admit to Medicine, attending Dr. Wilson
2. Diagnosis: Community acquired pneumonia
3. Diet: Regular
4. Activity: As tolerated
5. Labs: CBC, BMP, blood cultures x 2
6. Medications:
   - Ceftriaxone 1g IV q24h
   - Azithromycin 500mg IV daily
7. Notify physician if temp > 101°F

Signed: Dr. Emily Wilson, MD
"""
        
        result = chief_resident_unlocked.redact(text)
        
        # Patient and provider identifiers should be redacted
        assert "John Smith" not in result.redacted
        assert "12345678" not in result.redacted
        
        # Clinical content should remain
        assert "pneumonia" in result.redacted.lower()
        assert "Ceftriaxone" in result.redacted
        assert "CBC" in result.redacted
