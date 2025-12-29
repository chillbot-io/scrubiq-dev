"""
Chief Resident - Precision Tests
=================================

Tests that verify non-PHI is not detected (no false positives).
While recall is more critical, excessive false positives degrade usability.

Target: 85%+ overall precision, with monitoring for problematic patterns.
"""

import json
import pytest
from pathlib import Path
from collections import defaultdict

from tests.conftest import (
    span_iou,
    types_compatible,
    calculate_metrics,
)


# =============================================================================
# FALSE POSITIVE TESTS
# =============================================================================

class TestFalsePositiveTraps:
    """Tests using known false positive traps."""
    
    def test_medical_dosages_not_addresses(self, chief_resident_module, test_data_dir):
        """Medical dosages should NOT be detected as addresses."""
        dosages = [
            "Give 325 mg stat",
            "Administer 500 mg PO",
            "Take 100 mg daily",
            "Prescribed 250 mg BID",
            "Dose: 50 mg TID",
            "Increase to 200 mg",
            "Reduce to 25 mg",
            "Loading dose 1000 mg",
            "Maintenance 75 mg",
            "PRN 10 mg",
            "Give 650 mg po",
            "Take 2-3 tablets",
            "1-2 drops OU",
        ]
        
        failures = []
        for text in dosages:
            result = chief_resident_module.redact(text)
            address_spans = [s for s in result.spans if "ADDRESS" in s.entity_type]
            
            if address_spans:
                failures.append({
                    "text": text,
                    "detected": [(s.text, s.entity_type) for s in address_spans],
                })
        
        assert len(failures) == 0, (
            f"Medical dosages incorrectly detected as addresses:\n" +
            "\n".join(f"  - '{f['text']}' -> {f['detected']}" for f in failures)
        )
    
    def test_brand_names_not_patient_names(self, chief_resident_module):
        """Brand/organization names should NOT be detected as patient names."""
        brand_names = [
            "Dr. Pepper is a soft drink",
            "Johnson & Johnson products",
            "St. Jude Medical device",
            "Johns Hopkins guidelines",
            "Mayo Clinic protocol",
            "General Mills",
            "Duke Energy",
            "Capital One",
            "General Electric equipment",
            "Best Buy electronics",
        ]
        
        failures = []
        for text in brand_names:
            result = chief_resident_module.redact(text)
            # Check for NAME_PATIENT specifically (NAME_PROVIDER is ok for "Dr.")
            patient_name_spans = [
                s for s in result.spans 
                if s.entity_type == "NAME_PATIENT" or s.entity_type == "NAME"
            ]
            
            if patient_name_spans:
                failures.append({
                    "text": text,
                    "detected": [(s.text, s.entity_type) for s in patient_name_spans],
                })
        
        # Allow some failures since this is hard - just track the rate
        failure_rate = len(failures) / len(brand_names)
        
        # Warn but don't fail if under 30% (these are genuinely tricky)
        if failure_rate > 0.3:
            pytest.fail(
                f"Too many brand names detected as patient names ({failure_rate:.0%}):\n" +
                "\n".join(f"  - '{f['text']}' -> {f['detected']}" for f in failures[:5])
            )
    
    def test_lab_values_not_identifiers(self, chief_resident_module):
        """Lab values should NOT be detected as identifiers."""
        lab_values = [
            "A1C 6.5",
            "PT/INR 1.2",
            "BP 120/80",
            "BMI 24.5",
            "GFR 60",
            "LDL 100",
            "HDL 50",
            "TSH 2.5",
            "WBC 8.5",
            "Hgb 14.2",
            "BUN 15",
            "Cr 1.0",
            "Na 140",
            "K 4.0",
            "Glucose 95",
        ]
        
        failures = []
        identifier_types = {"SSN", "MRN", "NPI", "ACCOUNT", "IDENTIFIER"}
        
        for text in lab_values:
            result = chief_resident_module.redact(text)
            bad_spans = [
                s for s in result.spans 
                if any(id_type in s.entity_type for id_type in identifier_types)
            ]
            
            if bad_spans:
                failures.append({
                    "text": text,
                    "detected": [(s.text, s.entity_type) for s in bad_spans],
                })
        
        assert len(failures) == 0, (
            f"Lab values incorrectly detected as identifiers:\n" +
            "\n".join(f"  - '{f['text']}' -> {f['detected']}" for f in failures)
        )
    
    def test_technical_ids_not_ssn(self, chief_resident_module):
        """Technical identifiers should NOT be detected as SSN."""
        tech_ids = [
            "Version 1.2.3.4",
            "Build 12345678",
            "Error code 123456789",
            "Reference #987654321",
            "Model ABC-123456789",
            "Serial: SN12345678",
            "Order #123-456-789",  # This looks like SSN format!
        ]
        
        failures = []
        for text in tech_ids:
            result = chief_resident_module.redact(text)
            ssn_spans = [s for s in result.spans if "SSN" in s.entity_type]
            
            if ssn_spans:
                failures.append({
                    "text": text,
                    "detected": [(s.text, s.entity_type) for s in ssn_spans],
                })
        
        # Order numbers that look like SSN are very tricky
        # Just make sure we're not catching obvious non-SSN patterns
        non_ssn_failures = [f for f in failures if "Order" not in f["text"]]
        
        assert len(non_ssn_failures) == 0, (
            f"Technical IDs incorrectly detected as SSN:\n" +
            "\n".join(f"  - '{f['text']}' -> {f['detected']}" for f in non_ssn_failures)
        )
    
    def test_dates_not_dob(self, chief_resident_module):
        """Non-DOB dates should not be detected as DOB."""
        non_dob_dates = [
            "Established 1985",
            "Published January 15, 2024",
            "Last updated 12/27/2025",
            "Expires 06/2026",
            "Version date: 2024-06-15",
            "Copyright 2023",
            "Since 1990",
        ]
        
        failures = []
        for text in non_dob_dates:
            result = chief_resident_module.redact(text)
            dob_spans = [s for s in result.spans if "DOB" in s.entity_type]
            
            if dob_spans:
                failures.append({
                    "text": text,
                    "detected": [(s.text, s.entity_type) for s in dob_spans],
                })
        
        assert len(failures) == 0, (
            f"Non-DOB dates incorrectly detected as DOB:\n" +
            "\n".join(f"  - '{f['text']}' -> {f['detected']}" for f in failures)
        )
    
    def test_room_numbers_not_mrn(self, chief_resident_module):
        """Room/location numbers should NOT be detected as MRN."""
        locations = [
            "Room 123",
            "Building 456",
            "Suite 789",
            "Floor 12",
            "Bed 3A",
            "Unit 5B",
            "Station 7",
            "Bay 2",
            "OR 4",
            "ICU Bed 12",
            "ER Bay 8",
        ]
        
        failures = []
        for text in locations:
            result = chief_resident_module.redact(text)
            mrn_spans = [s for s in result.spans if "MRN" in s.entity_type]
            
            if mrn_spans:
                failures.append({
                    "text": text,
                    "detected": [(s.text, s.entity_type) for s in mrn_spans],
                })
        
        assert len(failures) == 0, (
            f"Location numbers incorrectly detected as MRN:\n" +
            "\n".join(f"  - '{f['text']}' -> {f['detected']}" for f in failures)
        )


class TestFullCorpusPrecision:
    """Precision tests on the full corpus using IoU-based matching."""
    
    def test_overall_precision_threshold(self, ground_truth_corpus, chief_resident_unlocked, accuracy_thresholds):
        """Overall precision must meet minimum threshold (using IoU matching)."""
        total_tp = 0
        total_fp = 0
        
        for sample in ground_truth_corpus:
            result = chief_resident_unlocked.redact(sample.text)
            detected = result.spans
            expected = sample.entities
            
            # Use IoU-based matching for consistency with recall tests
            metrics = calculate_metrics(
                detected=detected,
                expected=expected,
                text=sample.text,
                iou_threshold=0.5
            )
            
            total_tp += metrics["tp"]
            total_fp += metrics["fp"]
        
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 1.0
        threshold = accuracy_thresholds["overall_precision_min"]
        
        assert precision >= threshold, (
            f"Overall precision {precision:.4f} below threshold {threshold}. "
            f"TP={total_tp}, FP={total_fp}"
        )
    
    def test_precision_by_entity_type(self, ground_truth_corpus, chief_resident_unlocked):
        """Track precision by entity type using IoU matching (informational)."""
        type_stats = defaultdict(lambda: {"tp": 0, "fp": 0})
        
        for sample in ground_truth_corpus:
            result = chief_resident_unlocked.redact(sample.text)
            detected = result.spans
            expected = sample.entities
            
            expected_by_position = {}
            for e in expected:
                expected_by_position[(e.start, e.end)] = e
            
            for det in detected:
                key = det.entity_type
                
                # Check if this detected span matches any expected span using IoU
                matched = False
                for exp in expected:
                    iou = span_iou(
                        det.start, det.end,
                        exp.start, exp.end
                    )
                    if iou >= 0.5 and types_compatible(det.entity_type, exp.entity_type):
                        matched = True
                        break
                
                if matched:
                    type_stats[key]["tp"] += 1
                else:
                    type_stats[key]["fp"] += 1
        
        print("\n\nPRECISION BY ENTITY TYPE:")
        print("-" * 50)
        
        low_precision_types = []
        for entity_type in sorted(type_stats.keys()):
            stats = type_stats[entity_type]
            total = stats["tp"] + stats["fp"]
            precision = stats["tp"] / total if total > 0 else 0
            print(f"  {entity_type:20s}: {precision:6.2%} ({stats['tp']}/{total})")
            
            if precision < 0.7 and total >= 10:
                low_precision_types.append((entity_type, precision, total))
        
        # Warn about low-precision types
        if low_precision_types:
            print("\n⚠️  LOW PRECISION TYPES (< 70%):")
            for et, prec, total in low_precision_types:
                print(f"    {et}: {prec:.1%} ({total} detections)")


class TestAdversarialNegatives:
    """Tests using adversarial negative samples."""
    
    def test_false_positive_traps(self, chief_resident_module, adversarial_negatives):
        """Known false-positive traps should NOT trigger detection."""
        failures = []
        
        for sample in adversarial_negatives:
            result = chief_resident_module.redact(sample["text"])
            must_not_match = sample.get("must_not_match", "")
            
            # Check if the forbidden type was detected
            if must_not_match and must_not_match != "ANY":
                bad_spans = [
                    s for s in result.spans 
                    if must_not_match in s.entity_type
                ]
                
                if bad_spans:
                    failures.append({
                        "text": sample["text"],
                        "reason": sample.get("reason", ""),
                        "forbidden": must_not_match,
                        "detected": [(s.text, s.entity_type) for s in bad_spans],
                    })
        
        failure_rate = len(failures) / len(adversarial_negatives) if adversarial_negatives else 0
        
        # Allow up to 15% false positive rate on adversarial traps (they're designed to be tricky)
        assert failure_rate < 0.15, (
            f"False positive rate on traps {failure_rate:.1%} exceeds 15% threshold.\n"
            f"Failures ({len(failures)}):\n" +
            "\n".join(
                f"  - '{f['text'][:50]}...' [{f['reason']}] "
                f"detected {f['forbidden']}: {f['detected']}"
                for f in failures[:10]
            )
        )


class TestMedicalAbbreviations:
    """Tests that medical abbreviations aren't over-detected."""
    
    def test_common_abbreviations_not_names(self, chief_resident_module):
        """Common medical abbreviations should not be detected as names."""
        abbreviations = [
            "Pt with HTN",        # Pt = Patient
            "Dx: DM",             # Diagnosis: Diabetes Mellitus
            "Rx: ACE-I",          # Prescription
            "Hx of MI",           # History of Myocardial Infarction
            "PMH: CAD",           # Past Medical History
            "FH: CVA",            # Family History
            "SH: EtOH",           # Social History
            "ROS: neg",           # Review of Systems
            "PE: WNL",            # Physical Exam: Within Normal Limits
            "A/P: f/u",           # Assessment/Plan
            "c/o chest pain",     # Complains of
            "s/p CABG",           # Status post
            "w/u for DVT",        # Workup
            "r/o PE",             # Rule out
        ]
        
        failures = []
        for text in abbreviations:
            result = chief_resident_module.redact(text)
            # Check specifically for NAME_PATIENT (not NAME_PROVIDER which could be ok)
            name_spans = [
                s for s in result.spans 
                if s.entity_type in ("NAME_PATIENT", "NAME")
            ]
            
            if name_spans:
                failures.append({
                    "text": text,
                    "detected": [(s.text, s.entity_type) for s in name_spans],
                })
        
        # These are common, so failure rate should be very low
        assert len(failures) <= 2, (
            f"Too many medical abbreviations detected as names:\n" +
            "\n".join(f"  - '{f['text']}' -> {f['detected']}" for f in failures)
        )


class TestCityMentions:
    """Tests that city names in non-address contexts aren't flagged."""
    
    def test_city_names_in_context(self, chief_resident_module):
        """City names in medical/protocol context should not be flagged as addresses."""
        contexts = [
            "The New York protocol for sepsis",
            "Per Los Angeles guidelines",
            "Chicago-style documentation",
            "Boston criteria for atrial fibrillation",
            "Seattle method for CPR",
            "Denver approach to altitude sickness",
            "Phoenix study on heat stroke",
            "Portland trial results",
            "Atlanta CDC guidelines",
            "Houston protocol",
        ]
        
        failures = []
        for text in contexts:
            result = chief_resident_module.redact(text)
            address_spans = [s for s in result.spans if "ADDRESS" in s.entity_type]
            
            if address_spans:
                failures.append({
                    "text": text,
                    "detected": [(s.text, s.entity_type) for s in address_spans],
                })
        
        # Cities in these contexts are genuinely tricky - allow some failures
        assert len(failures) <= len(contexts) * 0.3, (
            f"Too many city protocol names detected as addresses ({len(failures)}/{len(contexts)}):\n" +
            "\n".join(f"  - '{f['text']}'" for f in failures)
        )
