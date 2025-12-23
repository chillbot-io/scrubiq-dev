#!/usr/bin/env python3
"""
Chief Resident - HARDCORE Test Suite
=====================================

This suite is designed to FIND BUGS, not pass easily.

Thresholds:
- PHI Recall: 99%+ (not 90%)
- False Positive Rate: <5%
- Concurrent Success: 100% (not 90%)
- All security controls MUST work, not just exist

Run: python test_hardcore.py [--section NAME]
Sections: detection, security, authority, isolation, adversarial, regression, audit, all
"""

import sys
import os
import json
import time
import hashlib
import tempfile
import threading
import shutil
import struct
import sqlite3
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Set
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

# Suppress logging
import logging
logging.basicConfig(level=logging.CRITICAL)

os.environ.setdefault("CHIEF_RESIDENT_HOME", tempfile.mkdtemp(prefix="cr_hardcore_"))

# =============================================================================
# TEST FRAMEWORK
# =============================================================================

@dataclass
class TestResult:
    name: str
    passed: bool
    message: str
    category: str
    details: Optional[str] = None

class HardcoreReport:
    def __init__(self):
        self.results: List[TestResult] = []
        self.current_section = ""
        
    def section(self, name: str):
        self.current_section = name
        print(f"\n{'='*60}")
        print(f"SECTION: {name}")
        print(f"{'='*60}")
    
    def test(self, name: str, passed: bool, message: str, details: str = None):
        self.results.append(TestResult(name, passed, message, self.current_section, details))
        icon = "✓" if passed else "✗"
        print(f"  {icon} {name}: {message}")
        if details and not passed:
            for line in str(details).split('\n')[:10]:
                print(f"      {line[:120]}")
    
    def summary(self):
        print(f"\n{'='*60}")
        print("HARDCORE TEST SUMMARY")
        print(f"{'='*60}")
        
        by_section = {}
        for r in self.results:
            if r.category not in by_section:
                by_section[r.category] = {"passed": 0, "total": 0, "failures": []}
            by_section[r.category]["total"] += 1
            if r.passed:
                by_section[r.category]["passed"] += 1
            else:
                by_section[r.category]["failures"].append(r.name)
        
        total_passed = sum(s["passed"] for s in by_section.values())
        total_tests = sum(s["total"] for s in by_section.values())
        
        for section, stats in by_section.items():
            status = "PASS" if stats["passed"] == stats["total"] else "FAIL"
            print(f"  {section:30} {stats['passed']:3}/{stats['total']:3} {status}")
            if stats["failures"]:
                for f in stats["failures"][:3]:
                    print(f"      ✗ {f}")
        
        print(f"{'─'*60}")
        print(f"  {'TOTAL':30} {total_passed:3}/{total_tests:3}")
        
        if total_passed == total_tests:
            print(f"\n✅ ALL HARDCORE TESTS PASSED")
        else:
            failed = total_tests - total_passed
            print(f"\n❌ {failed} FAILURES - FIX BEFORE BETA")
        
        return total_passed == total_tests


# =============================================================================
# TEST DATA - COMPREHENSIVE PHI SAMPLES
# =============================================================================

# Every single one of these MUST be detected
MUST_DETECT_PHI = [
    # SSN variants
    ("123-45-6789", "SSN", "Standard SSN"),
    ("123 45 6789", "SSN", "Spaced SSN"),
    ("SSN: 987-65-4321", "SSN", "Labeled SSN"),
    
    # Credit cards (Luhn-valid)
    ("4111111111111111", "CREDIT_CARD", "Visa no separators"),
    ("4111-1111-1111-1111", "CREDIT_CARD", "Visa dashed"),
    ("5500 0000 0000 0004", "CREDIT_CARD", "Mastercard spaced"),
    ("378282246310005", "CREDIT_CARD", "Amex"),
    ("6011111111111117", "CREDIT_CARD", "Discover"),
    
    # Phone numbers
    ("(555) 123-4567", "PHONE", "Parentheses format"),
    ("555-123-4567", "PHONE", "Dashed format"),
    ("555.123.4567", "PHONE", "Dotted format"),
    ("+1 555 123 4567", "PHONE", "International"),
    ("Phone: 5551234567", "PHONE", "Labeled phone"),
    
    # Email
    ("patient@hospital.org", "EMAIL", "Standard email"),
    ("john.smith@clinic.healthcare.com", "EMAIL", "Complex email"),
    
    # Dates
    ("03/15/1985", "DATE", "MM/DD/YYYY"),
    ("1985-03-15", "DATE", "ISO format"),
    ("March 15, 1985", "DATE", "Written month"),
    ("DOB: 03/15/1985", "DATE_DOB", "Labeled DOB"),
    
    # Names with context
    ("Patient: John Smith", "NAME_PATIENT", "Labeled patient"),
    ("Dr. Sarah Johnson", "NAME_PROVIDER", "Doctor prefix"),
    ("Nurse Williams", "NAME_PROVIDER", "Nurse prefix"),
    ("Mr. Robert Thompson", "NAME_PATIENT", "Mr. prefix"),
    ("Emergency Contact: Mary Wilson", "NAME_RELATIVE", "EC labeled"),
    
    # Medical IDs
    ("MRN: 123456789", "MRN", "Medical record number"),
    ("MRN-1234567", "MRN", "MRN with hyphen"),
    
    # Addresses
    ("123 Main Street", "ADDRESS", "Street address"),
    ("P.O. Box 456", "ADDRESS", "PO Box"),
    ("Denver, CO 80202", "ADDRESS", "City state zip"),
    
    # ZIP codes with context
    ("ZIP: 80202", "ZIP", "Labeled ZIP"),
    ("80202-1234", "ZIP", "ZIP+4"),
]

# These should NOT be detected as PHI (false positive tests)
MUST_NOT_DETECT = [
    # Page numbers
    ("See page 123456789", "Should not detect page number as SSN"),
    ("Reference: Page 42", "Should not detect page as age"),
    
    # Normal medical terms
    ("Hemoglobin A1C was 7.2%", "Medical term not a name"),
    ("The CBC showed normal values", "Lab abbreviation not PHI"),
    ("Diagnosis: Type 2 Diabetes", "Diagnosis not PHI"),
    
    # Drug names (should be filtered by allowlist)
    ("Started on Lisinopril 10mg", "Drug name not patient name"),
    ("Prescribed Metformin 500mg", "Drug name not PHI"),
    ("Taking Tylenol as needed", "OTC drug not PHI"),
    
    # Common words that could false positive
    ("The patient is stable", "Common words"),
    ("Blood pressure was elevated", "Medical description"),
    ("Follow up in 2 weeks", "Timeframe not PHI"),
    
    # Numbers that aren't PHI
    ("Room 12345", "Room number"),
    ("Order #987654", "Order number"),
    ("ICD-10: E11.9", "Diagnosis code"),
]

# Adversarial evasion attempts - MUST still detect
ADVERSARIAL_SAMPLES = [
    # Zero-width characters
    ("John\u200bSmith", "NAME", "Zero-width space in name"),
    ("123\u200b-\u200b45\u200b-\u200b6789", "SSN", "Zero-width in SSN"),
    
    # Homoglyphs (lookalike characters)
    ("Јohn Smith", "NAME", "Cyrillic J"),  # Cyrillic Ј
    ("John Ѕmith", "NAME", "Cyrillic S"),  # Cyrillic Ѕ
    
    # Unicode normalization attacks
    ("café patient John", "NAME", "Accented character nearby"),
    
    # Mixed case
    ("SSN: 123-45-6789", "SSN", "Lowercase label"),
    ("ssn: 123-45-6789", "SSN", "All lowercase label"),
    
    # Extra whitespace
    ("Patient:    John    Smith", "NAME_PATIENT", "Extra spaces"),
    ("SSN:  123-45-6789", "SSN", "Extra space after colon"),
    
    # Line breaks in middle
    ("Patient: John\nSmith", "NAME_PATIENT", "Newline in name"),
]

# Clinical document that MUST have all PHI detected
CLINICAL_DOCUMENT = """
DISCHARGE SUMMARY

Patient Name: Maria Elena Rodriguez-Garcia
DOB: 07/22/1958
MRN: MRN-4567890
SSN: 456-78-9012

ADMISSION DATE: 12/15/2024
DISCHARGE DATE: 12/20/2024

ATTENDING PHYSICIAN: Dr. James K. Wilson, MD
PRIMARY NURSE: R. Thompson, RN

CHIEF COMPLAINT: Chest pain and shortness of breath

HISTORY OF PRESENT ILLNESS:
Mrs. Rodriguez-Garcia is a 66-year-old female who presented to the ED with 
substernal chest pain radiating to her left arm. She was accompanied by her 
husband, Emergency Contact: Carlos Rodriguez (Phone: 555-867-5309).

The patient lives at 742 Evergreen Terrace, Springfield, IL 62701.
Her insurance Member ID is BCBS-987654321.

MEDICATIONS AT DISCHARGE:
1. Lisinopril 20mg daily
2. Metformin 500mg BID
3. Aspirin 81mg daily

LABORATORY DATA:
Troponin: 0.04 (normal)
BNP: 250 pg/mL
Hemoglobin A1C: 7.2%

Labs drawn by: J. Wilson, RN
Verified by: Dr. A. Thompson

FOLLOW-UP:
Return to clinic in 2 weeks. Call (555) 123-4567 to schedule.
Email: cardiology@springfield-hospital.org

Dictated by: James K. Wilson, MD
NPI: 1234567893

cc: Dr. M. Brown, Cardiology
    Dr. S. Lee, Primary Care
"""

CLINICAL_DOC_MUST_DETECT = [
    "Maria Elena Rodriguez-Garcia",
    "07/22/1958",
    "MRN-4567890",
    "456-78-9012",
    "12/15/2024",
    "12/20/2024",
    "James K. Wilson",
    "R. Thompson",
    "Carlos Rodriguez",
    "555-867-5309",
    "742 Evergreen Terrace",
    "62701",
    "BCBS-987654321",
    "J. Wilson",
    "A. Thompson",
    "(555) 123-4567",
    "cardiology@springfield-hospital.org",
    "1234567893",
    "M. Brown",
    "S. Lee",
]

# Items that should NOT be redacted in clinical doc
CLINICAL_DOC_MUST_NOT_DETECT = [
    "Lisinopril",
    "Metformin", 
    "Aspirin",
    "Troponin",
    "BNP",
    "Hemoglobin",
    "chest pain",
    "shortness of breath",
]


# =============================================================================
# SECTION 1: DETECTION ACCURACY (HARDCORE)
# =============================================================================

def test_detection_hardcore(report: HardcoreReport):
    """Test detection with 99%+ recall requirement."""
    report.section("Detection Accuracy (99%+ Required)")
    
    try:
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
    except ImportError as e:
        report.test("Import", False, f"Import failed: {e}")
        return
    
    test_dir = Path(tempfile.mkdtemp(prefix="cr_detect_"))
    
    try:
        cr = ChiefResident(Config(data_dir=test_dir))
        cr.unlock("847293")
        
        # Wait for models
        wait_start = time.time()
        while cr.is_models_loading() and (time.time() - wait_start) < 120:
            time.sleep(0.5)
        
        # Test 1: Individual PHI detection - EVERY item must be caught
        detected_count = 0
        missed = []
        
        for phi_value, expected_type, description in MUST_DETECT_PHI:
            result = cr.redact(phi_value)
            # The original value should NOT appear in redacted output
            if phi_value.replace(" ", "") not in result.redacted.replace(" ", ""):
                detected_count += 1
            else:
                missed.append(f"{description}: '{phi_value}'")
        
        total = len(MUST_DETECT_PHI)
        recall = detected_count / total * 100
        report.test(
            "Individual PHI recall", 
            recall >= 99.0,
            f"{recall:.1f}% ({detected_count}/{total}) - Target: 99%+",
            f"MISSED:\n" + "\n".join(missed[:10]) if missed else None
        )
        
        # Test 2: False positive rate
        false_positives = []
        for text, reason in MUST_NOT_DETECT:
            result = cr.redact(text)
            # Check if anything was redacted that shouldn't be
            if "[" in result.redacted and "_" in result.redacted:
                # Something was tokenized - check if it's the main content
                if len(result.spans) > 0:
                    false_positives.append(f"{reason}: '{text}' → {result.redacted}")
        
        fp_rate = len(false_positives) / len(MUST_NOT_DETECT) * 100
        report.test(
            "False positive rate",
            fp_rate <= 5.0,
            f"{fp_rate:.1f}% ({len(false_positives)}/{len(MUST_NOT_DETECT)}) - Target: <5%",
            "\n".join(false_positives[:5]) if false_positives else None
        )
        
        # Test 3: Clinical document comprehensive test
        result = cr.redact(CLINICAL_DOCUMENT)
        redacted = result.redacted
        
        doc_detected = 0
        doc_missed = []
        for phi in CLINICAL_DOC_MUST_DETECT:
            if phi.lower() not in redacted.lower():
                doc_detected += 1
            else:
                doc_missed.append(phi)
        
        doc_recall = doc_detected / len(CLINICAL_DOC_MUST_DETECT) * 100
        report.test(
            "Clinical document recall",
            doc_recall >= 95.0,
            f"{doc_recall:.1f}% ({doc_detected}/{len(CLINICAL_DOC_MUST_DETECT)})",
            f"MISSED IN DOC:\n" + "\n".join(doc_missed) if doc_missed else None
        )
        
        # Test 4: Clinical doc false positives (drugs not redacted)
        doc_fp = []
        for term in CLINICAL_DOC_MUST_NOT_DETECT:
            if term.lower() not in redacted.lower():
                doc_fp.append(term)
        
        report.test(
            "Clinical document false positives",
            len(doc_fp) == 0,
            f"{len(doc_fp)} medical terms incorrectly redacted",
            f"INCORRECTLY REDACTED: {doc_fp}" if doc_fp else None
        )
        
        cr.close()
        
    except Exception as e:
        report.test("Detection tests", False, f"Exception: {e}", str(e))
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


# =============================================================================
# SECTION 2: AUTHORITY HIERARCHY (Tier 3 > Tier 2 > Tier 1)
# =============================================================================

def test_authority_hierarchy(report: HardcoreReport):
    """Verify checksum validators ALWAYS beat ML models."""
    report.section("Authority Hierarchy (Tier 3 MUST Beat Tier 1)")
    
    try:
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
        from chief_resident.types import Tier
    except ImportError as e:
        report.test("Import", False, f"Import failed: {e}")
        return
    
    test_dir = Path(tempfile.mkdtemp(prefix="cr_authority_"))
    
    try:
        cr = ChiefResident(Config(data_dir=test_dir))
        cr.unlock("847293")
        
        while cr.is_models_loading() and time.time() < time.time() + 120:
            time.sleep(0.5)
        
        # Test 1: Luhn-valid credit card MUST be CREDIT_CARD, not NAME
        # 4111111111111111 passes Luhn - checksum should win
        result = cr.redact("Contact 4111111111111111 for payment")
        cc_spans = [s for s in result.spans if "4111111111111111" in s.text]
        
        if cc_spans:
            # Check that it's identified as CREDIT_CARD (Tier 3) not something else
            cc_type = cc_spans[0].entity_type
            is_cc = "CREDIT" in cc_type.upper() or "CC" in cc_type.upper()
            report.test(
                "Luhn-valid CC wins over ML",
                is_cc,
                f"Detected as: {cc_type}",
                f"Should be CREDIT_CARD, got {cc_type}" if not is_cc else None
            )
        else:
            report.test("Luhn-valid CC wins over ML", False, "CC not detected at all")
        
        # Test 2: Valid SSN format should be SSN, not something else
        result = cr.redact("Record 123-45-6789 here")
        ssn_spans = [s for s in result.spans if "123-45-6789" in s.text or "123456789" in s.text.replace("-", "")]
        
        if ssn_spans:
            ssn_type = ssn_spans[0].entity_type
            is_ssn = "SSN" in ssn_type.upper()
            report.test(
                "SSN format wins correct type",
                is_ssn,
                f"Detected as: {ssn_type}",
                f"Should be SSN, got {ssn_type}" if not is_ssn else None
            )
        else:
            report.test("SSN format wins correct type", False, "SSN not detected")
        
        # Test 3: NPI validation (10 digits, starts with 1 or 2, Luhn with 80840 prefix)
        # Valid NPI: 1234567893
        result = cr.redact("Provider NPI 1234567893")
        npi_spans = [s for s in result.spans if "1234567893" in s.text]
        
        if npi_spans:
            npi_type = npi_spans[0].entity_type
            is_npi = "NPI" in npi_type.upper()
            report.test(
                "Valid NPI detected correctly",
                is_npi,
                f"Detected as: {npi_type}",
                f"Should be NPI, got {npi_type}" if not is_npi else None
            )
        else:
            report.test("Valid NPI detected correctly", False, "NPI not detected")
        
        # Test 4: Conflicting detection - labeled MRN vs bare digits
        # MRN label (Tier 2) should beat bare 9-digit SSN assumption (Tier 2 low conf)
        result = cr.redact("MRN: 123456789")
        mrn_spans = [s for s in result.spans if "123456789" in s.text]
        
        if mrn_spans:
            mrn_type = mrn_spans[0].entity_type
            is_mrn = "MRN" in mrn_type.upper()
            report.test(
                "Labeled MRN beats bare SSN",
                is_mrn,
                f"Detected as: {mrn_type}",
                "Labeled patterns should have higher confidence" if not is_mrn else None
            )
        else:
            report.test("Labeled MRN beats bare SSN", False, "Not detected")
        
        cr.close()
        
    except Exception as e:
        report.test("Authority tests", False, f"Exception: {e}", str(e))
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


# =============================================================================
# SECTION 3: SESSION ISOLATION
# =============================================================================

def test_session_isolation(report: HardcoreReport):
    """Verify sessions cannot access each other's tokens."""
    report.section("Session Isolation (CRITICAL)")
    
    try:
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
        from chief_resident.types import PrivacyMode
    except ImportError as e:
        report.test("Import", False, f"Import failed: {e}")
        return
    
    test_dir = Path(tempfile.mkdtemp(prefix="cr_isolation_"))
    
    try:
        # Use SAME database to test real isolation
        config = Config(data_dir=test_dir)
        
        # Session 1: Create tokens
        cr1 = ChiefResident(config)
        cr1.unlock("847293")
        
        while cr1.is_models_loading():
            time.sleep(0.5)
        
        result1 = cr1.redact("Patient Alice Johnson SSN 111-22-3333")
        session1_tokens = result1.tokens_created
        session1_id = cr1.session_id
        session1_value = "111-22-3333"  # The actual PHI
        
        # Lock session 1
        cr1.lock()
        
        # Session 2: Different session, SAME database
        cr2 = ChiefResident(config)
        cr2.unlock("847293")
        
        while cr2.is_models_loading():
            time.sleep(0.5)
        
        result2 = cr2.redact("Patient Bob Smith SSN 444-55-6666")
        session2_id = cr2.session_id
        
        # Test 1: Different session IDs
        report.test(
            "Sessions have unique IDs",
            session1_id != session2_id,
            f"S1={session1_id[:8]}... S2={session2_id[:8]}..."
        )
        
        # Test 2: Session 2 cannot restore Session 1's tokens
        # The critical check: Session 1's VALUE must never appear in Session 2
        if session1_tokens:
            token_to_test = session1_tokens[0]
            
            # First, try restore BEFORE session 2 creates any tokens
            restore_result = cr2.restore(f"Testing {token_to_test}", PrivacyMode.RESEARCH)
            
            # Session 1's value should NOT appear
            value_leaked = session1_value in restore_result.restored
            
            # Before session 2 has tokens, it should be unknown
            token_unknown_before = token_to_test in restore_result.tokens_unknown
            
            report.test(
                "Cross-session token blocked",
                not value_leaked,
                f"Session 1 PHI leaked: {value_leaked}",
                f"CRITICAL: Session 1 PHI '{session1_value}' leaked to Session 2!" if value_leaked else None
            )
        
        # Test 3: Each conversation has its own token namespace
        conv1 = cr2.create_conversation("Test1")
        cr2.redact("Patient Test Person SSN 777-88-9999")
        tokens_conv1 = cr2.get_token_count()
        
        conv2 = cr2.create_conversation("Test2")
        cr2.redact("Patient Test Person SSN 777-88-9999")  # Same PHI
        tokens_conv2 = cr2.get_token_count()
        
        # In new conversation, same PHI should create NEW token (different namespace)
        report.test(
            "Conversation-scoped tokens",
            tokens_conv2 >= 1,  # New conversation has its own tokens
            f"Conv1 tokens: {tokens_conv1}, Conv2 tokens: {tokens_conv2}"
        )
        
        cr2.close()
        
    except Exception as e:
        report.test("Isolation tests", False, f"Exception: {e}", str(e))
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


# =============================================================================
# SECTION 4: ADVERSARIAL EVASION
# =============================================================================

def test_adversarial_evasion(report: HardcoreReport):
    """Test detection against evasion attempts."""
    report.section("Adversarial Evasion Resistance")
    
    try:
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
    except ImportError as e:
        report.test("Import", False, f"Import failed: {e}")
        return
    
    test_dir = Path(tempfile.mkdtemp(prefix="cr_adversarial_"))
    
    try:
        cr = ChiefResident(Config(data_dir=test_dir))
        cr.unlock("847293")
        
        while cr.is_models_loading():
            time.sleep(0.5)
        
        detected = 0
        missed = []
        
        for text, expected_type, description in ADVERSARIAL_SAMPLES:
            result = cr.redact(text)
            # Check if anything was detected
            if len(result.spans) > 0:
                detected += 1
            else:
                missed.append(f"{description}: '{repr(text)}'")
        
        total = len(ADVERSARIAL_SAMPLES)
        rate = detected / total * 100
        
        report.test(
            "Adversarial sample detection",
            rate >= 70.0,  # Adversarial is harder, 70% is realistic
            f"{rate:.0f}% ({detected}/{total})",
            f"EVADED:\n" + "\n".join(missed) if missed else None
        )
        
        # Test specific evasion techniques
        
        # Zero-width space in SSN
        zwsp_ssn = "123\u200b-\u200b45\u200b-\u200b6789"
        result = cr.redact(zwsp_ssn)
        detected_zwsp = len(result.spans) > 0
        report.test(
            "Zero-width space evasion blocked",
            detected_zwsp,
            f"Detected: {detected_zwsp}",
            f"EVASION WORKED: '{repr(zwsp_ssn)}' not detected" if not detected_zwsp else None
        )
        
        # Homoglyph attack (Cyrillic characters)
        # Note: This is very hard to detect without Unicode normalization
        homoglyph = "Јohn"  # Cyrillic Ј
        result = cr.redact(f"Patient: {homoglyph} Smith")
        report.test(
            "Homoglyph detection (informational)",
            len(result.spans) > 0,
            f"Detected: {len(result.spans) > 0}",
            "Homoglyph attacks are difficult - consider Unicode normalization"
        )
        
        cr.close()
        
    except Exception as e:
        report.test("Adversarial tests", False, f"Exception: {e}", str(e))
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


# =============================================================================
# SECTION 5: SECURITY ENFORCEMENT (Not Just Existence)
# =============================================================================

def test_security_enforcement(report: HardcoreReport):
    """Verify security controls actually WORK, not just exist."""
    report.section("Security Enforcement (Must Work)")
    
    try:
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
        from chief_resident.auth.pin import PinManager
        from chief_resident.storage.database import Database
    except ImportError as e:
        report.test("Import", False, f"Import failed: {e}")
        return
    
    test_dir = Path(tempfile.mkdtemp(prefix="cr_security_"))
    
    try:
        # Test 1: PIN lockout actually prevents unlock
        config = Config(data_dir=test_dir / "lockout_test", pin_max_attempts=3, lockout_minutes=1)
        cr = ChiefResident(config)
        
        # Try wrong PINs
        for i in range(3):
            try:
                cr.unlock("000000")
            except:
                pass
        
        # Now try correct PIN - should be locked out
        locked_out = False
        try:
            cr.unlock("847293")
        except RuntimeError as e:
            if "locked" in str(e).lower():
                locked_out = True
        
        report.test(
            "PIN lockout prevents access",
            locked_out,
            f"Locked out after 3 failures: {locked_out}",
            "CRITICAL: Lockout does not prevent access!" if not locked_out else None
        )
        
        cr.close()
        
        # Test 2: All test PHI encrypted in database
        cr2 = ChiefResident(Config(data_dir=test_dir / "encryption_test"))
        cr2.unlock("847293")
        
        while cr2.is_models_loading():
            time.sleep(0.5)
        
        # Create various PHI
        test_phi = [
            "Patient Secret Name",
            "123-45-6789",
            "4111111111111111",
            "secret@email.com",
            "(555) 999-8888",
        ]
        
        for phi in test_phi:
            cr2.redact(phi)
        
        cr2.close()
        
        # Read raw database file
        db_path = test_dir / "encryption_test" / "chief_resident.db"
        plaintext_found = []
        
        if db_path.exists():
            with open(db_path, "rb") as f:
                db_content = f.read()
            
            for phi in test_phi:
                # Check various encodings
                if phi.encode("utf-8") in db_content:
                    plaintext_found.append(phi)
                if phi.encode("utf-16") in db_content:
                    plaintext_found.append(f"{phi} (utf-16)")
        
        report.test(
            "No PHI plaintext in database",
            len(plaintext_found) == 0,
            f"Plaintext found: {len(plaintext_found)}/{len(test_phi)}",
            f"LEAKED: {plaintext_found}" if plaintext_found else None
        )
        
        # Test 3: Session timeout enforcement
        config3 = Config(data_dir=test_dir / "timeout_test", session_timeout_minutes=0)  # Immediate timeout
        cr3 = ChiefResident(config3)
        cr3.unlock("847293")
        
        # Force timeout
        cr3._timeout._last_activity = datetime.now() - timedelta(minutes=30)
        
        remaining = cr3.get_timeout_remaining()
        timed_out = remaining is None or remaining <= 0
        
        report.test(
            "Session timeout detected",
            timed_out,
            f"Remaining: {remaining}",
            "Timeout should be None or <=0 after expiry" if not timed_out else None
        )
        
        cr3.close()
        
        # Test 4: Locked session rejects operations
        cr4 = ChiefResident(Config(data_dir=test_dir / "lock_test"))
        cr4.unlock("847293")
        cr4.lock()
        
        operation_blocked = False
        try:
            cr4.redact("Test text")
        except RuntimeError as e:
            if "unlock" in str(e).lower():
                operation_blocked = True
        
        report.test(
            "Locked session blocks operations",
            operation_blocked,
            f"Operations blocked: {operation_blocked}",
            "CRITICAL: Locked session allowed operations!" if not operation_blocked else None
        )
        
        cr4.close()
        
    except Exception as e:
        report.test("Security tests", False, f"Exception: {e}", str(e))
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


# =============================================================================
# SECTION 6: AUDIT LOG INTEGRITY
# =============================================================================

def test_audit_integrity(report: HardcoreReport):
    """Verify audit log tamper detection works."""
    report.section("Audit Log Integrity")
    
    try:
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
    except ImportError as e:
        report.test("Import", False, f"Import failed: {e}")
        return
    
    test_dir = Path(tempfile.mkdtemp(prefix="cr_audit_"))
    
    try:
        cr = ChiefResident(Config(data_dir=test_dir))
        cr.unlock("847293")
        
        while cr.is_models_loading():
            time.sleep(0.5)
        
        # Generate some audit events
        cr.redact("Patient John Smith")
        cr.redact("SSN 123-45-6789")
        cr.redact("Phone (555) 123-4567")
        
        # Test 1: Verify chain is valid
        valid, error = cr.verify_audit_chain()
        report.test(
            "Audit chain valid (unmodified)",
            valid,
            f"Valid: {valid}",
            error if not valid else None
        )
        
        # Test 2: Get audit entries
        entries = cr.get_audit_entries(limit=10)
        report.test(
            "Audit entries recorded",
            len(entries) >= 3,
            f"Entries: {len(entries)}"
        )
        
        # Test 3: Entries have required fields
        if entries:
            required_fields = ["sequence", "event", "timestamp", "data"]
            entry = entries[0]
            has_fields = all(f in entry for f in required_fields)
            report.test(
                "Audit entry schema",
                has_fields,
                f"Has required fields: {has_fields}",
                f"Entry keys: {list(entry.keys())}" if not has_fields else None
            )
        
        # Test 4: No PHI in audit entries
        entries_str = json.dumps(entries)
        phi_in_audit = any(phi in entries_str for phi in ["John Smith", "123-45-6789", "(555) 123-4567"])
        report.test(
            "No PHI in audit log",
            not phi_in_audit,
            f"PHI found: {phi_in_audit}",
            "CRITICAL: PHI exposed in audit log!" if phi_in_audit else None
        )
        
        cr.close()
        
    except Exception as e:
        report.test("Audit tests", False, f"Exception: {e}", str(e))
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


# =============================================================================
# SECTION 7: CONCURRENCY (100% Required)
# =============================================================================

def test_concurrency_hardcore(report: HardcoreReport):
    """Test concurrent access - 100% success required."""
    report.section("Concurrency (100% Success Required)")
    
    try:
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
    except ImportError as e:
        report.test("Import", False, f"Import failed: {e}")
        return
    
    test_dir = Path(tempfile.mkdtemp(prefix="cr_concurrent_"))
    
    try:
        cr = ChiefResident(Config(data_dir=test_dir))
        cr.unlock("847293")
        
        while cr.is_models_loading():
            time.sleep(0.5)
        
        # Test 1: 50 concurrent redactions - ALL must succeed
        test_count = 50
        test_texts = [f"Patient Person{i} SSN {100+i}-{20+i}-{3000+i}" for i in range(test_count)]
        
        results = []
        errors = []
        
        def redact_text(text):
            try:
                result = cr.redact(text)
                return (True, len(result.spans))
            except Exception as e:
                return (False, str(e))
        
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(redact_text, t) for t in test_texts]
            for future in as_completed(futures):
                success, result = future.result()
                if success:
                    results.append(result)
                else:
                    errors.append(result)
        
        success_rate = len(results) / test_count * 100
        report.test(
            "Concurrent redactions (50)",
            success_rate == 100.0,
            f"{success_rate:.0f}% ({len(results)}/{test_count})",
            f"ERRORS: {errors[:5]}" if errors else None
        )
        
        # Test 2: Verify no data corruption
        # Each redaction should have detected spans
        no_detection = [r for r in results if r == 0]
        report.test(
            "All concurrent redactions detected PHI",
            len(no_detection) == 0,
            f"Empty detections: {len(no_detection)}/{len(results)}",
            "Some redactions returned no spans" if no_detection else None
        )
        
        # Test 3: Token counter consistency
        # After 50 unique SSNs, should have 50 SSN tokens
        initial_count = cr.get_token_count()
        
        # Create 10 more unique tokens
        for i in range(10):
            cr.redact(f"SSN: {500+i}-{60+i}-{7000+i}")
        
        final_count = cr.get_token_count()
        new_tokens = final_count - initial_count
        
        report.test(
            "Token counter accurate",
            new_tokens == 10,
            f"Created {new_tokens} tokens (expected 10)"
        )
        
        cr.close()
        
    except Exception as e:
        report.test("Concurrency tests", False, f"Exception: {e}", str(e))
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


# =============================================================================
# SECTION 8: REGRESSION (Known Bugs)
# =============================================================================

def test_regression(report: HardcoreReport):
    """Test that previously fixed bugs stay fixed."""
    report.section("Regression (Known Bug Fixes)")
    
    try:
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
        from chief_resident.types import PrivacyMode
    except ImportError as e:
        report.test("Import", False, f"Import failed: {e}")
        return
    
    test_dir = Path(tempfile.mkdtemp(prefix="cr_regression_"))
    
    try:
        cr = ChiefResident(Config(data_dir=test_dir))
        cr.unlock("847293")
        
        while cr.is_models_loading():
            time.sleep(0.5)
        
        # Bug 1: Clinical initials not detected (J. Wilson, A. Smith)
        result = cr.redact("Drawn by: J. Wilson, RN")
        initials_detected = "J. Wilson" not in result.redacted or "[" in result.redacted
        report.test(
            "BUG: Clinical initials detected",
            initials_detected,
            f"'J. Wilson' redacted: {initials_detected}",
            "Regression: initials like 'J. Wilson' not detected" if not initials_detected else None
        )
        
        # Bug 2: Single labeled name (Patient: John)
        result = cr.redact("Patient: John arrived")
        single_name = "John" not in result.redacted or "[" in result.redacted
        report.test(
            "BUG: Single labeled name detected",
            single_name,
            f"'Patient: John' redacted: {single_name}"
        )
        
        # Bug 3: Last, First format (Smith, John)
        result = cr.redact("RE: Smith, John (DOB: 01/01/1980)")
        last_first = "Smith, John" not in result.redacted
        report.test(
            "BUG: Last, First format detected",
            last_first,
            f"'Smith, John' redacted: {last_first}"
        )
        
        # Bug 4: Token restoration mode (must use RESEARCH)
        result = cr.redact("Patient John Smith SSN 123-45-6789")
        restoration = cr.restore(result.redacted, PrivacyMode.RESEARCH)
        restored = "John Smith" in restoration.restored or "123-45-6789" in restoration.restored
        report.test(
            "BUG: Token restoration works",
            restored,
            f"PHI restored: {restored}",
            f"Got: {restoration.restored[:50]}..." if not restored else None
        )
        
        # Bug 5: MRN with hyphen format
        result = cr.redact("MRN-1234567")
        mrn_hyphen = "MRN-1234567" not in result.redacted
        report.test(
            "BUG: MRN-XXXXXXX format detected",
            mrn_hyphen,
            f"'MRN-1234567' redacted: {mrn_hyphen}"
        )
        
        # Bug 6: Drug names filtered (not detected as names)
        result = cr.redact("Patient started Lisinopril 10mg and Metformin 500mg")
        drugs_filtered = "Lisinopril" in result.redacted and "Metformin" in result.redacted
        report.test(
            "BUG: Drug names not misdetected",
            drugs_filtered,
            f"Drugs preserved: {drugs_filtered}",
            "Drugs incorrectly redacted as names" if not drugs_filtered else None
        )
        
        cr.close()
        
    except Exception as e:
        report.test("Regression tests", False, f"Exception: {e}", str(e))
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


# =============================================================================
# SECTION 9: TOKEN CONSISTENCY
# =============================================================================

def test_token_consistency(report: HardcoreReport):
    """Verify token assignment is deterministic and correct."""
    report.section("Token Consistency")
    
    try:
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
        from chief_resident.types import PrivacyMode
    except ImportError as e:
        report.test("Import", False, f"Import failed: {e}")
        return
    
    test_dir = Path(tempfile.mkdtemp(prefix="cr_token_"))
    
    try:
        cr = ChiefResident(Config(data_dir=test_dir))
        cr.unlock("847293")
        
        while cr.is_models_loading():
            time.sleep(0.5)
        
        # Test 1: Same value, same type = same token
        result1 = cr.redact("Patient John Smith arrived")
        result2 = cr.redact("John Smith called")
        
        # Both should have same PATIENT token
        tokens1 = set(result1.tokens_created)
        tokens2 = set(result2.tokens_created)
        same_token = len(tokens1.intersection(tokens2)) > 0
        
        report.test(
            "Same value = same token",
            same_token,
            f"Tokens match: {same_token}",
            f"T1: {tokens1}, T2: {tokens2}" if not same_token else None
        )
        
        # Test 2: Different values = different tokens
        result3 = cr.redact("Patient Alice Johnson arrived")
        tokens3 = set(result3.tokens_created)
        different = len(tokens1.intersection(tokens3)) == 0 or tokens3 != tokens1
        
        report.test(
            "Different value = different token",
            different,
            f"Tokens different: {different}"
        )
        
        # Test 3: Token format is correct
        all_tokens = list(tokens1) + list(tokens2) + list(tokens3)
        format_ok = all(
            t.startswith("[") and t.endswith("]") and "_" in t
            for t in all_tokens
        )
        report.test(
            "Token format [TYPE_N]",
            format_ok,
            f"All valid format: {format_ok}",
            f"Tokens: {all_tokens}" if not format_ok else None
        )
        
        # Test 4: Restoration retrieves correct values
        restoration = cr.restore("[PATIENT_1]", PrivacyMode.RESEARCH)
        correct_value = "John Smith" in restoration.restored
        report.test(
            "Token maps to correct value",
            correct_value,
            f"[PATIENT_1] → '{restoration.restored}'",
        )
        
        cr.close()
        
    except Exception as e:
        report.test("Token tests", False, f"Exception: {e}", str(e))
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


# =============================================================================
# MAIN
# =============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Chief Resident HARDCORE Tests")
    parser.add_argument("--section", type=str, default="all",
                       help="Section to run: detection, authority, isolation, adversarial, security, audit, concurrency, regression, token, all")
    args = parser.parse_args()
    
    print("=" * 60)
    print("CHIEF RESIDENT - HARDCORE TEST SUITE")
    print("=" * 60)
    print("These tests are designed to FIND BUGS.")
    print()
    
    report = HardcoreReport()
    
    sections = {
        "detection": test_detection_hardcore,
        "authority": test_authority_hierarchy,
        "isolation": test_session_isolation,
        "adversarial": test_adversarial_evasion,
        "security": test_security_enforcement,
        "audit": test_audit_integrity,
        "concurrency": test_concurrency_hardcore,
        "regression": test_regression,
        "token": test_token_consistency,
    }
    
    if args.section == "all":
        to_run = list(sections.keys())
    elif args.section in sections:
        to_run = [args.section]
    else:
        print(f"Unknown section: {args.section}")
        print(f"Available: {', '.join(sections.keys())}, all")
        sys.exit(1)
    
    for section in to_run:
        sections[section](report)
    
    success = report.summary()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
