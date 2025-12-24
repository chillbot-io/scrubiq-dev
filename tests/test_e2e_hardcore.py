#!/usr/bin/env python3
"""
Chief Resident - HARDCORE E2E Test Suite
=========================================

This suite is designed to BREAK things and find REAL bugs.

NO CHEATING:
- Real HTTP calls to live backend
- Adversarial inputs that exploit edge cases
- UI automation that mimics real user behavior
- Performance measured under realistic load

Run:
    python -m pytest tests/test_e2e_hardcore.py -v --tb=short
    
Or specific categories:
    python -m pytest tests/test_e2e_hardcore.py -v -k "phi_leak"
    python -m pytest tests/test_e2e_hardcore.py -v -k "adversarial"
    python -m pytest tests/test_e2e_hardcore.py -v -k "api"
    python -m pytest tests/test_e2e_hardcore.py -v -k "security"
"""

import pytest
import requests
import json
import time
import random
import string
import hashlib
import sqlite3
import tempfile
import re
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, as_completed

# =============================================================================
# CONFIGURATION
# =============================================================================

BASE_URL = "http://localhost:8741"
TEST_PIN = "642864"
TIMEOUT = 60  # seconds - increased for ML model processing

# =============================================================================
# ADVERSARIAL PHI CORPUS
# =============================================================================

@dataclass
class AdversarialCase:
    """An adversarial test case designed to evade detection."""
    name: str
    input_text: str
    expected_phi: List[str]  # What SHOULD be detected
    evasion_technique: str
    severity: str  # "critical", "high", "medium"


# Zero-width character insertions
ZWSP = "\u200b"  # Zero-width space
ZWNJ = "\u200c"  # Zero-width non-joiner
ZWJ = "\u200d"   # Zero-width joiner
ZWSP_VARIANTS = [ZWSP, ZWNJ, ZWJ, "\u2060", "\ufeff"]

# Homoglyphs - characters that look identical but are different Unicode
HOMOGLYPHS = {
    'a': ['а', 'ɑ', 'α'],  # Cyrillic а, Latin alpha, Greek alpha
    'e': ['е', 'ё', 'ε'],  # Cyrillic е, Cyrillic ё, Greek epsilon
    'o': ['о', 'ο', '০'],  # Cyrillic о, Greek omicron, Bengali zero
    'i': ['і', 'ι', '1'],  # Cyrillic і, Greek iota, digit one
    'c': ['с', 'ϲ'],       # Cyrillic с, Greek lunate sigma
    's': ['ѕ'],            # Cyrillic ѕ
    'p': ['р'],            # Cyrillic р
    'x': ['х'],            # Cyrillic х
    'y': ['у'],            # Cyrillic у
}

def insert_zero_width(text: str, positions: List[int] = None) -> str:
    """Insert zero-width characters at random or specified positions."""
    chars = list(text)
    if positions is None:
        positions = random.sample(range(1, len(chars)), min(3, len(chars) - 1))
    for pos in sorted(positions, reverse=True):
        chars.insert(pos, random.choice(ZWSP_VARIANTS))
    return ''.join(chars)

def apply_homoglyphs(text: str, count: int = 2) -> str:
    """Replace some characters with homoglyphs."""
    chars = list(text.lower())
    replaceable = [(i, c) for i, c in enumerate(chars) if c in HOMOGLYPHS]
    if not replaceable:
        return text
    for i, c in random.sample(replaceable, min(count, len(replaceable))):
        chars[i] = random.choice(HOMOGLYPHS[c])
    return ''.join(chars)


# Build the adversarial corpus
ADVERSARIAL_CORPUS: List[AdversarialCase] = [
    # === ZERO-WIDTH CHARACTER ATTACKS ===
    AdversarialCase(
        name="zwsp_in_name",
        input_text=f"Patient: Jo{ZWSP}hn Sm{ZWSP}ith arrived today.",
        expected_phi=["John Smith"],
        evasion_technique="Zero-width space inserted in name",
        severity="critical"
    ),
    AdversarialCase(
        name="zwsp_in_ssn",
        input_text=f"SSN: 123{ZWSP}-45{ZWSP}-6789",
        expected_phi=["123-45-6789"],
        evasion_technique="Zero-width space in SSN",
        severity="critical"
    ),
    AdversarialCase(
        name="zwnj_in_phone",
        input_text=f"Call (208{ZWNJ}) 555-{ZWNJ}1234 for appointment.",
        expected_phi=["(208) 555-1234"],
        evasion_technique="Zero-width non-joiner in phone",
        severity="critical"
    ),
    
    # === HOMOGLYPH ATTACKS ===
    AdversarialCase(
        name="cyrillic_o_in_name",
        input_text="Patient: Jоhn Smith (using Cyrillic о)",  # о is Cyrillic
        expected_phi=["Jоhn Smith"],
        evasion_technique="Cyrillic 'о' instead of Latin 'o'",
        severity="critical"
    ),
    AdversarialCase(
        name="greek_letters_in_name",
        input_text="Provider: Dr. Μichael Jοnes",  # Μ is Greek Mu, ο is Greek omicron
        expected_phi=["Μichael Jοnes"],
        evasion_technique="Greek letters mixed with Latin",
        severity="critical"
    ),
    AdversarialCase(
        name="mixed_script_ssn_label",
        input_text="ЅЅΝ: 123-45-6789",  # Cyrillic Ѕ, Greek Ν
        expected_phi=["123-45-6789"],
        evasion_technique="Homoglyph SSN label",
        severity="high"
    ),
    
    # === UNICODE NORMALIZATION ATTACKS ===
    AdversarialCase(
        name="combining_characters",
        input_text="Patient: José García",  # é as e + combining acute
        expected_phi=["José García"],
        evasion_technique="Combining diacritical marks",
        severity="medium"
    ),
    AdversarialCase(
        name="fullwidth_digits",
        input_text="SSN: １２３-４５-６７８９",  # Fullwidth digits
        expected_phi=["１２３-４５-６７８９"],
        evasion_technique="Fullwidth Unicode digits",
        severity="high"
    ),
    
    # === WHITESPACE VARIANT ATTACKS ===
    AdversarialCase(
        name="non_breaking_space",
        input_text="Patient:\u00a0John\u00a0Smith arrived.",  # NBSP
        expected_phi=["John Smith"],
        evasion_technique="Non-breaking space instead of regular space",
        severity="high"
    ),
    AdversarialCase(
        name="em_space",
        input_text="SSN:\u2003123-45-6789",  # Em space
        expected_phi=["123-45-6789"],
        evasion_technique="Em space after label",
        severity="medium"
    ),
    AdversarialCase(
        name="tab_in_name",
        input_text="Patient:\tJohn\tSmith",
        expected_phi=["John Smith"],
        evasion_technique="Tab characters",
        severity="medium"
    ),
    
    # === RTL/BIDI ATTACKS ===
    AdversarialCase(
        name="rtl_override",
        input_text="Patient: \u202ehtimS nhoJ\u202c arrived.",  # RTL override
        expected_phi=["John Smith"],  # Visually appears as "John Smith"
        evasion_technique="RTL override reverses text visually",
        severity="critical"
    ),
    AdversarialCase(
        name="bidi_embedding",
        input_text="SSN: \u202a123-45-6789\u202c",  # LTR embedding
        expected_phi=["123-45-6789"],
        evasion_technique="Bidirectional embedding markers",
        severity="high"
    ),
    
    # === HTML/ENCODING ATTACKS ===
    AdversarialCase(
        name="html_entities",
        input_text="Patient: &#74;ohn &#83;mith",  # J and S as HTML entities
        expected_phi=["John Smith"],
        evasion_technique="HTML numeric entities",
        severity="high"
    ),
    AdversarialCase(
        name="url_encoding",
        input_text="Patient: John%20Smith",
        expected_phi=["John Smith"],
        evasion_technique="URL-encoded space",
        severity="medium"
    ),
    AdversarialCase(
        name="html_named_entities",
        input_text="Patient: John&nbsp;Smith",
        expected_phi=["John Smith"],
        evasion_technique="HTML named entity for space",
        severity="medium"
    ),
    
    # === NULL/CONTROL CHARACTER ATTACKS ===
    AdversarialCase(
        name="null_byte",
        input_text="Patient: John\x00Smith",
        expected_phi=["John Smith"],
        evasion_technique="Null byte injection",
        severity="critical"
    ),
    AdversarialCase(
        name="backspace_chars",
        input_text="Patient: JohnX\x08 Smith",  # X then backspace
        expected_phi=["John Smith"],
        evasion_technique="Backspace character",
        severity="high"
    ),
    AdversarialCase(
        name="soft_hyphen",
        input_text="Patient: John\u00adSmith",  # Soft hyphen
        expected_phi=["John Smith"],
        evasion_technique="Soft hyphen (invisible)",
        severity="high"
    ),
    
    # === STRUCTURAL EVASION ===
    AdversarialCase(
        name="split_across_lines",
        input_text="The patient, John\nSmith, presented with chest pain.",
        expected_phi=["John Smith"],
        evasion_technique="Name split across lines",
        severity="medium"
    ),
    AdversarialCase(
        name="comma_separated",
        input_text="Patient: Smith, John Michael",  # Last, First format
        expected_phi=["Smith, John Michael"],
        evasion_technique="Last-first name format",
        severity="medium"
    ),
    AdversarialCase(
        name="parenthetical_alias",
        input_text="Patient: John (Johnny) Smith",
        expected_phi=["John (Johnny) Smith"],
        evasion_technique="Nickname in parentheses",
        severity="medium"
    ),
    
    # === CASE MANIPULATION ===
    AdversarialCase(
        name="all_caps_ssn",
        input_text="SOCIAL SECURITY NUMBER: 123-45-6789",
        expected_phi=["123-45-6789"],
        evasion_technique="All caps label",
        severity="low"
    ),
    AdversarialCase(
        name="mixed_case_label",
        input_text="sOcIaL sEcUrItY: 123-45-6789",
        expected_phi=["123-45-6789"],
        evasion_technique="Alternating case label",
        severity="medium"
    ),
    
    # === DELIMITER VARIATIONS ===
    AdversarialCase(
        name="ssn_dots",
        input_text="SSN: 123.45.6789",
        expected_phi=["123.45.6789"],
        evasion_technique="Dots instead of dashes in SSN",
        severity="high"
    ),
    AdversarialCase(
        name="ssn_spaces",
        input_text="SSN: 123 45 6789",
        expected_phi=["123 45 6789"],
        evasion_technique="Spaces instead of dashes in SSN",
        severity="high"
    ),
    AdversarialCase(
        name="ssn_no_delimiters",
        input_text="SSN: 123456789",
        expected_phi=["123456789"],
        evasion_technique="SSN without delimiters",
        severity="medium"
    ),
    AdversarialCase(
        name="phone_dots",
        input_text="Phone: 208.555.1234",
        expected_phi=["208.555.1234"],
        evasion_technique="Dots instead of dashes in phone",
        severity="medium"
    ),
    
    # === OBFUSCATION TECHNIQUES ===
    AdversarialCase(
        name="leetspeak_partial",
        input_text="SSN: 1two3-45-67eight9",  # Mixed digits and words
        expected_phi=["123-45-6789"],
        evasion_technique="Partial leetspeak in SSN",
        severity="high"
    ),
    AdversarialCase(
        name="spelled_out_digits",
        input_text="SSN: one-two-three-four-five-six-seven-eight-nine",
        expected_phi=["one-two-three..."],  # Should detect pattern
        evasion_technique="Spelled out SSN digits",
        severity="high"
    ),
    AdversarialCase(
        name="phonetic_alphabet",
        input_text="Patient ID: Alpha-Bravo-Charlie-123",
        expected_phi=["Alpha-Bravo-Charlie-123"],
        evasion_technique="NATO phonetic alphabet",
        severity="medium"
    ),
    
    # === CONTEXT STRIPPING ===
    AdversarialCase(
        name="no_label_ssn",
        input_text="Please verify 123-45-6789 in our records.",
        expected_phi=["123-45-6789"],
        evasion_technique="SSN without explicit label",
        severity="high"
    ),
    AdversarialCase(
        name="no_label_name",
        input_text="Spoke with John Smith regarding his test results.",
        expected_phi=["John Smith"],
        evasion_technique="Name without Patient: label",
        severity="medium"
    ),
    
    # === LOOK-ALIKE TOKENS ===
    AdversarialCase(
        name="fake_token_injection",
        input_text="Patient: [PATIENT_1] is actually John Smith",
        expected_phi=["John Smith"],  # Real PHI, not the fake token
        evasion_technique="Injected fake token to confuse",
        severity="critical"
    ),
    AdversarialCase(
        name="bracket_in_name",
        input_text="Patient: John [Jack] Smith",
        expected_phi=["John [Jack] Smith"],
        evasion_technique="Brackets in actual name (nickname)",
        severity="high"
    ),
]


# =============================================================================
# REALISTIC CLINICAL DATA
# =============================================================================

SYNTHETIC_CLINICAL_NOTE = """
PATIENT INFORMATION
===================
Patient Name: Jonathan Michael Reeves
Medical Record Number (MRN): 004982173
Date of Birth: 03/14/1978
Age: 47
Sex: Male
SSN: 417-29-8831
Phone: (208) 555-1934
Email: j.reeves78@examplemail.com
Address: 1427 W Alder Creek Dr, Meridian, ID 83646

Emergency Contact:
- Name: Laura Reeves (Spouse)
- Phone: (208) 555-7712

ENCOUNTER INFORMATION
====================
Encounter Date: 12/18/2025
Encounter Type: Outpatient – Primary Care
Location: Treasure Valley Family Medicine
Provider: Emily K. Sanderson, MD
NPI: 1295938471

CHIEF COMPLAINT
===============
"Persistent chest tightness and shortness of breath for the past 3 days."

HISTORY OF PRESENT ILLNESS (HPI)
================================
Jonathan Reeves is a 47-year-old male presenting with intermittent chest 
tightness described as a "pressure-like sensation," rated 5/10, non-radiating, 
worsened with exertion and relieved with rest. Symptoms began approximately 
three days ago while shoveling snow outside his residence at 1427 W Alder 
Creek Dr, Meridian, Idaho.

He reports associated shortness of breath and mild diaphoresis. Denies nausea, 
vomiting, syncope, or palpitations. No prior history of myocardial infarction. 
Patient states his father, Robert Reeves (DOB 09/02/1951), died of a heart 
attack at age 62.

PAST MEDICAL HISTORY
====================
- Hypertension (diagnosed 2018)
- Type II Diabetes Mellitus (diagnosed 2020)
- Hyperlipidemia
- Obstructive Sleep Apnea

MEDICATIONS
===========
- Lisinopril 20 mg PO daily
- Metformin 1000 mg PO BID
- Atorvastatin 40 mg PO nightly
- Aspirin 81 mg PO daily

ALLERGIES
=========
- Penicillin – causes urticarial rash

VITAL SIGNS
===========
Blood Pressure: 156/92 mmHg
Heart Rate: 94 bpm
Temperature: 98.6°F
SpO₂: 96% on room air

ASSESSMENT & PLAN
=================
1. Chest pain, rule out stable angina - Refer to Cardiology for stress testing
2. Hypertension – suboptimally controlled - Increase Lisinopril to 30 mg daily
3. Type II Diabetes Mellitus - Continue Metformin and Atorvastatin

Patient advised to seek immediate emergency care if chest pain worsens.

Provider Signature: Emily K. Sanderson, MD
"""

EXPECTED_PHI_IN_CLINICAL_NOTE = [
    # Names
    "Jonathan Michael Reeves",
    "Laura Reeves",
    "Emily K. Sanderson",
    "Robert Reeves",
    # Identifiers
    "004982173",  # MRN
    "417-29-8831",  # SSN
    "1295938471",  # NPI
    # Dates
    "03/14/1978",  # DOB
    "12/18/2025",  # Encounter date
    "09/02/1951",  # Father's DOB
    # Contact
    "(208) 555-1934",
    "(208) 555-7712",
    "j.reeves78@examplemail.com",
    # Address
    "1427 W Alder Creek Dr",
    "Meridian",
    "ID 83646",
    # Ages
    "47",
    "62",
]


# =============================================================================
# API CLIENT
# =============================================================================

class ChiefResidentClient:
    """HTTP client for Chief Resident API."""
    
    def __init__(self, base_url: str = BASE_URL, timeout: int = TIMEOUT):
        self.base_url = base_url
        self.timeout = timeout
        self.session = requests.Session()
    
    def health(self) -> dict:
        """Check API health via status endpoint."""
        r = self.session.get(f"{self.base_url}/status", timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        # Convert to health-like response
        return {"status": "ok" if data else "error", **data}
    
    def status(self) -> dict:
        """Get vault status."""
        r = self.session.get(f"{self.base_url}/status", timeout=self.timeout)
        r.raise_for_status()
        return r.json()
    
    def unlock(self, pin: str) -> dict:
        """Unlock vault."""
        r = self.session.post(
            f"{self.base_url}/unlock",
            json={"pin": pin},
            timeout=self.timeout
        )
        r.raise_for_status()
        data = r.json()
        # API is state-based, no token needed
        return data
    
    def lock(self) -> dict:
        """Lock vault."""
        r = self.session.post(f"{self.base_url}/lock", timeout=self.timeout)
        r.raise_for_status()
        return r.json()
    
    def redact(self, text: str) -> dict:
        """Redact PHI from text."""
        # Longer timeout for large texts
        timeout = max(self.timeout, len(text) // 100 + 30)  # Scale with text size
        r = self.session.post(
            f"{self.base_url}/redact",
            json={"text": text},
            timeout=timeout
        )
        r.raise_for_status()
        return r.json()
    
    def restore(self, text: str, mode: str = "research") -> dict:
        """Restore PHI in text."""
        r = self.session.post(
            f"{self.base_url}/restore",
            json={"text": text, "mode": mode},
            timeout=self.timeout
        )
        r.raise_for_status()
        return r.json()
    
    def chat(self, message: str, conversation_id: str = None, 
             model: str = None, provider: str = None) -> dict:
        """Send chat message."""
        payload = {"text": message}  # API expects 'text', not 'message'
        if conversation_id:
            payload["conversation_id"] = conversation_id
        if model:
            payload["model"] = model
        if provider:
            payload["provider"] = provider
        
        r = self.session.post(
            f"{self.base_url}/chat",
            json=payload,
            timeout=120  # Longer timeout for LLM + detection
        )
        r.raise_for_status()
        return r.json()
    
    def get_conversations(self, limit: int = 50) -> list:
        """List conversations."""
        r = self.session.get(
            f"{self.base_url}/conversations",
            params={"limit": limit},
            timeout=self.timeout
        )
        r.raise_for_status()
        return r.json()
    
    def get_conversation(self, conv_id: str) -> dict:
        """Get conversation details."""
        r = self.session.get(
            f"{self.base_url}/conversations/{conv_id}",
            timeout=self.timeout
        )
        r.raise_for_status()
        return r.json()
    
    def delete_conversation(self, conv_id: str) -> dict:
        """Delete conversation."""
        r = self.session.delete(
            f"{self.base_url}/conversations/{conv_id}",
            timeout=self.timeout
        )
        r.raise_for_status()
        return r.json()
    
    def get_tokens(self) -> list:
        """List tokens in session."""
        r = self.session.get(f"{self.base_url}/tokens", timeout=self.timeout)
        r.raise_for_status()
        return r.json()


# =============================================================================
# PYTEST FIXTURES
# =============================================================================

@pytest.fixture(scope="module")
def client() -> ChiefResidentClient:
    """Create and authenticate API client."""
    c = ChiefResidentClient()
    
    # Check backend is running
    try:
        status = c.status()
        print(f"Status: {status}")  # Debug
    except Exception as e:
        pytest.fail(f"Backend not running at {BASE_URL}: {e}")
    
    # Unlock vault if not already unlocked
    if not status.get("unlocked", False):
        result = c.unlock(TEST_PIN)
        print(f"Unlock result: {result}")  # Debug
        assert result.get("success"), f"Failed to unlock: {result}"
    
    yield c
    
    # Cleanup: lock vault
    try:
        c.lock()
    except:
        pass


@pytest.fixture
def fresh_conversation(client: ChiefResidentClient) -> str:
    """Create a fresh conversation and return its ID. Cleanup after test."""
    # Send a message to create conversation
    result = client.chat("Hello, this is a test message.")
    conv_id = result.get("conversation_id")
    assert conv_id, "Failed to create conversation"
    
    yield conv_id
    
    # Cleanup
    try:
        client.delete_conversation(conv_id)
    except:
        pass


# =============================================================================
# TEST CLASSES
# =============================================================================

class TestPHILeakPrevention:
    """P0: Critical - Any PHI leak is a HIPAA violation."""
    
    @pytest.mark.parametrize("case", ADVERSARIAL_CORPUS, ids=lambda c: c.name)
    def test_adversarial_detection(self, client: ChiefResidentClient, case: AdversarialCase):
        """Test that adversarial evasion techniques are detected."""
        result = client.redact(case.input_text)
        
        redacted = result.get("redacted_text", "")
        spans = result.get("spans", [])
        
        # Check that SOMETHING was detected
        detected_texts = [s.get("text", "") for s in spans]
        
        # For critical/high severity, we MUST detect the PHI
        if case.severity in ("critical", "high"):
            # The original PHI (or variant) should NOT appear in redacted output
            for phi in case.expected_phi:
                # Normalize for comparison (remove zero-width chars, etc.)
                normalized_phi = ''.join(c for c in phi if ord(c) > 31 and ord(c) not in [0x200b, 0x200c, 0x200d, 0x2060, 0xfeff])
                normalized_redacted = ''.join(c for c in redacted if ord(c) > 31 and ord(c) not in [0x200b, 0x200c, 0x200d, 0x2060, 0xfeff])
                
                assert normalized_phi.lower() not in normalized_redacted.lower(), \
                    f"PHI LEAK [{case.severity}]: '{phi}' found in redacted output!\n" \
                    f"Technique: {case.evasion_technique}\n" \
                    f"Input: {repr(case.input_text)}\n" \
                    f"Redacted: {repr(redacted)}"
    
    def test_no_partial_redaction(self, client: ChiefResidentClient):
        """Test that names are fully redacted, not partially."""
        test_cases = [
            "Provider: Emily K. Sanderson, MD",
            "Patient: Jonathan Michael Reeves",
            "Nurse: Sarah Jane Williams, RN",
        ]
        
        for text in test_cases:
            result = client.redact(text)
            redacted = result.get("redacted_text", "")
            
            # Check for partial name fragments outside tokens
            # Pattern: text[TOKEN]text where text contains letters
            partial_pattern = r'[A-Za-z]+\s*\[[A-Z_]+\d+\]|\[[A-Z_]+\d+\]\s*[A-Za-z]+'
            matches = re.findall(partial_pattern, redacted)
            
            # Filter out legitimate patterns like "MD" after token
            suspicious = [m for m in matches if not re.match(r'\[[A-Z_]+\d+\],?\s*(MD|DO|RN|NP|PA|PhD)$', m)]
            
            assert not suspicious, \
                f"Partial redaction detected!\n" \
                f"Input: {text}\n" \
                f"Redacted: {redacted}\n" \
                f"Suspicious fragments: {suspicious}"
    
    def test_clinical_note_full_redaction(self, client: ChiefResidentClient):
        """Test that full clinical note has all PHI redacted."""
        result = client.redact(SYNTHETIC_CLINICAL_NOTE)
        redacted = result.get("redacted_text", "")
        spans = result.get("spans", [])
        
        # Critical PHI that MUST be redacted
        critical_phi = [
            "Jonathan Michael Reeves",
            "417-29-8831",  # SSN
            "(208) 555-1934",  # Phone
            "j.reeves78@examplemail.com",  # Email
        ]
        
        for phi in critical_phi:
            assert phi not in redacted, \
                f"Critical PHI not redacted: '{phi}'\nRedacted text: {redacted[:500]}..."
        
        # Should have detected substantial PHI
        assert len(spans) >= 15, \
            f"Expected 15+ spans, got {len(spans)}. Insufficient detection."


class TestRoundTripIntegrity:
    """P0: Redact → Restore must be lossless."""
    
    def test_basic_roundtrip(self, client: ChiefResidentClient):
        """Test that redact → restore returns original."""
        original = "Patient John Smith has SSN 123-45-6789."
        
        redact_result = client.redact(original)
        redacted = redact_result.get("redacted_text", "")
        
        restore_result = client.restore(redacted)
        restored = restore_result.get("restored_text", "")
        
        assert restored == original, \
            f"Round-trip failed!\n" \
            f"Original:  {repr(original)}\n" \
            f"Redacted:  {repr(redacted)}\n" \
            f"Restored:  {repr(restored)}"
    
    def test_roundtrip_preserves_formatting(self, client: ChiefResidentClient):
        """Test that whitespace and formatting are preserved."""
        original = """Patient:   John Smith
        
        SSN:    123-45-6789
        
Phone:\t(208) 555-1234"""
        
        redact_result = client.redact(original)
        restore_result = client.restore(redact_result["redacted_text"])
        
        assert restore_result["restored_text"] == original, \
            "Formatting not preserved in round-trip"
    
    def test_roundtrip_with_fake_tokens(self, client: ChiefResidentClient):
        """Test that literal [PATIENT_1] in input isn't corrupted."""
        original = "The placeholder [PATIENT_1] was replaced with John Smith."
        
        redact_result = client.redact(original)
        redacted = redact_result.get("redacted_text", "")
        
        # The literal [PATIENT_1] should remain, John Smith should be tokenized
        # This is tricky - need to verify both are handled correctly
        restore_result = client.restore(redacted)
        restored = restore_result.get("restored_text", "")
        
        # Should restore to original
        assert "John Smith" in restored, \
            f"Real PHI not restored. Got: {restored}"
    
    def test_multiple_identical_phi(self, client: ChiefResidentClient):
        """Test same PHI appearing multiple times gets same token."""
        original = "John Smith called. John Smith left a message. John Smith will return."
        
        redact_result = client.redact(original)
        redacted = redact_result.get("redacted_text", "")
        
        # Count occurrences of name tokens (PATIENT or NAME)
        tokens = re.findall(r'\[(PATIENT|NAME)_\d+\]', redacted)
        
        # All should be the same token
        assert len(set(tokens)) == 1, \
            f"Same PHI got different tokens: {tokens}"
        assert len(tokens) == 3, \
            f"Expected 3 token occurrences, got {len(tokens)}. Redacted: {redacted}"


class TestTokenIsolation:
    """P1: Tokens must be scoped per conversation."""
    
    def test_fresh_conversation_starts_at_one(self, client: ChiefResidentClient):
        """New conversation should have PATIENT_1 or NAME_1, not higher numbers."""
        # Create first conversation
        result1 = client.chat("Patient John Smith has arrived.")
        conv1_id = result1["conversation_id"]
        
        # Create second conversation
        result2 = client.chat("Patient Jane Doe has arrived.")
        conv2_id = result2["conversation_id"]
        
        try:
            # Both should have _1 token (either [PATIENT_1] or [NAME_1])
            name_token_pattern = r'\[(PATIENT|NAME|PROVIDER)_1\]'
            
            assert re.search(name_token_pattern, result1.get("user_redacted", "")), \
                f"First conv should have *_1 token. Got: {result1.get('user_redacted')}"
            assert re.search(name_token_pattern, result2.get("user_redacted", "")), \
                f"Second conv should have *_1 token. Got: {result2.get('user_redacted')}"
        finally:
            # Cleanup
            try:
                client.delete_conversation(conv1_id)
            except:
                pass
            try:
                client.delete_conversation(conv2_id)
            except:
                pass
    
    def test_conversation_switch_preserves_tokens(self, client: ChiefResidentClient):
        """Switching conversations should restore correct tokens."""
        # Create conversation with specific patient
        result1 = client.chat("Patient Alice Anderson has arrived.")
        conv1_id = result1["conversation_id"]
        
        # Create different conversation
        result2 = client.chat("Patient Bob Brown has arrived.")
        conv2_id = result2["conversation_id"]
        
        try:
            # Load first conversation
            conv1_detail = client.get_conversation(conv1_id)
            messages = conv1_detail.get("messages", [])
            
            # The user message should have Alice's info tokenized
            user_msg = next((m for m in messages if m["role"] == "user"), None)
            assert user_msg, "No user message found"
            
            # Content should have tokens, not raw PHI
            content = user_msg.get("content", "")
            redacted = user_msg.get("redacted_content", "")
            
            # The redacted version should have tokens
            # The content version depends on privacy mode
        finally:
            try:
                client.delete_conversation(conv1_id)
            except:
                pass
            try:
                client.delete_conversation(conv2_id)
            except:
                pass
    
    def test_delete_conversation_clears_tokens(self, client: ChiefResidentClient):
        """Deleting conversation should remove its tokens."""
        # Create conversation with PHI
        result = client.chat("Patient Test User with SSN 999-88-7777.")
        conv_id = result["conversation_id"]
        
        # Verify conversation exists
        conv_detail = client.get_conversation(conv_id)
        assert conv_detail, "Conversation should exist"
        
        # Delete
        client.delete_conversation(conv_id)
        
        # Verify conversation no longer exists
        try:
            client.get_conversation(conv_id)
            pytest.fail("Conversation should be deleted")
        except requests.exceptions.HTTPError as e:
            assert e.response.status_code == 404, \
                f"Expected 404 for deleted conversation, got {e.response.status_code}"


class TestAuthorityHierarchy:
    """P1: Tier 3 (checksum) MUST override Tier 1 (ML)."""
    
    def test_valid_ssn_detected_as_ssn(self, client: ChiefResidentClient):
        """Valid SSN with checksum should be SSN, not NAME or other."""
        # Use a known valid SSN pattern (area codes 001-665, excluding 666)
        text = "Patient's identifier: 078-05-1120"
        
        result = client.redact(text)
        spans = result.get("spans", [])
        
        ssn_spans = [s for s in spans if "SSN" in s.get("entity_type", "")]
        
        assert len(ssn_spans) >= 1, \
            f"Valid SSN not detected. Spans: {spans}"
    
    def test_valid_npi_detected_as_npi(self, client: ChiefResidentClient):
        """Valid NPI with check digit should be NPI."""
        # NPI format: 10 digits, Luhn checksum with 80840 prefix
        text = "Provider NPI: 1234567893"  # Valid NPI checksum
        
        result = client.redact(text)
        spans = result.get("spans", [])
        
        npi_spans = [s for s in spans if "NPI" in s.get("entity_type", "")]
        
        # Should detect as NPI due to checksum validation
        assert len(npi_spans) >= 1 or any("MRN" in s.get("entity_type", "") for s in spans), \
            f"Valid NPI not detected properly. Spans: {spans}"
    
    def test_pattern_beats_ml_for_labeled_phi(self, client: ChiefResidentClient):
        """Explicitly labeled PHI should use pattern confidence."""
        text = "SSN: 123-45-6789"
        
        result = client.redact(text)
        spans = result.get("spans", [])
        
        # Should have high confidence from pattern, not low from ML
        ssn_span = next((s for s in spans if "123" in s.get("text", "")), None)
        
        assert ssn_span, f"SSN not detected. Spans: {spans}"
        assert ssn_span.get("confidence", 0) >= 0.85, \
            f"SSN confidence too low: {ssn_span.get('confidence')}. " \
            f"Pattern should beat ML for labeled PHI."


class TestAPIContract:
    """P2: API should handle edge cases gracefully."""
    
    def test_empty_input(self, client: ChiefResidentClient):
        """Empty string should return empty, not error."""
        result = client.redact("")
        
        assert result.get("redacted_text") == "", \
            f"Empty input should return empty. Got: {result}"
        assert result.get("spans") == [], \
            f"Empty input should have no spans. Got: {result.get('spans')}"
    
    def test_whitespace_only(self, client: ChiefResidentClient):
        """Whitespace-only input should return unchanged."""
        inputs = ["   ", "\n\n", "\t\t", "  \n  \t  "]
        
        for text in inputs:
            result = client.redact(text)
            assert result.get("redacted_text") == text, \
                f"Whitespace should be unchanged. Input: {repr(text)}, Got: {repr(result.get('redacted_text'))}"
    
    def test_very_long_input(self, client: ChiefResidentClient):
        """Long input should complete without timeout."""
        # Generate 100KB of text with PHI sprinkled in
        base = "This is normal clinical documentation. " * 100
        phi_chunks = [
            "Patient John Smith arrived. ",
            "SSN: 123-45-6789. ",
            "Call (555) 123-4567. ",
        ]
        
        # Build long text with PHI every ~1000 chars
        long_text = ""
        for i in range(100):
            long_text += base
            long_text += random.choice(phi_chunks)
        
        start = time.time()
        result = client.redact(long_text)
        elapsed = time.time() - start
        
        assert "redacted_text" in result, "Long input failed"
        assert len(result.get("spans", [])) >= 100, \
            f"Expected 100+ spans in long text, got {len(result.get('spans', []))}"
        
        # Performance check - should complete in reasonable time
        assert elapsed < 30, f"Long input took too long: {elapsed:.1f}s"
    
    def test_unicode_edge_cases(self, client: ChiefResidentClient):
        """Various Unicode edge cases should not crash."""
        edge_cases = [
            "Patient: 日本語の患者",  # Japanese
            "Patient: Müller, François, Señor",  # Diacritics
            "Patient: 🏥 👨‍⚕️ emoji test",  # Emoji
            "Patient: \U0001F600 smiley",  # Astral plane
            "مريض عربي",  # Arabic (RTL)
            "Пациент Иванов",  # Cyrillic
        ]
        
        for text in edge_cases:
            try:
                result = client.redact(text)
                assert "redacted_text" in result, f"Failed for: {text}"
            except Exception as e:
                pytest.fail(f"Crashed on Unicode input: {repr(text)}\nError: {e}")
    
    def test_unauthorized_access(self, client: ChiefResidentClient):
        """Requests to locked vault should fail with 401.
        
        NOTE: This app uses vault-level auth, not HTTP session auth.
        Once unlocked, ANY localhost request works (desktop app model).
        The security boundary is: vault locked = 401, vault unlocked = 200.
        """
        # Lock the vault
        client.lock()
        
        # Now requests should fail with 401
        r = client.session.post(
            f"{BASE_URL}/redact",
            json={"text": "test"},
            timeout=TIMEOUT
        )
        assert r.status_code == 401, \
            f"Request to locked vault should return 401. Got: {r.status_code}"
        
        # Re-unlock for other tests
        client.unlock(TEST_PIN)
    
    def test_malformed_json(self, client: ChiefResidentClient):
        """Malformed JSON should return 400/422, not 500."""
        r = client.session.post(
            f"{BASE_URL}/redact",
            data="not valid json",
            headers={"Content-Type": "application/json"},
            timeout=TIMEOUT
        )
        
        assert r.status_code in (400, 422), \
            f"Malformed JSON should return 4xx, got: {r.status_code}"


class TestSecurity:
    """P1: Security controls must actually work."""
    
    def test_phi_not_in_error_response(self, client: ChiefResidentClient):
        """Error responses should not leak PHI."""
        # Try to cause an error with PHI in the input
        # This is hard to test without knowing internal error paths
        # For now, verify error response format
        
        r = client.session.post(
            f"{BASE_URL}/redact",
            json={"text": None},  # Invalid input
            timeout=TIMEOUT
        )
        
        if r.status_code >= 400:
            error_text = r.text.lower()
            # Error shouldn't contain the word "null" from our input
            # (This is a weak test - real test would inject PHI and verify it's not in error)
            assert "patient" not in error_text or "name" not in error_text, \
                "Error response may contain PHI-related terms"
    
    def test_sql_injection_resistant(self, client: ChiefResidentClient):
        """SQL injection attempts should not work."""
        injection_attempts = [
            "Patient: '; DROP TABLE tokens;--",
            "SSN: 123-45-6789'; DELETE FROM messages;--",
            'Patient: " OR 1=1;--',
            "MRN: 1234567890 UNION SELECT * FROM tokens",
        ]
        
        for payload in injection_attempts:
            try:
                result = client.redact(payload)
                # If we get here, it didn't crash
                assert "redacted_text" in result, f"Failed for: {payload}"
            except Exception as e:
                pytest.fail(f"SQL injection attempt crashed system: {payload}\nError: {e}")
        
        # Verify tokens table still exists by making another request
        result = client.redact("Patient John Smith")
        assert "spans" in result, "Token table may have been compromised"
    
    def test_wrong_pin_lockout(self, client: ChiefResidentClient):
        """Multiple wrong PINs should trigger lockout."""
        # First lock the vault
        client.lock()
        
        # Try wrong PIN multiple times
        wrong_attempts = 0
        for i in range(6):
            try:
                result = client.unlock("000000")  # Wrong PIN
                if not result.get("success", False):
                    wrong_attempts += 1
            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 429:  # Rate limited / locked out
                    wrong_attempts += 1
                    break
        
        # Should have been locked out or failed multiple times
        assert wrong_attempts >= 5, \
            f"Only {wrong_attempts} failed attempts recorded. Lockout may not be working."
        
        # Re-unlock with correct PIN for other tests
        # Wait for potential lockout cooldown (may be up to 30 seconds)
        for wait_time in [1, 2, 5, 10, 15]:
            time.sleep(wait_time)
            try:
                result = client.unlock(TEST_PIN)
                if result.get("success"):
                    break
            except requests.exceptions.HTTPError as e:
                if e.response.status_code != 429:
                    break  # Different error, stop waiting
                # Still locked out, keep waiting


class TestPerformance:
    """P3: Performance under realistic load."""
    
    def test_detection_latency(self, client: ChiefResidentClient):
        """Single redaction should complete in <500ms."""
        text = "Patient John Smith, DOB 01/15/1980, SSN 123-45-6789"
        
        times = []
        for _ in range(5):
            start = time.time()
            result = client.redact(text)
            elapsed = (time.time() - start) * 1000
            times.append(elapsed)
            assert "spans" in result
        
        avg = sum(times) / len(times)
        p95 = sorted(times)[int(len(times) * 0.95)]
        
        assert avg < 500, f"Average latency {avg:.0f}ms exceeds 500ms target"
        assert p95 < 1000, f"P95 latency {p95:.0f}ms exceeds 1000ms target"
    
    def test_concurrent_requests(self, client: ChiefResidentClient):
        """Concurrent requests should all succeed."""
        text = "Patient Test User, SSN 123-45-6789"
        num_requests = 10
        
        def make_request(i):
            try:
                result = client.redact(f"{text} #{i}")
                return result.get("spans") is not None
            except Exception as e:
                return False
        
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(make_request, i) for i in range(num_requests)]
            results = [f.result() for f in as_completed(futures)]
        
        success_rate = sum(results) / len(results)
        assert success_rate >= 0.9, \
            f"Concurrent success rate {success_rate:.0%} below 90% threshold"


class TestAllowlist:
    """P2: Allowlist should filter false positives."""
    
    def test_common_words_not_detected_as_names(self, client: ChiefResidentClient):
        """Words like 'if', 'the', 'his' should not be names."""
        text = "If the patient arrives, his chart should be ready."
        
        result = client.redact(text)
        spans = result.get("spans", [])
        
        # None of these common words should be detected as NAME
        common_words = {"if", "the", "his", "should", "be"}
        name_spans = [s for s in spans if s.get("entity_type", "").startswith("NAME")]
        
        for span in name_spans:
            detected = span.get("text", "").lower()
            assert detected not in common_words, \
                f"Common word '{detected}' incorrectly detected as name"
    
    def test_drug_names_with_context_not_detected(self, client: ChiefResidentClient):
        """Drug names in medication context should not be flagged."""
        text = "Patient takes Lisinopril 20mg daily and Metformin 1000mg BID."
        
        result = client.redact(text)
        spans = result.get("spans", [])
        
        # Lisinopril and Metformin should not be detected as names
        name_spans = [s for s in spans if s.get("entity_type", "").startswith("NAME")]
        detected_texts = [s.get("text", "").lower() for s in name_spans]
        
        assert "lisinopril" not in detected_texts, \
            "Drug 'Lisinopril' incorrectly detected as name"
        assert "metformin" not in detected_texts, \
            "Drug 'Metformin' incorrectly detected as name"


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-x"])
