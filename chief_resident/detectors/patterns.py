"""Tier 2: Pattern-based detectors.

CHANGELOG (v2.0):
- Fixed multi-line ADDRESS detection (discharge summary format)
- Fixed Irish/Scottish names (O'Connor, McDonald, MacArthur)
- NAME_PROVIDER now includes Dr./Doctor prefix in span
- NAME_PROVIDER now includes credentials suffix in span (, RN, PA-C, etc.)
- Added single-word provider names ("Dr. Ali")
- Added electronic signature context patterns
- Expanded credential list (DNP, APRN, PA-C, FNP, CNM, DPM, DDS, DMD, OD, DC)
- Added VIN (Vehicle Identification Number) - HIPAA required
- Added Credit Card detection with Luhn validation
- Added Device Serial Number patterns
- Added expanded relative/family name patterns
- Added Military ID patterns (EDIPI)
"""

import re
from typing import List, Tuple

from ..types import Span, Tier
from .base import BaseDetector


# ============================================================================
# PATTERN DEFINITIONS
# ============================================================================

# Each pattern is (regex, entity_type, confidence, group_index)
# group_index is which capture group contains the value (default 0 = whole match)

PATTERNS: List[Tuple[re.Pattern, str, float, int]] = []


def add_pattern(pattern: str, entity_type: str, confidence: float, group: int = 0, flags: int = 0):
    """Helper to add patterns."""
    PATTERNS.append((re.compile(pattern, flags), entity_type, confidence, group))


# === Phone Numbers ===
add_pattern(r'\((\d{3})\)\s*(\d{3})[-.]?(\d{4})', 'PHONE', 0.90)
add_pattern(r'\b(\d{3})[-.](\d{3})[-.](\d{4})\b', 'PHONE', 0.85)
# International formats - no leading \b since + isn't a word character
add_pattern(r'(?:^|(?<=\s))\+1[-.\s]?(\d{3})[-.\s]?(\d{3})[-.\s]?(\d{4})\b', 'PHONE', 0.90)
add_pattern(r'(?:^|(?<=\s))\+\d{1,3}[-.\s]?\d{1,4}[-.\s]?\d{1,4}[-.\s]?\d{1,9}\b', 'PHONE', 0.85)
# Labeled phone - tighter pattern: only digits, spaces, dashes, parens, plus
add_pattern(r'(?:phone|tel|fax|call|contact)[:\s]+([()\d\s+.-]{10,20})', 'PHONE', 0.92, 1, re.I)

# === Email ===
add_pattern(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', 'EMAIL', 0.95)
add_pattern(r'(?:email|e-mail)[:\s]+([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,})', 'EMAIL', 0.96, 1, re.I)

# === Dates ===
add_pattern(r'\b(\d{1,2})/(\d{1,2})/(\d{4})\b', 'DATE', 0.70)
add_pattern(r'\b(\d{1,2})-(\d{1,2})-(\d{4})\b', 'DATE', 0.70)
add_pattern(r'\b(\d{4})-(\d{1,2})-(\d{1,2})\b', 'DATE', 0.70)
add_pattern(r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b', 'DATE', 0.75, 0, re.I)
add_pattern(r'\b\d{1,2}\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b', 'DATE', 0.75, 0, re.I)
# Abbreviated month names: "Oct 11, 1984", "Mar 19, 1988"
add_pattern(r'\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+\d{1,2},?\s+\d{4}\b', 'DATE', 0.75, 0, re.I)
add_pattern(r'\b\d{1,2}\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+\d{4}\b', 'DATE', 0.75, 0, re.I)
# DOB with abbreviated months
add_pattern(r'(?:DOB|Date\s+of\s+Birth|Birth\s*date)[:\s]+((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+\d{1,2},?\s+\d{4})', 'DATE_DOB', 0.95, 1, re.I)
add_pattern(r'(?:DOB|Date\s+of\s+Birth|Birth\s*date)[:\s]+(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})', 'DATE_DOB', 0.95, 1, re.I)
add_pattern(r'(?:admission|admit|discharge)[:\s]+(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})', 'DATE', 0.90, 1, re.I)

# === Time ===
# Safe Harbor requires removal of time elements (they're part of date under HIPAA)
# Standard 12-hour: "11:30 PM", "9:42 AM", "11:30PM"
add_pattern(r'\b(\d{1,2}:\d{2}\s*(?:AM|PM|am|pm|a\.m\.|p\.m\.))\b', 'TIME', 0.88, 0, re.I)
# With seconds: "11:30:45 PM"
add_pattern(r'\b(\d{1,2}:\d{2}:\d{2}\s*(?:AM|PM|am|pm|a\.m\.|p\.m\.))\b', 'TIME', 0.88, 0, re.I)
# Contextual: "at 3:30 PM", "@ 11:45"
add_pattern(r'(?:at|@)\s*(\d{1,2}:\d{2}\s*(?:AM|PM|am|pm)?)\b', 'TIME', 0.85, 1, re.I)
# Labeled: "Time: 14:30", "recorded at 2:15 PM"
add_pattern(r'(?:time|recorded|documented|signed)[:\s]+(\d{1,2}:\d{2}(?::\d{2})?\s*(?:AM|PM|am|pm)?)', 'TIME', 0.90, 1, re.I)

# === Age ===
# Standard forms: "46 years old", "46 year old"
add_pattern(r'\b(\d{1,3})\s*(?:year|yr)s?\s*old\b', 'AGE', 0.90, 1, re.I)
# Hyphenated form: "46-year-old" (common in clinical notes)
add_pattern(r'\b(\d{1,3})[-‐‑–—]\s*(?:year|yr)s?[-‐‑–—]\s*old\b', 'AGE', 0.90, 1, re.I)
# Abbreviations: "46 y/o", "46y/o", "46 yo", "46yo"
add_pattern(r'\b(\d{1,3})\s*y/?o\b', 'AGE', 0.88, 1, re.I)
# Labeled: "age 46", "aged 46"
add_pattern(r'\b(?:age|aged)[:\s]+(\d{1,3})\b', 'AGE', 0.92, 1, re.I)  # \b prevents matching "Page 123"


# ============================================================================
# NAME PATTERNS
# ============================================================================

# === Name Components ===
# Name part: MUST start with capital letter (proper noun)
# Unicode: include common accented characters (José, François)
# FIXED: Support Irish/Scottish names like O'Connor, O'Brien, McDonald, MacArthur
# Pattern: Capital + lowercase + optional (apostrophe/hyphen + Capital + lowercase)
_NAME = r"[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ''-]*(?:[''-][A-ZÀ-ÖØ-Þa-zà-öø-ÿ][a-zà-öø-ÿ]*)?"

# Multi-part names: handles "Mary Anne", "Jean-Pierre", "van der Berg"
_NAME_PART = r"(?:[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ''-]*(?:[''-][A-ZÀ-ÖØ-Þa-zà-öø-ÿ][a-zà-öø-ÿ]*)?)"

# Use [ \t]+ (horizontal whitespace) NOT \s+ (which includes newlines)

# === Initials patterns (J. Wilson, A. Smith, R.J. Thompson) ===
# Single initial: "J. Wilson" or "J Wilson" (with optional period)
_INITIAL = r"[A-Z]\.?"
# Double initial: "R.J." or "R. J." or "RJ"
_DOUBLE_INITIAL = r"[A-Z]\.?\s*[A-Z]\.?"

# === Credential Suffixes (comprehensive list) ===
# Medical doctors, nurses, physician assistants, pharmacists, therapists, dentists, etc.
_CREDENTIALS = (
    r'(?:MD|DO|MBBS|'                           # Medical doctors
    r'RN|BSN|MSN|LPN|LVN|CNA|'                  # Nurses
    r'NP|FNP|ANP|PNP|ACNP|AGNP|WHNP|'          # Nurse practitioners
    r'DNP|APRN|CNM|CNS|CRNA|'                   # Advanced practice nurses
    r'PA|PA-C|'                                  # Physician assistants
    r'PhD|PharmD|RPh|'                          # Pharmacists/researchers
    r'DPM|DPT|OT|OTR|PT|'                       # Podiatry, therapy
    r'DDS|DMD|RDH|'                             # Dentistry
    r'OD|'                                       # Optometry
    r'DC|'                                       # Chiropractic
    r'LCSW|LMFT|LPC|LMHC|PsyD|'                 # Mental health
    r'RT|RRT|CRT|'                              # Respiratory therapy
    r'EMT|EMT-P|Paramedic|'                     # Emergency medical
    r'MA|CMA|RMA|CCMA)'                         # Medical assistants
)

# === PROVIDER PATTERNS WITH TITLE AND CREDENTIALS ===
# These patterns capture the FULL span including Dr./Doctor prefix and credential suffixes

# Single-word provider name with Dr.: "Dr. Ali", "Dr. Singh" (common in consult notes)
add_pattern(rf'((?:Dr\.?|Doctor)[ \t]+{_NAME})\b', 'NAME_PROVIDER', 0.88, 1, re.I)

# Dr./Doctor + First Last: "Dr. John Smith", "Doctor Jane Doe"
add_pattern(rf'((?:Dr\.?|Doctor)[ \t]+{_NAME}(?:[ \t]+{_NAME}){{1,2}})', 'NAME_PROVIDER', 0.94, 1, re.I)

# Dr./Doctor + Initial + Last: "Dr. J. Smith", "Dr. R.J. Thompson"
add_pattern(rf'((?:Dr\.?|Doctor)[ \t]+{_INITIAL}[ \t]+{_NAME})', 'NAME_PROVIDER', 0.90, 1, re.I)
add_pattern(rf'((?:Dr\.?|Doctor)[ \t]+{_DOUBLE_INITIAL}[ \t]+{_NAME})', 'NAME_PROVIDER', 0.90, 1, re.I)

# Name + Credentials (no Dr.): "John Smith, MD", "Jane Doe, RN", "S. Roberts, DNP"
add_pattern(rf'({_NAME}(?:[ \t]+{_NAME}){{0,2}},?\s*{_CREDENTIALS})\b', 'NAME_PROVIDER', 0.92, 1, re.I)
add_pattern(rf'({_INITIAL}[ \t]+{_NAME},?\s*{_CREDENTIALS})\b', 'NAME_PROVIDER', 0.90, 1, re.I)
add_pattern(rf'({_DOUBLE_INITIAL}[ \t]+{_NAME},?\s*{_CREDENTIALS})\b', 'NAME_PROVIDER', 0.90, 1, re.I)

# Dr. + Name + Credentials: "Dr. John Smith, MD" (redundant but occurs)
add_pattern(rf'((?:Dr\.?|Doctor)[ \t]+{_NAME}(?:[ \t]+{_NAME}){{0,2}},?\s*{_CREDENTIALS})\b', 'NAME_PROVIDER', 0.95, 1, re.I)

# Electronic signature context (high confidence): "Electronically signed by: Joyce Kim, RN"
add_pattern(rf'(?:Electronically\s+signed|E-signed|Authenticated|Verified|Approved)\s+(?:by)[:\s]+({_NAME}(?:[ \t]+{_NAME}){{0,2}},?\s*{_CREDENTIALS})', 'NAME_PROVIDER', 0.96, 1, re.I)
add_pattern(rf'(?:Electronically\s+signed|E-signed|Authenticated|Verified|Approved)\s+(?:by)[:\s]+((?:Dr\.?|Doctor)[ \t]+{_NAME}(?:[ \t]+{_NAME}){{0,2}})', 'NAME_PROVIDER', 0.96, 1, re.I)

# Lab/clinical context: "drawn by J. Wilson" "reviewed by A. Smith MD"
add_pattern(rf'(?:drawn|reviewed|verified|reported|signed|approved|dictated|transcribed|entered|ordered)\s+(?:by|per)[:\s]+({_NAME}(?:[ \t]+{_NAME}){{0,2}},?\s*{_CREDENTIALS})', 'NAME_PROVIDER', 0.88, 1, re.I)
add_pattern(rf'(?:drawn|reviewed|verified|reported|signed|approved|dictated|transcribed|entered|ordered)\s+(?:by|per)[:\s]+({_INITIAL}[ \t]+{_NAME})', 'NAME_PROVIDER', 0.72, 1)
add_pattern(rf'(?:drawn|reviewed|verified|reported|signed|approved|dictated|transcribed|entered|ordered)\s+(?:by|per)[:\s]+({_DOUBLE_INITIAL}[ \t]+{_NAME})', 'NAME_PROVIDER', 0.72, 1)

# cc: list context: "cc: Dr. M. Brown, Cardiology"
add_pattern(rf'(?:cc|CC)[:\s]+((?:Dr\.?|Doctor)[ \t]+{_NAME}(?:[ \t]+{_NAME}){{0,2}})', 'NAME_PROVIDER', 0.85, 1, re.I)
add_pattern(rf'(?:cc|CC)[:\s]+({_NAME}(?:[ \t]+{_NAME}){{0,2}},?\s*{_CREDENTIALS})', 'NAME_PROVIDER', 0.85, 1, re.I)

# Nurse/NP/PA with name: "Nurse Jane Smith", "NP John Doe"
add_pattern(rf'(?:Nurse|NP|PA|RN)[:\s]+({_NAME}(?:[ \t]+{_NAME}){{0,2}})', 'NAME_PROVIDER', 0.85, 1, re.I)

# Provider with label - IMPORTANT: Middle initial requires period
_MIDDLE_INITIAL = r"[A-Z]\."

# Primary patterns - First Last, First Middle Last
add_pattern(rf'(?:Provider|Attending|Referring|Ordering|Treating|Primary\s+Care|Consultant)[:\s]+({_NAME}(?:[ \t]+{_NAME}){{1,2}})', 'NAME_PROVIDER', 0.94, 1, re.I)
add_pattern(rf'(?:Provider|Attending|Referring|Ordering|Treating|Primary\s+Care|Consultant)[:\s]+((?:Dr\.?|Doctor)[ \t]+{_NAME}(?:[ \t]+{_NAME}){{0,2}})', 'NAME_PROVIDER', 0.95, 1, re.I)
# With middle initial (period required): "Provider: Jonathan K. Kim"
add_pattern(rf'(?:Provider|Attending|Referring|Ordering|Treating|Primary\s+Care)[:\s]+({_NAME}[ \t]+{_MIDDLE_INITIAL}[ \t]+{_NAME})', 'NAME_PROVIDER', 0.94, 1)
# Signature patterns
add_pattern(rf'(?:Provider\s+Signature)[:\s]*({_NAME}(?:[ \t]+{_NAME}){{1,2}})', 'NAME_PROVIDER', 0.94, 1, re.I)
add_pattern(rf'(?:Provider\s+Signature)[:\s]*({_NAME}[ \t]+{_MIDDLE_INITIAL}[ \t]+{_NAME})', 'NAME_PROVIDER', 0.94, 1)

# === PATIENT NAME PATTERNS ===

# Patient labeled patterns
add_pattern(rf'(?:Patient(?:\s+Name)?|Pt)[:\s]+({_NAME}(?:[ \t]+{_NAME}){{1,3}})', 'NAME_PATIENT', 0.92, 1, re.I)
add_pattern(rf'(?:Name)[:\s]+({_NAME}(?:[ \t]+{_NAME}){{1,3}})', 'NAME_PATIENT', 0.88, 1, re.I)
add_pattern(rf'(?:RE|Re|Regarding)[:\s]+({_NAME}(?:[ \t]+{_NAME}){{1,3}})\s*\(', 'NAME_PATIENT', 0.90, 1, re.I)
# Last, First format common in referrals: "RE: Smith, John" - capture as "Smith, John"
add_pattern(rf'(?:RE|Re|Regarding)[:\s]+({_NAME},\s*{_NAME}(?:[ \t]+{_NAME}){{0,1}})', 'NAME_PATIENT', 0.90, 1, re.I)

# Single labeled name: "Patient: John" - requires explicit label
add_pattern(rf'(?:Patient)[:\s]+({_NAME})\b', 'NAME_PATIENT', 0.75, 1, re.I)

# Patient names with initials: "Patient: A. Whitaker", "Patient: A. B. Smith"
add_pattern(rf'(?:Patient(?:\s+Name)?|Pt)[:\s]+({_INITIAL}[ \t]+{_NAME})', 'NAME_PATIENT', 0.90, 1, re.I)
add_pattern(rf'(?:Patient(?:\s+Name)?|Pt)[:\s]+({_DOUBLE_INITIAL}[ \t]+{_NAME})', 'NAME_PATIENT', 0.90, 1, re.I)
# Patient names with middle initial: "Patient: John A. Smith"
add_pattern(rf'(?:Patient(?:\s+Name)?|Pt)[:\s]+({_NAME}[ \t]+{_INITIAL}[ \t]+{_NAME})', 'NAME_PATIENT', 0.92, 1, re.I)

# Last, First format without RE: prefix (common in headers/lists)
# "Smith, John" - only when followed by context like DOB, MRN, or newline
add_pattern(rf'({_NAME}),\s+({_NAME})(?=\s*(?:\(|DOB|MRN|SSN|\d{{1,2}}/|\n))', 'NAME_PATIENT', 0.72, 0)

# Last, First in prescription/order context: "prescribed to Smith, John"
add_pattern(rf'(?:prescribed|ordered|given|administered|dispensed)\s+(?:to|for)\s+({_NAME},\s+{_NAME})', 'NAME_PATIENT', 0.75, 1, re.I)

# Inline names: "the patient, John Smith, arrived" - comma-delimited name
add_pattern(rf'(?:(?:the)\s+)?(?:patient),\s+({_NAME}(?:[ \t]+{_NAME}){{1,2}}),', 'NAME_PATIENT', 0.78, 1, re.I)

# Patient patterns - Mr/Mrs/Ms/Miss indicate patient (non-provider) in clinical context
add_pattern(rf'(?:Mr\.?|Mrs\.?|Ms\.?|Miss)[ \t]+({_NAME}(?:[ \t]+{_NAME}){{0,2}})', 'NAME_PATIENT', 0.90, 1, re.I)
# With initials: "Mr. A. Whitaker", "Mrs. A. B. Smith"
add_pattern(rf'(?:Mr\.?|Mrs\.?|Ms\.?|Miss)[ \t]+({_INITIAL}[ \t]+{_NAME})', 'NAME_PATIENT', 0.90, 1, re.I)
add_pattern(rf'(?:Mr\.?|Mrs\.?|Ms\.?|Miss)[ \t]+({_DOUBLE_INITIAL}[ \t]+{_NAME})', 'NAME_PATIENT', 0.90, 1, re.I)
# With middle initial: "Mr. John A. Smith"
add_pattern(rf'(?:Mr\.?|Mrs\.?|Ms\.?|Miss)[ \t]+({_NAME}[ \t]+{_INITIAL}[ \t]+{_NAME})', 'NAME_PATIENT', 0.92, 1, re.I)

# === RELATIVE/FAMILY NAME PATTERNS ===

# Explicit labels
add_pattern(rf'(?:Emergency\s+Contact|Next\s+of\s+Kin|NOK)[:\s]+({_NAME}(?:[ \t]+{_NAME}){{0,3}})', 'NAME_RELATIVE', 0.88, 1, re.I)
add_pattern(rf'(?:Spouse|Partner|Guardian|Caregiver)[:\s]+({_NAME}(?:[ \t]+{_NAME}){{0,2}})', 'NAME_RELATIVE', 0.88, 1, re.I)

# Relationship context: "husband John", "wife Mary", "son Michael"
add_pattern(rf'(?:husband|wife|spouse|partner|son|daughter|mother|father|brother|sister|parent|child|guardian)\s+({_NAME}(?:[ \t]+{_NAME}){{0,2}})', 'NAME_RELATIVE', 0.82, 1, re.I)
# Possessive: "patient's husband John", "her mother Mary"
add_pattern(rf'(?:patient\'?s?|his|her|their)\s+(?:husband|wife|spouse|partner|son|daughter|mother|father|brother|sister|parent|child)\s+({_NAME}(?:[ \t]+{_NAME}){{0,2}})', 'NAME_RELATIVE', 0.85, 1, re.I)
# "mother's name is Sarah", "father is John Smith"
add_pattern(rf'(?:mother|father|spouse|partner|guardian)(?:\'s\s+name)?\s+(?:is|was)\s+({_NAME}(?:[ \t]+{_NAME}){{0,2}})', 'NAME_RELATIVE', 0.80, 1, re.I)


# ============================================================================
# MEDICAL IDENTIFIERS
# ============================================================================

# === Medical Record Numbers ===
add_pattern(r'(?:MRN|Medical\s+Record)[:\s#]+([A-Z]*-?\d{6,12}[A-Z]*)', 'MRN', 0.95, 1, re.I)
add_pattern(r'\b(MRN-\d{6,12})\b', 'MRN', 0.92, 1, re.I)  # Bare MRN-1234567 format
add_pattern(r'(?:patient\s+ID|patient\s*#|pt\s+ID)[:\s#]+([A-Z]*-?\d{6,12}[A-Z]*)', 'MRN', 0.88, 1, re.I)  # "patient ID" variant
add_pattern(r'(?:Encounter|Visit)[:\s#]+([A-Z]*\d{6,12}[A-Z]*)', 'ENCOUNTER_ID', 0.90, 1, re.I)
add_pattern(r'(?:Accession|Lab)[:\s#]+([A-Z]*\d{6,12}[A-Z]*)', 'ACCESSION_ID', 0.90, 1, re.I)

# === NPI (National Provider Identifier) ===
# NPI is a 10-digit number with Luhn checksum (same algorithm as credit cards)
# Labeled: "NPI: 1234567890", "NPI# 1234567890"
add_pattern(r'(?:NPI)[:\s#]+(\d{10})\b', 'NPI', 0.95, 1, re.I)
# Contextual: "provider NPI 1234567890"
add_pattern(r'(?:provider|physician|prescriber|ordering)\s+NPI[:\s#]*(\d{10})\b', 'NPI', 0.92, 1, re.I)
# DEA number (provider controlled substance license): 2 letters + 7 digits
add_pattern(r'(?:DEA)[:\s#]+([A-Z]{2}\d{7})\b', 'DEA', 0.95, 1, re.I)

# === Health Plan IDs ===
add_pattern(r'(?:Member\s*ID|Subscriber)[:\s#]+([A-Z0-9]{6,15})', 'MEMBER_ID', 0.88, 1, re.I)
add_pattern(r'(?:Medicare)[:\s#]+(\d[A-Z]{2}\d{4}[A-Z]{2}\d{2})', 'MEDICARE_ID', 0.92, 1, re.I)  # MBI format
add_pattern(r'(?:Medicaid)[:\s#]+([A-Z0-9]{8,12})', 'HEALTH_PLAN_ID', 0.88, 1, re.I)
add_pattern(r'(?:RXBIN)[:\s]+(\d{6})', 'PHARMACY_ID', 0.90, 1, re.I)
add_pattern(r'(?:RXPCN)[:\s]+([A-Z0-9]{4,10})', 'PHARMACY_ID', 0.88, 1, re.I)
add_pattern(r'(?:Group)[:\s#]+([A-Z0-9]{4,15})', 'HEALTH_PLAN_ID', 0.75, 1, re.I)

# Payer-prefixed member IDs (e.g., BCBS-987654321, UHC123456789)
_PAYER_PREFIXES = (
    r'BCBS|BlueCross|BlueShield|'
    r'UHC|UnitedHealth(?:care)?|'
    r'Aetna|Cigna|Humana|Kaiser|'
    r'Anthem|Centene|Molina|HCSC|'
    r'Tricare|TRICARE|Medicaid|Medicare|'
    r'Ambetter|Amerigroup|WellCare|'
    r'Oscar|Clover|Devoted|'
    r'Caremark|OptumRx|Express\s*Scripts'
)
add_pattern(rf'(?:{_PAYER_PREFIXES})[- ]?([A-Z0-9]{{6,15}})', 'HEALTH_PLAN_ID', 0.90, 1, re.I)
add_pattern(rf'((?:{_PAYER_PREFIXES})[- ]?[A-Z0-9]{{6,15}})', 'HEALTH_PLAN_ID', 0.88, 0, re.I)


# ============================================================================
# ADDRESS PATTERNS
# ============================================================================

# === Street Suffixes (shared) ===
_STREET_SUFFIXES = (
    # Common
    r'Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|'
    r'Court|Ct|Way|Place|Pl|'
    # Additional common suffixes
    r'Terrace|Ter|Terr|Circle|Cir|Trail|Trl|Parkway|Pkwy|Pky|'
    r'Highway|Hwy|Square|Sq|Loop|Path|Alley|Aly|'
    r'Crossing|Xing|Point|Pt|Pike|Run|Pass|Cove|'
    r'Glen|Ridge|View|Hill|Heights|Hts|Park|Plaza|Walk|Commons|'
    r'Expressway|Expy|Freeway|Fwy|Turnpike|Tpke|'
    # Residential
    r'Row|Mews|Close|Gardens|Gdn|Estate|Estates'
)

# === State Abbreviations (shared) ===
_STATE_ABBREV = r'(?:AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC)'

# === Full State Names (shared) ===
_STATE_FULL = r'(?:Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|New\s+Hampshire|New\s+Jersey|New\s+Mexico|New\s+York|North\s+Carolina|North\s+Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode\s+Island|South\s+Carolina|South\s+Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|West\s+Virginia|Wisconsin|Wyoming)'

# === City Name Pattern (shared) ===
_CITY_NAME = r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*"  # Capitalized words

# === Multi-line Address (discharge summary format) ===
# Matches:
#   ADDRESS: 123 Main St
#            Springfield, IL 62701
# Captures the FULL address as a single span
add_pattern(
    rf'ADDRESS:\s*'
    rf'(\d+[A-Za-z]?\s+[A-Za-z]+(?:\s+[A-Za-z]+)*\s+(?:{_STREET_SUFFIXES})\.?'
    rf'\s*[\n\r]+\s*'  # Newline with leading whitespace on next line
    rf'{_CITY_NAME}\s*,\s*{_STATE_ABBREV}\s+\d{{5}}(?:-\d{{4}})?)',
    'ADDRESS', 0.96, 1, re.I
)

# === Full Address Patterns (industry standard - single span) ===
# Full address: street, optional apt, city, state, zip
# "5734 Mill Highway, Apt 773, Springfield, IL 62701"
add_pattern(
    rf'(\d+[A-Za-z]?\s+[A-Za-z]+(?:\s+[A-Za-z]+)*\s+(?:{_STREET_SUFFIXES})\.?'
    rf'(?:\s*,?\s*(?:Apt|Suite|Ste|Unit|#|Bldg|Building|Floor|Fl)\.?\s*#?\s*[A-Za-z0-9]+)?'
    rf'\s*,\s*{_CITY_NAME}'
    rf'\s*,\s*{_STATE_ABBREV}'
    rf'\s+\d{{5}}(?:-\d{{4}})?)',
    'ADDRESS', 0.95, 1, re.I
)

# Full address without apt: "123 Main St, Springfield, IL 62701"
add_pattern(
    rf'(\d+[A-Za-z]?\s+[A-Za-z]+(?:\s+[A-Za-z]+)*\s+(?:{_STREET_SUFFIXES})\.?'
    rf'\s*,\s*{_CITY_NAME}'
    rf'\s*,\s*{_STATE_ABBREV}'
    rf'\s+\d{{5}}(?:-\d{{4}})?)',
    'ADDRESS', 0.94, 1, re.I
)

# Address without ZIP: "123 Main St, Springfield, IL"
add_pattern(
    rf'(\d+[A-Za-z]?\s+[A-Za-z]+(?:\s+[A-Za-z]+)*\s+(?:{_STREET_SUFFIXES})\.?'
    rf'(?:\s*,?\s*(?:Apt|Suite|Ste|Unit|#|Bldg|Building|Floor|Fl)\.?\s*#?\s*[A-Za-z0-9]+)?'
    rf'\s*,\s*{_CITY_NAME}'
    rf'\s*,\s*{_STATE_ABBREV})\b',
    'ADDRESS', 0.92, 1, re.I
)

# City, State ZIP: "Springfield, IL 62701"
add_pattern(
    rf'({_CITY_NAME}\s*,\s*{_STATE_ABBREV}\s+\d{{5}}(?:-\d{{4}})?)',
    'ADDRESS', 0.90, 1
)

# City, State without ZIP: "Springfield, IL"
add_pattern(
    rf'({_CITY_NAME}\s*,\s*{_STATE_ABBREV})\b(?!\s*\d)',
    'ADDRESS', 0.85, 1
)

# Street address only (no city/state): "123 Main St" or "5734 Mill Highway, Apt 773"
add_pattern(
    rf'\d+[A-Za-z]?\s+[A-Za-z]+(?:\s+[A-Za-z]+)*\s+(?:{_STREET_SUFFIXES})\.?\b'
    rf'(?:\s*,?\s*(?:Apt|Suite|Ste|Unit|#|Bldg|Building|Floor|Fl)\.?\s*#?\s*[A-Za-z0-9]+)?',
    'ADDRESS', 0.82, 0, re.I
)

# PO Box
add_pattern(r'P\.?O\.?\s*Box\s+\d+', 'ADDRESS', 0.88, 0, re.I)

# Context-based location: "lives in Springfield", "from Chicago"
add_pattern(rf'(?:lives?\s+in|from|resident\s+of|located\s+in|based\s+in|born\s+in)\s+({_CITY_NAME})', 'ADDRESS', 0.80, 1, re.I)

# === ZIP Code (standalone, labeled only) ===
add_pattern(r'(?:ZIP|Postal|Zip\s*Code)[:\s]+(\d{5}(?:-\d{4})?)', 'ZIP', 0.95, 1, re.I)


# ============================================================================
# FACILITY PATTERNS
# ============================================================================

_FACILITY_PREFIX = r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}"  # 1-4 capitalized words
add_pattern(rf'({_FACILITY_PREFIX}\s+(?:Hospital|Medical\s+Center|Health\s+Center|Clinic|Health\s+System|Healthcare|Specialty\s+Clinic|Regional\s+Medical))\b', 'FACILITY', 0.85, 1)
add_pattern(rf'({_FACILITY_PREFIX}\s+(?:Memorial|General|Community|University|Regional|Veterans|Children\'s)\s+Hospital)\b', 'FACILITY', 0.88, 1)
add_pattern(rf'({_FACILITY_PREFIX}\s+(?:Group|LLC|Ltd|Inc|Associates|Partners)\s+Hospital)\b', 'FACILITY', 0.85, 1)


# ============================================================================
# NETWORK/DEVICE IDENTIFIERS
# ============================================================================

# === IP Address ===
add_pattern(r'\b(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})\b', 'IP_ADDRESS', 0.85)
# IPv6 - full or compressed format
add_pattern(r'\b([0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4}){7})\b', 'IP_ADDRESS', 0.85)  # Full
add_pattern(r'\b([0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4}){2,7})\b', 'IP_ADDRESS', 0.80)  # Compressed

# === MAC Address ===
add_pattern(r'\b([0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b', 'MAC_ADDRESS', 0.90)

# === IMEI ===
add_pattern(r'(?:IMEI)[:\s]+(\d{15})', 'IMEI', 0.95, 1, re.I)

# === Device Serial Numbers (medical devices) ===
# Labeled patterns for pacemakers, insulin pumps, hearing aids, etc.
add_pattern(r'(?:Serial(?:\s*(?:Number|No|#))?|S/N|SN)[:\s]+([A-Z0-9]{6,20})', 'DEVICE_ID', 0.90, 1, re.I)
add_pattern(r'(?:Device\s*(?:ID|Identifier|Serial))[:\s]+([A-Z0-9]{6,20})', 'DEVICE_ID', 0.92, 1, re.I)
add_pattern(r'(?:Pacemaker|ICD|Defibrillator|Pump|Implant)\s+(?:ID|Serial|S/N)[:\s]+([A-Z0-9]{6,20})', 'DEVICE_ID', 0.94, 1, re.I)

# === URLs ===
add_pattern(r'https?://[^\s<>"{}|\\^`\[\]]+', 'URL', 0.90)

# === Username ===
add_pattern(r'(?:username|user|login|userid)[:\s]+([A-Za-z0-9_.-]{3,30})', 'USERNAME', 0.85, 1, re.I)


# ============================================================================
# LICENSE/CREDENTIAL/GOVERNMENT IDs
# ============================================================================

add_pattern(r'(?:Driver\'?s?\s*License|DL)[:\s#]+([A-Z0-9]{5,15})', 'DRIVER_LICENSE', 0.88, 1, re.I)
add_pattern(r'(?:Passport)[:\s#]+([A-Z0-9]{6,12})', 'PASSPORT', 0.88, 1, re.I)
add_pattern(r'(?:Medical\s+License|License\s+#)[:\s]+([A-Z0-9]{5,15})', 'MEDICAL_LICENSE', 0.88, 1, re.I)

# === Military IDs ===
# EDIPI (Electronic Data Interchange Personal Identifier) - 10 digits
add_pattern(r'(?:EDIPI|DoD\s*ID|Military\s*ID)[:\s#]+(\d{10})\b', 'MILITARY_ID', 0.92, 1, re.I)


# ============================================================================
# FINANCIAL IDENTIFIERS
# ============================================================================

# === SSN (labeled) - higher confidence than unlabeled ===
add_pattern(r'(?:SSN|Social\s*Security)[:\s#]+(\d{3}[-\s]?\d{2}[-\s]?\d{4})', 'SSN', 0.96, 1, re.I)
add_pattern(r'(?:last\s*4|last\s*four)[:\s]+(\d{4})\b', 'SSN_PARTIAL', 0.80, 1, re.I)
# Bare 9-digit - LOW confidence (0.70) so labeled MRN/Account patterns (0.95) win
add_pattern(r'\b((?!000|666|9\d\d)\d{9})\b', 'SSN', 0.70)

# === ABA Routing (labeled only) ===
add_pattern(r'(?:Routing|ABA|RTN)[:\s#]+(\d{9})\b', 'ABA_ROUTING', 0.95, 1, re.I)
add_pattern(r'(?:Account)[:\s#]+(\d{8,17})\b', 'ACCOUNT_NUMBER', 0.88, 1, re.I)

# === Credit Card Numbers ===
# 13-19 digits, optionally separated by spaces/dashes
# Luhn validation done in detector
add_pattern(r'(?:Card|Credit\s*Card|CC|Payment)[:\s#]+(\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{1,7})', 'CREDIT_CARD', 0.94, 1, re.I)
# Bare credit card patterns (with separators to distinguish from random numbers)
add_pattern(r'\b(\d{4}[\s-]\d{4}[\s-]\d{4}[\s-]\d{4})\b', 'CREDIT_CARD', 0.88, 1)
add_pattern(r'\b(\d{4}[\s-]\d{6}[\s-]\d{5})\b', 'CREDIT_CARD', 0.88, 1)  # Amex format
# Last 4 of card
add_pattern(r'(?:ending\s+in|last\s+4|xxxx)[:\s]*(\d{4})\b', 'CREDIT_CARD_PARTIAL', 0.82, 1, re.I)


# ============================================================================
# VEHICLE IDENTIFIERS (HIPAA Required)
# ============================================================================

# === VIN (Vehicle Identification Number) ===
# 17 characters: A-Z (except I, O, Q) and 0-9
# Position 9 is check digit, position 10 is model year
# Common in accident/injury records, insurance claims
add_pattern(r'(?:VIN|Vehicle\s*(?:ID|Identification)(?:\s*Number)?)[:\s#]+([A-HJ-NPR-Z0-9]{17})\b', 'VIN', 0.96, 1, re.I)
# Bare VIN with word boundary - must be exactly 17 valid VIN characters
add_pattern(r'\b([A-HJ-NPR-Z0-9]{17})\b', 'VIN', 0.75, 1)

# === License Plate ===
add_pattern(r'(?:License\s*Plate|Plate\s*(?:Number|No|#)|Tag)[:\s#]+([A-Z0-9]{2,8})', 'LICENSE_PLATE', 0.88, 1, re.I)


# ============================================================================
# VALIDATORS
# ============================================================================

def _validate_ip(ip: str) -> bool:
    """Validate IP address octets are 0-255."""
    try:
        parts = ip.split('.')
        if len(parts) != 4:
            return False
        return all(0 <= int(p) <= 255 for p in parts)
    except ValueError:
        return False


def _validate_age(value: str) -> bool:
    """Validate age is reasonable (0-125)."""
    try:
        age = int(value)
        return 0 <= age <= 125
    except ValueError:
        return False


def _validate_luhn(number: str) -> bool:
    """
    Validate a number using the Luhn algorithm.
    Used for credit cards and NPIs.
    """
    # Remove spaces and dashes
    digits = ''.join(c for c in number if c.isdigit())
    if not digits:
        return False
    
    total = 0
    for i, digit in enumerate(reversed(digits)):
        d = int(digit)
        if i % 2 == 1:  # Double every second digit from right
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _validate_vin(vin: str) -> bool:
    """
    Validate VIN check digit (position 9).
    """
    if len(vin) != 17:
        return False
    
    # Transliteration values
    trans = {
        'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7, 'H': 8,
        'J': 1, 'K': 2, 'L': 3, 'M': 4, 'N': 5, 'P': 7, 'R': 9,
        'S': 2, 'T': 3, 'U': 4, 'V': 5, 'W': 6, 'X': 7, 'Y': 8, 'Z': 9,
    }
    
    # Position weights
    weights = [8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2]
    
    try:
        total = 0
        for i, char in enumerate(vin.upper()):
            if char.isdigit():
                value = int(char)
            elif char in trans:
                value = trans[char]
            else:
                return False  # Invalid character
            total += value * weights[i]
        
        check = total % 11
        check_char = 'X' if check == 10 else str(check)
        return vin[8].upper() == check_char
    except (ValueError, IndexError):
        return False


# Words that precede numbers but indicate non-SSN context
_SSN_FALSE_POSITIVE_PREFIXES = frozenset([
    'page', 'pg', 'room', 'rm', 'order', 'ref', 'reference', 'invoice',
    'confirmation', 'tracking', 'case', 'ticket', 'claim', 'check', 
    'acct', 'record', 'file', 'document', 'doc',
    'no', 'num', '#', 'code', 'pin', 'serial', 'model',
    'part', 'item', 'sku', 'upc', 'isbn', 'version', 'ver',
    'batch', 'lot', 'catalog', 'product', 'unit', 'id',
    'make', 'type', 'series',  # Added for "Model ABC-123456789"
])

# Regex to find these prefixes in a wider window
_SSN_FP_PATTERN = re.compile(
    r'\b(' + '|'.join(re.escape(w) for w in _SSN_FALSE_POSITIVE_PREFIXES) + r')\b',
    re.IGNORECASE
)


def _validate_ssn_context(text: str, start: int, confidence: float) -> bool:
    """
    Check if a 9-digit number is likely NOT an SSN based on preceding context.
    
    Only applies to LOW confidence (unlabeled) SSN matches.
    Returns True if it looks like a valid SSN context, False to reject.
    """
    # Only filter low-confidence bare 9-digit matches
    if confidence > 0.75:
        return True
    
    # Look at the 30 characters before the match (wider window)
    prefix_start = max(0, start - 30)
    prefix = text[prefix_start:start].lower()
    
    # Check if any false positive word appears in the prefix
    if _SSN_FP_PATTERN.search(prefix):
        return False
    
    # Also check immediate prefix for separators like "# " or ": "
    immediate_prefix = prefix[-5:].strip() if len(prefix) >= 5 else prefix.strip()
    if immediate_prefix.endswith(('#', ':', '.', '-')):
        before_sep = prefix[:-1].strip()
        for fp_word in _SSN_FALSE_POSITIVE_PREFIXES:
            if before_sep.endswith(fp_word):
                return False
    
    return True


# ============================================================================
# DETECTOR
# ============================================================================

class PatternDetector(BaseDetector):
    """
    Tier 2 detector: Regex patterns with format validation.
    
    Confidence varies by pattern (0.70 - 0.96).
    Labeled patterns get higher confidence.
    """

    name = "pattern"
    tier = Tier.PATTERN

    def detect(self, text: str) -> List[Span]:
        spans = []

        for idx, (pattern, entity_type, confidence, group_idx) in enumerate(PATTERNS):
            for match in pattern.finditer(text):
                if group_idx > 0 and match.lastindex and group_idx <= match.lastindex:
                    value = match.group(group_idx)
                    start = match.start(group_idx)
                    end = match.end(group_idx)
                else:
                    value = match.group(0)
                    start = match.start()
                    end = match.end()

                if not value or not value.strip():
                    continue

                # Post-validation for specific types
                if entity_type == 'IP_ADDRESS' and not _validate_ip(value):
                    continue

                # Date validation - check if pattern captured numeric groups
                if entity_type == 'DATE' and match.lastindex and match.lastindex >= 3:
                    try:
                        g1, g2, g3 = match.group(1), match.group(2), match.group(3)
                        if g1.isdigit() and g2.isdigit() and g3.isdigit():
                            if len(g1) == 4:  # YYYY-MM-DD
                                y, m, d = int(g1), int(g2), int(g3)
                            else:  # MM/DD/YYYY
                                m, d, y = int(g1), int(g2), int(g3)
                            if not (1 <= m <= 12 and 1 <= d <= 31 and 1900 <= y <= 2100):
                                continue
                    except (ValueError, IndexError):
                        pass

                # Age validation - reject impossible ages
                if entity_type == 'AGE' and not _validate_age(value):
                    continue

                # SSN context validation
                if entity_type == 'SSN' and not _validate_ssn_context(text, start, confidence):
                    continue

                # Credit card Luhn validation
                if entity_type == 'CREDIT_CARD' and not _validate_luhn(value):
                    continue

                # VIN validation (for low-confidence bare VIN matches)
                if entity_type == 'VIN' and confidence < 0.90:
                    if not _validate_vin(value):
                        continue

                span = Span(
                    start=start,
                    end=end,
                    text=value,
                    entity_type=entity_type,
                    confidence=confidence,
                    detector=self.name,
                    tier=self.tier,
                )
                spans.append(span)

        return spans
