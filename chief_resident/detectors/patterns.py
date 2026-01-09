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

CHANGELOG (v2.1):
- Added FALSE_POSITIVE_NAMES filter for common document words
- Improved credential pattern to require word boundaries

CHANGELOG (v2.9.4):
- Added ordinal date formats ("3rd of March", "1st January", "22nd of December")
- Added weekday + date formats ("Fri, Mar 3, 2024", "Monday, January 15")
- Added date range patterns ("between January 1 and January 15", "March 1-15")
- Added ISO 8601 datetime patterns ("2024-03-15T14:30:00Z")
- Added 24-hour time formats with seconds ("14:30:00")
- Added timezone-aware time patterns ("14:30:00-05:00", "14:30:00Z")
- Added clinical time contexts ("Surgery began 08:00")
- Added Biometric Identifiers (Safe Harbor #16)
- Added Photographic Image Identifiers (Safe Harbor #17)
- Added Certificate/License Numbers (Safe Harbor #11)
- Added additional Account Number patterns (Safe Harbor #10)
- Added Unique Identifier catch-all patterns (Safe Harbor #18)
- Added SSN patterns for unusual separators (dots, spaces around hyphens)
- Added European date format (dots): "15.03.1985"
- Added ROOM/Bed detection patterns
- BUGFIX: Removed re.I flag from credential patterns (was matching "slept"->PT, "edema"->MA)
- BUGFIX: Changed patient label patterns from [:\\s]+ to :\\s* (require colon, not just space)
- BUGFIX: Fixed NAME_FAMILY -> NAME_RELATIVE type mismatch in ground truth
- Added 85 missing entities to ground truth (75 AGE, 10 ROOM)

NOTE: OCR character substitution patterns (l→1, O→0, S→5, B→8) were removed 
due to excessive false positives. OCR handling should be done via input 
normalization before detection, not in pattern matching.
"""

import re
from typing import List, Tuple, Set

from ..types import Span, Tier
from .base import BaseDetector


# FALSE POSITIVE FILTERS

# Common words/phrases that get incorrectly matched as names
# These are document headers, labels, medical terms that match NAME patterns
FALSE_POSITIVE_NAMES: Set[str] = {
    # Document types/headers
    "LABORATORY", "REPORT", "LICENSE", "CERTIFICATE", "DOCUMENT",
    "INSURANCE", "CARD", "STATEMENT", "RECORD", "FORM", "APPLICATION",
    "DISCHARGE", "SUMMARY", "ASSESSMENT", "EVALUATION", "CONSULTATION",
    "HISTORY", "PHYSICAL", "PROGRESS", "NOTE", "NOTES", "CHART",
    
    # Field labels that might match
    "MRN", "DOB", "SSN", "DOD", "DOS", "NPI", "DEA", "EXP", "ISS",
    "PATIENT", "PROVIDER", "MEMBER", "SUBSCRIBER", "INSURED",
    "FACILITY", "HOSPITAL", "CLINIC", "PHARMACY", "LABORATORY",
    
    # State abbreviations that might match with credentials
    "PA", "MD", "MA", "ME", "NH", "NJ", "NM", "NY", "NC", "ND",
    "OH", "OK", "OR", "RI", "SC", "SD", "TN", "TX", "UT", "VT",
    "VA", "WA", "WV", "WI", "WY", "DC", "PR",
    
    # Common OCR artifacts
    "USA", "APT", "STE", "SUITE", "UNIT", "BLDG", "FLOOR",
    
    # Medical terms
    "DIAGNOSIS", "PROCEDURE", "MEDICATION", "PRESCRIPTION", "TREATMENT",
    "SPECIMEN", "COLLECTION", "RESULT", "RESULTS", "TEST", "TESTS",
    
    # Insurance company name fragments (not PHI)
    "BLUECROSS", "BLUESHIELD", "AETNA", "CIGNA", "UNITED", "HEALTHCARE",
    "ANTHEM", "HUMANA", "KAISER", "MEDICARE", "MEDICAID",
}

# Compile into lowercase set for case-insensitive matching
_FALSE_POSITIVE_NAMES_LOWER = {s.lower() for s in FALSE_POSITIVE_NAMES}


def _is_false_positive_name(value: str) -> bool:
    """Check if a detected name is likely a false positive."""
    # Split into words and check each
    words = value.split()
    
    # Single character "names" are almost always false positives
    if len(words) == 1 and len(words[0]) == 1:
        return True
    
    # Very short matches (< 3 chars) are usually false positives
    if len(value.replace(' ', '')) < 3:
        return True
    
    # If ALL words are false positives, reject
    if all(w.upper() in FALSE_POSITIVE_NAMES for w in words):
        return True
    
    # If first word is a common document term (not a name), likely FP
    if words and words[0].upper() in {
        "LABORATORY", "REPORT", "LICENSE", "CERTIFICATE", "DOCUMENT",
        "INSURANCE", "DISCHARGE", "SUMMARY", "ASSESSMENT", "CONSULTATION",
    }:
        return True
    
    # If last word is a common document term, likely FP (catches "Y REPORT", "RY REPORT")
    if words and words[-1].upper() in {
        "REPORT", "REPORTS", "FORM", "DOCUMENT", "CERTIFICATE", "LICENSE",
        "SUMMARY", "RESULTS", "HISTORY", "NOTES", "CHART",
    }:
        return True
    
    # Check for patterns that look like document text fragments
    # e.g., "Y REPORT", "A visitPA", "RY REPORT"
    # These usually have very short first words or all-caps
    if len(words) >= 2:
        first_word = words[0]
        last_word = words[-1]
        
        # Short first word + document term = likely fragment (e.g., "Y REPORT")
        # BUT exclude valid medical credentials after a comma (e.g., "E. Washington, MD")
        VALID_CREDENTIALS = {"MD", "DO", "PA", "NP", "RN", "PHD", "DNP", "APRN", "PAC"}
        if len(first_word) <= 2 and last_word.upper() in FALSE_POSITIVE_NAMES:
            # Exception: comma + credential = valid provider name
            last_clean = last_word.upper().replace("-", "")
            if not ("," in value and last_clean in VALID_CREDENTIALS):
                return True
        
        # Check if ends with state abbreviation mistaken for credentials
        # Full list of US state abbreviations
        US_STATE_ABBREVS = {
            "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
            "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD",
            "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
            "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC",
            "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "DC"
        }
        
        if last_word.upper() in US_STATE_ABBREVS:
            # Check for "City, STATE" pattern (address, not name)
            # Pattern: "Baltimore, MD" or "New York, NY"
            # Real credentials would be "John Smith, MD" (name + credential)
            if "," in value:
                # Split at comma to check what's before it
                before_comma = value.rsplit(",", 1)[0].strip()
                before_words = before_comma.split()
                
                # If only 1-2 words before comma, likely a city not a person
                # "Baltimore, MD" = 1 word → city
                # "New York, NY" = 2 words → city
                # "San Francisco, CA" = 2 words → city
                # "John Smith, MD" = 2 words → could be either, but...
                # Key insight: city names before state don't have typical name patterns
                
                # Simple heuristic: if 1 word before comma + state abbrev, it's a city
                if len(before_words) == 1:
                    return True
                
                # If 2 words and second word is a common city suffix/word, it's a city
                if len(before_words) == 2:
                    city_words = {"city", "york", "orleans", "angeles", "francisco", 
                                  "diego", "antonio", "vegas", "beach", "springs",
                                  "falls", "rapids", "creek", "river", "lake", "park",
                                  "heights", "hills", "valley", "grove", "point"}
                    if before_words[1].lower() in city_words:
                        return True
            else:
                # No comma - state abbrev without comma is likely false positive
                # e.g., pattern matched "visit MD" as name ending in MD
                return True
    
    # Check if the value ends with a false positive fragment
    # This catches things like "visitPA" where PA is mistaken for credential
    for fp in ["visitPA", "visitMA", "visitNY"]:
        if value.endswith(fp):
            return True
    
    return False


# PATTERN DEFINITIONS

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

# === OCR-Aware Phone Patterns ===
# Common OCR substitutions in phone numbers: l/I→1, O→0, S→5, B→8
# Only labeled to reduce false positives
# Phone with S for 5: "(S55) 123-4567" or "55S-1234"
add_pattern(r'(?:phone|tel|call|contact)[:\s]+\(([S5]\d{2})\)\s*(\d{3})[-.]?(\d{4})', 'PHONE', 0.88, 0, re.I)
add_pattern(r'(?:phone|tel|call|contact)[:\s]+\((\d[S5]\d)\)\s*(\d{3})[-.]?(\d{4})', 'PHONE', 0.88, 0, re.I)
add_pattern(r'(?:phone|tel|call|contact)[:\s]+\((\d{2}[S5])\)\s*(\d{3})[-.]?(\d{4})', 'PHONE', 0.88, 0, re.I)
# Phone with l/I for 1: "(555) l23-4567"
add_pattern(r'(?:phone|tel|call|contact)[:\s]+\((\d{3})\)\s*([lI1]\d{2})[-.]?(\d{4})', 'PHONE', 0.88, 0, re.I)
# Phone with B for 8: "(555) 123-456B" or "55B-1234"
add_pattern(r'(?:phone|tel|call|contact)[:\s]+\((\d{3})\)\s*(\d{3})[-.]?(\d{3}[B8])', 'PHONE', 0.88, 0, re.I)

# === Email ===
add_pattern(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', 'EMAIL', 0.95)
add_pattern(r'(?:email|e-mail)[:\s]+([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,})', 'EMAIL', 0.96, 1, re.I)

# === Dates ===
add_pattern(r'\b(\d{1,2})/(\d{1,2})/(\d{4})\b', 'DATE', 0.70)
add_pattern(r'\b(\d{1,2})-(\d{1,2})-(\d{4})\b', 'DATE', 0.70)
add_pattern(r'\b(\d{4})-(\d{1,2})-(\d{1,2})\b', 'DATE', 0.70)
# Dates with 2-digit years: "12/27/25", "01/15/24"
# Lower confidence due to ambiguity (could be scores, prices, etc.)
add_pattern(r'\b(\d{1,2}/\d{1,2}/\d{2})\b', 'DATE', 0.65)
add_pattern(r'\b(\d{1,2}-\d{1,2}-\d{2})\b', 'DATE', 0.65)

# Date with dots (European format): "15.03.1985" or "03.15.1985"
add_pattern(r'(?:DOB|Date)[:\s]+(\d{1,2}\.\d{1,2}\.\d{4})', 'DATE', 0.85, 1, re.I)
add_pattern(r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b', 'DATE', 0.75, 0, re.I)
add_pattern(r'\b\d{1,2}\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b', 'DATE', 0.75, 0, re.I)
# Abbreviated month names: "Oct 11, 1984", "Mar 19, 1988", "Jan 15th, 1980"
add_pattern(r'\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b', 'DATE', 0.75, 0, re.I)
add_pattern(r'\b\d{1,2}\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+\d{4}\b', 'DATE', 0.75, 0, re.I)
# DOB with abbreviated months
add_pattern(r'(?:DOB|Date\s+of\s+Birth|Birth\s*date)[:\s]+((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+\d{1,2},?\s+\d{4})', 'DATE_DOB', 0.95, 1, re.I)
add_pattern(r'(?:DOB|Date\s+of\s+Birth|Birth\s*date)[:\s]+(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})', 'DATE_DOB', 0.95, 1, re.I)
add_pattern(r'(?:admission|admit|discharge)[:\s]+(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})', 'DATE', 0.90, 1, re.I)

# === Ordinal Date Formats ===
# "3rd of March, 1990", "1st of January, 2020"
add_pattern(r'\b(\d{1,2}(?:st|nd|rd|th)\s+of\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)(?:\s*,?\s*\d{4})?)\b', 'DATE', 0.80, 0, re.I)
# "3rd of March" (without year), "22nd of December"
add_pattern(r'\b(\d{1,2}(?:st|nd|rd|th)\s+of\s+(?:January|February|March|April|May|June|July|August|September|October|November|December))\b', 'DATE', 0.75, 0, re.I)
# "3rd March 1990", "1st January 2020" (ordinal without "of")
add_pattern(r'\b(\d{1,2}(?:st|nd|rd|th)\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)(?:\s*,?\s*\d{4})?)\b', 'DATE', 0.78, 0, re.I)
# "the 15th of January" (with "the")
add_pattern(r'\b(the\s+\d{1,2}(?:st|nd|rd|th)\s+of\s+(?:January|February|March|April|May|June|July|August|September|October|November|December))\b', 'DATE', 0.80, 0, re.I)

# === Weekday + Date Formats ===
# "Fri, Mar 3, 2024", "Monday, January 15, 2024"
add_pattern(r'\b((?:Mon|Tue|Wed|Thu|Fri|Sat|Sun|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\s*,?\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|January|February|March|April|May|June|July|August|September|October|November|December)\.?\s+\d{1,2}\s*,?\s*\d{4})\b', 'DATE', 0.82, 0, re.I)

# === Date ranges with written months ===
# "between January 1 and January 15"
add_pattern(r'\b((?:between|from)\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2})\b', 'DATE', 0.75, 0, re.I)
add_pattern(r'\b((?:and|to|through)\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2})\b', 'DATE', 0.75, 0, re.I)
# "March 1-15, 2024" (date range with hyphen)
add_pattern(r'\b((?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}\s*[-–—]\s*\d{1,2}\s*,?\s*\d{4})\b', 'DATE', 0.78, 0, re.I)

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

# === 24-hour time formats ===
# "14:30:00" - 24-hour with seconds (ISO style)
add_pattern(r'\b(\d{2}:\d{2}:\d{2})\b', 'TIME', 0.82, 1)

# === ISO 8601 datetime formats ===
# "2024-03-15T14:30:00Z" - full ISO with timezone
add_pattern(r'\b(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\b', 'DATETIME', 0.92, 1)
# "2024-03-15 14:30:00" - ISO-like without T separator  
add_pattern(r'\b(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\b', 'DATETIME', 0.88, 1)

# === Timezone-aware times ===
# "14:30:00-05:00" - time with timezone offset
add_pattern(r'\b(\d{2}:\d{2}:\d{2}[+-]\d{2}:?\d{2})\b', 'TIME', 0.85, 1)
# "14:30:00Z" - time with Z (UTC) suffix
add_pattern(r'\b(\d{2}:\d{2}:\d{2}Z)\b', 'TIME', 0.88, 1)

# === Clinical time contexts ===
# "Surgery began 08:00", "procedure at 14:30"
add_pattern(r'(?:began|started|ended|completed|performed)\s+(?:at\s+)?(\d{2}:\d{2})\b', 'TIME', 0.85, 1, re.I)

# === Age ===
# Standard forms: "46 years old", "46 year old"
add_pattern(r'\b(\d{1,3})\s*(?:year|yr)s?\s*old\b', 'AGE', 0.90, 1, re.I)
# Hyphenated form: "46-year-old" (common in clinical notes)
add_pattern(r'\b(\d{1,3})[-‐‑–—]\s*(?:year|yr)s?[-‐‑–—]\s*old\b', 'AGE', 0.90, 1, re.I)
# Abbreviations: "46 y/o", "46y/o", "46 yo", "46yo"
add_pattern(r'\b(\d{1,3})\s*y/?o\b', 'AGE', 0.88, 1, re.I)
# Labeled: "age 46", "aged 46"
add_pattern(r'\b(?:age|aged)[:\s]+(\d{1,3})\b', 'AGE', 0.92, 1, re.I)  # \b prevents matching "Page 123"

# === Room/Bed Numbers (facility location identifiers) ===
# "Room: 625", "Rm: 302A", "Room 101"
add_pattern(r'(?:Room|Rm)[:\s#]+(\d{1,4}[A-Z]?)', 'ROOM', 0.88, 1, re.I)
# "Bed: 2", "Bed 3A"
add_pattern(r'(?:Bed)[:\s#]+(\d{1,2}[A-Z]?)', 'ROOM', 0.85, 1, re.I)
# Combined: "Room 302, Bed 2"
add_pattern(r'(?:Room|Rm)[:\s#]+(\d{1,4}[A-Z]?)\s*,?\s*(?:Bed)[:\s#]*(\d{1,2}[A-Z]?)', 'ROOM', 0.90, 0, re.I)


# NAME PATTERNS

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
# NOTE: Use (?i:...) for case-insensitive Dr./Doctor but keep _NAME case-sensitive
# to require proper capitalization (prevents "doctor examined" from matching)

# Single-word provider name with Dr.: "Dr. Ali", "Dr. Singh" (common in consult notes)
add_pattern(rf'((?i:Dr\.?|Doctor)[ \t]+{_NAME})\b', 'NAME_PROVIDER', 0.88, 1)

# Dr./Doctor + First Last: "Dr. John Smith", "Doctor Jane Doe"
add_pattern(rf'((?i:Dr\.?|Doctor)[ \t]+{_NAME}(?:[ \t]+{_NAME}){{1,2}})', 'NAME_PROVIDER', 0.94, 1)

# Dr./Doctor + Initial + Last: "Dr. J. Smith", "Dr. R.J. Thompson"
add_pattern(rf'((?i:Dr\.?|Doctor)[ \t]+{_INITIAL}[ \t]+{_NAME})', 'NAME_PROVIDER', 0.90, 1)
add_pattern(rf'((?i:Dr\.?|Doctor)[ \t]+{_DOUBLE_INITIAL}[ \t]+{_NAME})', 'NAME_PROVIDER', 0.90, 1)

# Name + Credentials (no Dr.): "John Smith, MD", "Jane Doe, RN", "S. Roberts, DNP"
# NOTE: No re.I flag - credentials must be uppercase to avoid matching "slept" as PT, "edema" as MA
# NOTE: \b at start prevents matching mid-word like "repORT" -> "O RT"
add_pattern(rf'\b({_NAME}(?:[ \t]+{_NAME}){{0,2}},?\s*{_CREDENTIALS})\b', 'NAME_PROVIDER', 0.92, 1)
add_pattern(rf'\b({_INITIAL}[ \t]+{_NAME},?\s*{_CREDENTIALS})\b', 'NAME_PROVIDER', 0.90, 1)
add_pattern(rf'\b({_DOUBLE_INITIAL}[ \t]+{_NAME},?\s*{_CREDENTIALS})\b', 'NAME_PROVIDER', 0.90, 1)

# Dr. + Name + Credentials: "Dr. John Smith, MD" (redundant but occurs)
# NOTE: Use (?i:...) for Dr./Doctor only, credentials must match case
add_pattern(rf'((?i:Dr\.?|Doctor)[ \t]+{_NAME}(?:[ \t]+{_NAME}){{0,2}},?\s*{_CREDENTIALS})\b', 'NAME_PROVIDER', 0.95, 1)

# Electronic signature context (high confidence): "Electronically signed by: Joyce Kim, RN"
# NOTE: Use (?i:...) for context words only, keep _NAME case-sensitive
add_pattern(rf'(?i:Electronically\s+signed|E-signed|Authenticated|Verified|Approved)\s+(?i:by)[:\s]+({_NAME}(?:[ \t]+{_NAME}){{0,2}},?\s*{_CREDENTIALS})', 'NAME_PROVIDER', 0.96, 1)
add_pattern(rf'(?i:Electronically\s+signed|E-signed|Authenticated|Verified|Approved)\s+(?i:by)[:\s]+((?i:Dr\.?|Doctor)[ \t]+{_NAME}(?:[ \t]+{_NAME}){{0,2}})', 'NAME_PROVIDER', 0.96, 1)

# Lab/clinical context: "drawn by J. Wilson" "reviewed by A. Smith MD"
# NOTE: Use (?i:...) for context words only, keep _NAME case-sensitive
add_pattern(rf'(?i:drawn|reviewed|verified|reported|signed|approved|dictated|transcribed|entered|ordered)\s+(?i:by|per)[:\s]+({_NAME}(?:[ \t]+{_NAME}){{0,2}},?\s*{_CREDENTIALS})', 'NAME_PROVIDER', 0.88, 1)
add_pattern(rf'(?i:drawn|reviewed|verified|reported|signed|approved|dictated|transcribed|entered|ordered)\s+(?i:by|per)[:\s]+({_INITIAL}[ \t]+{_NAME})', 'NAME_PROVIDER', 0.72, 1)
add_pattern(rf'(?i:drawn|reviewed|verified|reported|signed|approved|dictated|transcribed|entered|ordered)\s+(?i:by|per)[:\s]+({_DOUBLE_INITIAL}[ \t]+{_NAME})', 'NAME_PROVIDER', 0.72, 1)

# cc: list context: "cc: Dr. M. Brown, Cardiology"
# NOTE: Use (?i:...) for context words only, keep _NAME case-sensitive
add_pattern(rf'(?i:cc)[:\s]+((?i:Dr\.?|Doctor)[ \t]+{_NAME}(?:[ \t]+{_NAME}){{0,2}})', 'NAME_PROVIDER', 0.85, 1)
add_pattern(rf'(?i:cc)[:\s]+({_NAME}(?:[ \t]+{_NAME}){{0,2}},?\s*{_CREDENTIALS})', 'NAME_PROVIDER', 0.85, 1)

# Nurse/NP/PA with name: "Nurse Jane Smith", "NP John Doe"
# NOTE: \b prevents matching "Return" as "RN", colon required to prevent cross-line matching
# NOTE: Use (?i:...) for context words only, keep _NAME case-sensitive
add_pattern(rf'\b(?i:Nurse|NP|PA|RN):\s*({_NAME}(?:[ \t]+{_NAME}){{0,2}})', 'NAME_PROVIDER', 0.85, 1)

# Provider with label - IMPORTANT: Middle initial requires period
_MIDDLE_INITIAL = r"[A-Z]\."

# Primary patterns - First Last, First Middle Last
# NOTE: Use (?i:...) for context words only, keep _NAME case-sensitive
add_pattern(rf'(?i:Provider|Attending|Referring|Ordering|Treating|Primary\s+Care|Consultant)[:\s]+({_NAME}(?:[ \t]+{_NAME}){{1,2}})', 'NAME_PROVIDER', 0.94, 1)
add_pattern(rf'(?i:Provider|Attending|Referring|Ordering|Treating|Primary\s+Care|Consultant)[:\s]+((?i:Dr\.?|Doctor)[ \t]+{_NAME}(?:[ \t]+{_NAME}){{0,2}})', 'NAME_PROVIDER', 0.95, 1)
# With middle initial (period required): "Provider: Jonathan K. Kim"
add_pattern(rf'(?i:Provider|Attending|Referring|Ordering|Treating|Primary\s+Care)[:\s]+({_NAME}[ \t]+{_MIDDLE_INITIAL}[ \t]+{_NAME})', 'NAME_PROVIDER', 0.94, 1)
# Signature patterns
add_pattern(rf'(?i:Provider\s+Signature)[:\s]*({_NAME}(?:[ \t]+{_NAME}){{1,2}})', 'NAME_PROVIDER', 0.94, 1)
add_pattern(rf'(?i:Provider\s+Signature)[:\s]*({_NAME}[ \t]+{_MIDDLE_INITIAL}[ \t]+{_NAME})', 'NAME_PROVIDER', 0.94, 1)

# Handwritten/cursive signature detection (common on IDs)
# Matches names that appear with mixed case in signature style (e.g., "Andrew Sample")
# This catches signatures that OCR extracts from ID cards
add_pattern(rf'\b([A-Z][a-z]+\s+[A-Z][a-z]+)\s*$', 'NAME', 0.75, 1)  # First Last at end of line

# ID card signature after restrictions field (e.g., "RESTR:NONE Andrew Sample 5DD:")
# On driver's licenses, signature appears after the restrictions field
add_pattern(r'(?:RESTR|RESTRICTION)[:\s]*(?:NONE|[A-Z])\s+([A-Z][a-z]+\s+[A-Z][a-z]+)(?=\s+\d|\s*$)', 'NAME', 0.85, 1, re.I)

# === ID CARD ALL-CAPS NAME PATTERNS ===
# Driver's licenses and state IDs often have names in ALL CAPS
# These patterns use positional/contextual clues to avoid false positives

# Last name after DOB on ID cards: "DOB: 01/01/1990 SMITH 2 JOHN"
# Field code 1 = last name, but may not have "1" prefix in OCR
add_pattern(r'(?:DOB)[:\s]+\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\s+([A-Z]{2,20})(?=\s+\d|\s*$)', 'NAME', 0.82, 1, re.I)

# First/middle name after field code 2: "2 JOHN MICHAEL 8" or "2 ANDREW JASON 8123"
# Must be followed by field code 8 (address) which starts with digit
add_pattern(r'\b2\s+([A-Z]{2,15}(?:\s+[A-Z]{2,15})?)\s+(?=\d{1,5}\s+[A-Z])', 'NAME', 0.80, 1)

# === PATIENT NAME PATTERNS ===

# Patient labeled patterns - REQUIRE COLON to avoid matching "Patient reports..."
# NOTE: Use (?i:...) for context words only, keep _NAME case-sensitive
add_pattern(rf'(?i:Patient(?:\s+Name)?|Pt):\s*({_NAME}(?:[ \t]+{_NAME}){{1,3}})', 'NAME_PATIENT', 0.92, 1)
add_pattern(rf'(?i:Name):\s*({_NAME}(?:[ \t]+{_NAME}){{1,3}})', 'NAME_PATIENT', 0.88, 1)

# Patient without colon: "Patient John Smith" - _NAME is case-sensitive so won't match "Patient reports"
# Lower confidence since no explicit label separator
add_pattern(rf'\b(?i:Patient)[ \t]+({_NAME}(?:[ \t]+{_NAME}){{1,2}})\b', 'NAME_PATIENT', 0.82, 1)
add_pattern(rf'(?i:RE|Re|Regarding):\s*({_NAME}(?:[ \t]+{_NAME}){{1,3}})\s*\(', 'NAME_PATIENT', 0.90, 1)
# Last, First format common in referrals: "RE: Smith, John" - capture as "Smith, John"
add_pattern(rf'(?i:RE|Re|Regarding):\s*({_NAME},\s*{_NAME}(?:[ \t]+{_NAME}){{0,1}})', 'NAME_PATIENT', 0.90, 1)

# Single labeled name: "Patient: John" - requires explicit colon
add_pattern(rf'(?i:Patient):\s*({_NAME})\b', 'NAME_PATIENT', 0.75, 1)

# Patient names with initials: "Patient: A. Whitaker", "Patient: A. B. Smith"
add_pattern(rf'(?i:Patient(?:\s+Name)?|Pt):\s*({_INITIAL}[ \t]+{_NAME})', 'NAME_PATIENT', 0.90, 1)
add_pattern(rf'(?i:Patient(?:\s+Name)?|Pt):\s*({_DOUBLE_INITIAL}[ \t]+{_NAME})', 'NAME_PATIENT', 0.90, 1)
# Patient names with middle initial: "Patient: John A. Smith"
add_pattern(rf'(?i:Patient(?:\s+Name)?|Pt):\s*({_NAME}[ \t]+{_INITIAL}[ \t]+{_NAME})', 'NAME_PATIENT', 0.92, 1)

# Last, First format without RE: prefix (common in headers/lists)
# "Smith, John" - only when followed by context like DOB, MRN, or newline
add_pattern(rf'({_NAME}),\s+({_NAME})(?=\s*(?:\(|DOB|MRN|SSN|\d{{1,2}}/|\n))', 'NAME_PATIENT', 0.72, 0)

# Last, First in prescription/order context: "prescribed to Smith, John"
add_pattern(rf'(?i:prescribed|ordered|given|administered|dispensed)\s+(?i:to|for)\s+({_NAME},\s+{_NAME})', 'NAME_PATIENT', 0.75, 1)

# Inline names: "the patient, John Smith, arrived" - comma-delimited name
add_pattern(rf'(?i:(?:the)\s+)?(?i:patient),\s+({_NAME}(?:[ \t]+{_NAME}){{1,2}}),', 'NAME_PATIENT', 0.78, 1)

# Patient patterns - Mr/Mrs/Ms/Miss indicate patient (non-provider) in clinical context
# NOTE: \b required to prevent "symptoms" matching as "Ms" + name
add_pattern(rf'\b(?i:Mr\.?|Mrs\.?|Ms\.?|Miss)[ \t]+({_NAME}(?:[ \t]+{_NAME}){{0,2}})', 'NAME_PATIENT', 0.90, 1)
# With initials: "Mr. A. Whitaker", "Mrs. A. B. Smith"
add_pattern(rf'\b(?i:Mr\.?|Mrs\.?|Ms\.?|Miss)[ \t]+({_INITIAL}[ \t]+{_NAME})', 'NAME_PATIENT', 0.90, 1)
add_pattern(rf'\b(?i:Mr\.?|Mrs\.?|Ms\.?|Miss)[ \t]+({_DOUBLE_INITIAL}[ \t]+{_NAME})', 'NAME_PATIENT', 0.90, 1)
# With middle initial: "Mr. John A. Smith"
add_pattern(rf'\b(?i:Mr\.?|Mrs\.?|Ms\.?|Miss)[ \t]+({_NAME}[ \t]+{_INITIAL}[ \t]+{_NAME})', 'NAME_PATIENT', 0.92, 1)

# === RELATIVE/FAMILY NAME PATTERNS ===

# Explicit labels
# NOTE: Use (?i:...) for context words only, keep _NAME case-sensitive
add_pattern(rf'(?i:Emergency\s+Contact|Next\s+of\s+Kin|NOK)[:\s]+({_NAME}(?:[ \t]+{_NAME}){{0,3}})', 'NAME_RELATIVE', 0.88, 1)
add_pattern(rf'(?i:Spouse|Partner|Guardian|Caregiver)[:\s]+({_NAME}(?:[ \t]+{_NAME}){{0,2}})', 'NAME_RELATIVE', 0.88, 1)

# Relationship context: "husband John", "wife Mary", "son Michael"
# NOTE: \b required to prevent "Anderson" matching as "son", [ \t]+ prevents newline crossing
add_pattern(rf'\b(?i:husband|wife|spouse|partner|son|daughter|mother|father|brother|sister|parent|child|guardian)[ \t]+({_NAME}(?:[ \t]+{_NAME}){{0,2}})', 'NAME_RELATIVE', 0.82, 1)
# Possessive: "patient's husband John", "her mother Mary"
add_pattern(rf'\b(?i:patient\'?s?|his|her|their)[ \t]+(?i:husband|wife|spouse|partner|son|daughter|mother|father|brother|sister|parent|child)[ \t]+({_NAME}(?:[ \t]+{_NAME}){{0,2}})', 'NAME_RELATIVE', 0.85, 1)
# "mother's name is Sarah", "father is John Smith"
add_pattern(rf'\b(?i:mother|father|spouse|partner|guardian)(?:\'s[ \t]+name)?[ \t]+(?i:is|was)[ \t]+({_NAME}(?:[ \t]+{_NAME}){{0,2}})', 'NAME_RELATIVE', 0.80, 1)


# MEDICAL IDENTIFIERS

# === Medical Record Numbers ===
add_pattern(r'(?:MRN|Medical\s+Record(?:\s+Number)?)[:\s#]+([A-Z]*-?\d{6,12}[A-Z]*)', 'MRN', 0.95, 1, re.I)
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
add_pattern(r'(?:RXBIN|RX\s*BIN)[:\s]+(\d{6})', 'PHARMACY_ID', 0.90, 1, re.I)
add_pattern(r'(?:RXPCN|RX\s*PCN)[:\s]+([A-Z0-9]{4,10})', 'PHARMACY_ID', 0.88, 1, re.I)
add_pattern(r'(?:Group(?:\s*(?:Number|No|#))?)[:\s#]+([A-Z0-9-]{4,15})', 'HEALTH_PLAN_ID', 0.75, 1, re.I)

# Member ID with letter prefix and hyphen (e.g., BC-993812, BVH-882391)
add_pattern(r'(?:Member\s*ID)[:\s#]+([A-Z]{2,4}-\d{5,12})', 'MEMBER_ID', 0.92, 1, re.I)
# Bare insurance ID format: 2-4 letters, hyphen, 5-12 digits (contextual)
add_pattern(r'\b([A-Z]{2,4}-\d{5,12})\b', 'HEALTH_PLAN_ID', 0.70, 1)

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
# Require at least one digit in the ID portion to avoid matching company names
add_pattern(rf'(?:{_PAYER_PREFIXES})[- ]?([A-Z]*\d[A-Z0-9]{{5,14}})', 'HEALTH_PLAN_ID', 0.90, 1, re.I)
add_pattern(rf'((?:{_PAYER_PREFIXES})[- ]?[A-Z]*\d[A-Z0-9]{{5,14}})', 'HEALTH_PLAN_ID', 0.88, 0, re.I)


# ADDRESS PATTERNS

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

# === Multi-line Address WITHOUT label (common in forms/documents) ===
# Matches:
#   2199 Seventh Place
#            San Antonio, TX 78201
# Captures the FULL address as a single span
add_pattern(
    rf'(\d+[A-Za-z]?\s+[A-Za-z]+(?:\s+[A-Za-z]+)*\s+(?:{_STREET_SUFFIXES})\.?'
    rf'\s*[\n\r]+\s*'  # Newline with leading whitespace on next line
    rf'{_CITY_NAME}\s*,\s*{_STATE_ABBREV}\s+\d{{5}}(?:-\d{{4}})?)',
    'ADDRESS', 0.94, 1, re.I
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

# Full address without comma before state: "123 Main St, Boston MA 02101"
add_pattern(
    rf'(\d+[A-Za-z]?\s+[A-Za-z]+(?:\s+[A-Za-z]+)*\s+(?:{_STREET_SUFFIXES})\.?'
    rf'\s*,\s*{_CITY_NAME}'
    rf'\s+{_STATE_ABBREV}'  # No comma, just space before state
    rf'\s+\d{{5}}(?:-\d{{4}})?)',
    'ADDRESS', 0.93, 1, re.I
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

# ID card field-labeled address: "8 123 MAIN STREET" where 8 is field number
# Matches: single digit + space + normal street address
add_pattern(
    rf'\b\d\s+(\d+[A-Za-z]?\s+[A-Za-z]+(?:\s+[A-Za-z]+)*\s+(?:{_STREET_SUFFIXES}))\.?\b',
    'ADDRESS', 0.90, 1, re.I
)

# All-caps street address (common in OCR from IDs): "123 MAIN STREET"
add_pattern(
    rf'\b(\d+[A-Z]?\s+[A-Z]+(?:\s+[A-Z]+)*\s+(?:STREET|ST|AVENUE|AVE|ROAD|RD|BOULEVARD|BLVD|LANE|LN|DRIVE|DR|COURT|CT|WAY|PLACE|PL|TERRACE|TER|CIRCLE|CIR|TRAIL|TRL|PARKWAY|PKWY|HIGHWAY|HWY))\b',
    'ADDRESS', 0.88, 1
)

# PO Box
add_pattern(r'P\.?O\.?\s*Box\s+\d+', 'ADDRESS', 0.88, 0, re.I)

# Context-based location: "lives in Springfield", "from Chicago"
# NOTE: Use (?i:...) for context words only, keep _CITY_NAME case-sensitive
add_pattern(rf'(?i:lives?\s+in|from|resident\s+of|located\s+in|based\s+in|born\s+in)\s+({_CITY_NAME})', 'ADDRESS', 0.80, 1)

# === ZIP Code (standalone, labeled only) ===
add_pattern(r'(?:ZIP|Postal|Zip\s*Code)[:\s]+(\d{5}(?:-\d{4})?)', 'ZIP', 0.95, 1, re.I)


# FACILITY PATTERNS

_FACILITY_PREFIX = r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}"  # 1-4 capitalized words
add_pattern(rf'({_FACILITY_PREFIX}\s+(?:Hospital|Medical\s+Center|Health\s+Center|Clinic|Health\s+System|Healthcare|Specialty\s+Clinic|Regional\s+Medical))\b', 'FACILITY', 0.85, 1)
add_pattern(rf'({_FACILITY_PREFIX}\s+(?:Memorial|General|Community|University|Regional|Veterans|Children\'s)\s+Hospital)\b', 'FACILITY', 0.88, 1)
add_pattern(rf'({_FACILITY_PREFIX}\s+(?:Group|LLC|Ltd|Inc|Associates|Partners)\s+Hospital)\b', 'FACILITY', 0.85, 1)
# NETWORK/DEVICE IDENTIFIERS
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

# === Biometric Identifiers (Safe Harbor #16) ===
add_pattern(r'(?:Fingerprint|Biometric|Retinal?|Iris|Voice(?:print)?|DNA)\s+(?:ID|Sample|Scan|Record|Data)[:\s#]+([A-Z0-9]{6,30})', 'BIOMETRIC_ID', 0.90, 1, re.I)
add_pattern(r'(?:Genetic|Genomic|DNA)\s+(?:Test|Sample|Analysis)\s+(?:ID|#|Number)[:\s]+([A-Z0-9]{6,20})', 'BIOMETRIC_ID', 0.88, 1, re.I)

# === Photographic Image Identifiers (Safe Harbor #17) ===
add_pattern(r'(?:Photo|Image|Picture|Photograph)\s+(?:ID|File|#)[:\s]+([A-Z0-9_-]{6,30})', 'IMAGE_ID', 0.85, 1, re.I)
add_pattern(r'(?:DICOM|Study|Series|Image)\s+(?:UID|ID)[:\s]+([0-9.]{10,64})', 'IMAGE_ID', 0.92, 1, re.I)

# === Username ===
add_pattern(r'(?:username|user|login|userid)[:\s]+([A-Za-z0-9_.-]{3,30})', 'USERNAME', 0.85, 1, re.I)
# LICENSE/CREDENTIAL/GOVERNMENT IDs
# === Driver's License - Labeled ===
add_pattern(r'(?:Driver\'?s?\s*License|DL|DLN)[:\s#]+([A-Z0-9]{5,15})', 'DRIVER_LICENSE', 0.88, 1, re.I)

# === Driver's License - State-specific formats (bare patterns) ===
# These catch DL numbers even without labels, based on known state formats
# PA: 8 digits
add_pattern(r'\b(\d{8})\b(?=.*(?:PA|Pennsylvania|DL|License))', 'DRIVER_LICENSE', 0.75, 1, re.I)
# CA: 1 letter + 7 digits
add_pattern(r'\b([A-Z]\d{7})\b', 'DRIVER_LICENSE', 0.72, 1)
# NY: 9 digits (careful - overlaps with SSN, use low confidence)
# FL: 1 letter + 12 digits
add_pattern(r'\b([A-Z]\d{12})\b', 'DRIVER_LICENSE', 0.80, 1)
# TX: 8 digits (use context)
# General: Letter prefix + 5-14 digits (many states)
add_pattern(r'\b([A-Z]{1,2}\d{5,14})\b', 'DRIVER_LICENSE', 0.68, 1)
# DL with spaces (like "99 999999" from PA sample)
add_pattern(r'(?:DL|DLN)[:\s#]+(\d{2}\s+\d{6})', 'DRIVER_LICENSE', 0.90, 1, re.I)

# === State ID (non-driver) ===
add_pattern(r'(?:State\s*ID|ID\s*Card)[:\s#]+([A-Z0-9]{5,15})', 'STATE_ID', 0.88, 1, re.I)

# === ID Card trailing numbers (document discriminator, inventory numbers) ===
# These appear after "ORGAN DONOR", "DD:", or at end of ID card text
add_pattern(r'(?:ORGAN\s*DONOR|VETERAN)\s+(\d{10,15})\s*$', 'UNIQUE_ID', 0.85, 1, re.I)
# Document discriminator without DD label (often at end of ID)
add_pattern(r'(?:DD[:\s]+\d{10,15}\s+)(\d{10,15})\s*$', 'UNIQUE_ID', 0.80, 1)

# === Passport ===
add_pattern(r'(?:Passport)[:\s#]+([A-Z0-9]{6,12})', 'PASSPORT', 0.88, 1, re.I)
# US passport format: 9 digits or alphanumeric
add_pattern(r'\b([A-Z]?\d{8,9})\b(?=.*[Pp]assport)', 'PASSPORT', 0.75, 1)

# === Medical License ===
add_pattern(r'(?:Medical\s+License|License\s+#)[:\s]+([A-Z0-9]{5,15})', 'MEDICAL_LICENSE', 0.88, 1, re.I)

# === Military IDs ===
# EDIPI (Electronic Data Interchange Personal Identifier) - 10 digits
add_pattern(r'(?:EDIPI|DoD\s*ID|Military\s*ID)[:\s#]+(\d{10})\b', 'MILITARY_ID', 0.92, 1, re.I)
# FAX NUMBERS (explicit patterns - often caught by PHONE but good to be specific)
add_pattern(r'(?:fax|facsimile)[:\s]+([()\d\s+.-]{10,20})', 'FAX', 0.92, 1, re.I)
add_pattern(r'(?:f|fax)[:\s]*\((\d{3})\)\s*(\d{3})[-.]?(\d{4})', 'FAX', 0.90)
add_pattern(r'(?:f|fax)[:\s]*(\d{3})[-.](\d{3})[-.](\d{4})', 'FAX', 0.88)
# PRESCRIPTION / RX NUMBERS
add_pattern(r'(?:Rx|Rx\s*#|Prescription|Script)[:\s#]+(\d{6,12})', 'RX_NUMBER', 0.88, 1, re.I)
add_pattern(r'(?:Rx|Prescription)\s+(?:Number|No|#)[:\s]+([A-Z0-9]{6,15})', 'RX_NUMBER', 0.90, 1, re.I)
add_pattern(r'(?:Refill|Fill)\s+#[:\s]*(\d{1,3})\s+of\s+(\d{1,3})', 'RX_NUMBER', 0.75, 0, re.I)  # "Refill #2 of 5"


# FINANCIAL IDENTIFIERS

# === SSN (labeled) - higher confidence than unlabeled ===
add_pattern(r'(?:SSN|Social\s*Security(?:\s*(?:Number|No|#))?)[:\s#]+(\d{3}[-\s]?\d{2}[-\s]?\d{4})', 'SSN', 0.96, 1, re.I)
add_pattern(r'(?:last\s*4|last\s*four)[:\s]+(\d{4})\b', 'SSN_PARTIAL', 0.80, 1, re.I)
# Bare 9-digit - LOW confidence (0.70) so labeled MRN/Account patterns (0.95) win
add_pattern(r'\b((?!000|666|9\d\d)\d{9})\b', 'SSN', 0.70)

# SSN with unusual separators (dots, middle dots, spaces around hyphens)
add_pattern(r'(?:SSN|Social\s*Security)[:\s#]+(\d{3}[.\xb7]\d{2}[.\xb7]\d{4})', 'SSN', 0.85, 1, re.I)  # dots/middle dots
add_pattern(r'(?:SSN|Social\s*Security)[:\s#]+(\d{3}\s*-\s*\d{2}\s*-\s*\d{4})', 'SSN', 0.88, 1, re.I)  # spaces around hyphens

# === ABA Routing (labeled only) ===
add_pattern(r'(?:Routing|ABA|RTN)[:\s#]+(\d{9})\b', 'ABA_ROUTING', 0.95, 1, re.I)
add_pattern(r'(?:Account)[:\s#]+(\d{8,17})\b', 'ACCOUNT_NUMBER', 0.88, 1, re.I)

# === Certificate/License Numbers (Safe Harbor #11) ===
add_pattern(r'(?:Certificate|Certification)\s+(?:Number|No|#)[:\s]+([A-Z0-9-]{5,20})', 'CERTIFICATE_NUMBER', 0.85, 1, re.I)
# NOTE: Require at least one digit to avoid matching "Radiologist"
add_pattern(r'(?:Board\s+Certified?|Certified)\s+#?[:\s]*([A-Z]*\d[A-Z0-9]{4,14})', 'CERTIFICATE_NUMBER', 0.80, 1, re.I)

# === Additional Account Numbers (Safe Harbor #10) ===
add_pattern(r'(?:Patient\s+)?(?:Acct)\s*(?:Number|No|#)?[:\s#]+([A-Z0-9-]{6,20})', 'ACCOUNT_NUMBER', 0.85, 1, re.I)
add_pattern(r'(?:Invoice|Billing|Statement)\s*(?:Number|No|#)?[:\s#]+([A-Z0-9-]{6,20})', 'ACCOUNT_NUMBER', 0.80, 1, re.I)
add_pattern(r'(?:Claim)\s*(?:Number|No|#)?[:\s#]+([A-Z0-9-]{8,20})', 'CLAIM_NUMBER', 0.88, 1, re.I)

# === Unique Identifiers (Safe Harbor #18) - Catch-all ===
add_pattern(r'(?:Case|File|Record)\s*(?:Number|No|#)?[:\s#]+([A-Z0-9-]{5,20})', 'UNIQUE_ID', 0.75, 1, re.I)

# === Credit Card Numbers ===
# 13-19 digits, optionally separated by spaces/dashes
# Luhn validation done in detector
add_pattern(r'(?:Card|Credit\s*Card|CC|Payment)[:\s#]+(\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{1,7})', 'CREDIT_CARD', 0.94, 1, re.I)
# Bare credit card patterns (with separators to distinguish from random numbers)
add_pattern(r'\b(\d{4}[\s-]\d{4}[\s-]\d{4}[\s-]\d{4})\b', 'CREDIT_CARD', 0.88, 1)
add_pattern(r'\b(\d{4}[\s-]\d{6}[\s-]\d{5})\b', 'CREDIT_CARD', 0.88, 1)  # Amex format
# Last 4 of card
add_pattern(r'(?:ending\s+in|last\s+4|xxxx)[:\s]*(\d{4})\b', 'CREDIT_CARD_PARTIAL', 0.82, 1, re.I)
# VEHICLE IDENTIFIERS (HIPAA Required)
# === VIN (Vehicle Identification Number) ===
# 17 characters: A-Z (except I, O, Q) and 0-9
# Position 9 is check digit, position 10 is model year
# Common in accident/injury records, insurance claims
add_pattern(r'(?:VIN|Vehicle\s*(?:ID|Identification)(?:\s*Number)?)[:\s#]+([A-HJ-NPR-Z0-9]{17})\b', 'VIN', 0.96, 1, re.I)
# Bare VIN with word boundary - must be exactly 17 valid VIN characters
add_pattern(r'\b([A-HJ-NPR-Z0-9]{17})\b', 'VIN', 0.75, 1)

# === License Plate ===
add_pattern(r'(?:License\s*Plate|Plate\s*(?:Number|No|#)|Tag)[:\s#]+([A-Z0-9]{2,8})', 'LICENSE_PLATE', 0.88, 1, re.I)


# VALIDATORS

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


# DETECTOR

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

                # Name false positive filter
                if entity_type in ('NAME', 'NAME_PROVIDER', 'NAME_PATIENT', 'NAME_RELATIVE'):
                    if _is_false_positive_name(value):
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
