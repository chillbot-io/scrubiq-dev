"""Authority-based span merging."""

from typing import List, Dict

from ..types import Span


def trim_names_at_newlines(spans: List[Span], text: str) -> List[Span]:
    """
    Trim NAME spans at newlines to prevent over-extension.
    
    ML models sometimes extend NAME spans past line breaks into headers/labels.
    Example: "Dr. Luis Collins\nCOMPREHENSIVE METABOLIC PANEL" should be just 
    "Dr. Luis Collins".
    
    Args:
        spans: Spans to adjust (will create new spans, not mutate)
        text: Original text for boundary detection
        
    Returns:
        Adjusted spans
    """
    adjusted = []
    for span in spans:
        # Only trim NAME-type spans
        if not (span.entity_type == "NAME" or span.entity_type.startswith("NAME_")):
            adjusted.append(span)
            continue
        
        # Check for newline within span
        span_text = text[span.start:span.end]
        newline_pos = span_text.find('\n')
        
        if newline_pos == -1:
            # No newline, keep as-is
            adjusted.append(span)
            continue
        
        # Trim at newline
        new_end = span.start + newline_pos
        new_text = text[span.start:new_end].rstrip()
        
        # Only keep if we have meaningful content left (at least 2 chars)
        if len(new_text) >= 2:
            adjusted.append(Span(
                start=span.start,
                end=span.start + len(new_text),
                text=new_text,
                entity_type=span.entity_type,
                confidence=span.confidence,
                detector=span.detector,
                tier=span.tier,
            ))
        # else: discard span entirely (nothing left after trim)
    
    return adjusted


def snap_to_word_boundaries(spans: List[Span], text: str) -> List[Span]:
    """
    Snap span boundaries to word edges to prevent partial word tokenization.
    
    Fixes issues like:
    - "[PHYS_1]YES" → "EYES" should be fully captured or not at all
    - "r[NAME_4]" → end of "our" shouldn't be tokenized
    - "5D[NAME_3]23" → partial document ID
    
    Algorithm:
    - If span starts mid-word, expand left to word start
    - If span ends mid-word, expand right to word end
    - Word boundaries: whitespace, punctuation, or string edges
    
    Args:
        spans: Spans to adjust (will be mutated)
        text: Original text for boundary detection
        
    Returns:
        Adjusted spans
    """
    import re
    
    # Characters that constitute word boundaries
    WORD_BOUNDARY = re.compile(r'[\s\-\.,;:!?\(\)\[\]{}"\'/\\|<>]')
    
    def is_word_char(c: str) -> bool:
        """Check if character is part of a word (not a boundary)."""
        return bool(c) and not WORD_BOUNDARY.match(c)
    
    def find_word_start(pos: int) -> int:
        """Find the start of the word containing position."""
        while pos > 0 and is_word_char(text[pos - 1]):
            pos -= 1
        return pos
    
    def find_word_end(pos: int) -> int:
        """Find the end of the word containing position."""
        while pos < len(text) and is_word_char(text[pos]):
            pos += 1
        return pos
    
    adjusted = []
    for span in spans:
        new_start = span.start
        new_end = span.end
        
        # Safety: skip invalid spans
        if span.start < 0 or span.end > len(text) or span.start >= span.end:
            adjusted.append(span)
            continue
        
        # Check if we're starting mid-word
        # Need: char before exists, is word char, AND current char is word char
        if (span.start > 0 and 
            span.start < len(text) and 
            is_word_char(text[span.start - 1]) and 
            is_word_char(text[span.start])):
            # We're in the middle of a word - expand to word start
            new_start = find_word_start(span.start)
        
        # Check if we're ending mid-word  
        # Need: char at end exists, is word char, AND char before end is word char
        if (span.end > 0 and 
            span.end < len(text) and 
            is_word_char(text[span.end]) and 
            is_word_char(text[span.end - 1])):
            # We're in the middle of a word - expand to word end
            new_end = find_word_end(span.end)
        
        # Only adjust if boundaries changed and the expansion is reasonable
        # Don't expand more than 10 characters in either direction (prevents runaway)
        if new_start != span.start or new_end != span.end:
            start_delta = span.start - new_start
            end_delta = new_end - span.end
            
            if start_delta <= 10 and end_delta <= 10:
                # Create new span with adjusted boundaries
                new_text = text[new_start:new_end]
                adjusted.append(Span(
                    start=new_start,
                    end=new_end,
                    text=new_text,
                    entity_type=span.entity_type,
                    confidence=span.confidence * 0.95,  # Slight confidence reduction for adjusted spans
                    detector=span.detector,
                    tier=span.tier,
                ))
            else:
                # Expansion too large - likely a bad detection, keep original
                adjusted.append(span)
        else:
            adjusted.append(span)
    
    return adjusted


# Type normalization map - different detectors emit different labels
# Sources: i2b2 2014, AI4Privacy, Stanford PHI-BERT, custom PII-BERT
TYPE_NORMALIZE: Dict[str, str] = {
    # === NAMES ===
    "PERSON": "NAME",
    "PER": "NAME",
    "PATIENT": "NAME_PATIENT",
    "DOCTOR": "NAME_PROVIDER",
    "PHYSICIAN": "NAME_PROVIDER",
    "NURSE": "NAME_PROVIDER",
    "STAFF": "NAME_PROVIDER",
    "HCW": "NAME_PROVIDER",  # Healthcare Worker (Stanford PHI-BERT)
    "RELATIVE": "NAME_RELATIVE",
    "FAMILY": "NAME_RELATIVE",
    # AI4Privacy name components
    "FIRSTNAME": "NAME",
    "LASTNAME": "NAME",
    "MIDDLENAME": "NAME",
    "PREFIX": "NAME",
    "SUFFIX": "NAME",
    "FULLNAME": "NAME",
    # i2b2 specific
    "USERNAME": "USERNAME",
    
    # === LOCATIONS ===
    "GPE": "ADDRESS",
    "LOC": "ADDRESS",
    "STREET_ADDRESS": "ADDRESS",
    "STREET": "ADDRESS",
    "CITY": "ADDRESS",
    "STATE": "ADDRESS",
    "COUNTRY": "ADDRESS",
    "COUNTY": "ADDRESS",
    "LOCATION-OTHER": "ADDRESS",
    "LOCATION_OTHER": "ADDRESS",
    "SECONDARYADDRESS": "ADDRESS",  # AI4Privacy - apt/suite/unit
    "BUILDINGNUMBER": "ADDRESS",    # AI4Privacy
    "ZIPCODE": "ADDRESS",
    "LOCATION_ZIP": "ADDRESS",
    "ZIP_CODE": "ADDRESS",
    "ZIP": "ADDRESS",
    "POSTCODE": "ADDRESS",
    "GPS": "GPS_COORDINATE",
    "COORDINATE": "GPS_COORDINATE",
    "COORDINATES": "GPS_COORDINATE",
    "LATITUDE": "GPS_COORDINATE",
    "LONGITUDE": "GPS_COORDINATE",
    "NEARBYGPSCOORDINATE": "GPS_COORDINATE",  # AI4Privacy
    
    # === IDENTIFIERS ===
    "ID": "MRN",  # Stanford PHI-BERT generic ID label
    "US_SSN": "SSN",
    "SOCIAL_SECURITY": "SSN",
    "SOCIALSECURITYNUMBER": "SSN",
    "SSN_PARTIAL": "SSN",
    "UKNINUMBER": "SSN",  # UK National Insurance - treat as SSN equivalent
    "MEDICAL_RECORD": "MRN",
    "MEDICALRECORD": "MRN",
    "HEALTHPLAN": "HEALTH_PLAN_ID",
    "HEALTH_PLAN": "HEALTH_PLAN_ID",
    "MEMBERID": "HEALTH_PLAN_ID",
    "MEMBER_ID": "HEALTH_PLAN_ID",
    # Financial
    "CREDIT_CARD_NUMBER": "CREDIT_CARD",
    "CREDITCARDNUMBER": "CREDIT_CARD",
    "CREDITCARD": "CREDIT_CARD",
    "CC": "CREDIT_CARD",
    "IBAN_CODE": "IBAN",
    "IBANCODE": "IBAN",
    "ACCOUNTNUMBER": "ACCOUNT_NUMBER",
    "BANK_ACCOUNT": "ACCOUNT_NUMBER",
    "BITCOINADDRESS": "ACCOUNT_NUMBER",
    "LITECOINADDRESS": "ACCOUNT_NUMBER",  # AI4Privacy
    "ETHEREUMADDRESS": "ACCOUNT_NUMBER",  # AI4Privacy
    "BIC": "ACCOUNT_NUMBER",
    "SWIFT": "ACCOUNT_NUMBER",
    "ROUTING": "ABA_ROUTING",
    "ROUTING_NUMBER": "ABA_ROUTING",
    # Licenses
    "US_DRIVER_LICENSE": "DRIVER_LICENSE",
    "DRIVER_LICENSE_NUMBER": "DRIVER_LICENSE",
    "DRIVERSLICENSE": "DRIVER_LICENSE",
    "LICENSE": "DRIVER_LICENSE",
    "US_PASSPORT": "PASSPORT",
    "PASSPORT_NUMBER": "PASSPORT",
    "PASSPORTNUMBER": "PASSPORT",
    "ACCOUNT": "ACCOUNT_NUMBER",
    # Provider identifiers
    "NATIONAL_PROVIDER_IDENTIFIER": "NPI",
    "PROVIDER_NPI": "NPI",
    "DEA_NUMBER": "DEA",
    "PRESCRIBER_DEA": "DEA",
    
    # === CONTACT ===
    "PHONE_NUMBER": "PHONE",
    "PHONENUMBER": "PHONE",
    "US_PHONE_NUMBER": "PHONE",
    "TELEPHONE": "PHONE",
    "TEL": "PHONE",
    "MOBILE": "PHONE",
    "CELL": "PHONE",
    "EMAIL_ADDRESS": "EMAIL",
    "EMAILADDRESS": "EMAIL",
    "FAX_NUMBER": "FAX",
    "FAXNUMBER": "FAX",
    "PAGER": "PHONE",
    "PAGER_NUMBER": "PHONE",
    
    # === NETWORK/DEVICE ===
    "IP": "IP_ADDRESS",
    "IPADDRESS": "IP_ADDRESS",
    "IPV4": "IP_ADDRESS",
    "IPV6": "IP_ADDRESS",
    "MAC": "MAC_ADDRESS",
    "MACADDRESS": "MAC_ADDRESS",
    "IMEI": "DEVICE_ID",
    "DEVICE": "DEVICE_ID",
    "BIOID": "DEVICE_ID",
    "USERAGENT": "DEVICE_ID",
    "USER_AGENT": "DEVICE_ID",
    "PHONEIMEI": "DEVICE_ID",  # AI4Privacy
    
    # === DATES ===
    "DATE_TIME": "DATE",
    "DATETIME": "DATE",
    "TIME": "DATE",
    "BIRTHDAY": "DATE_DOB",
    "DOB": "DATE_DOB",
    "DATEOFBIRTH": "DATE_DOB",
    "DATE_OF_BIRTH": "DATE_DOB",
    "BIRTH_DATE": "DATE_DOB",
    "BIRTHDATE": "DATE_DOB",
    "BIRTH_YEAR": "BIRTH_YEAR",
    "YEAR_OF_BIRTH": "BIRTH_YEAR",
    
    # === VEHICLES ===
    "VEHICLEVIN": "VIN",
    "VEHICLE_VIN": "VIN",
    "VEHICLE_IDENTIFICATION": "VIN",
    "VEHICLEVRM": "LICENSE_PLATE",
    "VEHICLE_PLATE": "LICENSE_PLATE",
    "PLATE_NUMBER": "LICENSE_PLATE",
    "VEHICLE": "VIN",
    
    # === PROFESSIONAL (i2b2) ===
    "PROFESSION": "PROFESSION",
    "OCCUPATION": "PROFESSION",
    "JOB": "PROFESSION",
    "JOB_TITLE": "PROFESSION",
    "JOBTITLE": "PROFESSION",
    "JOBAREA": "PROFESSION",    # AI4Privacy
    "JOBTYPE": "PROFESSION",    # AI4Privacy
    
    # === CLINICAL (context-only, filtered before output) ===
    "HOSPITAL": "FACILITY",
    "ORG": "FACILITY",
    "ORGANIZATION": "FACILITY",
    "VENDOR": "FACILITY",
    "COMPANYNAME": "FACILITY",
    "COMPANY": "FACILITY",
}

# Context-only types - detected for context but not output
# These are NOT among HIPAA Safe Harbor's 18 identifiers
# NOTE: FACILITY is handled separately - redacted only when geographic signals present
CONTEXT_ONLY_TYPES = frozenset([
    "DRUG",
    "LAB_TEST",
    "DIAGNOSIS",
    "PROCEDURE",
    "PAYER",
    "PROFESSION",  # Not a HIPAA Safe Harbor identifier - context only
    # FACILITY removed - now conditionally redacted based on geo signals
    # See geo_signals.py and core.py step 3d
])

# Healthcare facility keywords - FACILITY spans must contain at least one
# to avoid false positives on generic company names
HEALTHCARE_FACILITY_KEYWORDS = frozenset([
    # Facility types
    "hospital", "medical", "clinic", "health", "healthcare", 
    "care", "center", "centre", "memorial", "general",
    "regional", "community", "university", "teaching",
    "children", "pediatric", "veterans", "va",
    "rehabilitation", "rehab", "psychiatric", "behavioral",
    "surgery", "surgical", "emergency", "urgent",
    "oncology", "cancer", "cardiac", "heart",
    "orthopedic", "dental", "eye", "vision",
    "pharmacy", "lab", "laboratory", "diagnostic",
    "imaging", "radiology", "hospice", "nursing",
    "assisted", "living", "senior", "elder",
    "specialty",  # Catches "X Specialty Clinic"
    # Common name patterns
    "st.", "saint", "mount", "mt.",
    "mercy", "providence", "good samaritan", "sacred heart",
    "baptist", "methodist", "presbyterian", "lutheran", "adventist",
])

# Major health systems without obvious keywords (whitelist)
KNOWN_HEALTH_SYSTEMS = frozenset([
    "kaiser", "kaiser permanente",
    "mayo", "mayo clinic",
    "cleveland clinic",
    "johns hopkins",
    "mass general", "massachusetts general",
    "cedars-sinai", "cedars sinai",
    "mount sinai", "mt sinai",
    "nyu langone",
    "scripps",
    "geisinger",
    "intermountain",
    "ascension",
    "hca",
    "tenet",
    "commonspirit",
    "dignity health",
    "sutter",
    "banner",
    "advocate",
    "atrium",
    "beaumont",
    "spectrum",
    "wellstar",
    "northwell",
    "ochsner",
    "piedmont",
    "sentara",
    "christus",
    "sharp",
    "uchealth",
    "ucsf",
    "ucla health",
])


def is_valid_healthcare_facility(text: str) -> bool:
    """
    Check if text looks like a healthcare facility name.
    
    Reduces false positives on generic company names while keeping
    hospitals, clinics, and known health systems.
    """
    text_lower = text.lower()
    
    # Check known health systems first (exact-ish match)
    for system in KNOWN_HEALTH_SYSTEMS:
        if system in text_lower:
            return True
    
    # Check for healthcare keywords
    for keyword in HEALTHCARE_FACILITY_KEYWORDS:
        if keyword in text_lower:
            return True
    
    return False


def normalize_type(entity_type: str) -> str:
    """Normalize entity type to canonical form."""
    return TYPE_NORMALIZE.get(entity_type, entity_type)


def normalize_name_types(spans: List[Span], text: str) -> List[Span]:
    """
    Normalize NAME subtypes based on context.
    
    Default to generic NAME unless strong contextual evidence exists.
    This prevents misclassification when ML models guess without context.
    
    Rules:
    - NAME_PROVIDER requires: Dr., MD, DO, NP, RN, PA, "ordered by", "reviewed by", etc.
    - NAME_PATIENT requires: "Patient:", "Pt:", admission/condition context
    - NAME_RELATIVE requires: family relationship terms
    - Otherwise → NAME (safe default)
    
    Args:
        spans: Merged spans (will be mutated)
        text: Original text for context lookup
        
    Returns:
        Spans with normalized name types
    """
    import re
    
    text_lower = text.lower()
    
    # Provider context patterns (look before the name)
    PROVIDER_PATTERNS = [
        r'\bdr\.?\s*$',
        r'\bdoctor\s*$',
        r'\bphysician\s*$',
        r'\bnurse\s*$',
        r'\bordered\s+by\s*:?\s*$',
        r'\breviewed\s+by\s*:?\s*$',
        r'\bsigned\s+by\s*:?\s*$',
        r'\bdictated\s+by\s*:?\s*$',
        r'\btranscribed\s+by\s*:?\s*$',
        r'\bverified\s+by\s*:?\s*$',
        r'\bapproved\s+by\s*:?\s*$',
        r'\battending\s*:?\s*$',
        r'\bprovider\s*:?\s*$',
        r'\bcc\s*:\s*$',
    ]
    
    # Provider context patterns (look after the name)  
    PROVIDER_SUFFIX_PATTERNS = [
        r'^\s*,?\s*(?:md|do|rn|np|pa|lpn|cna|phd|pharmd|dpm|dds|dmd)\b',
        r'^\s*,?\s*m\.?d\.?\b',
    ]
    
    # Patient context patterns (look before the name)
    PATIENT_PATTERNS = [
        r'\bpatient\s*:?\s*$',
        r'\bpt\.?\s*:?\s*$',
        r'\bpatient\s+name\s*:?\s*$',
        r'\bname\s*:\s*$',
        r'\bsubject\s*:\s*$',
        r'\bclient\s*:\s*$',
    ]
    
    # Patient context patterns (look after the name)
    PATIENT_SUFFIX_PATTERNS = [
        r'^\s+(?:has|had|have|is|was|were|presents?|complains?|reports?|denies?|states?)\s+',
        r'^\s+(?:was\s+)?admitted',
        r'^\s+(?:is\s+)?diagnosed',
        r'^\s+(?:has\s+)?history\s+of',
        r'^\s*,?\s*(?:age|aged|\d+\s*(?:y/?o|year))',
        r'^\s*,?\s*(?:a|an)\s+\d+\s*(?:year|y/?o)',
    ]
    
    # Relative context patterns
    RELATIVE_PATTERNS = [
        r'\b(?:mother|father|mom|dad|parent|spouse|wife|husband|son|daughter|brother|sister|sibling|child|guardian)\s*:?\s*$',
        r'\bemergency\s+contact\s*:?\s*$',
        r'\bnext\s+of\s+kin\s*:?\s*$',
        r'\bfamily\s+member\s*:?\s*$',
    ]
    
    def has_context(span: Span, before_patterns: list, after_patterns: list = None) -> bool:
        """Check if span has matching context before or after."""
        # Get text before span (up to 50 chars)
        before_start = max(0, span.start - 50)
        before_text = text_lower[before_start:span.start]
        
        for pattern in before_patterns:
            if re.search(pattern, before_text, re.IGNORECASE):
                return True
        
        # Check after patterns if provided
        if after_patterns:
            after_end = min(len(text), span.end + 50)
            after_text = text_lower[span.end:after_end]
            
            for pattern in after_patterns:
                if re.search(pattern, after_text, re.IGNORECASE):
                    return True
        
        return False
    
    for span in spans:
        if span.entity_type == "NAME_PROVIDER":
            if not has_context(span, PROVIDER_PATTERNS, PROVIDER_SUFFIX_PATTERNS):
                span.entity_type = "NAME"
                
        elif span.entity_type == "NAME_PATIENT":
            if not has_context(span, PATIENT_PATTERNS, PATIENT_SUFFIX_PATTERNS):
                span.entity_type = "NAME"
                
        elif span.entity_type == "NAME_RELATIVE":
            if not has_context(span, RELATIVE_PATTERNS):
                span.entity_type = "NAME"
    
    return spans


def merge_spans(spans: List[Span], min_confidence: float = 0.50, text: str = None) -> List[Span]:
    """
    Merge overlapping spans using authority ranking.
    
    WARNING: This function mutates input spans (normalizes entity_type).
    The pipeline expects spans to flow through stages, so mutation is
    acceptable. Callers should not reuse spans after calling this.
    
    Algorithm:
    1. Normalize entity types (MUTATES INPUT)
    2. Filter low confidence
    3. Filter context-only types
    4. Snap to word boundaries (if text provided)
    5. Exact dedup (same position + type → keep highest tier)
    6. Sort by authority (tier desc, confidence desc, length desc)
    7. Greedy select non-overlapping (O(n log n) using sorted endpoints)
    8. Sort output by position
    
    Args:
        spans: Raw spans from detectors (will be mutated)
        min_confidence: Minimum confidence threshold
        text: Original text (optional, enables word boundary snapping)
    
    Returns:
        Non-overlapping spans sorted by position
    """
    if not spans:
        return []

    # Step 1: Normalize types
    for span in spans:
        span.entity_type = normalize_type(span.entity_type)

    # Step 2: Filter low confidence
    spans = [s for s in spans if s.confidence >= min_confidence]

    # Step 3: Filter context-only types
    spans = [s for s in spans if s.entity_type not in CONTEXT_ONLY_TYPES]

    # Step 3b: Filter FACILITY spans that don't look like healthcare facilities
    # This reduces false positives on generic company names
    spans = [s for s in spans 
             if s.entity_type != "FACILITY" or is_valid_healthcare_facility(s.text)]

    if not spans:
        return []

    # Step 4: Snap to word boundaries (prevents partial word tokenization)
    if text:
        spans = snap_to_word_boundaries(spans, text)
        # Step 4b: Trim NAME spans at newlines (prevents over-extension into headers)
        spans = trim_names_at_newlines(spans, text)

    # Step 4: Exact dedup - group by (start, end, type)
    groups: Dict[tuple, List[Span]] = {}
    for span in spans:
        key = (span.start, span.end, span.entity_type)
        if key not in groups:
            groups[key] = []
        groups[key].append(span)

    # Keep best from each group
    deduped = []
    for group in groups.values():
        best = max(group, key=lambda s: (s.tier, s.confidence))
        deduped.append(best)

    # Step 5: Sort by authority
    # Higher tier wins, then higher confidence, then longer span
    deduped.sort(key=lambda s: (s.tier, s.confidence, len(s)), reverse=True)

    # Step 6: Greedy select non-overlapping
    # NOTE: This is O(n²) in worst case. For very large span counts (>1000),
    # consider implementing interval tree for O(n log n). Current approach
    # is sufficient for typical document sizes.
    selected = []
    
    for span in deduped:
        if not any(span.overlaps(s) for s in selected):
            selected.append(span)

    # Step 7: Sort by position
    selected.sort(key=lambda s: s.start)

    return selected
