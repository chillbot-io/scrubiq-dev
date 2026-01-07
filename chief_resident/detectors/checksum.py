"""Tier 3: Checksum-validated detectors."""

import re
from typing import List, Tuple

from ..types import Span, Tier
from .base import BaseDetector


# VALIDATORS

def luhn_check(num: str) -> bool:
    """Luhn algorithm for credit card / NPI validation."""
    digits = [int(d) for d in num if d.isdigit()]
    if len(digits) < 2:
        return False

    checksum = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d

    return checksum % 10 == 0


def validate_ssn(ssn: str) -> Tuple[bool, float]:
    """
    Validate SSN format and structure.
    
    Returns (True, confidence) for anything that LOOKS like an SSN.
    Security-first: Invalid area codes still detected with lower confidence.
    
    Confidence levels:
    - 0.99: Fully valid SSN (valid area, group, serial)
    - 0.85: Invalid area (000, 666, 900+) but otherwise valid structure
    - 0.80: Invalid group (00) or serial (0000) but valid format
    """
    digits = re.sub(r'\D', '', ssn)
    if len(digits) != 9:
        return False, 0.0

    area, group, serial = digits[:3], digits[3:5], digits[5:]
    
    # Check for invalid patterns - still detect, but lower confidence
    confidence = 0.99
    
    # Invalid area numbers (000, 666, 900-999)
    if area in ('000', '666') or area.startswith('9'):
        confidence = 0.85  # Still detect for safety
    
    # Invalid group (00) - even lower confidence
    if group == '00':
        confidence = min(confidence, 0.80)
    
    # Invalid serial (0000) - even lower confidence  
    if serial == '0000':
        confidence = min(confidence, 0.80)

    return True, confidence


def validate_credit_card(cc: str) -> Tuple[bool, float]:
    """Validate credit card using Luhn + prefix check."""
    digits = re.sub(r'\D', '', cc)

    if len(digits) < 13 or len(digits) > 19:
        return False, 0.0

    # Check known prefixes
    prefix2 = int(digits[:2]) if len(digits) >= 2 else 0
    prefix3 = int(digits[:3]) if len(digits) >= 3 else 0
    prefix4 = int(digits[:4]) if len(digits) >= 4 else 0
    
    valid_prefix = (
        digits.startswith('4') or                    # Visa
        (51 <= prefix2 <= 55) or                     # Mastercard (classic)
        (2221 <= prefix4 <= 2720) or                 # Mastercard (new range)
        digits.startswith(('34', '37')) or           # Amex
        digits.startswith('6011') or                 # Discover
        digits.startswith('65') or                   # Discover
        (644 <= prefix3 <= 649) or                   # Discover
        digits.startswith('35') or                   # JCB
        digits.startswith('36') or                   # Diners Club International
        (300 <= prefix3 <= 305) or                   # Diners Club Carte Blanche
        digits.startswith('38') or                   # Diners Club International
        digits.startswith('39')                      # Diners Club International
    )

    if not valid_prefix:
        return False, 0.0

    if not luhn_check(digits):
        return False, 0.0

    return True, 0.99


def validate_npi(npi: str) -> Tuple[bool, float]:
    """Validate NPI using Luhn with 80840 prefix."""
    digits = re.sub(r'\D', '', npi)

    if len(digits) != 10:
        return False, 0.0

    if digits[0] not in ('1', '2'):
        return False, 0.0

    # Prepend 80840 for Luhn check
    check_digits = '80840' + digits
    if not luhn_check(check_digits):
        return False, 0.0

    return True, 0.99


def validate_dea(dea: str) -> Tuple[bool, float]:
    """
    Validate DEA number using DEA checksum formula.
    
    Format: 2 letters + 7 digits
    Checksum: (d1 + d3 + d5 + 2*(d2 + d4 + d6)) mod 10 == d7
    """
    dea = dea.upper().replace(' ', '')

    if len(dea) != 9:
        return False, 0.0

    if not dea[0].isalpha() or not dea[1].isalpha():
        return False, 0.0

    if not dea[2:].isdigit():
        return False, 0.0

    d = [int(c) for c in dea[2:]]
    checksum = d[0] + d[2] + d[4] + 2 * (d[1] + d[3] + d[5])

    if checksum % 10 != d[6]:
        return False, 0.0

    return True, 0.99


def validate_iban(iban: str) -> Tuple[bool, float]:
    """Validate IBAN using Mod-97 algorithm."""
    iban = iban.upper().replace(' ', '')

    if len(iban) < 15 or len(iban) > 34:
        return False, 0.0

    # Move first 4 chars to end
    rearranged = iban[4:] + iban[:4]

    # Convert letters to numbers (A=10, B=11, etc.)
    numeric = ''
    for c in rearranged:
        if c.isdigit():
            numeric += c
        elif c.isalpha():
            numeric += str(ord(c) - 55)
        else:
            return False, 0.0

    # Mod 97 check
    if int(numeric) % 97 != 1:
        return False, 0.0

    return True, 0.99


def validate_vin(vin: str) -> Tuple[bool, float]:
    """
    Validate VIN using check digit (position 9).
    
    17 chars, no I/O/Q, weighted transliteration.
    """
    vin = vin.upper().replace(' ', '')

    if len(vin) != 17:
        return False, 0.0

    # I, O, Q not allowed
    if any(c in vin for c in 'IOQ'):
        return False, 0.0

    # Transliteration values
    trans = {
        'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7, 'H': 8,
        'J': 1, 'K': 2, 'L': 3, 'M': 4, 'N': 5, 'P': 7, 'R': 9,
        'S': 2, 'T': 3, 'U': 4, 'V': 5, 'W': 6, 'X': 7, 'Y': 8, 'Z': 9,
    }

    # Position weights
    weights = [8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2]

    total = 0
    for i, c in enumerate(vin):
        if c.isdigit():
            value = int(c)
        elif c in trans:
            value = trans[c]
        else:
            return False, 0.0
        total += value * weights[i]

    check = total % 11
    check_char = 'X' if check == 10 else str(check)

    if vin[8] != check_char:
        return False, 0.0

    return True, 0.99


def validate_aba_routing(aba: str) -> Tuple[bool, float]:
    """
    Validate ABA routing number using prefix and 3-7-1 weighted checksum.
    
    Valid ABA prefixes (first two digits):
    - 00-12: Federal Reserve Bank districts
    - 21-32: Thrift institutions
    - 61-72: Electronic transactions
    - 80: Traveler's checks
    """
    digits = re.sub(r'\D', '', aba)

    if len(digits) != 9:
        return False, 0.0

    # Check valid prefix ranges
    prefix = int(digits[:2])
    valid_prefix = (
        (0 <= prefix <= 12) or
        (21 <= prefix <= 32) or
        (61 <= prefix <= 72) or
        prefix == 80
    )
    
    if not valid_prefix:
        return False, 0.0

    d = [int(c) for c in digits]
    checksum = (3 * (d[0] + d[3] + d[6]) +
                7 * (d[1] + d[4] + d[7]) +
                1 * (d[2] + d[5] + d[8]))

    if checksum % 10 != 0:
        return False, 0.0

    return True, 0.99


# PATTERNS

CHECKSUM_PATTERNS = [
    # SSN - various formats
    (re.compile(r'\b(\d{3}-\d{2}-\d{4})\b'), 'SSN', validate_ssn),
    (re.compile(r'\b(\d{3}\s\d{2}\s\d{4})\b'), 'SSN', validate_ssn),
    # Bare 9-digit SSN - labeled context required to avoid false positives
    (re.compile(r'(?:SSN|social\s*security)[:\s#]*(\d{9})\b', re.I), 'SSN', validate_ssn),

    # Credit Card - various formats
    (re.compile(r'\b(\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4})\b'), 'CREDIT_CARD', validate_credit_card),
    (re.compile(r'\b(\d{4}[-\s]?\d{6}[-\s]?\d{5})\b'), 'CREDIT_CARD', validate_credit_card),  # Amex
    # Continuous 13-19 digits (let Luhn + prefix validation filter)
    (re.compile(r'\b(\d{13,19})\b'), 'CREDIT_CARD', validate_credit_card),

    # NPI - 10 digits starting with 1 or 2
    (re.compile(r'\b([12]\d{9})\b'), 'NPI', validate_npi),

    # DEA
    (re.compile(r'\b([A-Za-z]{2}\d{7})\b'), 'DEA', validate_dea),

    # IBAN
    (re.compile(r'\b([A-Z]{2}\d{2}[A-Z0-9]{4,30})\b', re.I), 'IBAN', validate_iban),

    # VIN
    (re.compile(r'\b([A-HJ-NPR-Z0-9]{17})\b', re.I), 'VIN', validate_vin),

    # ABA Routing - REQUIRE context to avoid SSN collision
    # Bare 9-digit numbers default to SSN in healthcare context
    # Labeled patterns handled in patterns.py
]


# DETECTOR

class ChecksumDetector(BaseDetector):
    """
    Tier 3 detector: Algorithmic validation.
    
    High confidence (0.99) because validation is mathematical.
    """

    name = "checksum"
    tier = Tier.CHECKSUM

    def detect(self, text: str) -> List[Span]:
        spans = []
        seen = set()  # (start, end, text) to avoid duplicates from overlapping patterns

        for pattern, entity_type, validator in CHECKSUM_PATTERNS:
            for match in pattern.finditer(text):
                value = match.group(1)
                is_valid, confidence = validator(value)

                if is_valid:
                    key = (match.start(1), match.end(1), value)
                    if key in seen:
                        continue
                    seen.add(key)
                    
                    span = Span(
                        start=match.start(1),
                        end=match.end(1),
                        text=value,
                        entity_type=entity_type,
                        confidence=confidence,
                        detector=self.name,
                        tier=self.tier,
                    )
                    spans.append(span)

        return spans
