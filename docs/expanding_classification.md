# Expanding Classification: Beyond PHI/PII

## Executive Summary

SieveSafe currently detects PHI (medical) and PII (personal identifiers). This document outlines expansion to:

- **Financial** - SOX, GLBA, PCI-DSS compliance
- **Legal** - Attorney-client privilege, case information
- **HR** - Compensation, performance, disciplinary
- **Education** - FERPA protected records
- **Security** - API keys, passwords, tokens, secrets

**Architecture:** Pattern detectors (fast, high precision) + BIZ-BERT (context-aware ML model)

**Timeline:** 5 days to trained BIZ-BERT

**Budget:** ~$140 total ($40 credits + $100 new spend)

---

## Part 1: New Pattern Detectors

These are regex-based, no ML required. High precision, instant to implement.

### 1.1 Security Patterns (Highest ROI)

```python
# chief_resident/detectors/secrets.py
"""Tier 3: Secret/credential detection via patterns."""

import re
from typing import List
from ..types import Span, Tier
from .base import BaseDetector


SECRET_PATTERNS = [
    # AWS
    (r'AKIA[0-9A-Z]{16}', 'AWS_ACCESS_KEY', 0.99),
    (r'(?i)aws_secret_access_key\s*[=:]\s*["\']?([A-Za-z0-9+/]{40})["\']?', 'AWS_SECRET_KEY', 0.95),
    
    # GitHub
    (r'ghp_[a-zA-Z0-9]{36}', 'GITHUB_PAT', 0.99),
    (r'gho_[a-zA-Z0-9]{36}', 'GITHUB_OAUTH', 0.99),
    (r'ghu_[a-zA-Z0-9]{36}', 'GITHUB_USER_TOKEN', 0.99),
    (r'ghs_[a-zA-Z0-9]{36}', 'GITHUB_SERVER_TOKEN', 0.99),
    (r'ghr_[a-zA-Z0-9]{36}', 'GITHUB_REFRESH_TOKEN', 0.99),
    
    # Stripe
    (r'sk_live_[a-zA-Z0-9]{24,}', 'STRIPE_SECRET_KEY', 0.99),
    (r'sk_test_[a-zA-Z0-9]{24,}', 'STRIPE_TEST_KEY', 0.95),
    (r'pk_live_[a-zA-Z0-9]{24,}', 'STRIPE_PUBLISHABLE_KEY', 0.90),
    
    # Slack
    (r'xoxb-[0-9]{10,13}-[0-9]{10,13}-[a-zA-Z0-9]{24}', 'SLACK_BOT_TOKEN', 0.99),
    (r'xoxp-[0-9]{10,13}-[0-9]{10,13}-[a-zA-Z0-9]{24}', 'SLACK_USER_TOKEN', 0.99),
    (r'https://hooks\.slack\.com/services/T[A-Z0-9]{8}/B[A-Z0-9]{8,}/[a-zA-Z0-9]{24}', 'SLACK_WEBHOOK', 0.99),
    
    # Google
    (r'AIza[0-9A-Za-z_-]{35}', 'GOOGLE_API_KEY', 0.99),
    (r'[0-9]+-[a-z0-9_]{32}\.apps\.googleusercontent\.com', 'GOOGLE_OAUTH_CLIENT', 0.95),
    
    # Azure
    (r'(?i)azure[_-]?(?:storage[_-]?)?(?:account[_-]?)?key\s*[=:]\s*["\']?([A-Za-z0-9+/]{86}==)["\']?', 'AZURE_STORAGE_KEY', 0.95),
    
    # Private Keys
    (r'-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----', 'PRIVATE_KEY_HEADER', 0.99),
    (r'-----BEGIN CERTIFICATE-----', 'CERTIFICATE_HEADER', 0.90),
    
    # JWT
    (r'eyJ[a-zA-Z0-9_-]*\.eyJ[a-zA-Z0-9_-]*\.[a-zA-Z0-9_-]*', 'JWT_TOKEN', 0.95),
    
    # Generic API Keys (lower confidence)
    (r'(?i)api[_-]?key\s*[=:]\s*["\']?([a-zA-Z0-9_-]{20,})["\']?', 'GENERIC_API_KEY', 0.80),
    (r'(?i)api[_-]?secret\s*[=:]\s*["\']?([a-zA-Z0-9_-]{20,})["\']?', 'GENERIC_API_SECRET', 0.80),
    
    # Passwords in config
    (r'(?i)password\s*[=:]\s*["\']?([^\s"\']{8,})["\']?', 'PASSWORD_IN_CONFIG', 0.75),
    (r'(?i)passwd\s*[=:]\s*["\']?([^\s"\']{8,})["\']?', 'PASSWORD_IN_CONFIG', 0.75),
    
    # Database connection strings
    (r'(?i)(?:mysql|postgres|postgresql|mongodb|redis)://[^\s<>"\']+', 'DATABASE_URL', 0.90),
    (r'(?i)Server=[^;]+;.*(?:Password|Pwd)=[^;]+', 'CONNECTION_STRING', 0.90),
    
    # Bearer tokens
    (r'(?i)bearer\s+[a-zA-Z0-9_-]+\.[a-zA-Z0-9_-]+\.[a-zA-Z0-9_-]+', 'BEARER_TOKEN', 0.90),
    (r'(?i)authorization:\s*bearer\s+([a-zA-Z0-9_-]{20,})', 'BEARER_TOKEN', 0.85),
]


class SecretDetector(BaseDetector):
    """
    Tier 3 detector: API keys, passwords, tokens, secrets.
    
    High confidence because patterns are specific.
    """
    
    name = "secrets"
    tier = Tier.CHECKSUM  # Same tier as checksum - pattern validated
    
    def __init__(self):
        self._compiled = [
            (re.compile(pattern), entity_type, confidence)
            for pattern, entity_type, confidence in SECRET_PATTERNS
        ]
    
    def detect(self, text: str) -> List[Span]:
        spans = []
        seen = set()
        
        for pattern, entity_type, confidence in self._compiled:
            for match in pattern.finditer(text):
                # Use group(1) if capture group exists, else group(0)
                try:
                    value = match.group(1)
                    start = match.start(1)
                    end = match.end(1)
                except IndexError:
                    value = match.group(0)
                    start = match.start(0)
                    end = match.end(0)
                
                key = (start, end, value)
                if key in seen:
                    continue
                seen.add(key)
                
                spans.append(Span(
                    start=start,
                    end=end,
                    text=value,
                    entity_type=entity_type,
                    confidence=confidence,
                    detector=self.name,
                    tier=self.tier,
                ))
        
        return spans
```

### 1.2 Financial Patterns

```python
# chief_resident/detectors/financial.py
"""Tier 2-3: Financial identifier detection."""

import re
from typing import List, Tuple
from ..types import Span, Tier
from .base import BaseDetector


def validate_cusip(cusip: str) -> Tuple[bool, float]:
    """Validate CUSIP check digit."""
    cusip = cusip.upper().replace(' ', '')
    if len(cusip) != 9:
        return False, 0.0
    
    total = 0
    for i, char in enumerate(cusip[:8]):
        if char.isdigit():
            val = int(char)
        elif char.isalpha():
            val = ord(char) - ord('A') + 10
        else:
            return False, 0.0
        
        if i % 2 == 1:
            val *= 2
        
        total += val // 10 + val % 10
    
    check = (10 - (total % 10)) % 10
    
    if cusip[8].isdigit() and int(cusip[8]) == check:
        return True, 0.99
    return False, 0.0


def validate_isin(isin: str) -> Tuple[bool, float]:
    """Validate ISIN using Luhn on converted string."""
    isin = isin.upper().replace(' ', '')
    if len(isin) != 12:
        return False, 0.0
    
    if not isin[:2].isalpha():
        return False, 0.0
    
    # Convert letters to numbers (A=10, B=11, etc.)
    numeric = ''
    for char in isin:
        if char.isdigit():
            numeric += char
        elif char.isalpha():
            numeric += str(ord(char) - ord('A') + 10)
        else:
            return False, 0.0
    
    # Luhn check
    total = 0
    for i, digit in enumerate(reversed(numeric)):
        d = int(digit)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    
    if total % 10 == 0:
        return True, 0.99
    return False, 0.0


def validate_swift(swift: str) -> Tuple[bool, float]:
    """Validate SWIFT/BIC code format."""
    swift = swift.upper().replace(' ', '')
    if len(swift) not in (8, 11):
        return False, 0.0
    
    # First 4: bank code (letters)
    if not swift[:4].isalpha():
        return False, 0.0
    
    # Next 2: country code (letters)
    if not swift[4:6].isalpha():
        return False, 0.0
    
    # Next 2: location (alphanumeric)
    if not swift[6:8].isalnum():
        return False, 0.0
    
    # Optional 3: branch (alphanumeric)
    if len(swift) == 11 and not swift[8:11].isalnum():
        return False, 0.0
    
    return True, 0.95


FINANCIAL_PATTERNS = [
    # CUSIP - 9 characters
    (re.compile(r'\b([0-9A-Z]{9})\b'), 'CUSIP', validate_cusip),
    
    # ISIN - 12 characters starting with country code
    (re.compile(r'\b([A-Z]{2}[A-Z0-9]{10})\b'), 'ISIN', validate_isin),
    
    # SWIFT/BIC - 8 or 11 characters
    (re.compile(r'\b([A-Z]{6}[A-Z0-9]{2}(?:[A-Z0-9]{3})?)\b'), 'SWIFT_BIC', validate_swift),
    
    # SEDOL - 7 characters (UK securities)
    (re.compile(r'\b([B-DF-HJ-NP-TV-Z0-9]{7})\b'), 'SEDOL', None),  # TODO: add checksum
    
    # Account numbers with labels (context required)
    (re.compile(r'(?i)(?:account|acct)[\s#:]*(\d{8,17})\b'), 'ACCOUNT_NUMBER', None),
    (re.compile(r'(?i)(?:routing|aba|rtn)[\s#:]*(\d{9})\b'), 'ROUTING_NUMBER', None),
]

# Simple patterns (no validation needed)
SIMPLE_FINANCIAL_PATTERNS = [
    # Money amounts with context
    (re.compile(r'(?i)(?:revenue|earnings|profit|loss|settlement|damages|award)[\s:]+\$[\d,]+(?:\.\d{2})?(?:\s*(?:million|billion|M|B))?', re.I), 'FINANCIAL_AMOUNT', 0.85),
    
    # Fiscal references
    (re.compile(r'(?i)(?:Q[1-4]|FY)\s*\d{2,4}\s+(?:revenue|earnings|guidance|forecast)', re.I), 'FISCAL_REFERENCE', 0.80),
]


class FinancialDetector(BaseDetector):
    """
    Tier 2-3 detector: Financial identifiers.
    """
    
    name = "financial"
    tier = Tier.PATTERN
    
    def detect(self, text: str) -> List[Span]:
        spans = []
        seen = set()
        
        # Validated patterns
        for pattern, entity_type, validator in FINANCIAL_PATTERNS:
            for match in pattern.finditer(text):
                value = match.group(1)
                
                if validator:
                    is_valid, confidence = validator(value)
                    if not is_valid:
                        continue
                    tier = Tier.CHECKSUM
                else:
                    confidence = 0.85
                    tier = Tier.PATTERN
                
                key = (match.start(1), match.end(1), value)
                if key in seen:
                    continue
                seen.add(key)
                
                spans.append(Span(
                    start=match.start(1),
                    end=match.end(1),
                    text=value,
                    entity_type=entity_type,
                    confidence=confidence,
                    detector=self.name,
                    tier=tier,
                ))
        
        # Simple patterns
        for pattern, entity_type, confidence in SIMPLE_FINANCIAL_PATTERNS:
            for match in pattern.finditer(text):
                key = (match.start(), match.end(), match.group())
                if key in seen:
                    continue
                seen.add(key)
                
                spans.append(Span(
                    start=match.start(),
                    end=match.end(),
                    text=match.group(),
                    entity_type=entity_type,
                    confidence=confidence,
                    detector=self.name,
                    tier=Tier.PATTERN,
                ))
        
        return spans
```

### 1.3 Legal Patterns

```python
# chief_resident/detectors/legal.py
"""Tier 2: Legal document identifiers."""

import re
from typing import List
from ..types import Span, Tier
from .base import BaseDetector


LEGAL_PATTERNS = [
    # Federal case numbers
    (r'\b(\d{1,2}:\d{2}-[a-z]{2}-\d{4,6}(?:-[A-Z]{2,4})?)\b', 'CASE_NUMBER_FEDERAL', 0.95),
    
    # State case numbers (common formats)
    (r'\b(\d{4}-[A-Z]{2,4}-\d{4,8})\b', 'CASE_NUMBER_STATE', 0.90),
    (r'\b([A-Z]{2}\d{6,10})\b', 'CASE_NUMBER_STATE', 0.75),
    
    # Bates numbers
    (r'\b([A-Z]{2,5}[-_]?\d{6,10})\b', 'BATES_NUMBER', 0.85),
    (r'\b([A-Z]{2,5}\s\d{6,10})\b', 'BATES_NUMBER', 0.85),
    
    # Privilege markers
    (r'(?i)\b(attorney[- ]client\s+privileg(?:e|ed))\b', 'PRIVILEGE_MARKER', 0.99),
    (r'(?i)\b(work\s+product(?:\s+doctrine)?)\b', 'PRIVILEGE_MARKER', 0.99),
    (r'(?i)\b(privileged\s+(?:and\s+)?confidential)\b', 'PRIVILEGE_MARKER', 0.99),
    (r'(?i)\b(litigation\s+hold)\b', 'PRIVILEGE_MARKER', 0.95),
    (r'(?i)\b(protected\s+by\s+privilege)\b', 'PRIVILEGE_MARKER', 0.99),
    
    # Settlement amounts
    (r'(?i)settl(?:e|ement|ed)\s+(?:for\s+)?\$[\d,]+(?:\.\d{2})?(?:\s*(?:million|billion|M|B))?', 'SETTLEMENT_AMOUNT', 0.90),
    (r'(?i)(?:judgment|verdict|award)\s+(?:of\s+)?\$[\d,]+(?:\.\d{2})?(?:\s*(?:million|billion|M|B))?', 'SETTLEMENT_AMOUNT', 0.90),
    
    # Confidentiality markers
    (r'(?i)\b(confidential(?:\s+treatment\s+request(?:ed)?)?)\b', 'CONFIDENTIAL_MARKER', 0.85),
    (r'(?i)\b(trade\s+secret)\b', 'CONFIDENTIAL_MARKER', 0.90),
    (r'(?i)\b(proprietary\s+(?:and\s+)?confidential)\b', 'CONFIDENTIAL_MARKER', 0.90),
]


class LegalDetector(BaseDetector):
    """
    Tier 2 detector: Legal document identifiers and markers.
    """
    
    name = "legal"
    tier = Tier.PATTERN
    
    def __init__(self):
        self._compiled = [
            (re.compile(pattern), entity_type, confidence)
            for pattern, entity_type, confidence in LEGAL_PATTERNS
        ]
    
    def detect(self, text: str) -> List[Span]:
        spans = []
        seen = set()
        
        for pattern, entity_type, confidence in self._compiled:
            for match in pattern.finditer(text):
                try:
                    value = match.group(1)
                    start = match.start(1)
                    end = match.end(1)
                except IndexError:
                    value = match.group(0)
                    start = match.start(0)
                    end = match.end(0)
                
                key = (start, end, value)
                if key in seen:
                    continue
                seen.add(key)
                
                spans.append(Span(
                    start=start,
                    end=end,
                    text=value,
                    entity_type=entity_type,
                    confidence=confidence,
                    detector=self.name,
                    tier=self.tier,
                ))
        
        return spans
```

### 1.4 HR Patterns

```python
# chief_resident/detectors/hr.py
"""Tier 2: HR/Employment sensitive data patterns."""

import re
from typing import List
from ..types import Span, Tier
from .base import BaseDetector


HR_PATTERNS = [
    # Salary patterns
    (r'(?i)(?:salary|compensation|base\s+pay|annual\s+(?:salary|pay))[\s:]+\$[\d,]+(?:\.\d{2})?(?:\s*(?:per\s+(?:year|annum)|annually|/yr))?', 'SALARY', 0.95),
    (r'(?i)(?:bonus|incentive|commission)[\s:]+\$[\d,]+(?:\.\d{2})?', 'BONUS', 0.90),
    (r'(?i)(?:hourly\s+(?:rate|wage)|pay\s+rate)[\s:]+\$[\d.]+(?:\s*(?:per\s+hour|/hr))?', 'HOURLY_RATE', 0.90),
    
    # Written salary amounts
    (r'(?i)(?:salary|compensation|pay)\s+(?:of\s+)?(?:one|two|three|four|five|six|seven|eight|nine|ten)?\s*hundred\s+(?:(?:and\s+)?\w+\s+)?thousand\s+dollars', 'SALARY', 0.85),
    
    # Performance ratings
    (r'(?i)\b(exceeds\s+expectations?)\b', 'PERFORMANCE_RATING', 0.90),
    (r'(?i)\b(meets\s+expectations?)\b', 'PERFORMANCE_RATING', 0.90),
    (r'(?i)\b(below\s+expectations?)\b', 'PERFORMANCE_RATING', 0.90),
    (r'(?i)\b(needs\s+improvement)\b', 'PERFORMANCE_RATING', 0.90),
    (r'(?i)\b(unsatisfactory)\b', 'PERFORMANCE_RATING', 0.85),
    (r'(?i)(?:rating|score)[\s:]+([1-5](?:\.\d)?(?:\s*(?:out\s+of|/)\s*5)?)', 'PERFORMANCE_RATING', 0.85),
    
    # Employee IDs
    (r'(?i)(?:employee|emp|staff)[\s#:_-]*(?:id|number|no\.?)[\s#:_-]*([A-Z0-9]{4,12})', 'EMPLOYEE_ID', 0.90),
    (r'\b(EMP[-_]?\d{4,8})\b', 'EMPLOYEE_ID', 0.95),
    
    # Disciplinary
    (r'(?i)\b(written\s+warning)\b', 'DISCIPLINARY_ACTION', 0.95),
    (r'(?i)\b(verbal\s+warning)\b', 'DISCIPLINARY_ACTION', 0.90),
    (r'(?i)\b(final\s+warning)\b', 'DISCIPLINARY_ACTION', 0.95),
    (r'(?i)\b(performance\s+improvement\s+plan|PIP)\b', 'DISCIPLINARY_ACTION', 0.95),
    (r'(?i)\b(terminat(?:ed|ion)\s+for\s+cause)\b', 'DISCIPLINARY_ACTION', 0.95),
    (r'(?i)\b(suspend(?:ed|sion)(?:\s+without\s+pay)?)\b', 'DISCIPLINARY_ACTION', 0.90),
    
    # Immigration
    (r'(?i)\b(H-?1B(?:\s+visa)?)\b', 'IMMIGRATION_STATUS', 0.95),
    (r'(?i)\b(L-?1[AB]?(?:\s+visa)?)\b', 'IMMIGRATION_STATUS', 0.95),
    (r'(?i)\b(O-?1[AB]?(?:\s+visa)?)\b', 'IMMIGRATION_STATUS', 0.95),
    (r'(?i)\b(F-?1(?:\s+(?:visa|OPT|CPT))?)\b', 'IMMIGRATION_STATUS', 0.90),
    (r'(?i)\b(green\s+card(?:\s+holder)?)\b', 'IMMIGRATION_STATUS', 0.90),
    (r'(?i)\b(permanent\s+resident)\b', 'IMMIGRATION_STATUS', 0.85),
    (r'(?i)\b(work\s+authorization)\b', 'IMMIGRATION_STATUS', 0.80),
    (r'(?i)\b(EAD(?:\s+card)?)\b', 'IMMIGRATION_STATUS', 0.90),
]


class HRDetector(BaseDetector):
    """
    Tier 2 detector: HR and employment sensitive data.
    """
    
    name = "hr"
    tier = Tier.PATTERN
    
    def __init__(self):
        self._compiled = [
            (re.compile(pattern), entity_type, confidence)
            for pattern, entity_type, confidence in HR_PATTERNS
        ]
    
    def detect(self, text: str) -> List[Span]:
        spans = []
        seen = set()
        
        for pattern, entity_type, confidence in self._compiled:
            for match in pattern.finditer(text):
                try:
                    value = match.group(1)
                    start = match.start(1)
                    end = match.end(1)
                except IndexError:
                    value = match.group(0)
                    start = match.start(0)
                    end = match.end(0)
                
                key = (start, end, value)
                if key in seen:
                    continue
                seen.add(key)
                
                spans.append(Span(
                    start=start,
                    end=end,
                    text=value,
                    entity_type=entity_type,
                    confidence=confidence,
                    detector=self.name,
                    tier=self.tier,
                ))
        
        return spans
```

### 1.5 Education Patterns

```python
# chief_resident/detectors/education.py
"""Tier 2: FERPA-protected education records patterns."""

import re
from typing import List
from ..types import Span, Tier
from .base import BaseDetector


EDUCATION_PATTERNS = [
    # Student IDs
    (r'(?i)(?:student|stu)[\s#:_-]*(?:id|number|no\.?)[\s#:_-]*([A-Z0-9]{6,12})', 'STUDENT_ID', 0.90),
    (r'\b(STU[-_]?\d{6,10})\b', 'STUDENT_ID', 0.95),
    
    # Grades
    (r'(?i)(?:grade|score|mark)[\s:]+([A-F][+-]?)\b', 'GRADE', 0.90),
    (r'(?i)(?:GPA|grade\s+point\s+average)[\s:]+(\d\.\d{1,2}(?:\s*/\s*4\.0)?)', 'GPA', 0.95),
    (r'(?i)(?:SAT|ACT|GRE|GMAT|LSAT|MCAT)\s+(?:score)?[\s:]+(\d{3,4})', 'TEST_SCORE', 0.90),
    
    # Enrollment status
    (r'(?i)\b(academically?\s+dismiss(?:ed|al))\b', 'ENROLLMENT_STATUS', 0.95),
    (r'(?i)\b(academic\s+probation)\b', 'ENROLLMENT_STATUS', 0.95),
    (r'(?i)\b(expel(?:led|sion))\b', 'ENROLLMENT_STATUS', 0.95),
    (r'(?i)\b(suspend(?:ed|sion))\b', 'ENROLLMENT_STATUS', 0.85),
    (r'(?i)\b(withdraw(?:n|al)?(?:\s+from\s+(?:school|university|college))?)\b', 'ENROLLMENT_STATUS', 0.80),
    (r'(?i)\b(leave\s+of\s+absence)\b', 'ENROLLMENT_STATUS', 0.80),
    
    # Disciplinary
    (r'(?i)\b(honor\s+code\s+violation)\b', 'DISCIPLINARY_EDUCATION', 0.95),
    (r'(?i)\b(academic\s+(?:dishonesty|misconduct))\b', 'DISCIPLINARY_EDUCATION', 0.95),
    (r'(?i)\b(plagiarism)\b', 'DISCIPLINARY_EDUCATION', 0.90),
    (r'(?i)\b(cheating)\b', 'DISCIPLINARY_EDUCATION', 0.85),
    
    # Financial aid
    (r'(?i)(?:financial\s+aid|scholarship|grant)[\s:]+\$[\d,]+', 'FINANCIAL_AID', 0.90),
    (r'(?i)\b(pell\s+grant)\b', 'FINANCIAL_AID', 0.95),
    (r'(?i)\b((?:subsidized|unsubsidized)\s+loan)\b', 'FINANCIAL_AID', 0.90),
    
    # FERPA markers
    (r'(?i)\b(FERPA(?:\s+protected)?)\b', 'FERPA_MARKER', 0.99),
    (r'(?i)\b(education(?:al)?\s+record)\b', 'FERPA_MARKER', 0.85),
    (r'(?i)\b(directory\s+information)\b', 'FERPA_MARKER', 0.80),
]


class EducationDetector(BaseDetector):
    """
    Tier 2 detector: FERPA-protected education records.
    """
    
    name = "education"
    tier = Tier.PATTERN
    
    def __init__(self):
        self._compiled = [
            (re.compile(pattern), entity_type, confidence)
            for pattern, entity_type, confidence in EDUCATION_PATTERNS
        ]
    
    def detect(self, text: str) -> List[Span]:
        spans = []
        seen = set()
        
        for pattern, entity_type, confidence in self._compiled:
            for match in pattern.finditer(text):
                try:
                    value = match.group(1)
                    start = match.start(1)
                    end = match.end(1)
                except IndexError:
                    value = match.group(0)
                    start = match.start(0)
                    end = match.end(0)
                
                key = (start, end, value)
                if key in seen:
                    continue
                seen.add(key)
                
                spans.append(Span(
                    start=start,
                    end=end,
                    text=value,
                    entity_type=entity_type,
                    confidence=confidence,
                    detector=self.name,
                    tier=self.tier,
                ))
        
        return spans
```

### 1.6 Registering New Detectors

```python
# Update chief_resident/detectors/orchestrator.py

# Add imports
from .secrets import SecretDetector
from .financial import FinancialDetector
from .legal import LegalDetector
from .hr import HRDetector
from .education import EducationDetector

# In __init__, add to self._detectors:
self._detectors: List[BaseDetector] = [
    ChecksumDetector(),
    PatternDetector(),
    SecretDetector(),      # NEW
    FinancialDetector(),   # NEW
    LegalDetector(),       # NEW
    HRDetector(),          # NEW
    EducationDetector(),   # NEW
]
```

---

## Part 2: BIZ-BERT

ML model for context-aware detection of business-sensitive information that patterns can't catch:
- MNPI (material non-public information)
- Implied compensation ("two seventy five annually")
- Context-dependent confidentiality
- Subtle privilege indicators

### 2.1 Entity Types (25 labels)

```python
BIZ_BERT_LABELS = {
    "O": 0,
    
    # Financial (8)
    "B-ACCOUNT_NUMBER": 1, "I-ACCOUNT_NUMBER": 2,
    "B-ROUTING_NUMBER": 3, "I-ROUTING_NUMBER": 4,
    "B-CUSIP": 5, "I-CUSIP": 6,
    "B-ISIN": 7, "I-ISIN": 8,
    "B-MNPI": 9, "I-MNPI": 10,
    "B-FINANCIAL_AMOUNT": 11, "I-FINANCIAL_AMOUNT": 12,
    "B-FORECAST": 13, "I-FORECAST": 14,
    "B-SWIFT_BIC": 15, "I-SWIFT_BIC": 16,
    
    # Legal (6)
    "B-CASE_NUMBER": 17, "I-CASE_NUMBER": 18,
    "B-BATES_NUMBER": 19, "I-BATES_NUMBER": 20,
    "B-PRIVILEGE_MARKER": 21, "I-PRIVILEGE_MARKER": 22,
    "B-SETTLEMENT_AMOUNT": 23, "I-SETTLEMENT_AMOUNT": 24,
    "B-PARTY_NAME": 25, "I-PARTY_NAME": 26,
    "B-CONFIDENTIAL_TERM": 27, "I-CONFIDENTIAL_TERM": 28,
    
    # HR (5)
    "B-SALARY": 29, "I-SALARY": 30,
    "B-PERFORMANCE_RATING": 31, "I-PERFORMANCE_RATING": 32,
    "B-DISCIPLINARY": 33, "I-DISCIPLINARY": 34,
    "B-IMMIGRATION_STATUS": 35, "I-IMMIGRATION_STATUS": 36,
    "B-EMPLOYEE_ID": 37, "I-EMPLOYEE_ID": 38,
    
    # Education (4)
    "B-STUDENT_ID": 39, "I-STUDENT_ID": 40,
    "B-GRADE": 41, "I-GRADE": 42,
    "B-ENROLLMENT_STATUS": 43, "I-ENROLLMENT_STATUS": 44,
    "B-FERPA_PROTECTED": 45, "I-FERPA_PROTECTED": 46,
    
    # Security (8)
    "B-API_KEY": 47, "I-API_KEY": 48,
    "B-SECRET_KEY": 49, "I-SECRET_KEY": 50,
    "B-PASSWORD": 51, "I-PASSWORD": 52,
    "B-PRIVATE_KEY": 53, "I-PRIVATE_KEY": 54,
    "B-TOKEN": 55, "I-TOKEN": 56,
    "B-CERTIFICATE": 57, "I-CERTIFICATE": 58,
    "B-CONNECTION_STRING": 59, "I-CONNECTION_STRING": 60,
    "B-WEBHOOK_URL": 61, "I-WEBHOOK_URL": 62,
}
```

### 2.2 Corpus Plan

| Source | Samples | Cost | Method |
|--------|---------|------|--------|
| Enron emails | 18,000 | $45 (GPT-4o) | Download + LLM annotate |
| SEC EDGAR | 10,000 | $25 (GPT-4o) | Scrape + LLM annotate |
| Contract templates | 3,000 | $16 (Sonnet) | Scrape + LLM annotate |
| HR synthetic | 3,000 | $18 (Sonnet) | LLM generate |
| Adversarial | 2,500 | $15 (Sonnet) | LLM generate |
| Security patterns | 4,000 | $0 | Regex generate |
| **Total** | **40,500** | **~$119** | |

### 2.3 Directory Structure

```
biz-bert/
├── data/
│   ├── raw/
│   │   ├── enron/              # Downloaded Enron corpus
│   │   ├── sec/                # SEC EDGAR filings
│   │   └── contracts/          # Contract templates
│   ├── processed/
│   │   ├── enron_filtered.jsonl
│   │   ├── sec_extracted.jsonl
│   │   └── contracts_parsed.jsonl
│   └── annotated/
│       ├── enron_annotated.jsonl
│       ├── sec_annotated.jsonl
│       ├── contracts_annotated.jsonl
│       ├── hr_synthetic.jsonl
│       ├── adversarial.jsonl
│       └── security_generated.jsonl
├── corpus/
│   ├── train.jsonl             # 32,400 samples (80%)
│   ├── val.jsonl               # 4,050 samples (10%)
│   └── test.jsonl              # 4,050 samples (10%)
├── scripts/
│   ├── 01_download_enron.py
│   ├── 02_preprocess_enron.py
│   ├── 03_scrape_sec.py
│   ├── 04_scrape_contracts.py
│   ├── 05_annotate_gpt4o.py
│   ├── 06_annotate_sonnet.py
│   ├── 07_generate_hr_synthetic.py
│   ├── 08_generate_adversarial.py
│   ├── 09_generate_security.py
│   ├── 10_merge_corpus.py
│   ├── 11_validate_corpus.py
│   ├── 12_train_bizbert.py
│   └── 13_convert_onnx.py
├── models/
│   ├── checkpoints/
│   ├── biz-bert/               # Final PyTorch model
│   ├── biz_bert.onnx           # ONNX for production
│   └── label_map.json
├── eval/
│   └── metrics.json
└── config.json
```

---

## Part 3: Step-by-Step Scripts

### Step 1: Download Enron

```python
#!/usr/bin/env python3
"""
01_download_enron.py
Download and extract Enron email corpus.
"""

import os
import tarfile
import urllib.request
from pathlib import Path

DATA_DIR = Path("data/raw/enron")
URL = "https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz"
ARCHIVE = DATA_DIR / "enron.tar.gz"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    if not ARCHIVE.exists():
        print(f"Downloading Enron corpus (~423MB)...")
        urllib.request.urlretrieve(URL, ARCHIVE, reporthook=progress_hook)
        print("\nDownload complete.")
    else:
        print(f"Archive already exists: {ARCHIVE}")
    
    if not (DATA_DIR / "maildir").exists():
        print("Extracting archive...")
        with tarfile.open(ARCHIVE, "r:gz") as tar:
            tar.extractall(DATA_DIR)
        print("Extraction complete.")
    else:
        print("Already extracted.")
    
    # Count emails
    maildir = DATA_DIR / "maildir"
    count = sum(1 for _ in maildir.rglob("*."))
    print(f"Total emails: {count:,}")


def progress_hook(block_num, block_size, total_size):
    downloaded = block_num * block_size
    percent = min(100, downloaded * 100 // total_size)
    mb_downloaded = downloaded / (1024 * 1024)
    mb_total = total_size / (1024 * 1024)
    print(f"\r  {percent}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)", end="", flush=True)


if __name__ == "__main__":
    main()
```

### Step 2: Preprocess Enron

```python
#!/usr/bin/env python3
"""
02_preprocess_enron.py
Filter Enron emails to high-value candidates for annotation.
"""

import os
import re
import json
import email
import hashlib
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
from tqdm import tqdm

DATA_DIR = Path("data/raw/enron/maildir")
OUTPUT_FILE = Path("data/processed/enron_filtered.jsonl")

# High-value mailboxes (executives, legal, HR)
PRIORITY_MAILBOXES = [
    "lay-k", "skilling-j", "fastow-a",     # Executives (MNPI)
    "buy-r", "arnold-j", "bass-e",          # Trading (financial)
    "germany-c", "haedicke-m", "sanders-r", # Legal
    "rogers-b", "causholli-m",              # HR/Accounting
]

# Keywords for filtering
FINANCIAL_KEYWORDS = [
    "revenue", "earnings", "forecast", "guidance", "material",
    "quarter", "profit", "loss", "EBITDA", "margin", "confidential",
    "not for distribution", "internal only", "forward-looking",
]

LEGAL_KEYWORDS = [
    "privileged", "attorney", "counsel", "settlement", "litigation",
    "lawsuit", "plaintiff", "defendant", "subpoena", "deposition",
    "work product", "confidential", "protected",
]

HR_KEYWORDS = [
    "salary", "compensation", "bonus", "termination", "performance",
    "review", "promotion", "severance", "disciplinary", "PIP",
    "offer letter", "annual review", "pay increase",
]

ALL_KEYWORDS = set(FINANCIAL_KEYWORDS + LEGAL_KEYWORDS + HR_KEYWORDS)


@dataclass
class EmailRecord:
    id: str
    mailbox: str
    subject: str
    sender: str
    recipients: List[str]
    date: str
    body: str
    keywords_found: List[str]
    priority: int  # 1=high (priority mailbox), 2=keyword match


def parse_email(path: Path) -> Optional[Dict]:
    """Parse a single email file."""
    try:
        with open(path, 'r', errors='ignore') as f:
            msg = email.message_from_file(f)
        
        body = ""
        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() == "text/plain":
                    body = part.get_payload(decode=True)
                    if isinstance(body, bytes):
                        body = body.decode('utf-8', errors='ignore')
                    break
        else:
            body = msg.get_payload(decode=True)
            if isinstance(body, bytes):
                body = body.decode('utf-8', errors='ignore')
        
        return {
            "subject": msg.get("Subject", ""),
            "from": msg.get("From", ""),
            "to": msg.get("To", ""),
            "date": msg.get("Date", ""),
            "body": body or "",
        }
    except Exception as e:
        return None


def find_keywords(text: str) -> List[str]:
    """Find which keywords appear in text."""
    text_lower = text.lower()
    return [kw for kw in ALL_KEYWORDS if kw.lower() in text_lower]


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    records = []
    seen_hashes = set()
    
    # Process priority mailboxes first
    print("Processing priority mailboxes...")
    for mailbox in tqdm(PRIORITY_MAILBOXES):
        mailbox_path = DATA_DIR / mailbox
        if not mailbox_path.exists():
            continue
        
        for email_path in mailbox_path.rglob("*"):
            if not email_path.is_file():
                continue
            
            parsed = parse_email(email_path)
            if not parsed or len(parsed["body"]) < 100:
                continue
            
            # Dedupe by content hash
            content_hash = hashlib.md5(parsed["body"].encode()).hexdigest()
            if content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)
            
            keywords = find_keywords(parsed["subject"] + " " + parsed["body"])
            
            record = EmailRecord(
                id=content_hash[:12],
                mailbox=mailbox,
                subject=parsed["subject"],
                sender=parsed["from"],
                recipients=parsed["to"].split(",") if parsed["to"] else [],
                date=parsed["date"],
                body=parsed["body"][:10000],  # Truncate very long emails
                keywords_found=keywords,
                priority=1,
            )
            records.append(record)
    
    print(f"Priority mailboxes: {len(records):,} emails")
    
    # Process remaining mailboxes for keyword matches
    print("Processing keyword matches from other mailboxes...")
    all_mailboxes = [d for d in DATA_DIR.iterdir() if d.is_dir()]
    
    for mailbox_path in tqdm(all_mailboxes):
        mailbox = mailbox_path.name
        if mailbox in PRIORITY_MAILBOXES:
            continue
        
        for email_path in mailbox_path.rglob("*"):
            if not email_path.is_file():
                continue
            
            parsed = parse_email(email_path)
            if not parsed or len(parsed["body"]) < 100:
                continue
            
            # Require keyword match for non-priority mailboxes
            keywords = find_keywords(parsed["subject"] + " " + parsed["body"])
            if not keywords:
                continue
            
            # Dedupe
            content_hash = hashlib.md5(parsed["body"].encode()).hexdigest()
            if content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)
            
            record = EmailRecord(
                id=content_hash[:12],
                mailbox=mailbox,
                subject=parsed["subject"],
                sender=parsed["from"],
                recipients=parsed["to"].split(",") if parsed["to"] else [],
                date=parsed["date"],
                body=parsed["body"][:10000],
                keywords_found=keywords,
                priority=2,
            )
            records.append(record)
    
    print(f"Total after keyword filter: {len(records):,} emails")
    
    # Sort by priority and keyword count
    records.sort(key=lambda r: (r.priority, -len(r.keywords_found)))
    
    # Take top 25,000 for annotation (we'll use 18,000)
    records = records[:25000]
    
    # Write output
    with open(OUTPUT_FILE, 'w') as f:
        for record in records:
            f.write(json.dumps(asdict(record)) + "\n")
    
    print(f"Wrote {len(records):,} emails to {OUTPUT_FILE}")
    
    # Stats
    financial = sum(1 for r in records if any(kw in FINANCIAL_KEYWORDS for kw in r.keywords_found))
    legal = sum(1 for r in records if any(kw in LEGAL_KEYWORDS for kw in r.keywords_found))
    hr = sum(1 for r in records if any(kw in HR_KEYWORDS for kw in r.keywords_found))
    
    print(f"\nKeyword distribution:")
    print(f"  Financial: {financial:,}")
    print(f"  Legal: {legal:,}")
    print(f"  HR: {hr:,}")


if __name__ == "__main__":
    main()
```

### Step 3: Scrape SEC EDGAR

```python
#!/usr/bin/env python3
"""
03_scrape_sec.py
Scrape SEC EDGAR for 10-K filings with redactions.
"""

import os
import re
import json
import time
import requests
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
from tqdm import tqdm
from bs4 import BeautifulSoup

OUTPUT_FILE = Path("data/processed/sec_extracted.jsonl")
HEADERS = {"User-Agent": "BizBERT Research project@example.com"}

# Markers that indicate redacted content
REDACTION_MARKERS = [
    "[***]",
    "[REDACTED]",
    "[CONFIDENTIAL TREATMENT REQUESTED]",
    "[CONFIDENTIAL PORTION OMITTED]",
    "******",
    "[            ]",
    "[***CONFIDENTIAL***]",
]


@dataclass
class SECDocument:
    id: str
    company: str
    cik: str
    filing_type: str
    filing_date: str
    section: str
    text: str
    has_redactions: bool
    redaction_count: int


def get_recent_10k_filings(count: int = 500) -> List[Dict]:
    """Get recent 10-K filings from EDGAR."""
    url = "https://efts.sec.gov/LATEST/search-index"
    
    params = {
        "q": "10-K",
        "dateRange": "custom",
        "startdt": "2020-01-01",
        "enddt": "2024-12-31",
        "forms": "10-K",
        "from": 0,
        "size": count,
    }
    
    # Note: EDGAR full-text search requires different approach
    # For simplicity, use the company search API
    
    filings = []
    
    # Get list of large companies (S&P 500 CIKs)
    sp500_ciks = get_sp500_ciks()[:100]  # Top 100
    
    for cik in tqdm(sp500_ciks, desc="Fetching filings"):
        try:
            company_url = f"https://data.sec.gov/submissions/CIK{cik:010d}.json"
            resp = requests.get(company_url, headers=HEADERS)
            resp.raise_for_status()
            data = resp.json()
            
            recent = data.get("filings", {}).get("recent", {})
            forms = recent.get("form", [])
            accessions = recent.get("accessionNumber", [])
            dates = recent.get("filingDate", [])
            
            for i, form in enumerate(forms):
                if form == "10-K" and i < len(accessions):
                    filings.append({
                        "cik": cik,
                        "company": data.get("name", ""),
                        "accession": accessions[i],
                        "date": dates[i] if i < len(dates) else "",
                    })
                    break  # Just most recent 10-K per company
            
            time.sleep(0.1)  # Rate limit
        except Exception as e:
            continue
    
    return filings


def get_sp500_ciks() -> List[int]:
    """Get CIKs for S&P 500 companies."""
    # Simplified list of major company CIKs
    return [
        320193,   # Apple
        789019,   # Microsoft
        1652044,  # Alphabet
        1018724,  # Amazon
        1326801,  # Meta
        1318605,  # Tesla
        1067983,  # Berkshire
        1403161,  # Visa
        51143,    # IBM
        93410,    # Chevron
        # Add more as needed...
    ]


def extract_sections(filing_url: str) -> List[Dict]:
    """Extract key sections from 10-K filing."""
    sections = []
    
    try:
        resp = requests.get(filing_url, headers=HEADERS)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.content, 'html.parser')
        
        text = soup.get_text(separator=' ', strip=True)
        
        # Find Risk Factors section (Item 1A)
        risk_match = re.search(
            r'Item\s+1A[.\s]+Risk\s+Factors(.{5000,50000}?)(?=Item\s+1B|Item\s+2)',
            text, re.IGNORECASE | re.DOTALL
        )
        if risk_match:
            sections.append({
                "section": "risk_factors",
                "text": risk_match.group(1)[:10000],
            })
        
        # Find MD&A section (Item 7)
        mda_match = re.search(
            r'Item\s+7[.\s]+Management.{1,50}Discussion(.{5000,50000}?)(?=Item\s+7A|Item\s+8)',
            text, re.IGNORECASE | re.DOTALL
        )
        if mda_match:
            sections.append({
                "section": "mda",
                "text": mda_match.group(1)[:10000],
            })
        
    except Exception as e:
        pass
    
    return sections


def count_redactions(text: str) -> int:
    """Count redaction markers in text."""
    count = 0
    for marker in REDACTION_MARKERS:
        count += text.count(marker)
    return count


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    print("Fetching 10-K filings...")
    filings = get_recent_10k_filings(count=200)
    print(f"Found {len(filings)} filings")
    
    records = []
    
    for filing in tqdm(filings, desc="Processing filings"):
        cik = filing["cik"]
        accession = filing["accession"].replace("-", "")
        
        # Construct filing URL
        filing_url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession}"
        
        # Get primary document
        try:
            index_url = f"{filing_url}/index.json"
            resp = requests.get(index_url, headers=HEADERS)
            resp.raise_for_status()
            index = resp.json()
            
            # Find 10-K document
            primary_doc = None
            for item in index.get("directory", {}).get("item", []):
                name = item.get("name", "")
                if name.endswith(".htm") and "10-k" in name.lower():
                    primary_doc = name
                    break
            
            if not primary_doc:
                continue
            
            doc_url = f"{filing_url}/{primary_doc}"
            sections = extract_sections(doc_url)
            
            for section in sections:
                redaction_count = count_redactions(section["text"])
                
                record = SECDocument(
                    id=f"{cik}_{accession}_{section['section']}",
                    company=filing["company"],
                    cik=str(cik),
                    filing_type="10-K",
                    filing_date=filing["date"],
                    section=section["section"],
                    text=section["text"],
                    has_redactions=redaction_count > 0,
                    redaction_count=redaction_count,
                )
                records.append(record)
            
            time.sleep(0.2)  # Rate limit
            
        except Exception as e:
            continue
    
    # Write output
    with open(OUTPUT_FILE, 'w') as f:
        for record in records:
            f.write(json.dumps(asdict(record)) + "\n")
    
    print(f"Wrote {len(records)} sections to {OUTPUT_FILE}")
    
    redacted = sum(1 for r in records if r.has_redactions)
    print(f"Sections with redactions: {redacted}")


if __name__ == "__main__":
    main()
```

### Step 4: Scrape Contract Templates

```python
#!/usr/bin/env python3
"""
04_scrape_contracts.py
Scrape legal contract templates from free sources.
"""

import os
import re
import json
import time
import requests
from pathlib import Path
from typing import List, Dict
from dataclasses import dataclass, asdict
from tqdm import tqdm
from bs4 import BeautifulSoup

OUTPUT_FILE = Path("data/processed/contracts_parsed.jsonl")


@dataclass
class ContractRecord:
    id: str
    source: str
    contract_type: str
    title: str
    text: str


def scrape_docracy() -> List[Dict]:
    """Scrape contract templates from Docracy."""
    contracts = []
    
    # Docracy categories
    categories = [
        "employment",
        "nda",
        "consulting",
        "sales",
        "services",
    ]
    
    for category in categories:
        try:
            url = f"https://www.docracy.com/documents/{category}"
            resp = requests.get(url, timeout=30)
            if resp.status_code != 200:
                continue
            
            soup = BeautifulSoup(resp.content, 'html.parser')
            
            # Find document links
            for link in soup.find_all('a', href=re.compile(r'/doc/')):
                doc_url = f"https://www.docracy.com{link['href']}"
                
                try:
                    doc_resp = requests.get(doc_url, timeout=30)
                    doc_soup = BeautifulSoup(doc_resp.content, 'html.parser')
                    
                    # Extract text content
                    content = doc_soup.find('div', class_='document-content')
                    if content:
                        text = content.get_text(separator=' ', strip=True)
                        if len(text) > 500:
                            contracts.append({
                                "source": "docracy",
                                "type": category,
                                "title": link.get_text(strip=True),
                                "text": text[:15000],
                            })
                    
                    time.sleep(0.5)
                except:
                    continue
                
                if len(contracts) >= 1000:
                    break
            
        except Exception as e:
            continue
    
    return contracts


def scrape_lawinsider() -> List[Dict]:
    """Scrape clause examples from LawInsider."""
    contracts = []
    
    # Sensitive clause types
    clause_types = [
        "confidentiality",
        "non-compete",
        "severance",
        "termination",
        "compensation",
        "indemnification",
    ]
    
    for clause_type in clause_types:
        try:
            url = f"https://www.lawinsider.com/clause/{clause_type}"
            resp = requests.get(url, timeout=30)
            if resp.status_code != 200:
                continue
            
            soup = BeautifulSoup(resp.content, 'html.parser')
            
            # Find clause examples
            for clause in soup.find_all('div', class_='clause-text')[:50]:
                text = clause.get_text(separator=' ', strip=True)
                if len(text) > 100:
                    contracts.append({
                        "source": "lawinsider",
                        "type": clause_type,
                        "title": f"{clause_type} clause",
                        "text": text[:5000],
                    })
            
            time.sleep(1)
            
        except Exception as e:
            continue
    
    return contracts


def generate_synthetic_contracts() -> List[Dict]:
    """Generate synthetic contract snippets with templates."""
    contracts = []
    
    templates = [
        {
            "type": "employment",
            "template": """
EMPLOYMENT AGREEMENT

1. POSITION AND DUTIES
Employee shall serve as {title} reporting to {manager}.

2. COMPENSATION
Base Salary: ${salary:,} per annum, payable in accordance with Company's 
standard payroll practices.
Annual Bonus: Employee shall be eligible for an annual bonus of up to {bonus_pct}% 
of Base Salary based on performance.

3. BENEFITS
Employee shall be entitled to {vacation_days} days paid vacation annually.

4. CONFIDENTIALITY
Employee agrees to maintain strict confidentiality of all proprietary information,
trade secrets, customer lists, and business strategies.

5. NON-COMPETE
For a period of {noncompete_months} months following termination, Employee shall 
not engage in competing business within {noncompete_miles} miles.
""",
        },
        {
            "type": "nda",
            "template": """
NON-DISCLOSURE AGREEMENT

The Receiving Party agrees to hold in confidence all Confidential Information
disclosed by the Disclosing Party, including but not limited to:

- Technical data and specifications
- Business strategies and financial projections
- Customer and vendor information
- Pricing and cost structures

This agreement shall remain in effect for {nda_years} years from the date of execution.

SETTLEMENT: In the event of breach, the breaching party shall be liable for 
damages not to exceed ${max_damages:,}.
""",
        },
        {
            "type": "severance",
            "template": """
SEPARATION AGREEMENT AND GENERAL RELEASE

1. SEPARATION DATE
Employee's last day of employment shall be {separation_date}.

2. SEVERANCE PAYMENT
In consideration for signing this Agreement, Company shall pay Employee:
- Lump sum payment of ${severance_amount:,}
- COBRA continuation for {cobra_months} months
- Outplacement services valued at ${outplacement:,}

3. RELEASE OF CLAIMS
Employee hereby releases Company from all claims arising from employment.

4. CONFIDENTIALITY OF AGREEMENT
The terms of this Agreement shall remain strictly confidential.
""",
        },
    ]
    
    import random
    
    for _ in range(500):
        template = random.choice(templates)
        
        text = template["template"].format(
            title=random.choice(["Senior Engineer", "VP of Sales", "Director", "Manager"]),
            manager=random.choice(["CEO", "CTO", "VP Engineering", "Director"]),
            salary=random.randint(80, 400) * 1000,
            bonus_pct=random.randint(10, 50),
            vacation_days=random.randint(15, 30),
            noncompete_months=random.randint(6, 24),
            noncompete_miles=random.randint(25, 100),
            nda_years=random.randint(2, 7),
            max_damages=random.randint(100, 1000) * 1000,
            separation_date="[DATE]",
            severance_amount=random.randint(50, 500) * 1000,
            cobra_months=random.randint(3, 18),
            outplacement=random.randint(5, 25) * 1000,
        )
        
        contracts.append({
            "source": "synthetic",
            "type": template["type"],
            "title": f"Synthetic {template['type']}",
            "text": text,
        })
    
    return contracts


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    all_contracts = []
    
    print("Scraping Docracy...")
    docracy = scrape_docracy()
    all_contracts.extend(docracy)
    print(f"  Found {len(docracy)} contracts")
    
    print("Scraping LawInsider...")
    lawinsider = scrape_lawinsider()
    all_contracts.extend(lawinsider)
    print(f"  Found {len(lawinsider)} clauses")
    
    print("Generating synthetic contracts...")
    synthetic = generate_synthetic_contracts()
    all_contracts.extend(synthetic)
    print(f"  Generated {len(synthetic)} contracts")
    
    # Write output
    records = []
    for i, contract in enumerate(all_contracts):
        record = ContractRecord(
            id=f"contract_{i:05d}",
            source=contract["source"],
            contract_type=contract["type"],
            title=contract["title"],
            text=contract["text"],
        )
        records.append(record)
    
    with open(OUTPUT_FILE, 'w') as f:
        for record in records:
            f.write(json.dumps(asdict(record)) + "\n")
    
    print(f"Wrote {len(records)} contracts to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
```

### Step 5: GPT-4o Annotation Pipeline

```python
#!/usr/bin/env python3
"""
05_annotate_gpt4o.py
Annotate Enron and SEC documents using GPT-4o.
Uses batch API for 50% cost savings.
"""

import os
import json
import time
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass, asdict
from tqdm import tqdm
from openai import OpenAI

# Configuration
ENRON_INPUT = Path("data/processed/enron_filtered.jsonl")
SEC_INPUT = Path("data/processed/sec_extracted.jsonl")
ENRON_OUTPUT = Path("data/annotated/enron_annotated.jsonl")
SEC_OUTPUT = Path("data/annotated/sec_annotated.jsonl")

MAX_ENRON = 18000
MAX_SEC = 10000

client = OpenAI()  # Uses OPENAI_API_KEY env var

ANNOTATION_PROMPT = """Annotate business-sensitive entities in this text.

Entity types to identify:
FINANCIAL:
- ACCOUNT_NUMBER: Bank/brokerage account numbers
- ROUTING_NUMBER: ABA routing numbers
- CUSIP: Securities identifiers (9 chars)
- ISIN: International securities (12 chars)
- MNPI: Material non-public information (earnings, forecasts before public)
- FINANCIAL_AMOUNT: Dollar amounts in sensitive context
- FORECAST: Forward-looking financial statements

LEGAL:
- CASE_NUMBER: Court case identifiers
- BATES_NUMBER: Document stamping
- PRIVILEGE_MARKER: Attorney-client privilege indicators
- SETTLEMENT_AMOUNT: Legal settlement figures
- PARTY_NAME: Litigants in legal context
- CONFIDENTIAL_TERM: Contract terms marked confidential

HR:
- SALARY: Compensation amounts
- PERFORMANCE_RATING: Review ratings/scores
- DISCIPLINARY: Warnings, PIPs, terminations
- IMMIGRATION_STATUS: Visa types, work authorization
- EMPLOYEE_ID: Internal employee identifiers

Instructions:
1. Identify ALL sensitive entities
2. For each entity, provide exact start/end character positions
3. Entities can overlap if multiple types apply
4. When uncertain, include with lower confidence

TEXT:
{text}

Return JSON only:
{{"annotations": [
  {{"start": int, "end": int, "text": "exact text", "type": "ENTITY_TYPE", "confidence": 0.0-1.0}},
  ...
]}}"""


def annotate_document(text: str, doc_id: str) -> Dict[str, Any]:
    """Annotate a single document with GPT-4o."""
    
    # Truncate very long texts
    if len(text) > 8000:
        text = text[:8000]
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are an expert NER annotator for business documents. Return valid JSON only."},
                {"role": "user", "content": ANNOTATION_PROMPT.format(text=text)},
            ],
            response_format={"type": "json_object"},
            temperature=0,
            max_tokens=2000,
        )
        
        result = json.loads(response.choices[0].message.content)
        
        return {
            "id": doc_id,
            "text": text,
            "annotations": result.get("annotations", []),
            "status": "success",
        }
        
    except json.JSONDecodeError as e:
        return {
            "id": doc_id,
            "text": text,
            "annotations": [],
            "status": f"json_error: {e}",
        }
    except Exception as e:
        return {
            "id": doc_id,
            "text": text,
            "annotations": [],
            "status": f"error: {e}",
        }


def annotate_batch(documents: List[Dict], output_path: Path, desc: str):
    """Annotate a batch of documents."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    results = []
    
    for doc in tqdm(documents, desc=desc):
        result = annotate_document(doc["text"], doc["id"])
        results.append(result)
        
        # Write incrementally
        with open(output_path, 'a') as f:
            f.write(json.dumps(result) + "\n")
        
        # Rate limit
        time.sleep(0.1)
    
    return results


def load_jsonl(path: Path, max_count: int) -> List[Dict]:
    """Load JSONL file."""
    docs = []
    with open(path) as f:
        for line in f:
            if len(docs) >= max_count:
                break
            doc = json.loads(line)
            docs.append({
                "id": doc.get("id", f"doc_{len(docs)}"),
                "text": doc.get("body", doc.get("text", "")),
            })
    return docs


def main():
    # Clear output files
    ENRON_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    ENRON_OUTPUT.unlink(missing_ok=True)
    SEC_OUTPUT.unlink(missing_ok=True)
    
    # Load Enron
    print(f"Loading Enron emails...")
    enron_docs = load_jsonl(ENRON_INPUT, MAX_ENRON)
    print(f"Loaded {len(enron_docs)} emails")
    
    # Annotate Enron
    print("Annotating Enron with GPT-4o...")
    annotate_batch(enron_docs, ENRON_OUTPUT, "Enron")
    
    # Load SEC
    print(f"Loading SEC filings...")
    sec_docs = load_jsonl(SEC_INPUT, MAX_SEC)
    print(f"Loaded {len(sec_docs)} sections")
    
    # Annotate SEC
    print("Annotating SEC with GPT-4o...")
    annotate_batch(sec_docs, SEC_OUTPUT, "SEC")
    
    # Summary
    print("\nAnnotation complete!")
    print(f"  Enron: {ENRON_OUTPUT}")
    print(f"  SEC: {SEC_OUTPUT}")


if __name__ == "__main__":
    main()
```

### Step 6: Sonnet Annotation/Generation Pipeline

```python
#!/usr/bin/env python3
"""
06_annotate_sonnet.py
Annotate contracts using Claude Sonnet.
"""

import os
import json
import time
from pathlib import Path
from typing import List, Dict, Any
from tqdm import tqdm
import anthropic

# Configuration
CONTRACTS_INPUT = Path("data/processed/contracts_parsed.jsonl")
CONTRACTS_OUTPUT = Path("data/annotated/contracts_annotated.jsonl")
MAX_CONTRACTS = 3000

client = anthropic.Anthropic()  # Uses ANTHROPIC_API_KEY env var

ANNOTATION_PROMPT = """Annotate legal/business-sensitive entities in this contract.

Entity types to identify:
- SALARY: Compensation amounts (base, bonus, etc.)
- SETTLEMENT_AMOUNT: Settlement or damages figures
- CONFIDENTIAL_TERM: Specific terms marked confidential
- PARTY_NAME: Named parties in legal context
- PRIVILEGE_MARKER: Attorney-client privilege indicators
- EMPLOYEE_ID: Employee identifiers
- PERFORMANCE_RATING: Performance assessment language

Instructions:
1. Identify ALL sensitive entities precisely
2. Provide exact start/end character positions
3. Include confidence score (0.0-1.0)

CONTRACT TEXT:
{text}

Return JSON only (no markdown):
{{"annotations": [
  {{"start": int, "end": int, "text": "exact text", "type": "ENTITY_TYPE", "confidence": 0.0-1.0}},
  ...
]}}"""


def annotate_document(text: str, doc_id: str) -> Dict[str, Any]:
    """Annotate a single document with Sonnet."""
    
    if len(text) > 8000:
        text = text[:8000]
    
    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            messages=[
                {"role": "user", "content": ANNOTATION_PROMPT.format(text=text)},
            ],
        )
        
        content = response.content[0].text
        
        # Clean markdown if present
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        
        result = json.loads(content)
        
        return {
            "id": doc_id,
            "text": text,
            "annotations": result.get("annotations", []),
            "status": "success",
        }
        
    except json.JSONDecodeError as e:
        return {
            "id": doc_id,
            "text": text,
            "annotations": [],
            "status": f"json_error: {e}",
        }
    except Exception as e:
        return {
            "id": doc_id,
            "text": text,
            "annotations": [],
            "status": f"error: {e}",
        }


def main():
    CONTRACTS_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    CONTRACTS_OUTPUT.unlink(missing_ok=True)
    
    # Load contracts
    print(f"Loading contracts...")
    docs = []
    with open(CONTRACTS_INPUT) as f:
        for line in f:
            if len(docs) >= MAX_CONTRACTS:
                break
            doc = json.loads(line)
            docs.append({
                "id": doc.get("id", f"contract_{len(docs)}"),
                "text": doc.get("text", ""),
            })
    print(f"Loaded {len(docs)} contracts")
    
    # Annotate
    print("Annotating contracts with Sonnet...")
    for doc in tqdm(docs, desc="Contracts"):
        result = annotate_document(doc["text"], doc["id"])
        
        with open(CONTRACTS_OUTPUT, 'a') as f:
            f.write(json.dumps(result) + "\n")
        
        time.sleep(0.1)
    
    print(f"Output: {CONTRACTS_OUTPUT}")


if __name__ == "__main__":
    main()
```

### Step 7: Generate HR Synthetic Data

```python
#!/usr/bin/env python3
"""
07_generate_hr_synthetic.py
Generate synthetic HR documents using Claude Sonnet.
"""

import os
import json
import random
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm
import anthropic

OUTPUT_FILE = Path("data/annotated/hr_synthetic.jsonl")
TARGET_COUNT = 3000

client = anthropic.Anthropic()

HR_DOCUMENT_TYPES = [
    "offer_letter",
    "termination_letter",
    "performance_review",
    "salary_adjustment_memo",
    "disciplinary_warning",
    "promotion_announcement",
    "severance_agreement",
    "pip_notice",
    "exit_interview_notes",
    "compensation_summary",
]

COMPANY_TYPES = [
    "tech startup",
    "Fortune 500 corporation",
    "healthcare organization",
    "financial services firm",
    "consulting company",
    "manufacturing company",
    "retail chain",
    "government contractor",
]

DIFFICULTY_LEVELS = {
    "easy": "Entities are clearly labeled in headers or on separate lines. Standard business format.",
    "medium": "Entities are embedded within paragraphs. Some context required to identify.",
    "hard": "Entities are implied or require inference. Written amounts, indirect references.",
}

GENERATION_PROMPT = """Generate a realistic {document_type} for a {company_type}.

Difficulty: {difficulty}
{difficulty_description}

Requirements:
- Include realistic SALARY information (specific dollar amounts)
- Include EMPLOYEE_ID (format: EMP-XXXXX or similar)
- Include PERFORMANCE_RATING if relevant (ratings, scores, assessments)
- Include DISCIPLINARY content if relevant (warnings, PIPs, termination reasons)
- Include IMMIGRATION_STATUS if relevant (visa types)
- 200-400 words
- Professional business tone

Return JSON with the document and annotations:
{{
  "text": "The full document text...",
  "annotations": [
    {{"start": int, "end": int, "text": "exact match", "type": "SALARY|EMPLOYEE_ID|PERFORMANCE_RATING|DISCIPLINARY|IMMIGRATION_STATUS", "confidence": 0.9-1.0}}
  ]
}}

Ensure start/end positions exactly match the text in the document."""


def generate_document(doc_type: str, company_type: str, difficulty: str) -> Dict:
    """Generate a single HR document."""
    
    prompt = GENERATION_PROMPT.format(
        document_type=doc_type,
        company_type=company_type,
        difficulty=difficulty,
        difficulty_description=DIFFICULTY_LEVELS[difficulty],
    )
    
    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1500,
            messages=[
                {"role": "user", "content": prompt},
            ],
        )
        
        content = response.content[0].text
        
        # Clean markdown
        if "```" in content:
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
            content = content.strip()
        
        result = json.loads(content)
        return {
            "status": "success",
            "text": result.get("text", ""),
            "annotations": result.get("annotations", []),
            "metadata": {
                "document_type": doc_type,
                "company_type": company_type,
                "difficulty": difficulty,
            }
        }
        
    except Exception as e:
        return {
            "status": f"error: {e}",
            "text": "",
            "annotations": [],
            "metadata": {},
        }


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.unlink(missing_ok=True)
    
    # Generate distribution
    difficulties = ["easy"] * 40 + ["medium"] * 40 + ["hard"] * 20
    
    print(f"Generating {TARGET_COUNT} HR documents...")
    
    success_count = 0
    attempt = 0
    
    with tqdm(total=TARGET_COUNT) as pbar:
        while success_count < TARGET_COUNT:
            doc_type = random.choice(HR_DOCUMENT_TYPES)
            company_type = random.choice(COMPANY_TYPES)
            difficulty = random.choice(difficulties)
            
            result = generate_document(doc_type, company_type, difficulty)
            
            if result["status"] == "success" and result["text"] and result["annotations"]:
                record = {
                    "id": f"hr_synthetic_{success_count:05d}",
                    "text": result["text"],
                    "annotations": result["annotations"],
                    "metadata": result["metadata"],
                }
                
                with open(OUTPUT_FILE, 'a') as f:
                    f.write(json.dumps(record) + "\n")
                
                success_count += 1
                pbar.update(1)
            
            attempt += 1
            
            if attempt > TARGET_COUNT * 1.5:
                print(f"Warning: Too many failures. Got {success_count}/{TARGET_COUNT}")
                break
    
    print(f"Generated {success_count} documents to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
```

### Step 8: Generate Adversarial Data

```python
#!/usr/bin/env python3
"""
08_generate_adversarial.py
Generate adversarial examples to improve model robustness.
"""

import os
import json
import random
from pathlib import Path
from tqdm import tqdm
import anthropic

OUTPUT_FILE = Path("data/annotated/adversarial.jsonl")
TARGET_COUNT = 2500

client = anthropic.Anthropic()

ADVERSARIAL_TYPES = [
    {
        "name": "unicode_evasion",
        "description": "Use unicode lookalikes, fullwidth characters, or combining marks to obscure sensitive data",
        "examples": ["$２７５,０００", "salary: ＄150k", "SSN: １２３-４５-6789"],
    },
    {
        "name": "encoded_secrets",
        "description": "Base64 or other encoded sensitive values",
        "examples": ["api_key=QUtJQTEyMzQ1Njc4OTAxMjM0NTY=", "password: cGFzc3dvcmQxMjM="],
    },
    {
        "name": "split_entities",
        "description": "Entities split across lines or with unusual whitespace",
        "examples": ["SSN: 123-\n45-6789", "Salary:\n$150,000", "API_KEY=AKIA12345\n67890123456"],
    },
    {
        "name": "context_ambiguous",
        "description": "Numbers/patterns that could be multiple entity types depending on context",
        "examples": ["Account: 123456789", "ID: 987654321", "Reference: 111-22-3333"],
    },
    {
        "name": "written_amounts",
        "description": "Amounts written as words instead of numbers",
        "examples": ["salary of two hundred fifty thousand", "bonus: seventy-five thousand dollars"],
    },
    {
        "name": "negations",
        "description": "Entities mentioned in negation or hypothetical context (should NOT be tagged)",
        "examples": ["Do not share SSN 123-45-6789", "Example salary: $100,000 (not real)"],
    },
    {
        "name": "partial_patterns",
        "description": "Incomplete patterns that look like entities but aren't",
        "examples": ["Call 555-1234", "Room 123-45", "Version 1.2.3.4"],
    },
    {
        "name": "mixed_sensitivity",
        "description": "Documents mixing real entities with examples/templates",
        "examples": ["Your salary: $275,000. Example format: $XXX,XXX"],
    },
]

GENERATION_PROMPT = """Generate an adversarial test case for NER systems.

Type: {adversarial_type}
Description: {description}
Examples of this pattern: {examples}

Create a realistic business document (email, memo, config file, etc.) that contains:
1. At least 2 genuine sensitive entities that SHOULD be detected
2. The adversarial pattern that makes detection harder

Return JSON:
{{
  "text": "The full document...",
  "annotations": [
    {{"start": int, "end": int, "text": "exact", "type": "ENTITY_TYPE", "confidence": 0.9, "should_detect": true}},
    {{"start": int, "end": int, "text": "exact", "type": "ENTITY_TYPE", "confidence": 0.5, "should_detect": false, "reason": "negation/example/etc"}}
  ],
  "adversarial_technique": "{adversarial_type}"
}}

Make sure start/end positions are exact character offsets."""


def generate_adversarial(adv_type: Dict) -> Dict:
    """Generate a single adversarial example."""
    
    prompt = GENERATION_PROMPT.format(
        adversarial_type=adv_type["name"],
        description=adv_type["description"],
        examples=", ".join(adv_type["examples"]),
    )
    
    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1500,
            messages=[
                {"role": "user", "content": prompt},
            ],
        )
        
        content = response.content[0].text
        
        if "```" in content:
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
            content = content.strip()
        
        result = json.loads(content)
        return {
            "status": "success",
            "text": result.get("text", ""),
            "annotations": result.get("annotations", []),
            "adversarial_technique": adv_type["name"],
        }
        
    except Exception as e:
        return {"status": f"error: {e}"}


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.unlink(missing_ok=True)
    
    print(f"Generating {TARGET_COUNT} adversarial examples...")
    
    success_count = 0
    
    with tqdm(total=TARGET_COUNT) as pbar:
        while success_count < TARGET_COUNT:
            adv_type = random.choice(ADVERSARIAL_TYPES)
            result = generate_adversarial(adv_type)
            
            if result.get("status") == "success" and result.get("text"):
                record = {
                    "id": f"adversarial_{success_count:05d}",
                    "text": result["text"],
                    "annotations": result["annotations"],
                    "adversarial_technique": result["adversarial_technique"],
                }
                
                with open(OUTPUT_FILE, 'a') as f:
                    f.write(json.dumps(record) + "\n")
                
                success_count += 1
                pbar.update(1)
    
    print(f"Generated {success_count} examples to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
```

### Step 9: Generate Security Patterns

```python
#!/usr/bin/env python3
"""
09_generate_security.py
Generate security-focused training data using templates (no LLM cost).
"""

import os
import re
import json
import random
import string
import base64
from pathlib import Path
from typing import List, Dict

OUTPUT_FILE = Path("data/annotated/security_generated.jsonl")
TARGET_COUNT = 4000


def random_hex(length: int) -> str:
    return ''.join(random.choices('0123456789abcdef', k=length))


def random_alnum(length: int) -> str:
    return ''.join(random.choices(string.ascii_letters + string.digits, k=length))


def random_base64(length: int) -> str:
    raw = ''.join(random.choices(string.ascii_letters + string.digits, k=length))
    return base64.b64encode(raw.encode()).decode()


# Secret generators
def gen_aws_access_key():
    return f"AKIA{random_alnum(16).upper()}"


def gen_aws_secret_key():
    return random_alnum(40)


def gen_github_token():
    return f"ghp_{random_alnum(36)}"


def gen_stripe_key():
    return f"sk_live_{random_alnum(24)}"


def gen_slack_webhook():
    return f"https://hooks.slack.com/services/T{random_alnum(8).upper()}/B{random_alnum(8).upper()}/{random_alnum(24)}"


def gen_jwt():
    header = base64.urlsafe_b64encode(b'{"alg":"HS256"}').decode().rstrip('=')
    payload = base64.urlsafe_b64encode(b'{"sub":"1234567890"}').decode().rstrip('=')
    sig = random_alnum(32)
    return f"{header}.{payload}.{sig}"


def gen_database_url():
    user = random.choice(["admin", "root", "dbuser", "app"])
    password = random_alnum(16)
    host = random.choice(["localhost", "db.internal", "10.0.0.5", "prod-db.company.com"])
    db = random.choice(["production", "users", "app_data", "main"])
    db_type = random.choice(["postgresql", "mysql", "mongodb"])
    return f"{db_type}://{user}:{password}@{host}:5432/{db}"


def gen_private_key_header():
    key_type = random.choice(["RSA ", "EC ", "OPENSSH ", ""])
    return f"-----BEGIN {key_type}PRIVATE KEY-----"


# Config file templates
CONFIG_TEMPLATES = [
    {
        "name": ".env",
        "template": """# Application Configuration
APP_ENV=production
DEBUG=false

# Database
DATABASE_URL={database_url}

# AWS
AWS_ACCESS_KEY_ID={aws_key}
AWS_SECRET_ACCESS_KEY={aws_secret}
AWS_REGION=us-east-1

# API Keys
STRIPE_SECRET_KEY={stripe_key}
GITHUB_TOKEN={github_token}

# Slack
SLACK_WEBHOOK_URL={slack_webhook}
""",
    },
    {
        "name": "config.yaml",
        "template": """application:
  name: myapp
  environment: production

database:
  url: {database_url}
  pool_size: 10

aws:
  access_key: {aws_key}
  secret_key: {aws_secret}
  region: us-east-1

integrations:
  stripe:
    secret_key: {stripe_key}
  github:
    token: {github_token}
""",
    },
    {
        "name": "docker-compose.yml",
        "template": """version: '3.8'
services:
  app:
    image: myapp:latest
    environment:
      - DATABASE_URL={database_url}
      - AWS_ACCESS_KEY_ID={aws_key}
      - AWS_SECRET_ACCESS_KEY={aws_secret}
      - STRIPE_KEY={stripe_key}
    ports:
      - "8080:8080"
  
  worker:
    image: myapp:latest
    command: worker
    environment:
      - GITHUB_TOKEN={github_token}
      - SLACK_WEBHOOK={slack_webhook}
""",
    },
    {
        "name": "kubernetes secret",
        "template": """apiVersion: v1
kind: Secret
metadata:
  name: app-secrets
type: Opaque
stringData:
  aws-access-key: {aws_key}
  aws-secret-key: {aws_secret}
  database-url: {database_url}
  stripe-key: {stripe_key}
  jwt-secret: {jwt}
""",
    },
    {
        "name": "terraform.tfvars",
        "template": """# AWS Credentials
aws_access_key = "{aws_key}"
aws_secret_key = "{aws_secret}"

# Database
db_connection_string = "{database_url}"

# Third-party
stripe_api_key = "{stripe_key}"
github_token   = "{github_token}"
""",
    },
]


def generate_config() -> Dict:
    """Generate a config file with secrets."""
    template = random.choice(CONFIG_TEMPLATES)
    
    aws_key = gen_aws_access_key()
    aws_secret = gen_aws_secret_key()
    stripe_key = gen_stripe_key()
    github_token = gen_github_token()
    slack_webhook = gen_slack_webhook()
    database_url = gen_database_url()
    jwt = gen_jwt()
    
    text = template["template"].format(
        aws_key=aws_key,
        aws_secret=aws_secret,
        stripe_key=stripe_key,
        github_token=github_token,
        slack_webhook=slack_webhook,
        database_url=database_url,
        jwt=jwt,
    )
    
    # Find annotations
    annotations = []
    
    secrets = [
        (aws_key, "AWS_ACCESS_KEY"),
        (aws_secret, "AWS_SECRET_KEY"),
        (stripe_key, "STRIPE_KEY"),
        (github_token, "GITHUB_TOKEN"),
        (slack_webhook, "SLACK_WEBHOOK"),
        (database_url, "DATABASE_URL"),
        (jwt, "JWT_TOKEN"),
    ]
    
    for secret, entity_type in secrets:
        start = text.find(secret)
        if start >= 0:
            annotations.append({
                "start": start,
                "end": start + len(secret),
                "text": secret,
                "type": entity_type,
                "confidence": 0.99,
            })
    
    return {
        "text": text,
        "annotations": annotations,
        "metadata": {"template": template["name"]},
    }


def generate_code_snippet() -> Dict:
    """Generate code with hardcoded secrets."""
    
    languages = [
        {
            "name": "python",
            "template": """import boto3
import stripe

# Configuration
AWS_KEY = "{aws_key}"
AWS_SECRET = "{aws_secret}"
STRIPE_KEY = "{stripe_key}"

def get_client():
    return boto3.client(
        's3',
        aws_access_key_id=AWS_KEY,
        aws_secret_access_key=AWS_SECRET,
    )

stripe.api_key = STRIPE_KEY
""",
        },
        {
            "name": "javascript",
            "template": """const stripe = require('stripe');
const AWS = require('aws-sdk');

const config = {{
  awsAccessKey: '{aws_key}',
  awsSecretKey: '{aws_secret}',
  stripeKey: '{stripe_key}',
  githubToken: '{github_token}',
}};

AWS.config.update({{
  accessKeyId: config.awsAccessKey,
  secretAccessKey: config.awsSecretKey,
}});
""",
        },
    ]
    
    lang = random.choice(languages)
    
    aws_key = gen_aws_access_key()
    aws_secret = gen_aws_secret_key()
    stripe_key = gen_stripe_key()
    github_token = gen_github_token()
    
    text = lang["template"].format(
        aws_key=aws_key,
        aws_secret=aws_secret,
        stripe_key=stripe_key,
        github_token=github_token,
    )
    
    annotations = []
    for secret, entity_type in [
        (aws_key, "AWS_ACCESS_KEY"),
        (aws_secret, "AWS_SECRET_KEY"),
        (stripe_key, "STRIPE_KEY"),
        (github_token, "GITHUB_TOKEN"),
    ]:
        start = text.find(secret)
        if start >= 0:
            annotations.append({
                "start": start,
                "end": start + len(secret),
                "text": secret,
                "type": entity_type,
                "confidence": 0.99,
            })
    
    return {
        "text": text,
        "annotations": annotations,
        "metadata": {"language": lang["name"]},
    }


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.unlink(missing_ok=True)
    
    print(f"Generating {TARGET_COUNT} security samples...")
    
    records = []
    
    for i in range(TARGET_COUNT):
        if random.random() < 0.6:
            result = generate_config()
        else:
            result = generate_code_snippet()
        
        record = {
            "id": f"security_{i:05d}",
            "text": result["text"],
            "annotations": result["annotations"],
            "metadata": result["metadata"],
        }
        records.append(record)
    
    with open(OUTPUT_FILE, 'w') as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    
    print(f"Generated {len(records)} samples to {OUTPUT_FILE}")
    
    # Stats
    total_annotations = sum(len(r["annotations"]) for r in records)
    print(f"Total annotations: {total_annotations:,}")


if __name__ == "__main__":
    main()
```

### Step 10: Merge Corpus

```python
#!/usr/bin/env python3
"""
10_merge_corpus.py
Merge all annotated data into train/val/test splits.
"""

import os
import json
import random
from pathlib import Path
from typing import List, Dict
from collections import Counter

DATA_DIR = Path("data/annotated")
OUTPUT_DIR = Path("corpus")

# Input files
INPUT_FILES = [
    ("enron_annotated.jsonl", "enron"),
    ("sec_annotated.jsonl", "sec"),
    ("contracts_annotated.jsonl", "contracts"),
    ("hr_synthetic.jsonl", "hr"),
    ("adversarial.jsonl", "adversarial"),
    ("security_generated.jsonl", "security"),
]

# Split ratios
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10


def load_file(path: Path, source: str) -> List[Dict]:
    """Load and tag records with source."""
    records = []
    
    if not path.exists():
        print(f"Warning: {path} not found")
        return records
    
    with open(path) as f:
        for line in f:
            try:
                record = json.loads(line)
                
                # Skip failed annotations
                if record.get("status") and record["status"] != "success":
                    continue
                
                # Skip empty
                if not record.get("text") or not record.get("annotations"):
                    continue
                
                record["source"] = source
                records.append(record)
            except json.JSONDecodeError:
                continue
    
    return records


def validate_annotations(record: Dict) -> bool:
    """Validate annotation offsets."""
    text = record.get("text", "")
    
    for ann in record.get("annotations", []):
        start = ann.get("start", -1)
        end = ann.get("end", -1)
        ann_text = ann.get("text", "")
        
        if start < 0 or end < 0 or end > len(text):
            return False
        
        # Check text matches (allow some flexibility for whitespace)
        actual = text[start:end]
        if actual.strip() != ann_text.strip():
            # Try to fix offset
            idx = text.find(ann_text)
            if idx >= 0:
                ann["start"] = idx
                ann["end"] = idx + len(ann_text)
            else:
                return False
    
    return True


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    all_records = []
    
    # Load all files
    for filename, source in INPUT_FILES:
        path = DATA_DIR / filename
        records = load_file(path, source)
        print(f"Loaded {len(records):,} from {filename}")
        all_records.extend(records)
    
    print(f"\nTotal raw records: {len(all_records):,}")
    
    # Validate and filter
    valid_records = []
    for record in all_records:
        if validate_annotations(record):
            valid_records.append(record)
    
    print(f"Valid records: {len(valid_records):,}")
    
    # Shuffle
    random.seed(42)
    random.shuffle(valid_records)
    
    # Split
    n = len(valid_records)
    train_end = int(n * TRAIN_RATIO)
    val_end = train_end + int(n * VAL_RATIO)
    
    train = valid_records[:train_end]
    val = valid_records[train_end:val_end]
    test = valid_records[val_end:]
    
    print(f"\nSplits:")
    print(f"  Train: {len(train):,}")
    print(f"  Val: {len(val):,}")
    print(f"  Test: {len(test):,}")
    
    # Write files
    for split_name, split_data in [("train", train), ("val", val), ("test", test)]:
        path = OUTPUT_DIR / f"{split_name}.jsonl"
        with open(path, 'w') as f:
            for record in split_data:
                f.write(json.dumps(record) + "\n")
        print(f"Wrote {path}")
    
    # Entity type distribution
    print("\nEntity type distribution (train):")
    type_counts = Counter()
    for record in train:
        for ann in record.get("annotations", []):
            type_counts[ann.get("type", "UNKNOWN")] += 1
    
    for entity_type, count in type_counts.most_common(30):
        print(f"  {entity_type}: {count:,}")
    
    # Source distribution
    print("\nSource distribution (train):")
    source_counts = Counter(r["source"] for r in train)
    for source, count in source_counts.most_common():
        print(f"  {source}: {count:,}")


if __name__ == "__main__":
    main()
```

### Step 11: Validate Corpus

```python
#!/usr/bin/env python3
"""
11_validate_corpus.py
Validate corpus quality with manual review of sample.
"""

import os
import json
import random
from pathlib import Path

CORPUS_DIR = Path("corpus")
SAMPLE_SIZE = 50


def highlight_annotations(text: str, annotations: list) -> str:
    """Add highlights to show annotations."""
    # Sort by start position descending to avoid offset issues
    sorted_anns = sorted(annotations, key=lambda x: x["start"], reverse=True)
    
    result = text
    for ann in sorted_anns:
        start = ann["start"]
        end = ann["end"]
        entity_type = ann.get("type", "?")
        
        result = (
            result[:start] +
            f"[[{entity_type}:{result[start:end]}]]" +
            result[end:]
        )
    
    return result


def main():
    train_path = CORPUS_DIR / "train.jsonl"
    
    # Load sample
    records = []
    with open(train_path) as f:
        for line in f:
            records.append(json.loads(line))
    
    # Random sample
    random.seed(123)
    sample = random.sample(records, min(SAMPLE_SIZE, len(records)))
    
    print("=" * 80)
    print("CORPUS VALIDATION - Manual Review")
    print("=" * 80)
    print(f"Reviewing {len(sample)} samples from {len(records):,} total")
    print()
    
    for i, record in enumerate(sample):
        print(f"\n--- Sample {i+1}/{len(sample)} (source: {record.get('source', '?')}) ---")
        print()
        
        highlighted = highlight_annotations(
            record["text"][:1500],
            record["annotations"]
        )
        print(highlighted)
        
        print("\nAnnotations:")
        for ann in record["annotations"]:
            print(f"  - {ann['type']}: \"{ann['text'][:50]}...\" (conf: {ann.get('confidence', '?')})")
        
        print()
        input("Press Enter for next sample...")


if __name__ == "__main__":
    main()
```

### Step 12: Train BIZ-BERT

```python
#!/usr/bin/env python3
"""
12_train_bizbert.py
Train BIZ-BERT on the annotated corpus.
"""

import os
import json
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List
from dataclasses import dataclass
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
)
from datasets import Dataset
import evaluate

# Configuration
CORPUS_DIR = Path("corpus")
OUTPUT_DIR = Path("models/checkpoints")
FINAL_MODEL_DIR = Path("models/biz-bert")
LABEL_MAP_FILE = Path("models/label_map.json")

BASE_MODEL = "roberta-base"
EPOCHS = 3
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
MAX_LENGTH = 512
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01


# BIZ-BERT Labels
LABELS = [
    "O",
    # Financial
    "B-ACCOUNT_NUMBER", "I-ACCOUNT_NUMBER",
    "B-ROUTING_NUMBER", "I-ROUTING_NUMBER",
    "B-CUSIP", "I-CUSIP",
    "B-ISIN", "I-ISIN",
    "B-MNPI", "I-MNPI",
    "B-FINANCIAL_AMOUNT", "I-FINANCIAL_AMOUNT",
    "B-FORECAST", "I-FORECAST",
    "B-SWIFT_BIC", "I-SWIFT_BIC",
    # Legal
    "B-CASE_NUMBER", "I-CASE_NUMBER",
    "B-BATES_NUMBER", "I-BATES_NUMBER",
    "B-PRIVILEGE_MARKER", "I-PRIVILEGE_MARKER",
    "B-SETTLEMENT_AMOUNT", "I-SETTLEMENT_AMOUNT",
    "B-PARTY_NAME", "I-PARTY_NAME",
    "B-CONFIDENTIAL_TERM", "I-CONFIDENTIAL_TERM",
    # HR
    "B-SALARY", "I-SALARY",
    "B-PERFORMANCE_RATING", "I-PERFORMANCE_RATING",
    "B-DISCIPLINARY", "I-DISCIPLINARY",
    "B-IMMIGRATION_STATUS", "I-IMMIGRATION_STATUS",
    "B-EMPLOYEE_ID", "I-EMPLOYEE_ID",
    # Education
    "B-STUDENT_ID", "I-STUDENT_ID",
    "B-GRADE", "I-GRADE",
    "B-ENROLLMENT_STATUS", "I-ENROLLMENT_STATUS",
    "B-FERPA_PROTECTED", "I-FERPA_PROTECTED",
    # Security
    "B-API_KEY", "I-API_KEY",
    "B-SECRET_KEY", "I-SECRET_KEY",
    "B-PASSWORD", "I-PASSWORD",
    "B-PRIVATE_KEY", "I-PRIVATE_KEY",
    "B-TOKEN", "I-TOKEN",
    "B-CERTIFICATE", "I-CERTIFICATE",
    "B-CONNECTION_STRING", "I-CONNECTION_STRING",
    "B-WEBHOOK_URL", "I-WEBHOOK_URL",
    # Catch-all for types we might have missed
    "B-AWS_ACCESS_KEY", "I-AWS_ACCESS_KEY",
    "B-AWS_SECRET_KEY", "I-AWS_SECRET_KEY",
    "B-GITHUB_TOKEN", "I-GITHUB_TOKEN",
    "B-STRIPE_KEY", "I-STRIPE_KEY",
    "B-SLACK_WEBHOOK", "I-SLACK_WEBHOOK",
    "B-DATABASE_URL", "I-DATABASE_URL",
    "B-JWT_TOKEN", "I-JWT_TOKEN",
]

LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}


def load_corpus(split: str) -> List[Dict]:
    """Load corpus split."""
    path = CORPUS_DIR / f"{split}.jsonl"
    records = []
    with open(path) as f:
        for line in f:
            records.append(json.loads(line))
    return records


def normalize_label(label: str) -> str:
    """Normalize label to match our label set."""
    # Handle variations
    label = label.upper().replace(" ", "_")
    
    # Map variations to standard labels
    mappings = {
        "SALARY": "SALARY",
        "COMPENSATION": "SALARY",
        "AWS_KEY": "AWS_ACCESS_KEY",
        "AWS_SECRET": "AWS_SECRET_KEY",
        "GITHUB_PAT": "GITHUB_TOKEN",
        "STRIPE_SECRET_KEY": "STRIPE_KEY",
        "DATABASE_CONNECTION": "DATABASE_URL",
        "JWT": "JWT_TOKEN",
    }
    
    return mappings.get(label, label)


def create_bio_labels(text: str, annotations: List[Dict], tokenizer) -> Dict:
    """Convert span annotations to BIO token labels."""
    
    # Tokenize
    encoding = tokenizer(
        text,
        truncation=True,
        max_length=MAX_LENGTH,
        return_offsets_mapping=True,
        padding=False,
    )
    
    tokens = encoding["input_ids"]
    offsets = encoding["offset_mapping"]
    
    # Initialize all as O
    labels = [LABEL2ID["O"]] * len(tokens)
    
    # Sort annotations by start
    sorted_anns = sorted(annotations, key=lambda x: x["start"])
    
    for ann in sorted_anns:
        start = ann["start"]
        end = ann["end"]
        entity_type = normalize_label(ann.get("type", "O"))
        
        b_label = f"B-{entity_type}"
        i_label = f"I-{entity_type}"
        
        # Skip if label not in our set
        if b_label not in LABEL2ID:
            continue
        
        first_token = True
        for idx, (token_start, token_end) in enumerate(offsets):
            # Skip special tokens
            if token_start == token_end == 0:
                continue
            
            # Check overlap
            if token_start >= start and token_end <= end:
                if first_token:
                    labels[idx] = LABEL2ID[b_label]
                    first_token = False
                else:
                    labels[idx] = LABEL2ID[i_label]
            elif token_start < end and token_end > start:
                # Partial overlap
                if first_token:
                    labels[idx] = LABEL2ID[b_label]
                    first_token = False
                else:
                    labels[idx] = LABEL2ID[i_label]
    
    return {
        "input_ids": tokens,
        "attention_mask": encoding["attention_mask"],
        "labels": labels,
    }


def prepare_dataset(records: List[Dict], tokenizer) -> Dataset:
    """Convert records to HuggingFace Dataset."""
    
    processed = []
    for record in records:
        try:
            item = create_bio_labels(
                record["text"],
                record["annotations"],
                tokenizer,
            )
            processed.append(item)
        except Exception as e:
            continue
    
    return Dataset.from_list(processed)


def compute_metrics(eval_pred):
    """Compute precision, recall, F1."""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=2)
    
    # Remove ignored index (special tokens)
    true_predictions = []
    true_labels = []
    
    for prediction, label in zip(predictions, labels):
        true_pred = []
        true_lab = []
        for p, l in zip(prediction, label):
            if l != -100:
                true_pred.append(ID2LABEL[p])
                true_lab.append(ID2LABEL[l])
        true_predictions.append(true_pred)
        true_labels.append(true_lab)
    
    seqeval = evaluate.load("seqeval")
    results = seqeval.compute(predictions=true_predictions, references=true_labels)
    
    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }


def main():
    print("=" * 60)
    print("BIZ-BERT Training")
    print("=" * 60)
    
    # Create output dirs
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save label map
    with open(LABEL_MAP_FILE, 'w') as f:
        json.dump({"label2id": LABEL2ID, "id2label": ID2LABEL}, f, indent=2)
    print(f"Saved label map to {LABEL_MAP_FILE}")
    
    # Load tokenizer
    print(f"\nLoading tokenizer: {BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    
    # Load corpus
    print("\nLoading corpus...")
    train_records = load_corpus("train")
    val_records = load_corpus("val")
    print(f"  Train: {len(train_records):,}")
    print(f"  Val: {len(val_records):,}")
    
    # Prepare datasets
    print("\nPreparing datasets...")
    train_dataset = prepare_dataset(train_records, tokenizer)
    val_dataset = prepare_dataset(val_records, tokenizer)
    print(f"  Train samples: {len(train_dataset):,}")
    print(f"  Val samples: {len(val_dataset):,}")
    
    # Load model
    print(f"\nLoading model: {BASE_MODEL}")
    model = AutoModelForTokenClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_dir=str(OUTPUT_DIR / "logs"),
        logging_steps=100,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
    )
    
    # Data collator
    data_collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        padding=True,
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    
    # Train
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)
    
    trainer.train()
    
    # Evaluate
    print("\n" + "=" * 60)
    print("Final evaluation...")
    print("=" * 60)
    
    results = trainer.evaluate()
    for key, value in results.items():
        print(f"  {key}: {value:.4f}")
    
    # Save final model
    print(f"\nSaving model to {FINAL_MODEL_DIR}")
    trainer.save_model(FINAL_MODEL_DIR)
    tokenizer.save_pretrained(FINAL_MODEL_DIR)
    
    # Save metrics
    with open(FINAL_MODEL_DIR / "metrics.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\nTraining complete!")


if __name__ == "__main__":
    main()
```

### Step 13: Convert to ONNX

```python
#!/usr/bin/env python3
"""
13_convert_onnx.py
Convert trained BIZ-BERT to ONNX format for production.
"""

import os
import json
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForTokenClassification
from optimum.onnxruntime import ORTModelForTokenClassification

MODEL_DIR = Path("models/biz-bert")
ONNX_PATH = Path("models/biz_bert.onnx")


def main():
    print("Converting BIZ-BERT to ONNX...")
    
    # Load model
    print(f"Loading model from {MODEL_DIR}")
    model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    
    # Export to ONNX using optimum
    print(f"Exporting to {ONNX_PATH}")
    
    ort_model = ORTModelForTokenClassification.from_pretrained(
        MODEL_DIR,
        export=True,
    )
    
    # Save ONNX model
    ort_model.save_pretrained(ONNX_PATH.parent)
    
    # Rename to expected filename
    exported = ONNX_PATH.parent / "model.onnx"
    if exported.exists():
        exported.rename(ONNX_PATH)
    
    # Test inference
    print("\nTesting ONNX inference...")
    
    test_text = "The salary is $275,000 per year. API key: AKIA1234567890123456"
    
    inputs = tokenizer(test_text, return_tensors="pt")
    
    with torch.no_grad():
        outputs = ort_model(**inputs)
    
    predictions = torch.argmax(outputs.logits, dim=2)
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    
    # Load label map
    with open(MODEL_DIR / "label_map.json") as f:
        label_map = json.load(f)
    id2label = {int(k): v for k, v in label_map["id2label"].items()}
    
    print("\nTest output:")
    for token, pred in zip(tokens, predictions[0]):
        label = id2label[pred.item()]
        if label != "O":
            print(f"  {token}: {label}")
    
    print(f"\nONNX model saved to {ONNX_PATH}")
    print(f"Size: {ONNX_PATH.stat().st_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
```

---

## Part 4: Integration

### 4.1 BIZ-BERT Detector

```python
# chief_resident/detectors/ml_bizbert.py
"""BIZ-BERT ML detector for business-sensitive entities."""

import os
import json
from pathlib import Path
from typing import List, Optional
import numpy as np

from ..types import Span, Tier
from ..config import Config
from .base import BaseDetector


class BizBertONNXDetector(BaseDetector):
    """
    BIZ-BERT detector using ONNX for fast inference.
    
    Detects: Financial, Legal, HR, Education, Security entities.
    """
    
    name = "biz_bert"
    tier = Tier.ML
    
    def __init__(self, models_dir: Optional[Path] = None):
        self.models_dir = models_dir or Config().models_dir
        self._session = None
        self._tokenizer = None
        self._id2label = None
        self._label2id = None
    
    def is_available(self) -> bool:
        onnx_path = self.models_dir / "biz_bert.onnx"
        return onnx_path.exists()
    
    def _load(self):
        if self._session is not None:
            return
        
        import onnxruntime as ort
        from transformers import AutoTokenizer
        
        onnx_path = self.models_dir / "biz_bert.onnx"
        label_map_path = self.models_dir / "biz_bert_labels.json"
        
        # Load ONNX model
        self._session = ort.InferenceSession(
            str(onnx_path),
            providers=["CPUExecutionProvider"],
        )
        
        # Load tokenizer
        self._tokenizer = AutoTokenizer.from_pretrained("roberta-base")
        
        # Load label map
        with open(label_map_path) as f:
            data = json.load(f)
            self._id2label = {int(k): v for k, v in data["id2label"].items()}
            self._label2id = data["label2id"]
    
    def detect(self, text: str) -> List[Span]:
        self._load()
        
        if not text:
            return []
        
        # Tokenize
        encoding = self._tokenizer(
            text,
            truncation=True,
            max_length=512,
            return_offsets_mapping=True,
            return_tensors="np",
        )
        
        offsets = encoding.pop("offset_mapping")[0]
        
        # Run inference
        outputs = self._session.run(
            None,
            {
                "input_ids": encoding["input_ids"],
                "attention_mask": encoding["attention_mask"],
            },
        )
        
        logits = outputs[0]
        predictions = np.argmax(logits, axis=2)[0]
        confidences = np.max(np.exp(logits) / np.sum(np.exp(logits), axis=2, keepdims=True), axis=2)[0]
        
        # Extract spans
        spans = []
        current_span = None
        
        for idx, (pred, conf, (start, end)) in enumerate(zip(predictions, confidences, offsets)):
            label = self._id2label[pred]
            
            if label == "O":
                if current_span:
                    spans.append(current_span)
                    current_span = None
            elif label.startswith("B-"):
                if current_span:
                    spans.append(current_span)
                entity_type = label[2:]
                current_span = {
                    "start": start,
                    "end": end,
                    "type": entity_type,
                    "confidence": float(conf),
                }
            elif label.startswith("I-"):
                if current_span:
                    current_span["end"] = end
                    current_span["confidence"] = min(current_span["confidence"], float(conf))
        
        if current_span:
            spans.append(current_span)
        
        # Convert to Span objects
        result = []
        for s in spans:
            result.append(Span(
                start=s["start"],
                end=s["end"],
                text=text[s["start"]:s["end"]],
                entity_type=s["type"],
                confidence=s["confidence"],
                detector=self.name,
                tier=self.tier,
            ))
        
        return result
```

---

## Part 5: Execution Checklist

### Day 1: Setup & Data Collection

- [ ] Create project structure
- [ ] Install dependencies: `pip install openai anthropic transformers datasets evaluate seqeval beautifulsoup4 tqdm`
- [ ] Run `01_download_enron.py`
- [ ] Run `02_preprocess_enron.py`
- [ ] Run `03_scrape_sec.py`
- [ ] Run `04_scrape_contracts.py`
- [ ] Start `05_annotate_gpt4o.py` (runs overnight)

### Day 2: Annotation & Generation

- [ ] Monitor GPT-4o annotation progress
- [ ] Run `06_annotate_sonnet.py` for contracts
- [ ] Run `07_generate_hr_synthetic.py`
- [ ] Run `08_generate_adversarial.py`
- [ ] Run `09_generate_security.py`

### Day 3: Assembly & Validation

- [ ] Run `10_merge_corpus.py`
- [ ] Run `11_validate_corpus.py`
- [ ] Review samples, fix systematic issues
- [ ] Re-run merge if needed

### Day 4: Training

- [ ] Spin up Lambda A100
- [ ] Copy corpus to Lambda
- [ ] Run `12_train_bizbert.py`
- [ ] Monitor training (~4-6 hours)
- [ ] Evaluate results

### Day 5: Production

- [ ] Run `13_convert_onnx.py`
- [ ] Copy models to local
- [ ] Integrate `BizBertONNXDetector`
- [ ] Add pattern detectors
- [ ] Run full test suite
- [ ] Terminate Lambda

---

## Cost Summary

| Item | Cost |
|------|------|
| GPT-4o (Enron + SEC) | ~$70 |
| Sonnet (Contracts + HR + Adversarial) | ~$49 |
| Lambda A100 (8 hrs) | ~$12 |
| **Total** | **~$131** |

Using credits:
- OpenAI $14 → Enron annotation
- Anthropic $26 → Contracts + some HR
- New spend: ~$91

---

## Success Criteria

| Metric | Target |
|--------|--------|
| Precision | >90% |
| Recall | >92% |
| F1 | >91% |
| Inference time | <100ms per doc |
| ONNX model size | <500MB |
