"""
Chief Resident - Compliance Test Suite
=======================================

AUDIT-CRITICAL test suite for HIPAA Safe Harbor compliance.

This module contains tests that can be presented to auditors as evidence
of systematic compliance verification:

1. test_safe_harbor_18_identifiers.py
   - Explicit mapping of all 18 HIPAA Safe Harbor identifiers
   - Sample-based verification for each identifier type
   - Full document compliance test

2. test_ocr_noise_safe_harbor.py
   - OCR character substitution handling (O→0, l→1, etc.)
   - Formatting artifact handling (line breaks, column bleed)
   - Scanned document simulation

3. test_dates_comprehensive.py
   - All date format variations
   - Written dates, relative dates, partial dates
   - Time component removal
   - Age/date interaction prevention

4. test_quasi_identifiers.py
   - Dangerous combination detection
   - Re-identification risk assessment
   - Sweeney 87% rule coverage

Run compliance tests:
    pytest tests/compliance/ -v

Generate compliance report:
    pytest tests/compliance/ --html=compliance_report.html
"""

__all__ = [
    'SAFE_HARBOR_IDENTIFIERS',
    'DANGEROUS_COMBINATIONS',
]
