"""
Comprehensive PHI Test Corpus Generator

Generates test cases for every PHI type in multiple format variations.
Used for systematic gap analysis and regression testing.
"""

from dataclasses import dataclass
from typing import List, Optional
import random


@dataclass
class TestCase:
    """A single PHI detection test case."""
    text: str                    # Input text containing PHI
    entity_type: str             # Expected entity type
    expected_value: str          # Expected detected value
    format_name: str             # Description of format variant
    category: str                # Grouping (e.g., "labeled", "bare", "ocr_error")
    difficulty: str = "normal"   # "easy", "normal", "hard", "adversarial"


def generate_name_tests() -> List[TestCase]:
    """Generate NAME test cases."""
    tests = []
    
    # Sample names
    names = [
        ("John", "Smith"),
        ("Mary", "Johnson"),
        ("Robert", "Williams"),
        ("Jennifer", "Brown"),
        ("Michael", "Davis"),
    ]
    
    # With middle names/initials
    full_names = [
        ("John", "A.", "Smith"),
        ("Mary", "Elizabeth", "Johnson"),
        ("Robert", "J", "Williams"),
    ]
    
    # === LABELED FORMATS ===
    for first, last in names:
        full = f"{first} {last}"
        
        # Patient name labels
        for label in ["Patient Name:", "Patient:", "Pt:", "Name:", "PATIENT NAME:", "Client:"]:
            tests.append(TestCase(
                text=f"{label} {full}",
                entity_type="NAME_PATIENT",
                expected_value=full,
                format_name=f"labeled_{label.replace(':', '').replace(' ', '_').lower()}",
                category="labeled",
            ))
        
        # Provider name labels
        for label in ["Provider:", "Physician:", "Doctor:", "Attending:", "Ordered by:", "Dr."]:
            tests.append(TestCase(
                text=f"{label} {full}",
                entity_type="NAME_PROVIDER",
                expected_value=full,
                format_name=f"labeled_{label.replace(':', '').replace(' ', '_').lower()}",
                category="labeled",
            ))
    
    # With credentials
    for first, last in names[:3]:
        for cred in ["MD", "DO", "NP", "RN", "PA", "PhD", "PharmD"]:
            tests.append(TestCase(
                text=f"Dr. {first} {last}, {cred}",
                entity_type="NAME_PROVIDER",
                expected_value=f"{first} {last}",
                format_name=f"with_credential_{cred}",
                category="labeled",
            ))
    
    # Last, First format
    for first, last in names[:3]:
        tests.append(TestCase(
            text=f"Patient: {last}, {first}",
            entity_type="NAME_PATIENT",
            expected_value=f"{last}, {first}",
            format_name="last_comma_first",
            category="labeled",
        ))
    
    # With middle name/initial
    for first, middle, last in full_names:
        tests.append(TestCase(
            text=f"Patient Name: {first} {middle} {last}",
            entity_type="NAME_PATIENT",
            expected_value=f"{first} {middle} {last}",
            format_name="with_middle",
            category="labeled",
        ))
    
    return tests


def generate_ssn_tests() -> List[TestCase]:
    """Generate SSN test cases."""
    tests = []
    
    ssns = [
        ("123-45-6789", "123-45-6789"),
        ("234-56-7890", "234-56-7890"),
        ("345 67 8901", "345 67 8901"),
        ("456789012", "456789012"),  # No separators
    ]
    
    # Labeled formats
    labels = [
        "SSN:", "SSN#:", "SS#:", "SS:", 
        "Social Security:", "Social Security Number:",
        "Social Security No:", "Social Security #:",
        "Soc Sec:", "SOC SEC NO:",
    ]
    
    for ssn, expected in ssns[:2]:  # Use formatted SSNs for labeled
        for label in labels:
            tests.append(TestCase(
                text=f"{label} {ssn}",
                entity_type="SSN",