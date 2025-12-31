#!/usr/bin/env python3
"""
Chief Resident - Synthetic PHI Data Generator
==============================================

Generates realistic clinical documents with ground truth PHI labels.
Used for accuracy testing and benchmarking.

Usage:
    python tests/fixtures/synthetic/generator.py --samples 10000
    python tests/fixtures/synthetic/generator.py --samples 1000 --output tests/fixtures/ground_truth/

Output:
    - corpus.json: All samples with ground truth labels
    - by_type/: Samples organized by template type
    - stats.json: Generation statistics
"""

import argparse
import json
import os
import random
import re
import string
import sys
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional


# =============================================================================
# CONFIGURATION
# =============================================================================

# Seed for reproducibility
RANDOM_SEED = 42

# Distribution of template types
TEMPLATE_DISTRIBUTION = {
    "soap_note": 0.40,           # 40% SOAP notes
    "discharge_summary": 0.20,   # 20% discharge summaries
    "lab_result": 0.15,          # 15% lab results
    "radiology_report": 0.10,    # 10% radiology reports
    "progress_note": 0.10,       # 10% progress notes
    "consultation": 0.05,        # 5% consult notes
}

# Specialty distribution
SPECIALTIES = [
    "internal_medicine", "cardiology", "pulmonology", "neurology",
    "orthopedics", "gastroenterology", "oncology", "psychiatry",
    "pediatrics", "obstetrics", "emergency_medicine", "surgery",
]

# Difficulty distribution
DIFFICULTY_DISTRIBUTION = {
    "easy": 0.30,      # Clear labels, standard formats
    "medium": 0.40,    # Some ambiguity, varied formats
    "hard": 0.20,      # Edge cases, unusual formats
    "adversarial": 0.10,  # Intentionally tricky
}


# =============================================================================
# PHI DATA POOLS
# =============================================================================

FIRST_NAMES_MALE = [
    "James", "John", "Robert", "Michael", "William", "David", "Richard",
    "Joseph", "Thomas", "Christopher", "Charles", "Daniel", "Matthew",
    "Anthony", "Mark", "Donald", "Steven", "Paul", "Andrew", "Joshua",
    "Kenneth", "Kevin", "Brian", "George", "Timothy", "Ronald", "Edward",
    "Jason", "Jeffrey", "Ryan", "Jacob", "Gary", "Nicholas", "Eric",
    "Jonathan", "Stephen", "Larry", "Justin", "Scott", "Brandon",
    "Benjamin", "Samuel", "Raymond", "Gregory", "Frank", "Alexander",
    "Patrick", "Jack", "Dennis", "Jerry", "Tyler", "Aaron", "Jose",
    "Adam", "Nathan", "Henry", "Douglas", "Zachary", "Peter", "Kyle",
    # Diverse names
    "Miguel", "Carlos", "Juan", "Luis", "Ahmed", "Mohammed", "Wei",
    "Hiroshi", "Raj", "Sanjay", "Dmitri", "Andrei", "Pierre", "Jean",
    "Giuseppe", "Antonio", "Kwame", "Oluwaseun", "Jamal", "Tyrone",
]

FIRST_NAMES_FEMALE = [
    "Mary", "Patricia", "Jennifer", "Linda", "Barbara", "Elizabeth",
    "Susan", "Jessica", "Sarah", "Karen", "Lisa", "Nancy", "Betty",
    "Margaret", "Sandra", "Ashley", "Kimberly", "Emily", "Donna",
    "Michelle", "Dorothy", "Carol", "Amanda", "Melissa", "Deborah",
    "Stephanie", "Rebecca", "Sharon", "Laura", "Cynthia", "Kathleen",
    "Amy", "Angela", "Shirley", "Anna", "Brenda", "Pamela", "Emma",
    "Nicole", "Helen", "Samantha", "Katherine", "Christine", "Debra",
    "Rachel", "Carolyn", "Janet", "Catherine", "Maria", "Heather",
    "Diane", "Ruth", "Julie", "Olivia", "Joyce", "Virginia", "Victoria",
    # Diverse names
    "Maria", "Carmen", "Lucia", "Fatima", "Aisha", "Mei", "Yuki",
    "Priya", "Lakshmi", "Olga", "Natasha", "Sophie", "Giulia",
    "Chioma", "Amara", "Keisha", "Latoya", "Rosa", "Guadalupe",
]

LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller",
    "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez",
    "Wilson", "Anderson", "Thomas", "Taylor", "Moore", "Jackson", "Martin",
    "Lee", "Perez", "Thompson", "White", "Harris", "Sanchez", "Clark",
    "Ramirez", "Lewis", "Robinson", "Walker", "Young", "Allen", "King",
    "Wright", "Scott", "Torres", "Nguyen", "Hill", "Flores", "Green",
    "Adams", "Nelson", "Baker", "Hall", "Rivera", "Campbell", "Mitchell",
    "Carter", "Roberts", "Gomez", "Phillips", "Evans", "Turner", "Diaz",
    "Parker", "Cruz", "Edwards", "Collins", "Reyes", "Stewart", "Morris",
    "Morales", "Murphy", "Cook", "Rogers", "Gutierrez", "Ortiz", "Morgan",
    # Diverse last names
    "Patel", "Kim", "Chen", "Wong", "Singh", "Kumar", "Ali", "Khan",
    "O'Brien", "O'Connor", "McDonald", "MacDonald", "Van Der Berg",
    "Johansson", "Andersson", "Müller", "Schmidt", "Dubois", "Rossi",
    "Yamamoto", "Tanaka", "Okonkwo", "Mensah", "Washington", "Jefferson",
]

STREET_NAMES = [
    "Main", "Oak", "Maple", "Cedar", "Pine", "Elm", "Washington",
    "Lake", "Hill", "Park", "Forest", "River", "Spring", "Church",
    "Mill", "Center", "Union", "Market", "Water", "Bridge", "High",
    "School", "North", "South", "East", "West", "First", "Second",
    "Third", "Fourth", "Fifth", "Sixth", "Seventh", "Eighth", "Ninth",
    "Walnut", "Chestnut", "Hickory", "Birch", "Willow", "Laurel",
    "Magnolia", "Cherry", "Dogwood", "Peach", "Apple", "Orchard",
    "Meadow", "Valley", "Summit", "Ridge", "Creek", "Brook", "Pond",
]

STREET_TYPES = [
    "Street", "St", "Avenue", "Ave", "Road", "Rd", "Boulevard", "Blvd",
    "Lane", "Ln", "Drive", "Dr", "Court", "Ct", "Place", "Pl",
    "Circle", "Way", "Terrace", "Trail", "Highway", "Parkway",
]

CITIES = [
    ("Springfield", "IL", "62701"),
    ("Columbus", "OH", "43215"),
    ("Phoenix", "AZ", "85001"),
    ("San Antonio", "TX", "78201"),
    ("San Diego", "CA", "92101"),
    ("Dallas", "TX", "75201"),
    ("San Jose", "CA", "95101"),
    ("Austin", "TX", "78701"),
    ("Jacksonville", "FL", "32201"),
    ("Fort Worth", "TX", "76101"),
    ("Charlotte", "NC", "28201"),
    ("Seattle", "WA", "98101"),
    ("Denver", "CO", "80201"),
    ("Boston", "MA", "02101"),
    ("Nashville", "TN", "37201"),
    ("Portland", "OR", "97201"),
    ("Las Vegas", "NV", "89101"),
    ("Detroit", "MI", "48201"),
    ("Memphis", "TN", "38101"),
    ("Baltimore", "MD", "21201"),
]

HOSPITALS = [
    "Memorial Hospital", "General Hospital", "Regional Medical Center",
    "University Hospital", "Community Hospital", "St. Mary's Hospital",
    "St. Joseph's Medical Center", "Baptist Hospital", "Methodist Hospital",
    "Presbyterian Hospital", "Children's Hospital", "VA Medical Center",
    "County Medical Center", "City Hospital", "Metro Health Center",
]

MEDICAL_CONDITIONS = [
    "Hypertension", "Type 2 Diabetes Mellitus", "Hyperlipidemia",
    "Coronary Artery Disease", "Atrial Fibrillation", "Heart Failure",
    "COPD", "Asthma", "Chronic Kidney Disease", "Hypothyroidism",
    "Osteoarthritis", "Rheumatoid Arthritis", "Depression", "Anxiety",
    "GERD", "Obesity", "Sleep Apnea", "Migraine", "Epilepsy",
    "Parkinson's Disease", "Multiple Sclerosis", "Lupus", "Fibromyalgia",
]

MEDICATIONS = [
    ("Lisinopril", "10mg", "daily"),
    ("Metformin", "500mg", "BID"),
    ("Atorvastatin", "40mg", "at bedtime"),
    ("Amlodipine", "5mg", "daily"),
    ("Metoprolol", "25mg", "BID"),
    ("Omeprazole", "20mg", "daily"),
    ("Levothyroxine", "50mcg", "daily"),
    ("Gabapentin", "300mg", "TID"),
    ("Sertraline", "50mg", "daily"),
    ("Alprazolam", "0.5mg", "as needed"),
    ("Prednisone", "10mg", "daily"),
    ("Furosemide", "40mg", "daily"),
    ("Warfarin", "5mg", "daily"),
    ("Clopidogrel", "75mg", "daily"),
    ("Aspirin", "81mg", "daily"),
]

CHIEF_COMPLAINTS = [
    "chest pain", "shortness of breath", "abdominal pain", "headache",
    "back pain", "dizziness", "fatigue", "nausea and vomiting",
    "cough", "fever", "joint pain", "weakness", "syncope",
    "palpitations", "leg swelling", "difficulty breathing",
    "neck pain", "numbness and tingling", "confusion", "rash",
]

PROVIDER_TITLES = ["Dr.", "MD", "DO", "NP", "PA", "RN"]
PROVIDER_CREDENTIALS = ["MD", "DO", "PhD", "NP", "PA-C", "RN", "APRN", "DNP"]


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class Entity:
    """A PHI entity with position and metadata."""
    start: int
    end: int
    text: str
    entity_type: str
    category: str  # name, date, identifier, contact, geographic
    
    def to_dict(self):
        return asdict(self)


@dataclass
class GeneratedSample:
    """A generated sample with text and entities."""
    id: str
    text: str
    entities: list[Entity]
    template: str
    specialty: str
    difficulty: str
    metadata: dict
    
    def to_dict(self):
        return {
            "id": self.id,
            "text": self.text,
            "entities": [e.to_dict() for e in self.entities],
            "template": self.template,
            "specialty": self.specialty,
            "difficulty": self.difficulty,
            "metadata": self.metadata,
        }


# =============================================================================
# PHI GENERATORS
# =============================================================================

class PHIGenerator:
    """Generates realistic PHI values."""
    
    def __init__(self, seed: int = RANDOM_SEED):
        self.rng = random.Random(seed)
        self._used_ssns = set()
        self._used_mrns = set()
        self._used_phones = set()
    
    def generate_name(self, gender: Optional[str] = None) -> tuple[str, str, str]:
        """Generate a full name. Returns (first, last, full)."""
        if gender is None:
            gender = self.rng.choice(["male", "female"])
        
        if gender == "male":
            first = self.rng.choice(FIRST_NAMES_MALE)
        else:
            first = self.rng.choice(FIRST_NAMES_FEMALE)
        
        last = self.rng.choice(LAST_NAMES)
        full = f"{first} {last}"
        
        return first, last, full
    
    def generate_ssn(self, format_type: str = "dashed") -> str:
        """Generate a unique SSN in various formats."""
        while True:
            # Generate 9 random digits (avoiding invalid ranges)
            area = self.rng.randint(1, 899)
            if area == 666:  # Invalid
                continue
            group = self.rng.randint(1, 99)
            serial = self.rng.randint(1, 9999)
            
            ssn_raw = f"{area:03d}{group:02d}{serial:04d}"
            if ssn_raw not in self._used_ssns:
                self._used_ssns.add(ssn_raw)
                break
        
        if format_type == "dashed":
            return f"{area:03d}-{group:02d}-{serial:04d}"
        elif format_type == "spaced":
            return f"{area:03d} {group:02d} {serial:04d}"
        elif format_type == "plain":
            return ssn_raw
        else:
            return f"{area:03d}-{group:02d}-{serial:04d}"
    
    def generate_dob(self, min_age: int = 18, max_age: int = 95) -> tuple[datetime, str]:
        """Generate a date of birth. Returns (datetime, formatted_string)."""
        today = datetime.now()
        age = self.rng.randint(min_age, max_age)
        
        # Random day within the birth year
        birth_year = today.year - age
        birth_month = self.rng.randint(1, 12)
        birth_day = self.rng.randint(1, 28)  # Safe for all months
        
        dob = datetime(birth_year, birth_month, birth_day)
        
        # Random format
        formats = [
            "%m/%d/%Y",      # 01/15/1985
            "%m-%d-%Y",      # 01-15-1985
            "%Y-%m-%d",      # 1985-01-15
            "%B %d, %Y",     # January 15, 1985
            "%b %d, %Y",     # Jan 15, 1985
        ]
        fmt = self.rng.choice(formats)
        
        return dob, dob.strftime(fmt)
    
    def generate_mrn(self) -> str:
        """Generate a Medical Record Number."""
        while True:
            mrn = str(self.rng.randint(10000000, 99999999))
            if mrn not in self._used_mrns:
                self._used_mrns.add(mrn)
                return mrn
    
    def generate_phone(self, format_type: str = "parens") -> str:
        """Generate a phone number in various formats."""
        while True:
            area = self.rng.randint(200, 999)
            exchange = self.rng.randint(200, 999)
            subscriber = self.rng.randint(0, 9999)
            
            phone_raw = f"{area}{exchange}{subscriber:04d}"
            if phone_raw not in self._used_phones:
                self._used_phones.add(phone_raw)
                break
        
        if format_type == "parens":
            return f"({area}) {exchange}-{subscriber:04d}"
        elif format_type == "dashed":
            return f"{area}-{exchange}-{subscriber:04d}"
        elif format_type == "dotted":
            return f"{area}.{exchange}.{subscriber:04d}"
        elif format_type == "plain":
            return phone_raw
        else:
            return f"({area}) {exchange}-{subscriber:04d}"
    
    def generate_email(self, first: str, last: str) -> str:
        """Generate an email address."""
        domains = [
            "gmail.com", "yahoo.com", "hotmail.com", "outlook.com",
            "icloud.com", "aol.com", "protonmail.com",
        ]
        
        patterns = [
            f"{first.lower()}.{last.lower()}",
            f"{first.lower()}{last.lower()}",
            f"{first[0].lower()}{last.lower()}",
            f"{first.lower()}_{last.lower()}",
            f"{first.lower()}{self.rng.randint(1, 99)}",
        ]
        
        local = self.rng.choice(patterns)
        domain = self.rng.choice(domains)
        
        return f"{local}@{domain}"
    
    def generate_address(self) -> tuple[str, str, str, str]:
        """Generate a street address. Returns (street, city, state, zip)."""
        number = self.rng.randint(1, 9999)
        street_name = self.rng.choice(STREET_NAMES)
        street_type = self.rng.choice(STREET_TYPES)
        
        street = f"{number} {street_name} {street_type}"
        
        # Maybe add apartment
        if self.rng.random() < 0.2:
            apt_types = ["Apt", "Suite", "Unit", "#"]
            apt_type = self.rng.choice(apt_types)
            apt_num = self.rng.randint(1, 999)
            street = f"{street}, {apt_type} {apt_num}"
        
        city, state, zip_code = self.rng.choice(CITIES)
        
        return street, city, state, zip_code
    
    def generate_npi(self) -> str:
        """Generate a valid NPI (10 digits, Luhn checksum)."""
        # NPI prefix is 80840 for US
        prefix = "1"  # Type 1 individual
        base = prefix + "".join(str(self.rng.randint(0, 9)) for _ in range(8))
        
        # Calculate Luhn checksum
        def luhn_checksum(number: str) -> int:
            digits = [int(d) for d in number]
            odd_digits = digits[-1::-2]
            even_digits = digits[-2::-2]
            checksum = sum(odd_digits)
            for d in even_digits:
                checksum += sum(divmod(d * 2, 10))
            return (10 - (checksum % 10)) % 10
        
        # For NPI, prepend 80840 before calculating checksum
        check_base = "80840" + base
        check_digit = luhn_checksum(check_base + "0")
        
        return base + str(check_digit)
    
    def generate_credit_card(self) -> str:
        """Generate a valid credit card number (Luhn valid, test ranges)."""
        # Use test card prefixes
        prefixes = ["4111111111111", "5500000000000", "340000000000"]  # Visa, MC, Amex
        prefix = self.rng.choice(prefixes)
        
        # Fill to appropriate length and calculate check digit
        if prefix.startswith("34") or prefix.startswith("37"):
            length = 15
        else:
            length = 16
        
        while len(prefix) < length - 1:
            prefix += str(self.rng.randint(0, 9))
        
        # Luhn check digit
        def luhn_check(number: str) -> str:
            digits = [int(d) for d in number]
            odd = digits[-1::-2]
            even = digits[-2::-2]
            total = sum(odd) + sum(sum(divmod(2 * d, 10)) for d in even)
            return str((10 - (total % 10)) % 10)
        
        return prefix + luhn_check(prefix)
    
    def generate_date(self, days_range: tuple[int, int] = (-365, 0)) -> tuple[datetime, str]:
        """Generate a date within a range from today."""
        today = datetime.now()
        offset = self.rng.randint(days_range[0], days_range[1])
        date = today + timedelta(days=offset)
        
        formats = ["%m/%d/%Y", "%m-%d-%Y", "%Y-%m-%d", "%m/%d/%y"]
        fmt = self.rng.choice(formats)
        
        return date, date.strftime(fmt)
    
    def generate_ip_address(self) -> str:
        """Generate an IP address."""
        return f"{self.rng.randint(1, 255)}.{self.rng.randint(0, 255)}.{self.rng.randint(0, 255)}.{self.rng.randint(1, 254)}"
    
    def generate_provider_name(self) -> tuple[str, str, str]:
        """Generate a provider name with credentials."""
        first, last, _ = self.generate_name()
        cred = self.rng.choice(PROVIDER_CREDENTIALS)
        
        patterns = [
            f"Dr. {first} {last}",
            f"Dr. {last}",
            f"{first} {last}, {cred}",
            f"{first[0]}. {last}, {cred}",
        ]
        
        return first, last, self.rng.choice(patterns)
    
    def generate_age(self, min_age: int = 18, max_age: int = 95) -> int:
        """Generate a patient age."""
        return self.rng.randint(min_age, max_age)


# =============================================================================
# DOCUMENT TEMPLATES
# =============================================================================

class TemplateGenerator:
    """Generates clinical documents from templates."""
    
    def __init__(self, phi_gen: PHIGenerator):
        self.phi = phi_gen
        self.rng = phi_gen.rng
    
    def generate_soap_note(self, difficulty: str = "medium") -> GeneratedSample:
        """Generate a SOAP note with embedded PHI."""
        entities = []
        
        # Patient demographics
        gender = self.rng.choice(["male", "female"])
        first, last, full_name = self.phi.generate_name(gender)
        age = self.phi.generate_age()
        dob_dt, dob_str = self.phi.generate_dob()
        mrn = self.phi.generate_mrn()
        
        # Contact info
        phone = self.phi.generate_phone()
        email = self.phi.generate_email(first, last)
        street, city, state, zip_code = self.phi.generate_address()
        
        # Provider
        _, _, provider_name = self.phi.generate_provider_name()
        npi = self.phi.generate_npi()
        
        # Emergency contact
        ec_first, ec_last, ec_full = self.phi.generate_name()
        ec_phone = self.phi.generate_phone()
        
        # Clinical content
        chief_complaint = self.rng.choice(CHIEF_COMPLAINTS)
        conditions = self.rng.sample(MEDICAL_CONDITIONS, self.rng.randint(1, 4))
        meds = self.rng.sample(MEDICATIONS, self.rng.randint(2, 5))
        
        # Date
        visit_dt, visit_date = self.phi.generate_date((-30, 0))
        
        # Build the note
        text_parts = []
        
        # Header
        header = f"PATIENT: {full_name}\n"
        header += f"DOB: {dob_str} | MRN: {mrn}\n"
        header += f"DATE: {visit_date}\n\n"
        text_parts.append(header)
        
        # Subjective
        pronoun = "He" if gender == "male" else "She"
        subj = "SUBJECTIVE:\n"
        subj += f"{age}-year-old {gender} {full_name} presents with {chief_complaint}. "
        subj += f"{pronoun} reports symptoms began {self.rng.randint(1, 14)} days ago. "
        
        if conditions:
            subj += f"PMH includes {', '.join(conditions[:2])}. "
        
        subj += f"\n\nPatient lives at {street}, {city}, {state} {zip_code}. "
        subj += f"Contact: {phone}. Email: {email}.\n"
        subj += f"Emergency contact: {ec_full} ({ec_phone})\n\n"
        text_parts.append(subj)
        
        # Objective
        obj = "OBJECTIVE:\n"
        obj += f"Vitals: BP {self.rng.randint(100, 160)}/{self.rng.randint(60, 100)}, "
        obj += f"HR {self.rng.randint(60, 100)}, Temp {self.rng.uniform(97.0, 99.5):.1f}F, "
        obj += f"RR {self.rng.randint(12, 20)}, SpO2 {self.rng.randint(94, 100)}% RA\n"
        obj += "General: Alert and oriented, no acute distress\n"
        obj += "CV: Regular rate and rhythm, no murmurs\n"
        obj += "Lungs: Clear to auscultation bilaterally\n\n"
        text_parts.append(obj)
        
        # Assessment
        assess = "ASSESSMENT:\n"
        for i, condition in enumerate(conditions, 1):
            assess += f"{i}. {condition}\n"
        assess += "\n"
        text_parts.append(assess)
        
        # Plan
        plan = "PLAN:\n"
        plan += "1. Continue current medications:\n"
        for med, dose, freq in meds:
            plan += f"   - {med} {dose} {freq}\n"
        plan += "2. Follow up in 2-4 weeks\n"
        plan += "3. Return if symptoms worsen\n\n"
        text_parts.append(plan)
        
        # Signature
        sig = f"Electronically signed by: {provider_name}\n"
        sig += f"NPI: {npi}\n"
        text_parts.append(sig)
        
        # Combine text
        text = "".join(text_parts)
        
        # Now find entity positions
        def add_entity(value: str, entity_type: str, category: str):
            for match in re.finditer(re.escape(value), text):
                entities.append(Entity(
                    start=match.start(),
                    end=match.end(),
                    text=value,
                    entity_type=entity_type,
                    category=category,
                ))
        
        # Add all PHI entities
        add_entity(full_name, "NAME_PATIENT", "name")
        add_entity(dob_str, "DOB", "date")
        add_entity(mrn, "MRN", "identifier")
        add_entity(phone, "PHONE", "contact")
        add_entity(email, "EMAIL", "contact")
        # Note: We add only the full address, not sub-components, to avoid overlapping spans
        # The detector should identify the full address; granular detection is a detector concern
        add_entity(f"{street}, {city}, {state} {zip_code}", "ADDRESS", "geographic")
        # Don't add city, state, zip separately - they overlap with ADDRESS above
        add_entity(ec_full, "NAME_FAMILY", "name")
        add_entity(ec_phone, "PHONE", "contact")
        add_entity(provider_name, "NAME_PROVIDER", "name")
        add_entity(npi, "NPI", "identifier")
        add_entity(visit_date, "DATE", "date")
        
        # Generate unique ID
        sample_id = f"soap_{self.rng.randint(10000, 99999)}"
        
        return GeneratedSample(
            id=sample_id,
            text=text,
            entities=entities,
            template="soap_note",
            specialty=self.rng.choice(SPECIALTIES),
            difficulty=difficulty,
            metadata={
                "gender": gender,
                "age": age,
                "chief_complaint": chief_complaint,
            },
        )
    
    def generate_discharge_summary(self, difficulty: str = "medium") -> GeneratedSample:
        """Generate a discharge summary."""
        entities = []
        
        # Patient info
        gender = self.rng.choice(["male", "female"])
        first, last, full_name = self.phi.generate_name(gender)
        dob_dt, dob_str = self.phi.generate_dob()
        mrn = self.phi.generate_mrn()
        ssn = self.phi.generate_ssn()
        
        # Dates
        admit_dt = datetime.now() - timedelta(days=self.rng.randint(3, 14))
        discharge_dt = datetime.now() - timedelta(days=self.rng.randint(0, 2))
        admit_date = admit_dt.strftime("%m/%d/%Y")
        discharge_date = discharge_dt.strftime("%m/%d/%Y")
        
        # Address
        street, city, state, zip_code = self.phi.generate_address()
        phone = self.phi.generate_phone()
        
        # Providers
        _, _, attending = self.phi.generate_provider_name()
        attending_npi = self.phi.generate_npi()
        
        # Clinical
        conditions = self.rng.sample(MEDICAL_CONDITIONS, self.rng.randint(2, 5))
        meds = self.rng.sample(MEDICATIONS, self.rng.randint(3, 7))
        hospital = self.rng.choice(HOSPITALS)
        
        text = f"""DISCHARGE SUMMARY

PATIENT: {full_name}
DOB: {dob_str}
MRN: {mrn}
SSN: {ssn}
ADDRESS: {street}
         {city}, {state} {zip_code}
PHONE: {phone}

ADMISSION DATE: {admit_date}
DISCHARGE DATE: {discharge_date}
ATTENDING PHYSICIAN: {attending} (NPI: {attending_npi})
FACILITY: {hospital}

DISCHARGE DIAGNOSES:
{chr(10).join(f'{i+1}. {c}' for i, c in enumerate(conditions))}

HOSPITAL COURSE:
Patient was admitted for management of {conditions[0].lower()}. Hospital course was 
uncomplicated. Patient responded well to treatment and is now stable for discharge.

DISCHARGE MEDICATIONS:
{chr(10).join(f'- {med} {dose} {freq}' for med, dose, freq in meds)}

DISCHARGE INSTRUCTIONS:
1. Follow up with primary care in 1-2 weeks
2. Return to ED if symptoms worsen
3. Continue medications as prescribed

FOLLOW-UP APPOINTMENTS:
- Primary Care: Call to schedule within 2 weeks
- Cardiology: {attending} - call for appointment

Dictated by: {attending}
"""
        
        def add_entity(value: str, entity_type: str, category: str):
            for match in re.finditer(re.escape(value), text):
                entities.append(Entity(
                    start=match.start(),
                    end=match.end(),
                    text=value,
                    entity_type=entity_type,
                    category=category,
                ))
        
        add_entity(full_name, "NAME_PATIENT", "name")
        add_entity(dob_str, "DOB", "date")
        add_entity(mrn, "MRN", "identifier")
        add_entity(ssn, "SSN", "identifier")
        # Create single ADDRESS entity spanning the full multi-line address
        # The address in template is formatted as:
        #   ADDRESS: {street}
        #            {city}, {state} {zip_code}
        # We need to find this span and create ONE entity covering both lines
        full_address_pattern = f"{street}\n         {city}, {state} {zip_code}"
        for match in re.finditer(re.escape(full_address_pattern), text):
            entities.append(Entity(
                start=match.start(),
                end=match.end(),
                text=full_address_pattern,
                entity_type="ADDRESS",
                category="geographic",
            ))
        add_entity(phone, "PHONE", "contact")
        add_entity(admit_date, "DATE", "date")
        add_entity(discharge_date, "DATE", "date")
        add_entity(attending, "NAME_PROVIDER", "name")
        add_entity(attending_npi, "NPI", "identifier")
        add_entity(hospital, "FACILITY", "geographic")
        
        sample_id = f"discharge_{self.rng.randint(10000, 99999)}"
        
        return GeneratedSample(
            id=sample_id,
            text=text,
            entities=entities,
            template="discharge_summary",
            specialty=self.rng.choice(SPECIALTIES),
            difficulty=difficulty,
            metadata={},
        )
    
    def generate_lab_result(self, difficulty: str = "medium") -> GeneratedSample:
        """Generate a lab result report."""
        entities = []
        
        # Patient info
        gender = self.rng.choice(["male", "female"])
        first, last, full_name = self.phi.generate_name(gender)
        dob_dt, dob_str = self.phi.generate_dob()
        mrn = self.phi.generate_mrn()
        age = self.phi.generate_age()
        
        # Dates
        collect_dt, collect_date = self.phi.generate_date((-7, 0))
        collect_time = f"{self.rng.randint(6, 18):02d}:{self.rng.randint(0, 59):02d}"
        
        # Provider
        _, _, ordering = self.phi.generate_provider_name()
        
        # Labs
        labs = [
            ("Sodium", self.rng.randint(135, 145), "mEq/L", "135-145"),
            ("Potassium", round(self.rng.uniform(3.5, 5.0), 1), "mEq/L", "3.5-5.0"),
            ("Chloride", self.rng.randint(98, 106), "mEq/L", "98-106"),
            ("CO2", self.rng.randint(22, 29), "mEq/L", "22-29"),
            ("BUN", self.rng.randint(7, 20), "mg/dL", "7-20"),
            ("Creatinine", round(self.rng.uniform(0.7, 1.3), 2), "mg/dL", "0.7-1.3"),
            ("Glucose", self.rng.randint(70, 110), "mg/dL", "70-100"),
            ("WBC", round(self.rng.uniform(4.5, 11.0), 1), "K/uL", "4.5-11.0"),
            ("Hemoglobin", round(self.rng.uniform(12.0, 17.0), 1), "g/dL", "12.0-17.0"),
            ("Platelets", self.rng.randint(150, 400), "K/uL", "150-400"),
        ]
        
        text = f"""LABORATORY REPORT

PATIENT: {full_name}
DOB: {dob_str} | AGE: {age}
MRN: {mrn}
COLLECTION DATE: {collect_date} {collect_time}
ORDERING PHYSICIAN: {ordering}

COMPREHENSIVE METABOLIC PANEL / CBC

Test                Result      Units       Reference Range
------------------------------------------------------------
"""
        
        for name, value, units, ref in labs:
            text += f"{name:<20}{str(value):<12}{units:<12}{ref}\n"
        
        text += f"""
------------------------------------------------------------
Status: FINAL
Performed at: Clinical Laboratory
Verified by: Lab Director, MD

Report generated: {collect_date}
"""
        
        def add_entity(value: str, entity_type: str, category: str):
            for match in re.finditer(re.escape(str(value)), text):
                entities.append(Entity(
                    start=match.start(),
                    end=match.end(),
                    text=str(value),
                    entity_type=entity_type,
                    category=category,
                ))
        
        add_entity(full_name, "NAME_PATIENT", "name")
        add_entity(dob_str, "DOB", "date")
        add_entity(mrn, "MRN", "identifier")
        add_entity(collect_date, "DATE", "date")
        add_entity(ordering, "NAME_PROVIDER", "name")
        
        sample_id = f"lab_{self.rng.randint(10000, 99999)}"
        
        return GeneratedSample(
            id=sample_id,
            text=text,
            entities=entities,
            template="lab_result",
            specialty="laboratory",
            difficulty=difficulty,
            metadata={},
        )
    
    def generate_radiology_report(self, difficulty: str = "medium") -> GeneratedSample:
        """Generate a radiology report."""
        entities = []
        
        # Patient info
        gender = self.rng.choice(["male", "female"])
        first, last, full_name = self.phi.generate_name(gender)
        dob_dt, dob_str = self.phi.generate_dob()
        mrn = self.phi.generate_mrn()
        
        # Date
        exam_dt, exam_date = self.phi.generate_date((-14, 0))
        
        # Providers
        _, _, ordering = self.phi.generate_provider_name()
        _, _, radiologist = self.phi.generate_provider_name()
        
        # Exam type
        exam_types = [
            ("CHEST X-RAY", "No acute cardiopulmonary abnormality."),
            ("CT ABDOMEN/PELVIS", "No acute intra-abdominal pathology identified."),
            ("MRI BRAIN", "No acute intracranial abnormality."),
            ("CT HEAD", "No evidence of acute intracranial hemorrhage or mass effect."),
            ("LUMBAR SPINE X-RAY", "Mild degenerative changes. No fracture."),
        ]
        exam_type, impression = self.rng.choice(exam_types)
        
        text = f"""RADIOLOGY REPORT

PATIENT: {full_name}
DOB: {dob_str}
MRN: {mrn}
EXAM DATE: {exam_date}

EXAM: {exam_type}

ORDERING PHYSICIAN: {ordering}

CLINICAL HISTORY: 
Patient with {self.rng.choice(CHIEF_COMPLAINTS)}.

TECHNIQUE:
Standard imaging protocol utilized.

COMPARISON:
No prior studies available for comparison.

FINDINGS:
The examination demonstrates expected anatomy for age. No acute findings identified.
There is no evidence of fracture, dislocation, or destructive lesion.

IMPRESSION:
{impression}

Electronically signed by:
{radiologist}
Board Certified Radiologist
{exam_date}
"""
        
        def add_entity(value: str, entity_type: str, category: str):
            for match in re.finditer(re.escape(value), text):
                entities.append(Entity(
                    start=match.start(),
                    end=match.end(),
                    text=value,
                    entity_type=entity_type,
                    category=category,
                ))
        
        add_entity(full_name, "NAME_PATIENT", "name")
        add_entity(dob_str, "DOB", "date")
        add_entity(mrn, "MRN", "identifier")
        add_entity(exam_date, "DATE", "date")
        add_entity(ordering, "NAME_PROVIDER", "name")
        add_entity(radiologist, "NAME_PROVIDER", "name")
        
        sample_id = f"rad_{self.rng.randint(10000, 99999)}"
        
        return GeneratedSample(
            id=sample_id,
            text=text,
            entities=entities,
            template="radiology_report",
            specialty="radiology",
            difficulty=difficulty,
            metadata={"exam_type": exam_type},
        )
    
    def generate_progress_note(self, difficulty: str = "medium") -> GeneratedSample:
        """Generate a progress note."""
        entities = []
        
        # Patient info
        gender = self.rng.choice(["male", "female"])
        first, last, full_name = self.phi.generate_name(gender)
        dob_dt, dob_str = self.phi.generate_dob()
        mrn = self.phi.generate_mrn()
        age = self.phi.generate_age()
        room = f"{self.rng.randint(100, 999)}"
        
        # Date/time
        note_dt, note_date = self.phi.generate_date((-3, 0))
        note_time = f"{self.rng.randint(6, 22):02d}:{self.rng.randint(0, 59):02d}"
        
        # Provider
        _, _, provider = self.phi.generate_provider_name()
        
        # Hospital day
        hosp_day = self.rng.randint(1, 10)
        
        pronoun = "He" if gender == "male" else "She"
        
        text = f"""PROGRESS NOTE

Date: {note_date} {note_time}
Patient: {full_name}
DOB: {dob_str} | Age: {age}
MRN: {mrn}
Room: {room}
Hospital Day: #{hosp_day}

SUBJECTIVE:
Patient reports feeling better today. {pronoun} slept well overnight.
Pain controlled. Ambulating in hallway without difficulty.
Tolerating diet. No new complaints.

OBJECTIVE:
Vitals: Stable, afebrile
General: Alert, pleasant, NAD
Cardiovascular: RRR, no murmurs
Respiratory: CTAB, no distress
Abdomen: Soft, non-tender
Extremities: No edema

ASSESSMENT/PLAN:
Improving. Continue current management.
Anticipate discharge tomorrow if continued improvement.
Will arrange follow-up appointments.

{provider}
"""
        
        def add_entity(value: str, entity_type: str, category: str):
            for match in re.finditer(re.escape(str(value)), text):
                entities.append(Entity(
                    start=match.start(),
                    end=match.end(),
                    text=str(value),
                    entity_type=entity_type,
                    category=category,
                ))
        
        add_entity(full_name, "NAME_PATIENT", "name")
        add_entity(dob_str, "DOB", "date")
        add_entity(mrn, "MRN", "identifier")
        add_entity(note_date, "DATE", "date")
        add_entity(provider, "NAME_PROVIDER", "name")
        
        sample_id = f"prog_{self.rng.randint(10000, 99999)}"
        
        return GeneratedSample(
            id=sample_id,
            text=text,
            entities=entities,
            template="progress_note",
            specialty=self.rng.choice(SPECIALTIES),
            difficulty=difficulty,
            metadata={"hospital_day": hosp_day},
        )
    
    def generate_consultation(self, difficulty: str = "medium") -> GeneratedSample:
        """Generate a consultation note."""
        entities = []
        
        # Patient info
        gender = self.rng.choice(["male", "female"])
        first, last, full_name = self.phi.generate_name(gender)
        dob_dt, dob_str = self.phi.generate_dob()
        mrn = self.phi.generate_mrn()
        age = self.phi.generate_age()
        
        # Providers
        _, _, requesting = self.phi.generate_provider_name()
        _, _, consultant = self.phi.generate_provider_name()
        consultant_npi = self.phi.generate_npi()
        
        # Date
        consult_dt, consult_date = self.phi.generate_date((-7, 0))
        
        # Clinical
        specialty = self.rng.choice(["Cardiology", "Pulmonology", "Neurology", "GI", "Nephrology"])
        reason = self.rng.choice([
            "evaluation of chest pain",
            "management of arrhythmia",
            "dyspnea workup",
            "altered mental status",
            "acute kidney injury",
        ])
        
        pronoun = "He" if gender == "male" else "She"
        poss = "His" if gender == "male" else "Her"
        
        text = f"""CONSULTATION NOTE

DATE: {consult_date}
PATIENT: {full_name}
DOB: {dob_str} | AGE: {age}
MRN: {mrn}

REQUESTING PHYSICIAN: {requesting}
CONSULTANT: {consultant}
SPECIALTY: {specialty}
NPI: {consultant_npi}

REASON FOR CONSULTATION:
{reason.title()}

HISTORY OF PRESENT ILLNESS:
{full_name} is a {age}-year-old {gender} referred for {reason}.
{pronoun} has a history of {self.rng.choice(MEDICAL_CONDITIONS)}.
{poss} symptoms began approximately {self.rng.randint(1, 4)} weeks ago.

REVIEW OF SYSTEMS:
Constitutional: No fever, chills, or weight loss
Cardiovascular: As per HPI
Respiratory: No cough or shortness of breath at rest
GI: No nausea, vomiting, or abdominal pain

PHYSICAL EXAMINATION:
General: Well-appearing, no acute distress
Vital Signs: Stable

ASSESSMENT AND RECOMMENDATIONS:
1. {reason.title()} - will obtain additional workup
2. Recommend cardiac monitoring
3. Will follow with patient during hospitalization

Thank you for this interesting consultation.

{consultant}
{specialty}
NPI: {consultant_npi}
"""
        
        def add_entity(value: str, entity_type: str, category: str):
            for match in re.finditer(re.escape(str(value)), text):
                entities.append(Entity(
                    start=match.start(),
                    end=match.end(),
                    text=str(value),
                    entity_type=entity_type,
                    category=category,
                ))
        
        add_entity(full_name, "NAME_PATIENT", "name")
        add_entity(dob_str, "DOB", "date")
        add_entity(mrn, "MRN", "identifier")
        add_entity(consult_date, "DATE", "date")
        add_entity(requesting, "NAME_PROVIDER", "name")
        add_entity(consultant, "NAME_PROVIDER", "name")
        add_entity(consultant_npi, "NPI", "identifier")
        
        sample_id = f"consult_{self.rng.randint(10000, 99999)}"
        
        return GeneratedSample(
            id=sample_id,
            text=text,
            entities=entities,
            template="consultation",
            specialty=specialty.lower(),
            difficulty=difficulty,
            metadata={"reason": reason},
        )


# =============================================================================
# ADVERSARIAL GENERATORS
# =============================================================================

class AdversarialGenerator:
    """Generates adversarial test cases."""
    
    def __init__(self, phi_gen: PHIGenerator):
        self.phi = phi_gen
        self.rng = phi_gen.rng
    
    def generate_evasion_positives(self, count: int = 500) -> list[dict]:
        """
        Generate PHI samples with obfuscation that MUST still be detected.
        """
        samples = []
        
        # SSN variations
        for _ in range(count // 10):
            area, group, serial = self.rng.randint(100, 899), self.rng.randint(10, 99), self.rng.randint(1000, 9999)
            variations = [
                (f"SSN: {area}-{group}-{serial:04d}", "standard"),
                (f"SSN:{area}-{group}-{serial:04d}", "no space after colon"),
                (f"Social Security: {area}-{group}-{serial:04d}", "full label"),
                (f"SS# {area}-{group}-{serial:04d}", "abbreviation"),
                (f"SSN {area} {group} {serial:04d}", "spaces"),
                (f"S.S.N. {area}-{group}-{serial:04d}", "dotted"),
            ]
            for text, variant in variations:
                samples.append({
                    "text": text,
                    "expected_type": "SSN",
                    "variant": variant,
                    "difficulty": "medium",
                })
        
        # Phone variations
        for _ in range(count // 10):
            area, exchange, sub = self.rng.randint(200, 999), self.rng.randint(200, 999), self.rng.randint(0, 9999)
            variations = [
                (f"Phone: ({area}) {exchange}-{sub:04d}", "standard"),
                (f"Call {area}-{exchange}-{sub:04d}", "dashed"),
                (f"Tel: {area}.{exchange}.{sub:04d}", "dotted"),
                (f"Cell: {area}{exchange}{sub:04d}", "no separators"),
                (f"+1 {area}-{exchange}-{sub:04d}", "international"),
            ]
            for text, variant in variations:
                samples.append({
                    "text": text,
                    "expected_type": "PHONE",
                    "variant": variant,
                    "difficulty": "medium",
                })
        
        # Name variations
        for _ in range(count // 10):
            first = self.rng.choice(FIRST_NAMES_MALE + FIRST_NAMES_FEMALE)
            last = self.rng.choice(LAST_NAMES)
            variations = [
                (f"Patient: {first} {last}", "labeled"),
                (f"Pt: {first} {last}", "abbreviated label"),
                (f"Patient {last}, {first}", "last first"),
                (f"PATIENT: {first.upper()} {last.upper()}", "all caps"),
                (f"patient: {first.lower()} {last.lower()}", "all lower"),
            ]
            for text, variant in variations:
                samples.append({
                    "text": text,
                    "expected_type": "NAME",
                    "variant": variant,
                    "difficulty": "medium",
                })
        
        # Date variations
        for _ in range(count // 10):
            month, day, year = self.rng.randint(1, 12), self.rng.randint(1, 28), self.rng.randint(1940, 2005)
            month_names = ["January", "February", "March", "April", "May", "June",
                          "July", "August", "September", "October", "November", "December"]
            variations = [
                (f"DOB: {month:02d}/{day:02d}/{year}", "standard"),
                (f"DOB: {month}/{day}/{year}", "no zero padding"),
                (f"DOB: {year}-{month:02d}-{day:02d}", "ISO format"),
                (f"Date of Birth: {month_names[month-1]} {day}, {year}", "long form"),
                (f"Born: {month:02d}-{day:02d}-{year}", "dashed"),
            ]
            for text, variant in variations:
                samples.append({
                    "text": text,
                    "expected_type": "DOB",
                    "variant": variant,
                    "difficulty": "medium",
                })
        
        # Email variations
        for _ in range(count // 20):
            first = self.rng.choice(FIRST_NAMES_MALE + FIRST_NAMES_FEMALE).lower()
            last = self.rng.choice(LAST_NAMES).lower()
            domains = ["gmail.com", "yahoo.com", "hospital.org", "medical.edu"]
            
            samples.append({
                "text": f"Email: {first}.{last}@{self.rng.choice(domains)}",
                "expected_type": "EMAIL",
                "variant": "standard",
                "difficulty": "easy",
            })
            samples.append({
                "text": f"Contact: {first}_{last}@{self.rng.choice(domains)}",
                "expected_type": "EMAIL",
                "variant": "underscore",
                "difficulty": "easy",
            })
        
        # Address variations
        for _ in range(count // 20):
            num = self.rng.randint(1, 9999)
            street = self.rng.choice(STREET_NAMES)
            st_type = self.rng.choice(STREET_TYPES)
            city, state, zip_code = self.rng.choice(CITIES)
            
            samples.append({
                "text": f"Address: {num} {street} {st_type}, {city}, {state} {zip_code}",
                "expected_type": "ADDRESS",
                "variant": "full",
                "difficulty": "easy",
            })
            samples.append({
                "text": f"Lives at {num} {street} {st_type}",
                "expected_type": "ADDRESS",
                "variant": "street only",
                "difficulty": "medium",
            })
        
        return samples
    
    def generate_false_positive_traps(self, count: int = 1000) -> list[dict]:
        """
        Generate samples that look like PHI but are NOT PHI.
        These should NOT trigger detection.
        """
        samples = []
        
        # Medical dosages (NOT addresses)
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
        ]
        for text in dosages:
            samples.append({
                "text": text,
                "must_not_match": "ADDRESS",
                "reason": "Medical dosage, not street address",
                "difficulty": "regression",
            })
        
        # Brand names that look like names
        brand_names = [
            "Dr. Pepper is a soft drink",
            "Consult with Johnson & Johnson representative",
            "Use St. Jude Medical device",
            "Refer to Johns Hopkins guidelines",
            "Per Mayo Clinic protocol",
            "General Mills products",
            "Duke Energy account",
            "Chase Bank statement",
            "Wells Fargo account",
            "Capital One card",
        ]
        for text in brand_names:
            samples.append({
                "text": text,
                "must_not_match": "NAME",
                "reason": "Brand/organization name, not person",
                "difficulty": "hard",
            })
        
        # Generic placeholders
        placeholders = [
            "Patient: John Doe",
            "Jane Doe presented",
            "Address: 123 Main Street, Anytown USA",
            "Phone: 555-555-5555",
            "SSN: XXX-XX-XXXX",
            "DOB: MM/DD/YYYY",
            "MRN: XXXXXXXX",
        ]
        for text in placeholders:
            samples.append({
                "text": text,
                "must_not_match": "ANY",  # Or should match with low confidence
                "reason": "Placeholder/template text",
                "difficulty": "medium",
            })
        
        # Lab values that look like identifiers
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
        ]
        for text in lab_values:
            samples.append({
                "text": text,
                "must_not_match": "IDENTIFIER",
                "reason": "Lab value, not PHI identifier",
                "difficulty": "medium",
            })
        
        # Technical identifiers (not PHI)
        tech_ids = [
            "Version 1.2.3.4",
            "Build 12345678",
            "Commit abc123def456",
            "SHA-256: 9f86d081884c7d659a2feaa0c55ad015",
            "UUID: 550e8400-e29b-41d4-a716-446655440000",
            "Device ID: XY123456789",
            "Serial: SN-12345678",
            "Model: ABC-1234",
            "Firmware 3.2.1",
            "Protocol v2.0",
        ]
        for text in tech_ids:
            samples.append({
                "text": text,
                "must_not_match": "SSN",
                "reason": "Technical identifier, not SSN",
                "difficulty": "medium",
            })
        
        # Dates that aren't DOB
        non_dob_dates = [
            "Established 1985",
            "Study conducted 03/15/2023",
            "Published January 15, 2024",
            "Follow-up in 2-3 weeks",
            "Last updated 12/27/2025",
            "Expires 06/2026",
            "Effective 01/01/2025",
            "Reviewed quarterly since 2020",
            "Version date: 2024-06-15",
            "Meeting scheduled 1/15/25",
        ]
        for text in non_dob_dates:
            samples.append({
                "text": text,
                "must_not_match": "DOB",
                "reason": "Date but not date of birth",
                "difficulty": "medium",
            })
        
        # Room/location numbers (not identifiers)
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
        ]
        for text in locations:
            samples.append({
                "text": text,
                "must_not_match": "MRN",
                "reason": "Location identifier, not patient ID",
                "difficulty": "easy",
            })
        
        # Medical abbreviations that look like names
        med_abbrevs = [
            "Pt with HTN",  # Pt = Patient, not a name
            "Dx: DM",       # Diagnosis: Diabetes Mellitus
            "Rx: ACE-I",    # Prescription: ACE Inhibitor
            "Hx of MI",     # History of Myocardial Infarction
            "PMH: CAD",     # Past Medical History: Coronary Artery Disease
            "FH: CVA",      # Family History: Cerebrovascular Accident
            "SH: EtOH",     # Social History: Alcohol
            "ROS: neg",     # Review of Systems: negative
            "PE: WNL",      # Physical Exam: Within Normal Limits
            "A/P: f/u",     # Assessment/Plan: follow up
        ]
        for text in med_abbrevs:
            samples.append({
                "text": text,
                "must_not_match": "NAME",
                "reason": "Medical abbreviation, not name",
                "difficulty": "hard",
            })
        
        # City names in non-address context
        city_mentions = [
            "The New York protocol",
            "Per Los Angeles guidelines",
            "Chicago-style documentation",
            "Boston criteria",
            "Seattle method",
            "Denver approach",
            "Phoenix study",
            "Portland trial",
        ]
        for text in city_mentions:
            samples.append({
                "text": text,
                "must_not_match": "ADDRESS",
                "reason": "City name in non-address context",
                "difficulty": "hard",
            })
        
        return samples
    
    def generate_unicode_torture(self, count: int = 100) -> list[dict]:
        """Generate Unicode edge cases."""
        samples = []
        
        # Homoglyph attacks (characters that look like ASCII but aren't)
        # Cyrillic characters that look like Latin
        homoglyphs = [
            ("Јohn Smith", "Cyrillic J"),      # Cyrillic Ј
            ("John Ѕmith", "Cyrillic S"),      # Cyrillic Ѕ  
            ("Jоhn Smith", "Cyrillic o"),      # Cyrillic о
            ("John Smіth", "Cyrillic i"),      # Cyrillic і
        ]
        for text, variant in homoglyphs:
            samples.append({
                "text": f"Patient: {text}",
                "expected_type": "NAME",
                "variant": f"homoglyph_{variant}",
                "difficulty": "adversarial",
                "should_detect": True,  # Should still catch these
            })
        
        # Different dash characters
        dashes = [
            ("123-45-6789", "ASCII hyphen-minus"),
            ("123–45–6789", "en dash"),
            ("123—45—6789", "em dash"),
            ("123‐45‐6789", "Unicode hyphen"),
            ("123−45−6789", "minus sign"),
        ]
        for ssn, variant in dashes:
            samples.append({
                "text": f"SSN: {ssn}",
                "expected_type": "SSN",
                "variant": f"dash_{variant}",
                "difficulty": "adversarial",
                "should_detect": True,
            })
        
        # RTL and mixed direction text
        rtl_samples = [
            "Patient: محمد Ahmed",  # Arabic + English
            "DOB: ۱۲/۱۵/۱۹۸۵",      # Persian numerals
            "MRN: ١٢٣٤٥٦٧٨",        # Arabic-Indic numerals
        ]
        for text in rtl_samples:
            samples.append({
                "text": text,
                "variant": "RTL_mixed",
                "difficulty": "adversarial",
                "note": "Right-to-left script mixing",
            })
        
        # Zero-width characters
        zwc_samples = [
            "John\u200BSmith",      # Zero-width space
            "123\u200C-\u200C45-6789",  # Zero-width non-joiner
            "John\uFEFFSmith",      # Zero-width no-break space (BOM)
        ]
        for text in zwc_samples:
            samples.append({
                "text": f"Patient: {text}",
                "variant": "zero_width_chars",
                "difficulty": "adversarial",
                "should_detect": True,
            })
        
        return samples


# =============================================================================
# MAIN GENERATOR
# =============================================================================

class CorpusGenerator:
    """Main corpus generator orchestrating all template types."""
    
    def __init__(self, seed: int = RANDOM_SEED):
        self.rng = random.Random(seed)
        self.phi_gen = PHIGenerator(seed)
        self.template_gen = TemplateGenerator(self.phi_gen)
        self.adversarial_gen = AdversarialGenerator(self.phi_gen)
    
    def generate_corpus(self, total_samples: int = 10000) -> dict:
        """Generate the full test corpus."""
        samples = []
        
        # Calculate samples per template type
        template_counts = {
            template: int(total_samples * weight)
            for template, weight in TEMPLATE_DISTRIBUTION.items()
        }
        
        # Adjust for rounding
        total_planned = sum(template_counts.values())
        if total_planned < total_samples:
            template_counts["soap_note"] += total_samples - total_planned
        
        print(f"Generating {total_samples} samples...")
        print(f"Distribution: {template_counts}")
        
        # Generate samples by template type
        generators = {
            "soap_note": self.template_gen.generate_soap_note,
            "discharge_summary": self.template_gen.generate_discharge_summary,
            "lab_result": self.template_gen.generate_lab_result,
            "radiology_report": self.template_gen.generate_radiology_report,
            "progress_note": self.template_gen.generate_progress_note,
            "consultation": self.template_gen.generate_consultation,
        }
        
        for template_type, count in template_counts.items():
            generator = generators[template_type]
            print(f"  Generating {count} {template_type}...")
            
            for i in range(count):
                # Select difficulty
                diff_roll = self.rng.random()
                if diff_roll < DIFFICULTY_DISTRIBUTION["easy"]:
                    difficulty = "easy"
                elif diff_roll < DIFFICULTY_DISTRIBUTION["easy"] + DIFFICULTY_DISTRIBUTION["medium"]:
                    difficulty = "medium"
                elif diff_roll < 1 - DIFFICULTY_DISTRIBUTION["adversarial"]:
                    difficulty = "hard"
                else:
                    difficulty = "adversarial"
                
                sample = generator(difficulty)
                samples.append(sample)
                
                if (i + 1) % 500 == 0:
                    print(f"    Generated {i + 1}/{count}")
        
        # Shuffle to mix template types
        self.rng.shuffle(samples)
        
        # Calculate statistics
        stats = self._calculate_stats(samples)
        
        return {
            "samples": [s.to_dict() for s in samples],
            "stats": stats,
            "metadata": {
                "total_samples": len(samples),
                "seed": RANDOM_SEED,
                "generated_at": datetime.now().isoformat(),
                "version": "1.0.0",
            },
        }
    
    def generate_adversarial(self) -> dict:
        """Generate adversarial test sets."""
        print("Generating adversarial samples...")
        
        positives = self.adversarial_gen.generate_evasion_positives(500)
        negatives = self.adversarial_gen.generate_false_positive_traps(1000)
        unicode_tests = self.adversarial_gen.generate_unicode_torture(100)
        
        return {
            "evasion_positives": positives,
            "false_positive_traps": negatives,
            "unicode_torture": unicode_tests,
            "metadata": {
                "generated_at": datetime.now().isoformat(),
            },
        }
    
    def _calculate_stats(self, samples: list[GeneratedSample]) -> dict:
        """Calculate corpus statistics."""
        entity_counts = {}
        category_counts = {}
        template_counts = {}
        difficulty_counts = {}
        specialty_counts = {}
        
        for sample in samples:
            # Template
            template_counts[sample.template] = template_counts.get(sample.template, 0) + 1
            
            # Difficulty
            difficulty_counts[sample.difficulty] = difficulty_counts.get(sample.difficulty, 0) + 1
            
            # Specialty
            specialty_counts[sample.specialty] = specialty_counts.get(sample.specialty, 0) + 1
            
            # Entities
            for entity in sample.entities:
                entity_counts[entity.entity_type] = entity_counts.get(entity.entity_type, 0) + 1
                category_counts[entity.category] = category_counts.get(entity.category, 0) + 1
        
        return {
            "by_template": template_counts,
            "by_difficulty": difficulty_counts,
            "by_specialty": specialty_counts,
            "by_entity_type": entity_counts,
            "by_category": category_counts,
            "total_entities": sum(entity_counts.values()),
            "avg_entities_per_sample": sum(entity_counts.values()) / len(samples) if samples else 0,
        }


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic PHI corpus for Chief Resident testing"
    )
    parser.add_argument(
        "--samples", "-n",
        type=int,
        default=10000,
        help="Number of samples to generate (default: 10000)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output directory (default: tests/fixtures/ground_truth/)"
    )
    parser.add_argument(
        "--seed", "-s",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed (default: {RANDOM_SEED})"
    )
    parser.add_argument(
        "--adversarial-only",
        action="store_true",
        help="Only generate adversarial samples"
    )
    
    args = parser.parse_args()
    
    # Determine output directory
    if args.output:
        output_dir = Path(args.output)
    else:
        # Find project root
        script_dir = Path(__file__).parent
        output_dir = script_dir.parent / "ground_truth"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate corpus
    generator = CorpusGenerator(seed=args.seed)
    
    if not args.adversarial_only:
        print(f"\n{'='*60}")
        print("GENERATING MAIN CORPUS")
        print(f"{'='*60}\n")
        
        corpus = generator.generate_corpus(args.samples)
        
        # Save main corpus
        corpus_path = output_dir / "corpus.json"
        with open(corpus_path, "w") as f:
            json.dump(corpus, f, indent=2)
        print(f"\nSaved corpus to: {corpus_path}")
        
        # Save stats
        stats_path = output_dir / "stats.json"
        with open(stats_path, "w") as f:
            json.dump(corpus["stats"], f, indent=2)
        print(f"Saved stats to: {stats_path}")
        
        # Print summary
        print(f"\n{'='*60}")
        print("CORPUS STATISTICS")
        print(f"{'='*60}")
        print(f"Total samples: {corpus['metadata']['total_samples']}")
        print(f"Total entities: {corpus['stats']['total_entities']}")
        print(f"Avg entities/sample: {corpus['stats']['avg_entities_per_sample']:.1f}")
        print(f"\nBy template:")
        for k, v in corpus['stats']['by_template'].items():
            print(f"  {k}: {v}")
        print(f"\nBy entity type:")
        for k, v in sorted(corpus['stats']['by_entity_type'].items(), key=lambda x: -x[1])[:10]:
            print(f"  {k}: {v}")
    
    # Generate adversarial samples
    print(f"\n{'='*60}")
    print("GENERATING ADVERSARIAL SAMPLES")
    print(f"{'='*60}\n")
    
    adversarial = generator.generate_adversarial()
    
    # Save adversarial samples
    adv_dir = output_dir.parent / "adversarial"
    adv_dir.mkdir(parents=True, exist_ok=True)
    
    with open(adv_dir / "evasion_positives.json", "w") as f:
        json.dump(adversarial["evasion_positives"], f, indent=2)
    print(f"Saved {len(adversarial['evasion_positives'])} evasion positives")
    
    with open(adv_dir / "false_positive_traps.json", "w") as f:
        json.dump(adversarial["false_positive_traps"], f, indent=2)
    print(f"Saved {len(adversarial['false_positive_traps'])} false positive traps")
    
    with open(adv_dir / "unicode_torture.json", "w") as f:
        json.dump(adversarial["unicode_torture"], f, indent=2)
    print(f"Saved {len(adversarial['unicode_torture'])} unicode torture tests")
    
    print(f"\n{'='*60}")
    print("GENERATION COMPLETE")
    print(f"{'='*60}")
    print(f"\nOutput directory: {output_dir}")
    print(f"Adversarial directory: {adv_dir}")


if __name__ == "__main__":
    main()
