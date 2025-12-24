#!/usr/bin/env python3
"""
Benchmark harness for Chief Resident PHI/PII detection.

Evaluates performance against:
1. Synthetic PHI - Faker-generated clinical documents with ground truth
2. AI4Privacy - Real PII dataset from HuggingFace
3. i2b2 2014 - Clinical NER (stub - data not included)

Usage:
    python benchmark.py
    python benchmark.py --test phi --samples 500
    python benchmark.py --test pii --samples 1000
"""

import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Set, Tuple, Optional
from collections import defaultdict

# Set environment before imports
CHIEF_RESIDENT_HOME = Path(os.environ.get(
    "CHIEF_RESIDENT_HOME", 
    "/mnt/d/chief_resident/.chief_resident"
))
os.environ["CHIEF_RESIDENT_HOME"] = str(CHIEF_RESIDENT_HOME)

BENCHMARK_DIR = CHIEF_RESIDENT_HOME / "benchmarks"
AI4PRIVACY_DIR = BENCHMARK_DIR / "ai4privacy"
SYNTHETIC_PHI_DIR = BENCHMARK_DIR / "synthetic_phi"
I2B2_DIR = BENCHMARK_DIR / "i2b2"


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class GroundTruthSpan:
    """A labeled span from ground truth data."""
    start: int
    end: int
    text: str
    entity_type: str


@dataclass
class BenchmarkSample:
    """A single benchmark sample with text and ground truth."""
    id: str
    text: str
    entities: List[GroundTruthSpan]
    source: str  # 'synthetic_phi', 'ai4privacy', 'i2b2'


@dataclass
class EntityResult:
    """Results for a single entity type."""
    entity_type: str
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    
    @property
    def precision(self) -> float:
        denom = self.true_positives + self.false_positives
        return self.true_positives / denom if denom > 0 else 0.0
    
    @property
    def recall(self) -> float:
        denom = self.true_positives + self.false_negatives
        return self.true_positives / denom if denom > 0 else 0.0
    
    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


@dataclass
class BenchmarkResults:
    """Complete benchmark results."""
    test_name: str
    samples_total: int
    samples_processed: int
    duration_seconds: float
    entity_results: Dict[str, EntityResult] = field(default_factory=dict)
    missed_entities: List[Dict] = field(default_factory=list)
    
    @property
    def micro_precision(self) -> float:
        tp = sum(r.true_positives for r in self.entity_results.values())
        fp = sum(r.false_positives for r in self.entity_results.values())
        return tp / (tp + fp) if (tp + fp) > 0 else 0.0
    
    @property
    def micro_recall(self) -> float:
        tp = sum(r.true_positives for r in self.entity_results.values())
        fn = sum(r.false_negatives for r in self.entity_results.values())
        return tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    @property
    def micro_f1(self) -> float:
        p, r = self.micro_precision, self.micro_recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    
    @property
    def macro_f1(self) -> float:
        f1s = [r.f1 for r in self.entity_results.values() if r.true_positives + r.false_negatives > 0]
        return sum(f1s) / len(f1s) if f1s else 0.0


# =============================================================================
# TYPE NORMALIZATION
# =============================================================================

def normalize_type(entity_type: str) -> str:
    """Normalize entity types for fair comparison."""
    t = entity_type.upper().replace("-", "_")
    
    # Names
    if t in ("NAME", "NAME_PATIENT", "NAME_PROVIDER", "NAME_RELATIVE", 
             "PATIENT", "DOCTOR", "PERSON", "PER", "HCW", "FIRSTNAME", 
             "LASTNAME", "MIDDLENAME", "FULLNAME", "PREFIX", "SUFFIX"):
        return "NAME"
    
    # Dates
    if t in ("DATE", "DATE_DOB", "DOB", "BIRTHDAY", "DATE_TIME", "DATETIME",
             "DATEOFBIRTH", "BIRTH_DATE", "BIRTHDATE"):
        return "DATE"
    
    # Locations
    if t in ("ADDRESS", "STREET", "CITY", "STATE", "COUNTRY", "ZIP", "ZIPCODE",
             "GPE", "LOC", "LOCATION", "LOCATION_OTHER", "STREET_ADDRESS",
             "POSTCODE", "ZIP_CODE", "COUNTY"):
        return "LOCATION"
    
    # Phone
    if t in ("PHONE", "PHONE_NUMBER", "PHONENUMBER", "FAX", "PAGER", 
             "TELEPHONE", "TEL", "MOBILE", "CELL"):
        return "PHONE"
    
    # Email
    if t in ("EMAIL", "EMAIL_ADDRESS", "EMAILADDRESS"):
        return "EMAIL"
    
    # SSN
    if t in ("SSN", "US_SSN", "SOCIAL_SECURITY", "SOCIALSECURITYNUMBER",
             "SSN_PARTIAL", "UKNINUMBER"):
        return "SSN"
    
    # Medical IDs
    if t in ("MRN", "MEDICAL_RECORD", "MEDICALRECORD", "ID", "IDNUM",
             "ENCOUNTER_ID", "ACCESSION_ID"):
        return "ID"
    
    # Organization/Facility
    if t in ("HOSPITAL", "FACILITY", "ORG", "ORGANIZATION", "COMPANY",
             "COMPANYNAME", "VENDOR"):
        return "ORGANIZATION"
    
    # Credit card
    if t in ("CREDIT_CARD", "CREDITCARD", "CREDITCARDNUMBER", "CC"):
        return "CREDIT_CARD"
    
    # IP
    if t in ("IP_ADDRESS", "IP", "IPADDRESS", "IPV4", "IPV6"):
        return "IP_ADDRESS"
    
    # URL
    if t in ("URL", "WEBSITE", "DOMAIN"):
        return "URL"
    
    # Account numbers
    if t in ("ACCOUNT_NUMBER", "ACCOUNT", "ACCOUNTNUMBER", "IBAN", 
             "BANK_ACCOUNT", "BIC", "SWIFT"):
        return "ACCOUNT"
    
    # Username
    if t in ("USERNAME", "USER", "USERID"):
        return "USERNAME"
    
    # Age
    if t in ("AGE",):
        return "AGE"
    
    # Profession
    if t in ("PROFESSION", "OCCUPATION", "JOB", "JOB_TITLE", "JOBTITLE"):
        return "PROFESSION"
    
    # Driver's license
    if t in ("DRIVER_LICENSE", "DRIVERSLICENSE", "LICENSE", "US_DRIVER_LICENSE"):
        return "LICENSE"
    
    # Vehicle
    if t in ("VIN", "VEHICLEVIN", "LICENSE_PLATE", "VEHICLEVRM"):
        return "VEHICLE"
    
    # MAC address
    if t in ("MAC_ADDRESS", "MAC", "MACADDRESS"):
        return "MAC_ADDRESS"
    
    return t


# =============================================================================
# SYNTHETIC PHI GENERATOR (FAKER)
# =============================================================================

def generate_synthetic_phi(num_samples: int, seed: int = 42) -> List[BenchmarkSample]:
    """
    Generate synthetic clinical documents with known ground truth.
    
    Creates a mix of:
    - Progress notes
    - Discharge summaries
    - Referral letters
    - Lab results
    - Consultation notes
    """
    try:
        from faker import Faker
    except ImportError:
        print("ERROR: Faker not installed. Run: pip install faker")
        sys.exit(1)
    
    fake = Faker()
    Faker.seed(seed)
    random.seed(seed)
    
    samples = []
    
    # Document templates
    templates = [
        generate_progress_note,
        generate_discharge_summary,
        generate_referral_letter,
        generate_lab_result,
        generate_consultation_note,
    ]
    
    for i in range(num_samples):
        template_fn = random.choice(templates)
        text, entities = template_fn(fake, i)
        
        samples.append(BenchmarkSample(
            id=f"synthetic_{i:05d}",
            text=text,
            entities=entities,
            source="synthetic_phi"
        ))
    
    return samples


def _track(entities: List[GroundTruthSpan], text: str, value: str, 
           entity_type: str, offset: int) -> int:
    """Track an entity and return new offset."""
    start = offset
    end = offset + len(value)
    entities.append(GroundTruthSpan(
        start=start,
        end=end,
        text=value,
        entity_type=entity_type
    ))
    return end


def generate_progress_note(fake: 'Faker', idx: int) -> Tuple[str, List[GroundTruthSpan]]:
    """Generate a progress note with tracked entities."""
    entities = []
    
    # Generate values
    patient_name = fake.name()
    dob = fake.date_of_birth(minimum_age=18, maximum_age=90).strftime("%m/%d/%Y")
    mrn = f"MRN-{fake.random_number(digits=7, fix_len=True)}"
    ssn = fake.ssn()
    phone = fake.phone_number()
    provider_name = f"Dr. {fake.last_name()}"
    facility = f"{fake.city()} {random.choice(['Medical Center', 'Hospital', 'Clinic', 'Health System'])}"
    visit_date = fake.date_this_year().strftime("%m/%d/%Y")
    profession = random.choice(["registered nurse", "teacher", "accountant", "engineer", "retired", "construction worker"])
    
    # Build document with tracking
    parts = []
    
    parts.append("PROGRESS NOTE\n\n")
    parts.append("Patient: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(patient_name), patient_name, "NAME_PATIENT"))
    parts.append(patient_name)
    
    parts.append("\nDOB: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(dob), dob, "DATE_DOB"))
    parts.append(dob)
    
    parts.append("\nMRN: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(mrn), mrn, "MRN"))
    parts.append(mrn)
    
    parts.append("\nSSN: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(ssn), ssn, "SSN"))
    parts.append(ssn)
    
    parts.append("\nPhone: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(phone), phone, "PHONE"))
    parts.append(phone)
    
    parts.append("\nDate of Visit: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(visit_date), visit_date, "DATE"))
    parts.append(visit_date)
    
    parts.append("\nProvider: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(provider_name), provider_name, "NAME_PROVIDER"))
    parts.append(provider_name)
    
    parts.append("\nFacility: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(facility), facility, "FACILITY"))
    parts.append(facility)
    
    parts.append("\n\nCHIEF COMPLAINT:\n")
    parts.append(f"Patient presents with {random.choice(['chest pain', 'shortness of breath', 'abdominal pain', 'headache', 'back pain'])}.\n\n")
    
    parts.append("HISTORY:\n")
    parts.append(f"The patient is a ")
    # PROFESSION not tracked - not a HIPAA Safe Harbor identifier
    parts.append(profession)
    parts.append(f" who reports symptoms beginning {random.randint(1, 14)} days ago.\n\n")
    
    parts.append("ASSESSMENT/PLAN:\n")
    parts.append(f"{random.choice(['Continue current medications', 'Order labs', 'Refer to specialist', 'Follow up in 2 weeks'])}.\n")
    
    text = "".join(parts)
    return text, entities


def generate_discharge_summary(fake: 'Faker', idx: int) -> Tuple[str, List[GroundTruthSpan]]:
    """Generate a discharge summary."""
    entities = []
    parts = []
    
    patient_name = fake.name()
    dob = fake.date_of_birth(minimum_age=18, maximum_age=90).strftime("%m/%d/%Y")
    mrn = f"{fake.random_number(digits=8, fix_len=True)}"
    ssn = fake.ssn()
    address = fake.address().replace("\n", ", ")
    admit_date = fake.date_this_year().strftime("%m/%d/%Y")
    discharge_date = fake.date_this_year().strftime("%m/%d/%Y")
    provider_name = f"Dr. {fake.name()}"
    facility = f"{fake.company()} Hospital"
    email = fake.email()
    
    parts.append("DISCHARGE SUMMARY\n")
    parts.append("=" * 40 + "\n\n")
    
    parts.append("Patient Name: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(patient_name), patient_name, "NAME_PATIENT"))
    parts.append(patient_name)
    
    parts.append("\nDate of Birth: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(dob), dob, "DATE_DOB"))
    parts.append(dob)
    
    parts.append("\nMedical Record #: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(mrn), mrn, "MRN"))
    parts.append(mrn)
    
    parts.append("\nSocial Security: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(ssn), ssn, "SSN"))
    parts.append(ssn)
    
    parts.append("\nAddress: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(address), address, "ADDRESS"))
    parts.append(address)
    
    parts.append("\nEmail: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(email), email, "EMAIL"))
    parts.append(email)
    
    parts.append("\n\nAdmission Date: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(admit_date), admit_date, "DATE"))
    parts.append(admit_date)
    
    parts.append("\nDischarge Date: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(discharge_date), discharge_date, "DATE"))
    parts.append(discharge_date)
    
    parts.append("\nAttending Physician: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(provider_name), provider_name, "NAME_PROVIDER"))
    parts.append(provider_name)
    
    parts.append("\nDischarging Facility: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(facility), facility, "FACILITY"))
    parts.append(facility)
    
    parts.append("\n\nDISCHARGE DIAGNOSIS:\n")
    parts.append(f"1. {random.choice(['Type 2 Diabetes Mellitus', 'Hypertension', 'COPD Exacerbation', 'CHF', 'Pneumonia'])}\n")
    parts.append(f"2. {random.choice(['Hyperlipidemia', 'Obesity', 'Chronic Kidney Disease', 'Anemia', 'Anxiety'])}\n")
    
    parts.append("\nDISCHARGE INSTRUCTIONS:\n")
    parts.append("Follow up with primary care in 1 week. Take medications as prescribed.\n")
    
    text = "".join(parts)
    return text, entities


def generate_referral_letter(fake: 'Faker', idx: int) -> Tuple[str, List[GroundTruthSpan]]:
    """Generate a referral letter."""
    entities = []
    parts = []
    
    patient_name = fake.name()
    dob = fake.date_of_birth(minimum_age=25, maximum_age=85).strftime("%m/%d/%Y")
    phone = fake.phone_number()
    referring_dr = f"Dr. {fake.name()}"
    receiving_dr = f"Dr. {fake.name()}"
    facility = f"{fake.city()} Specialty Clinic"
    ref_date = fake.date_this_month().strftime("%m/%d/%Y")
    
    parts.append("REFERRAL LETTER\n\n")
    
    parts.append("Date: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(ref_date), ref_date, "DATE"))
    parts.append(ref_date)
    
    parts.append("\n\nTo: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(receiving_dr), receiving_dr, "NAME_PROVIDER"))
    parts.append(receiving_dr)
    
    parts.append("\n")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(facility), facility, "FACILITY"))
    parts.append(facility)
    
    parts.append("\n\nFrom: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(referring_dr), referring_dr, "NAME_PROVIDER"))
    parts.append(referring_dr)
    
    parts.append("\n\nRE: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(patient_name), patient_name, "NAME_PATIENT"))
    parts.append(patient_name)
    
    parts.append(" (DOB: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(dob), dob, "DATE_DOB"))
    parts.append(dob)
    
    parts.append(", Phone: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(phone), phone, "PHONE"))
    parts.append(phone)
    parts.append(")\n\n")
    
    parts.append("Dear Colleague,\n\n")
    parts.append(f"I am referring the above patient for evaluation of {random.choice(['persistent headaches', 'cardiac symptoms', 'GI complaints', 'joint pain', 'skin lesions'])}. ")
    parts.append(f"The patient has been symptomatic for {random.randint(2, 12)} weeks despite conservative management.\n\n")
    parts.append("Please see the patient at your earliest convenience.\n\n")
    parts.append("Sincerely,\n")
    
    text = "".join(parts)
    return text, entities


def generate_lab_result(fake: 'Faker', idx: int) -> Tuple[str, List[GroundTruthSpan]]:
    """Generate a lab result document."""
    entities = []
    parts = []
    
    patient_name = fake.name()
    dob = fake.date_of_birth(minimum_age=18, maximum_age=90).strftime("%m/%d/%Y")
    mrn = f"{fake.random_number(digits=9, fix_len=True)}"
    collection_date = fake.date_this_month().strftime("%m/%d/%Y %H:%M")
    ordering_dr = f"Dr. {fake.last_name()}"
    
    parts.append("LABORATORY RESULTS\n\n")
    
    parts.append("Patient: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(patient_name), patient_name, "NAME_PATIENT"))
    parts.append(patient_name)
    
    parts.append("\nDOB: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(dob), dob, "DATE_DOB"))
    parts.append(dob)
    
    parts.append("\nMRN: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(mrn), mrn, "MRN"))
    parts.append(mrn)
    
    parts.append("\nCollection Date: ")
    start = sum(len(p) for p in parts)
    # Just use date portion for entity
    date_only = collection_date.split()[0]
    entities.append(GroundTruthSpan(start, start + len(date_only), date_only, "DATE"))
    parts.append(collection_date)
    
    parts.append("\nOrdering Physician: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(ordering_dr), ordering_dr, "NAME_PROVIDER"))
    parts.append(ordering_dr)
    
    parts.append("\n\n" + "-" * 40 + "\n")
    parts.append("TEST                  RESULT    REFERENCE\n")
    parts.append("-" * 40 + "\n")
    parts.append(f"Glucose               {random.randint(70, 200)} mg/dL   70-100\n")
    parts.append(f"Hemoglobin A1C        {random.uniform(4.5, 10.0):.1f}%       <5.7\n")
    parts.append(f"Creatinine            {random.uniform(0.6, 2.0):.2f} mg/dL  0.7-1.3\n")
    parts.append(f"eGFR                  {random.randint(30, 120)} mL/min  >60\n")
    parts.append("-" * 40 + "\n")
    
    text = "".join(parts)
    return text, entities


def generate_consultation_note(fake: 'Faker', idx: int) -> Tuple[str, List[GroundTruthSpan]]:
    """Generate a consultation note."""
    entities = []
    parts = []
    
    patient_name = fake.name()
    dob = fake.date_of_birth(minimum_age=30, maximum_age=80).strftime("%m/%d/%Y")
    ssn = fake.ssn()
    phone = fake.phone_number()
    email = fake.email()
    consultant = f"Dr. {fake.name()}"
    referring = f"Dr. {fake.last_name()}"
    consult_date = fake.date_this_month().strftime("%m/%d/%Y")
    age = random.randint(30, 80)
    profession = random.choice(["pharmacist", "attorney", "nurse", "mechanic", "manager", "chef"])
    cc_num = fake.credit_card_number()
    
    parts.append("CONSULTATION NOTE\n\n")
    
    parts.append("Date: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(consult_date), consult_date, "DATE"))
    parts.append(consult_date)
    
    parts.append("\nConsultant: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(consultant), consultant, "NAME_PROVIDER"))
    parts.append(consultant)
    
    parts.append("\nReferring Physician: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(referring), referring, "NAME_PROVIDER"))
    parts.append(referring)
    
    parts.append("\n\nPATIENT INFORMATION:\n")
    parts.append("Name: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(patient_name), patient_name, "NAME_PATIENT"))
    parts.append(patient_name)
    
    parts.append("\nDOB: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(dob), dob, "DATE_DOB"))
    parts.append(dob)
    
    age_str = str(age)
    parts.append("\nAge: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(age_str), age_str, "AGE"))
    parts.append(age_str)
    
    parts.append("\nSSN: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(ssn), ssn, "SSN"))
    parts.append(ssn)
    
    parts.append("\nPhone: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(phone), phone, "PHONE"))
    parts.append(phone)
    
    parts.append("\nEmail: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(email), email, "EMAIL"))
    parts.append(email)
    
    parts.append("\nOccupation: ")
    # PROFESSION not tracked - not a HIPAA Safe Harbor identifier
    parts.append(profession)
    
    parts.append("\n\nBILLING INFO:\n")
    parts.append("Credit Card: ")
    start = sum(len(p) for p in parts)
    entities.append(GroundTruthSpan(start, start + len(cc_num), cc_num, "CREDIT_CARD"))
    parts.append(cc_num)
    
    parts.append("\n\nREASON FOR CONSULTATION:\n")
    parts.append(f"{random.choice(['Second opinion requested', 'Surgical evaluation', 'Management of complex condition', 'Pre-operative clearance'])}\n\n")
    
    parts.append("RECOMMENDATIONS:\n")
    parts.append(f"1. {random.choice(['Proceed with surgery', 'Additional testing recommended', 'Conservative management', 'Refer to subspecialist'])}\n")
    parts.append("2. Follow up in 4 weeks\n")
    
    text = "".join(parts)
    return text, entities


def save_synthetic_corpus(samples: List[BenchmarkSample], output_dir: Path):
    """Save generated corpus for reproducibility."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "corpus.jsonl"
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for sample in samples:
            data = {
                "id": sample.id,
                "text": sample.text,
                "entities": [
                    {"start": e.start, "end": e.end, "text": e.text, "label": e.entity_type}
                    for e in sample.entities
                ]
            }
            f.write(json.dumps(data) + "\n")
    
    print(f"Saved {len(samples)} samples to {output_file}")


def load_synthetic_corpus(input_dir: Path) -> List[BenchmarkSample]:
    """Load previously generated corpus."""
    input_file = input_dir / "corpus.jsonl"
    if not input_file.exists():
        return []
    
    samples = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            entities = [
                GroundTruthSpan(e["start"], e["end"], e["text"], e["label"])
                for e in data["entities"]
            ]
            samples.append(BenchmarkSample(
                id=data["id"],
                text=data["text"],
                entities=entities,
                source="synthetic_phi"
            ))
    
    return samples


# =============================================================================
# AI4PRIVACY LOADER
# =============================================================================

def download_ai4privacy(output_dir: Path, max_samples: int = 10000) -> bool:
    """Download AI4Privacy dataset from HuggingFace."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: datasets library not installed. Run: pip install datasets")
        return False
    
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "ai4privacy.jsonl"
    
    if output_file.exists():
        print(f"AI4Privacy already downloaded at {output_file}")
        return True
    
    print("Downloading AI4Privacy dataset from HuggingFace...")
    print("This may take a few minutes...")
    
    try:
        dataset = load_dataset("ai4privacy/pii-masking-200k", split="train")
        
        # Save as JSONL
        count = 0
        with open(output_file, 'w', encoding='utf-8') as f:
            for item in dataset:
                if count >= max_samples:
                    break
                
                # Convert to our format
                data = {
                    "id": f"ai4privacy_{count:06d}",
                    "text": item.get("source_text", item.get("text", "")),
                    "entities": []
                }
                
                # Extract entities from various possible formats
                if "privacy_mask" in item:
                    # Parse privacy_mask format
                    for mask in item["privacy_mask"]:
                        if isinstance(mask, dict):
                            data["entities"].append({
                                "start": mask.get("start", 0),
                                "end": mask.get("end", 0),
                                "text": mask.get("value", ""),
                                "label": mask.get("label", "UNKNOWN")
                            })
                elif "entities" in item:
                    data["entities"] = item["entities"]
                
                f.write(json.dumps(data) + "\n")
                count += 1
        
        print(f"Downloaded {count} samples to {output_file}")
        return True
        
    except Exception as e:
        print(f"ERROR downloading AI4Privacy: {e}")
        return False


def load_ai4privacy(input_dir: Path, num_samples: int, seed: int = 42) -> List[BenchmarkSample]:
    """Load AI4Privacy samples with stratified sampling."""
    input_file = input_dir / "ai4privacy.jsonl"
    
    if not input_file.exists():
        print(f"AI4Privacy not found at {input_file}")
        print("Attempting download...")
        if not download_ai4privacy(input_dir):
            return []
    
    # Load all samples
    all_samples = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            entities = [
                GroundTruthSpan(e["start"], e["end"], e.get("text", ""), e["label"])
                for e in data.get("entities", [])
            ]
            all_samples.append(BenchmarkSample(
                id=data["id"],
                text=data["text"],
                entities=entities,
                source="ai4privacy"
            ))
    
    print(f"Loaded {len(all_samples)} AI4Privacy samples")
    
    # Stratified sample by entity type distribution
    random.seed(seed)
    
    if len(all_samples) <= num_samples:
        return all_samples
    
    # Group by dominant entity type for stratification
    type_groups = defaultdict(list)
    for sample in all_samples:
        if sample.entities:
            # Use first entity type as group key
            dominant_type = normalize_type(sample.entities[0].entity_type)
            type_groups[dominant_type].append(sample)
        else:
            type_groups["NONE"].append(sample)
    
    # Sample proportionally from each group
    selected = []
    for entity_type, samples in type_groups.items():
        proportion = len(samples) / len(all_samples)
        n_select = max(1, int(num_samples * proportion))
        selected.extend(random.sample(samples, min(n_select, len(samples))))
    
    # Trim or pad to exact size
    random.shuffle(selected)
    return selected[:num_samples]


# =============================================================================
# I2B2 LOADER (STUB)
# =============================================================================

def load_i2b2(input_dir: Path, num_samples: int) -> List[BenchmarkSample]:
    """
    Load i2b2 2014 de-identification dataset.
    
    STUB: Data must be obtained separately due to licensing.
    
    Expected format in input_dir:
    - *.txt files with raw clinical text
    - *.xml files with annotations
    
    To obtain i2b2 data:
    1. Register at https://portal.dbmi.hms.harvard.edu/
    2. Request access to 2014 De-identification challenge
    3. Download and extract to ~/.chief_resident/benchmarks/i2b2/
    """
    if not input_dir.exists():
        return []
    
    txt_files = list(input_dir.glob("*.txt"))
    if not txt_files:
        return []
    
    print(f"Found {len(txt_files)} i2b2 files")
    
    samples = []
    for txt_file in txt_files[:num_samples]:
        text = txt_file.read_text(encoding='utf-8')
        
        # Look for annotation file
        xml_file = txt_file.with_suffix('.xml')
        entities = []
        
        if xml_file.exists():
            entities = parse_i2b2_xml(xml_file)
        
        samples.append(BenchmarkSample(
            id=txt_file.stem,
            text=text,
            entities=entities,
            source="i2b2"
        ))
    
    return samples


def parse_i2b2_xml(xml_file: Path) -> List[GroundTruthSpan]:
    """Parse i2b2 XML annotation file."""
    import xml.etree.ElementTree as ET
    
    spans = []
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        tags = root.find('TAGS')
        if tags is None:
            return spans
        
        for tag in tags:
            entity_type = tag.tag
            start = int(tag.get('start', -1))
            end = int(tag.get('end', -1))
            tag_text = tag.get('text', '')
            
            if start >= 0 and end > start:
                spans.append(GroundTruthSpan(start, end, tag_text, entity_type))
                
    except Exception as e:
        print(f"Error parsing {xml_file}: {e}")
    
    return spans


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate(
    samples: List[BenchmarkSample],
    strict_matching: bool = False
) -> BenchmarkResults:
    """
    Run Chief Resident on samples and evaluate against ground truth.
    """
    from chief_resident import ChiefResident
    
    results = BenchmarkResults(
        test_name=samples[0].source if samples else "unknown",
        samples_total=len(samples),
        samples_processed=0,
        duration_seconds=0.0
    )
    
    print("\nInitializing Chief Resident...")
    cr = ChiefResident(pin="847291")
    
    print(f"Processing {len(samples)} samples...")
    start_time = time.time()
    
    for i, sample in enumerate(samples):
        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{len(samples)}...")
        
        try:
            # Run detection
            result = cr.redact(sample.text)
            
            # Compare predictions to ground truth
            compare_spans(
                predicted=result.spans,
                ground_truth=sample.entities,
                results=results,
                sample_id=sample.id,
                sample_text=sample.text,
                strict=strict_matching
            )
            
            results.samples_processed += 1
            
        except Exception as e:
            print(f"  Error processing {sample.id}: {e}")
    
    results.duration_seconds = time.time() - start_time
    
    return results


def compare_spans(
    predicted: List,
    ground_truth: List[GroundTruthSpan],
    results: BenchmarkResults,
    sample_id: str,
    sample_text: str,
    strict: bool = False
):
    """Compare predicted spans to ground truth and update results."""
    # Track which ground truth spans were matched
    gt_matched = [False] * len(ground_truth)
    
    for pred in predicted:
        pred_type = normalize_type(pred.entity_type)
        pred_start = pred.start
        pred_end = pred.end
        
        # Ensure entity type exists in results
        if pred_type not in results.entity_results:
            results.entity_results[pred_type] = EntityResult(pred_type)
        
        # Find matching ground truth
        matched = False
        for j, gt in enumerate(ground_truth):
            if gt_matched[j]:
                continue
            
            gt_type = normalize_type(gt.entity_type)
            
            # Check type match
            if pred_type != gt_type:
                continue
            
            # Check span overlap
            if strict:
                if pred_start == gt.start and pred_end == gt.end:
                    matched = True
                    gt_matched[j] = True
                    break
            else:
                # Relaxed: any overlap counts
                if pred_start < gt.end and pred_end > gt.start:
                    matched = True
                    gt_matched[j] = True
                    break
        
        if matched:
            results.entity_results[pred_type].true_positives += 1
        else:
            results.entity_results[pred_type].false_positives += 1
    
    # Count unmatched ground truth as false negatives
    for j, gt in enumerate(ground_truth):
        if not gt_matched[j]:
            gt_type = normalize_type(gt.entity_type)
            
            if gt_type not in results.entity_results:
                results.entity_results[gt_type] = EntityResult(gt_type)
            
            results.entity_results[gt_type].false_negatives += 1
            
            # Track missed entities with context (limit to avoid huge output)
            if len(results.missed_entities) < 500:
                # Extract context window (50 chars before and after)
                ctx_start = max(0, gt.start - 50)
                ctx_end = min(len(sample_text), gt.end + 50)
                context = sample_text[ctx_start:ctx_end]
                
                # Mark the entity in context
                entity_start_in_ctx = gt.start - ctx_start
                entity_end_in_ctx = gt.end - ctx_start
                
                results.missed_entities.append({
                    "sample_id": sample_id,
                    "entity_type": gt.entity_type,
                    "normalized_type": gt_type,
                    "text": gt.text,
                    "start": gt.start,
                    "end": gt.end,
                    "context": context,
                    "context_entity_start": entity_start_in_ctx,
                    "context_entity_end": entity_end_in_ctx,
                })


def print_results(results: BenchmarkResults, verbose: bool = False):
    """Print formatted benchmark results."""
    print("\n" + "=" * 60)
    print(f"BENCHMARK RESULTS: {results.test_name.upper()}")
    print("=" * 60)
    
    print(f"\nSamples: {results.samples_processed}/{results.samples_total}")
    print(f"Duration: {results.duration_seconds:.1f}s")
    print(f"Speed: {results.samples_processed / results.duration_seconds:.1f} samples/sec")
    
    print("\n" + "-" * 60)
    print(f"{'Entity Type':<20} {'Prec':>8} {'Recall':>8} {'F1':>8} {'TP':>6} {'FP':>6} {'FN':>6}")
    print("-" * 60)
    
    # Sort by F1 descending
    sorted_types = sorted(
        results.entity_results.values(),
        key=lambda x: x.f1,
        reverse=True
    )
    
    for er in sorted_types:
        print(f"{er.entity_type:<20} {er.precision:>7.1%} {er.recall:>7.1%} {er.f1:>7.1%} "
              f"{er.true_positives:>6} {er.false_positives:>6} {er.false_negatives:>6}")
    
    print("-" * 60)
    print(f"{'MICRO AVERAGE':<20} {results.micro_precision:>7.1%} {results.micro_recall:>7.1%} {results.micro_f1:>7.1%}")
    print(f"{'MACRO AVERAGE':<20} {'-':>8} {'-':>8} {results.macro_f1:>7.1%}")
    print("=" * 60)
    
    if results.missed_entities:
        if verbose:
            # Group missed entities by type
            by_type = defaultdict(list)
            for missed in results.missed_entities:
                by_type[missed.get('normalized_type', missed['entity_type'])].append(missed)
            
            print(f"\n{'='*60}")
            print("MISSED ENTITIES (VERBOSE)")
            print("="*60)
            
            for entity_type in sorted(by_type.keys()):
                entities = by_type[entity_type]
                print(f"\n[{entity_type}] - {len(entities)} missed")
                print("-" * 40)
                
                for missed in entities[:20]:  # Show up to 20 per type
                    text = missed['text']
                    context = missed.get('context', '')
                    ctx_start = missed.get('context_entity_start', 0)
                    ctx_end = missed.get('context_entity_end', len(text))
                    
                    # Highlight entity in context
                    if context:
                        highlighted = (
                            context[:ctx_start] + 
                            ">>>" + context[ctx_start:ctx_end] + "<<<" + 
                            context[ctx_end:]
                        )
                        # Clean up whitespace
                        highlighted = ' '.join(highlighted.split())
                        print(f"  \"{text}\"")
                        print(f"    Context: ...{highlighted}...")
                        print()
                    else:
                        print(f"  \"{text}\"")
                
                if len(entities) > 20:
                    print(f"  ... and {len(entities) - 20} more")
        else:
            print(f"\nMissed Entities (showing first 10, use --verbose for full list):")
            for missed in results.missed_entities[:10]:
                print(f"  [{missed['entity_type']}] \"{missed['text'][:40]}...\"" if len(missed['text']) > 40 
                      else f"  [{missed['entity_type']}] \"{missed['text']}\"")


def save_results(results: BenchmarkResults, output_path: Path):
    """Save results to JSON file."""
    data = {
        "test_name": results.test_name,
        "samples_total": results.samples_total,
        "samples_processed": results.samples_processed,
        "duration_seconds": results.duration_seconds,
        "micro_precision": results.micro_precision,
        "micro_recall": results.micro_recall,
        "micro_f1": results.micro_f1,
        "macro_f1": results.macro_f1,
        "entity_results": {
            k: {
                "precision": v.precision,
                "recall": v.recall,
                "f1": v.f1,
                "true_positives": v.true_positives,
                "false_positives": v.false_positives,
                "false_negatives": v.false_negatives
            }
            for k, v in results.entity_results.items()
        },
        "missed_entities": results.missed_entities
    }
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"\nResults saved to {output_path}")


# =============================================================================
# INTERACTIVE CLI
# =============================================================================

def interactive_menu() -> Tuple[str, int]:
    """Interactive menu for selecting test and sample size."""
    print("\n" + "=" * 50)
    print("     CHIEF RESIDENT BENCHMARK HARNESS")
    print("=" * 50)
    
    print("\nSelect test:")
    print("  [1] PHI - Synthetic clinical documents (Faker)")
    print("  [2] PII - AI4Privacy dataset")
    print("  [3] i2b2 - Clinical NER (unavailable)")
    print("  [q] Quit")
    
    while True:
        choice = input("\nChoice: ").strip().lower()
        
        if choice == 'q':
            sys.exit(0)
        elif choice == '1':
            test_name = 'phi'
            break
        elif choice == '2':
            test_name = 'pii'
            break
        elif choice == '3':
            # Check if i2b2 data exists
            if I2B2_DIR.exists() and list(I2B2_DIR.glob("*.txt")):
                test_name = 'i2b2'
                break
            else:
                print("\n  ⚠️  i2b2 data not available.")
                print("  To use i2b2 benchmark:")
                print("    1. Register at https://portal.dbmi.hms.harvard.edu/")
                print("    2. Request access to 2014 De-identification challenge")
                print(f"    3. Extract files to {I2B2_DIR}/")
                print("    4. Re-run benchmark")
                continue
        else:
            print("Invalid choice. Please enter 1, 2, 3, or q.")
    
    # Get sample size
    while True:
        try:
            samples_str = input("Samples (1-1000) [default: 100]: ").strip()
            if not samples_str:
                num_samples = 100
            else:
                num_samples = int(samples_str)
            
            if 1 <= num_samples <= 1000:
                break
            else:
                print("Please enter a number between 1 and 1000.")
        except ValueError:
            print("Invalid number. Please enter an integer.")
    
    # Ask about verbose mode
    verbose_str = input("Verbose output? (y/N): ").strip().lower()
    verbose = verbose_str in ('y', 'yes')
    
    return test_name, num_samples, verbose


def main():
    parser = argparse.ArgumentParser(description="Chief Resident Benchmark Harness")
    parser.add_argument("--test", choices=["phi", "pii", "i2b2"], 
                        help="Test to run (phi=synthetic, pii=AI4Privacy, i2b2=clinical)")
    parser.add_argument("--samples", type=int, default=100, 
                        help="Number of samples (1-1000)")
    parser.add_argument("--strict", action="store_true",
                        help="Use strict (exact) span matching")
    parser.add_argument("--output", type=str, 
                        help="Output path for results JSON")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Show detailed missed entities with context")
    
    args = parser.parse_args()
    
    # Interactive mode if no test specified
    if args.test is None:
        test_name, num_samples, verbose = interactive_menu()
    else:
        test_name = args.test
        num_samples = min(max(args.samples, 1), 1000)
        verbose = args.verbose
    
    print(f"\nRunning {test_name.upper()} benchmark with {num_samples} samples...")
    
    # Load appropriate dataset
    if test_name == "phi":
        # Check for cached corpus
        cached = load_synthetic_corpus(SYNTHETIC_PHI_DIR)
        if cached and len(cached) >= num_samples:
            print(f"Using cached synthetic corpus ({len(cached)} samples available)")
            samples = cached[:num_samples]
        else:
            print("Generating synthetic PHI corpus...")
            samples = generate_synthetic_phi(num_samples, seed=args.seed)
            save_synthetic_corpus(samples, SYNTHETIC_PHI_DIR)
    
    elif test_name == "pii":
        samples = load_ai4privacy(AI4PRIVACY_DIR, num_samples, seed=args.seed)
        if not samples:
            print("ERROR: Could not load AI4Privacy data.")
            sys.exit(1)
    
    elif test_name == "i2b2":
        samples = load_i2b2(I2B2_DIR, num_samples)
        if not samples:
            print("ERROR: i2b2 data not found.")
            print(f"Please download and extract to {I2B2_DIR}/")
            sys.exit(1)
    
    # Run evaluation
    results = evaluate(samples, strict_matching=args.strict)
    
    # Print and save results
    print_results(results, verbose=verbose)
    
    if args.output:
        save_results(results, Path(args.output))
    else:
        # Default output path
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = BENCHMARK_DIR / f"results_{test_name}_{timestamp}.json"
        save_results(results, output_path)


if __name__ == "__main__":
    main()
