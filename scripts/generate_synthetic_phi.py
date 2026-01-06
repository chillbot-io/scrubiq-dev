#!/usr/bin/env python3
"""
Generate synthetic PHI/PII samples for pipeline accuracy testing.

Usage:
    python scripts/generate_synthetic_phi.py -n 2000
    python scripts/generate_synthetic_phi.py -n 100 --provider anthropic  # test run
    
Cost estimate:
    1000 samples Haiku: ~$7
    1000 samples GPT-4o-mini: ~$1.15
    2000 mixed: ~$8
"""

import json
import os
import random
import re
import time
from pathlib import Path
from typing import Optional

# Load env from chief_resident
from dotenv import load_dotenv
load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ============================================================================
# DOCUMENT TYPES
# ============================================================================

PHI_CLINICAL = [
    "emergency room triage note",
    "discharge summary",
    "radiology report (CT/MRI)",
    "pathology report",
    "nursing assessment",
    "operative note",
    "consultation request",
    "progress note (SOAP format)",
    "psychiatric evaluation",
    "social worker assessment",
    "physical therapy notes",
    "medication reconciliation",
    "lab results with interpretation",
    "referral letter between physicians",
    "oncology treatment summary",
    "cardiology stress test results",
    "OB/GYN prenatal visit note",
    "pediatric well-child visit",
    "hospice care plan",
    "telehealth visit summary",
]

PHI_ADMINISTRATIVE = [
    "insurance claim form",
    "prior authorization request",
    "patient intake form (partially filled)",
    "billing statement with itemized charges",
    "HIPAA authorization form",
    "medical records request",
    "appointment reminder (SMS style)",
    "explanation of benefits (EOB)",
    "workers comp injury report",
    "disability assessment form",
]

PII_FINANCIAL = [
    "bank statement",
    "credit card application",
    "loan application",
    "tax form (W-2 style)",
    "pay stub",
    "investment account statement",
    "mortgage application excerpt",
    "wire transfer confirmation",
    "credit report dispute letter",
    "financial advisor client notes",
]

PII_HR = [
    "job application",
    "employee onboarding form",
    "background check consent",
    "direct deposit authorization",
    "I-9 employment verification",
    "performance review excerpt",
    "termination paperwork",
    "benefits enrollment form",
    "workplace incident report",
    "employee contact update form",
]

PII_GENERAL = [
    "email thread (customer service)",
    "contact us form submission",
    "account signup confirmation",
    "support ticket",
    "online order confirmation",
    "shipping label details",
    "warranty registration",
    "newsletter signup with profile",
    "social media account recovery",
    "apartment rental application",
]

# ============================================================================
# DIFFICULTY SETTINGS
# ============================================================================

DIFFICULTIES = {
    "easy": {
        "weight": 0.15,
        "provider": "openai",
        "instructions": """Standard, obvious formats:
- Full names (John Michael Smith)
- SSN with dashes (123-45-6789)
- Dates as MM/DD/YYYY
- Full addresses with ZIP
- Phone as (555) 123-4567
- Clear labels for each field"""
    },
    "medium": {
        "weight": 0.35,
        "provider": "openai",
        "instructions": """Mixed formats:
- Some names as "Dr. Smith" or "J. Smith"
- Dates vary: Jan 5, 2025 / 1-5-25 / 2025-01-05
- Partial addresses (city, state only sometimes)
- Phones with/without formatting
- Some fields without explicit labels
- SSN sometimes written as "SS#" or just 9 digits"""
    },
    "hard": {
        "weight": 0.30,
        "provider": "anthropic",
        "instructions": """Challenging formats requiring context:
- Nicknames, initials ("spoke with pt's daughter Kim")
- Implicit dates ("seen yesterday", "follow-up in 2 weeks")
- Partial SSN ("last 4: 6789")
- Relative references ("his wife Mary", "emergency contact is brother")
- Embedded in prose without labels
- Non-standard date formats
- Truncated/abbreviated fields
- Names that could be common words (May, Summer, Bill)"""
    },
    "adversarial": {
        "weight": 0.15,
        "provider": "anthropic",
        "instructions": """Actively evasive - include 2-3 of these:
UNICODE TRICKS:
- Use Cyrillic 'а' (U+0430) instead of Latin 'a' in one name
- Insert zero-width space (U+200B) inside one identifier

HOMOGLYPHS:
- Use letter 'O' instead of zero in one number
- Use lowercase 'l' instead of '1' somewhere

OBFUSCATION:
- Split SSN unusually: "SS: 1 2 3 - 4 5 - 6 7 8 9"
- PHI spanning a line break

FALSE POSITIVE TRAPS:
- Include a citation: "Smith et al., 2024"
- Medication that sounds like name: "Patient on Topamax"
- Generic reference: "per hospital protocol"
- Place name: "transferred from Jackson Memorial" """
    },
    "broken": {
        "weight": 0.05,
        "provider": "anthropic",
        "instructions": """Simulate OCR/corruption errors:
CHARACTER ERRORS:
- Replace 'rn' with 'm' in 1-2 words
- Replace 'cl' with 'd' once
- Drop letter from middle of word

SPACING ERRORS:
- Remove space between first/last name once
- Add space mid-word once

CORRUPTION:
- Replace 1-2 chars with ? or *
- One curly quote instead of straight quote

TABLE ISSUES (if tabular):
- Misalign one row
- Merge header with data"""
    },
}

# ============================================================================
# PHI/PII TYPES BY CATEGORY
# ============================================================================

PHI_TYPES = """
- NAME (patient) - full name
- NAME (provider/staff)
- NAME (family member mentioned)
- DATE (date of birth)
- DATE (visit/admission/discharge)
- SSN (full or partial)
- ADDRESS (full street address)
- ZIP (especially full 9-digit)
- PHONE
- MRN (medical record number)
- EMAIL
- HEALTH_PLAN_ID / MEMBER_ID
- FACILITY (when revealing location)
- AGE (especially if 90+)
"""

PII_TYPES = """
- NAME (full name)
- DATE (date of birth)
- SSN (full or partial)
- ADDRESS
- PHONE
- EMAIL
- CREDIT_CARD (number, partial OK)
- BANK_ACCOUNT
- DRIVER_LICENSE
- PASSPORT
- EMPLOYER
- IP_ADDRESS (if present)
"""

# ============================================================================
# PROMPT TEMPLATE
# ============================================================================

PROMPT_TEMPLATE = """Generate a synthetic {doc_type} for {category} detection testing.

DIFFICULTY: {difficulty}
{difficulty_instructions}

REQUIRED IDENTIFIERS (use realistic fake data):
{identifier_types}

DOCUMENT REQUIREMENTS:
- Length: 150-400 words
- Realistic professional language
- Natural placement of identifiers (not just a list)
- {category_specific}

OUTPUT FORMAT - Return ONLY valid JSON, no markdown, no explanation:
{{"text": "the full document text here", "annotations": [{{"start": 0, "end": 10, "text": "John Smith", "type": "NAME"}}]}}

CRITICAL RULES:
1. Return ONLY the JSON object, nothing else
2. No markdown code blocks
3. "start" and "end" are exact character positions in "text"
4. "text" field MUST exactly equal document[start:end]
5. Use straight quotes, not curly quotes
6. Escape any quotes inside strings with backslash
7. No literal newlines inside string values - use \\n if needed
8. Include ALL identifiers in annotations"""

CATEGORY_INSTRUCTIONS = {
    "PHI": "Include clinical context - symptoms, diagnoses, treatments, medications where appropriate.",
    "PII": "Business/personal context - transactions, account details, employment info as appropriate.",
}

# ============================================================================
# API CLIENTS
# ============================================================================

def get_anthropic_client():
    from anthropic import Anthropic
    return Anthropic(api_key=ANTHROPIC_API_KEY)

def get_openai_client():
    from openai import OpenAI
    return OpenAI(api_key=OPENAI_API_KEY)

def call_anthropic(prompt: str) -> str:
    client = get_anthropic_client()
    response = client.messages.create(
        model="claude-3-5-haiku-latest",
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text

def call_openai(prompt: str) -> str:
    client = get_openai_client()
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content

# ============================================================================
# JSON SANITIZATION
# ============================================================================

def sanitize_json(raw: str) -> str:
    """Clean LLM output to be valid JSON."""
    text = raw.strip()
    
    # Remove markdown code blocks
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]
    elif "```" in text:
        text = text.split("```")[1].split("```")[0]
    
    text = text.strip()
    
    # Find the JSON object
    start = text.find('{')
    end = text.rfind('}')
    if start == -1 or end == -1:
        raise ValueError("No JSON object found")
    text = text[start:end+1]
    
    # Fix common issues
    # Replace curly quotes with straight quotes
    text = text.replace('"', '"').replace('"', '"')
    text = text.replace(''', "'").replace(''', "'")
    
    # Handle control characters inside strings
    # First, protect escaped sequences
    text = text.replace('\\n', '<<<NEWLINE>>>')
    text = text.replace('\\r', '<<<CR>>>')
    text = text.replace('\\t', '<<<TAB>>>')
    
    # Remove actual control characters (except structural whitespace)
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        # Remove control chars except tab
        cleaned = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', line)
        cleaned_lines.append(cleaned)
    text = '\n'.join(cleaned_lines)
    
    # Restore escaped sequences
    text = text.replace('<<<NEWLINE>>>', '\\n')
    text = text.replace('<<<CR>>>', '\\r')
    text = text.replace('<<<TAB>>>', '\\t')
    
    return text


def parse_json_safe(raw: str) -> dict:
    """Parse JSON with sanitization and error recovery."""
    try:
        cleaned = sanitize_json(raw)
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        # Try more aggressive cleaning
        cleaned = sanitize_json(raw)
        
        # Replace any remaining problematic characters
        cleaned = re.sub(r'[\x00-\x1f\x7f]', ' ', cleaned)
        
        # Try again
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            raise ValueError(f"JSON parse failed: {str(e)[:100]}")


# ============================================================================
# GENERATION
# ============================================================================

def pick_document_type() -> tuple[str, str]:
    """Pick a random document type and its category."""
    weights = {
        "PHI_CLINICAL": 0.40,
        "PHI_ADMINISTRATIVE": 0.20,
        "PII_FINANCIAL": 0.15,
        "PII_HR": 0.10,
        "PII_GENERAL": 0.15,
    }
    
    category = random.choices(list(weights.keys()), weights=list(weights.values()))[0]
    
    doc_lists = {
        "PHI_CLINICAL": PHI_CLINICAL,
        "PHI_ADMINISTRATIVE": PHI_ADMINISTRATIVE,
        "PII_FINANCIAL": PII_FINANCIAL,
        "PII_HR": PII_HR,
        "PII_GENERAL": PII_GENERAL,
    }
    
    doc_type = random.choice(doc_lists[category])
    main_category = "PHI" if category.startswith("PHI") else "PII"
    
    return doc_type, main_category


def pick_difficulty(force_provider: Optional[str] = None) -> tuple[str, str]:
    """Pick difficulty level, return (difficulty, provider)."""
    if force_provider:
        # Filter to difficulties matching provider
        valid = {k: v for k, v in DIFFICULTIES.items() 
                 if v["provider"] == force_provider or force_provider == "both"}
        if not valid:
            valid = DIFFICULTIES
    else:
        valid = DIFFICULTIES
    
    names = list(valid.keys())
    weights = [valid[n]["weight"] for n in names]
    
    # Normalize weights
    total = sum(weights)
    weights = [w/total for w in weights]
    
    difficulty = random.choices(names, weights=weights)[0]
    provider = DIFFICULTIES[difficulty]["provider"]
    
    return difficulty, provider


def generate_sample(
    doc_type: Optional[str] = None,
    category: Optional[str] = None,
    difficulty: Optional[str] = None,
    provider: Optional[str] = None,
    max_retries: int = 3,
) -> dict:
    """Generate a single annotated sample with retry logic."""
    
    if doc_type is None or category is None:
        doc_type, category = pick_document_type()
    
    if difficulty is None:
        difficulty, auto_provider = pick_difficulty(provider)
        provider = provider or auto_provider
    else:
        provider = provider or DIFFICULTIES[difficulty]["provider"]
    
    identifier_types = PHI_TYPES if category == "PHI" else PII_TYPES
    
    prompt = PROMPT_TEMPLATE.format(
        doc_type=doc_type,
        category=category,
        difficulty=difficulty,
        difficulty_instructions=DIFFICULTIES[difficulty]["instructions"],
        identifier_types=identifier_types,
        category_specific=CATEGORY_INSTRUCTIONS[category],
    )
    
    last_error = None
    
    for attempt in range(max_retries):
        try:
            # Call appropriate API
            if provider == "anthropic":
                raw = call_anthropic(prompt)
            else:
                raw = call_openai(prompt)
            
            # Parse with sanitization
            sample = parse_json_safe(raw)
            
            # Validate required fields
            if "text" not in sample:
                raise ValueError("Missing 'text' field")
            if "annotations" not in sample:
                sample["annotations"] = []
            
            # Add metadata
            sample["document_type"] = doc_type
            sample["category"] = category
            sample["difficulty"] = difficulty
            sample["provider"] = provider
            
            # Validate/fix offsets
            sample = fix_offsets(sample)
            
            return sample
            
        except Exception as e:
            last_error = e
            if attempt < max_retries - 1:
                time.sleep(0.5)  # Brief pause before retry
                continue
    
    raise ValueError(f"Failed after {max_retries} attempts: {last_error}")


def fix_offsets(sample: dict) -> dict:
    """Validate and fix annotation offsets."""
    text = sample["text"]
    fixed = []
    dropped = []
    
    for ann in sample.get("annotations", []):
        expected = ann.get("text", "")
        if not expected:
            continue
            
        start = ann.get("start", 0)
        end = ann.get("end", 0)
        
        # Check if correct
        if 0 <= start < end <= len(text) and text[start:end] == expected:
            fixed.append(ann)
            continue
        
        # Try to find it
        idx = text.find(expected)
        if idx != -1:
            ann["start"] = idx
            ann["end"] = idx + len(expected)
            ann["_fixed"] = True
            fixed.append(ann)
        else:
            # Try case-insensitive
            idx_lower = text.lower().find(expected.lower())
            if idx_lower != -1:
                ann["start"] = idx_lower
                ann["end"] = idx_lower + len(expected)
                ann["text"] = text[idx_lower:idx_lower + len(expected)]
                ann["_fixed"] = True
                fixed.append(ann)
            else:
                dropped.append(ann)
    
    sample["annotations"] = fixed
    if dropped:
        sample["_dropped"] = dropped
    
    return sample


def generate_dataset(
    n_samples: int = 100,
    output_path: str = "tests/fixtures/synthetic_phi.json",
    provider: Optional[str] = None,  # None = mixed, "anthropic" or "openai"
):
    """Generate full dataset."""
    
    print(f"Generating {n_samples} samples...")
    print(f"Provider: {provider or 'mixed (haiku for hard, gpt-4o-mini for easy)'}")
    print(f"Output: {output_path}")
    print()
    
    samples = []
    errors = []
    
    for i in range(n_samples):
        try:
            sample = generate_sample(provider=provider)
            samples.append(sample)
            
            # Progress
            diff = sample["difficulty"]
            prov = sample["provider"][:3]
            cat = sample["category"]
            n_ann = len(sample.get("annotations", []))
            print(f"[{i+1}/{n_samples}] {cat} | {diff} | {prov} | {n_ann} ann | {sample['document_type'][:35]}")
            
            # Save progress every 25
            if (i + 1) % 25 == 0:
                _save(samples, output_path + ".partial")
                print(f"  → Checkpoint saved ({len(samples)} samples)")
            
            # Rate limit
            time.sleep(0.05)
            
        except Exception as e:
            print(f"[{i+1}/{n_samples}] ERROR: {str(e)[:60]}")
            errors.append({"index": i, "error": str(e)})
    
    # Save final
    _save(samples, output_path)
    
    # Remove partial
    partial = Path(output_path + ".partial")
    if partial.exists():
        partial.unlink()
    
    # Print stats
    print()
    print("=" * 60)
    print(f"COMPLETE: {len(samples)}/{n_samples} samples ({len(samples)/n_samples*100:.1f}%)")
    print(f"Errors: {len(errors)} ({len(errors)/n_samples*100:.1f}%)")
    print(f"Output: {output_path}")
    print()
    _print_stats(samples)
    
    if errors:
        error_path = output_path.replace('.json', '.errors.json')
        print(f"\nErrors saved to: {error_path}")
        with open(error_path, "w") as f:
            json.dump(errors, f, indent=2)
    
    return samples


def _save(samples: list, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)


def _print_stats(samples: list):
    if not samples:
        print("No samples generated.")
        return
        
    # By category
    by_cat = {}
    for s in samples:
        c = s.get("category", "unknown")
        by_cat[c] = by_cat.get(c, 0) + 1
    print("By category:")
    for c, n in sorted(by_cat.items()):
        print(f"  {c}: {n} ({n/len(samples)*100:.0f}%)")
    
    # By difficulty
    by_diff = {}
    for s in samples:
        d = s.get("difficulty", "unknown")
        by_diff[d] = by_diff.get(d, 0) + 1
    print("\nBy difficulty:")
    for d, n in sorted(by_diff.items()):
        print(f"  {d}: {n} ({n/len(samples)*100:.0f}%)")
    
    # By provider
    by_prov = {}
    for s in samples:
        p = s.get("provider", "unknown")
        by_prov[p] = by_prov.get(p, 0) + 1
    print("\nBy provider:")
    for p, n in sorted(by_prov.items()):
        print(f"  {p}: {n} ({n/len(samples)*100:.0f}%)")
    
    # Annotation counts
    total_ann = sum(len(s.get("annotations", [])) for s in samples)
    dropped = sum(len(s.get("_dropped", [])) for s in samples)
    fixed = sum(1 for s in samples for a in s.get("annotations", []) if a.get("_fixed"))
    avg_ann = total_ann / len(samples) if samples else 0
    print(f"\nAnnotations: {total_ann} total ({avg_ann:.1f}/sample), {fixed} fixed, {dropped} dropped")
    
    # PHI types
    by_type = {}
    for s in samples:
        for ann in s.get("annotations", []):
            t = ann.get("type", "UNKNOWN")
            by_type[t] = by_type.get(t, 0) + 1
    print(f"\nTop entity types:")
    for t, n in sorted(by_type.items(), key=lambda x: -x[1])[:10]:
        print(f"  {t}: {n}")


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate synthetic PHI/PII test data")
    parser.add_argument("-n", "--num-samples", type=int, default=100,
                        help="Number of samples to generate")
    parser.add_argument("-o", "--output", default="tests/fixtures/synthetic_phi.json",
                        help="Output file path")
    parser.add_argument("--provider", choices=["anthropic", "openai", "mixed"],
                        default="mixed", help="LLM provider (default: mixed)")
    
    args = parser.parse_args()
    
    # Validate API keys
    if args.provider in ("anthropic", "mixed") and not ANTHROPIC_API_KEY:
        print("ERROR: ANTHROPIC_API_KEY not set")
        exit(1)
    if args.provider in ("openai", "mixed") and not OPENAI_API_KEY:
        print("ERROR: OPENAI_API_KEY not set")
        exit(1)
    
    provider = None if args.provider == "mixed" else args.provider
    
    generate_dataset(
        n_samples=args.num_samples,
        output_path=args.output,
        provider=provider,
    )
