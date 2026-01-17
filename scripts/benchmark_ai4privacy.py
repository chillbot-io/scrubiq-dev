#!/usr/bin/env python3
"""
Benchmark ScrubIQ against AI4Privacy dataset.

Usage:
    python scripts/benchmark_ai4privacy.py [--samples 5000] [--seed 42]

Requires:
    pip install datasets
"""

import argparse
import json
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Optional

try:
    from datasets import load_dataset
except ImportError:
    print("Install datasets: pip install datasets")
    exit(1)

from scrubiq import ScrubIQ
from scrubiq.config import Config


# Map AI4Privacy entity types to ScrubIQ types
ENTITY_MAP = {
    # Direct mappings
    "FIRSTNAME": "NAME",
    "MIDDLENAME": "NAME",
    "LASTNAME": "NAME",
    "NAME": "NAME",
    "EMAIL": "EMAIL",
    "PHONENUMBER": "PHONE",
    "PHONE": "PHONE",
    "SSN": "SSN",
    "SOCIALSECURITYNUMBER": "SSN",
    "CREDITCARDNUMBER": "CREDIT_CARD",
    "CREDITCARD": "CREDIT_CARD",
    "DATE": "DATE",
    "DATEOFBIRTH": "DOB",
    "DOB": "DOB",
    "ADDRESS": "ADDRESS",
    "STREETADDRESS": "ADDRESS",
    "CITY": "ADDRESS",
    "STATE": "ADDRESS",
    "ZIPCODE": "ZIP",
    "ZIP": "ZIP",
    "COUNTRY": "ADDRESS",
    "IP": "IP_ADDRESS",
    "IPADDRESS": "IP_ADDRESS",
    "IPV4": "IP_ADDRESS",
    "IPV6": "IP_ADDRESS",
    "URL": "URL",
    "USERNAME": "USERNAME",
    "PASSWORD": "PASSWORD",
    "ACCOUNTNUMBER": "BANK_ACCOUNT",
    "IBAN": "BANK_ACCOUNT",
    "DRIVERLICENSE": "DRIVER_LICENSE",
    "DRIVERSLICENSE": "DRIVER_LICENSE",
    "PASSPORT": "PASSPORT",
    "PASSPORTNUMBER": "PASSPORT",
    "VEHICLEIDENTIFICATIONNUMBER": "VIN",
    "VIN": "VIN",
    "LICENSEPLATE": "LICENSE_PLATE",
    "MAC": "MAC_ADDRESS",
    "MACADDRESS": "MAC_ADDRESS",
    # Healthcare specific
    "MEDICALRECORDNUMBER": "MRN",
    "MRN": "MRN",
    "HEALTHINSURANCENUMBER": "INSURANCE_ID",
    # May not detect - track separately
    "COMPANY": "EMPLOYER",
    "ORGANIZATION": "EMPLOYER",
    "JOBTITLE": None,  # We don't detect job titles
    "GENDER": None,
    "AGE": "AGE",
    "AMOUNT": None,
    "CURRENCY": None,
    "TIME": None,
    "BUILDINGNUMBER": None,
    "SECONDARYADDRESS": "ADDRESS",
    "COUNTY": "ADDRESS",
    "PREFIX": None,
    "SUFFIX": None,
    "SEX": None,
    "EYECOLOR": None,
    "HEIGHT": None,
    "WEIGHT": None,
    "HAIRCOLOR": None,
    "BLOODTYPE": None,
    "NEARBYGPSCOORDINATE": "COORDINATES",
}


@dataclass
class BenchmarkResult:
    text: str
    expected: List[Dict]
    detected: List[Dict]
    redacted: str
    entity_results: Dict[str, Dict]  # by entity type


def normalize_entity_type(ai4_type: str) -> Optional[str]:
    """Map AI4Privacy entity type to ScrubIQ type."""
    return ENTITY_MAP.get(ai4_type.upper(), ai4_type.upper())


def extract_entities_from_ai4(sample: Dict) -> List[Dict]:
    """Extract entity annotations from AI4Privacy sample."""
    entities = []

    # AI4Privacy format has 'privacy_mask' with entity spans
    if 'privacy_mask' in sample:
        masks = sample['privacy_mask']
        if isinstance(masks, list):
            for mask in masks:
                if isinstance(mask, dict):
                    entities.append({
                        'text': mask.get('value', ''),
                        'type': mask.get('label', 'UNKNOWN'),
                        'start': mask.get('start', 0),
                        'end': mask.get('end', 0),
                    })

    # Alternative format with 'span_labels'
    if 'span_labels' in sample and 'source_text' in sample:
        text = sample['source_text']
        for span in sample['span_labels']:
            if isinstance(span, dict):
                start = span.get('start', 0)
                end = span.get('end', 0)
                entities.append({
                    'text': text[start:end],
                    'type': span.get('label', 'UNKNOWN'),
                    'start': start,
                    'end': end,
                })

    # Masked text format - extract from masked_text vs source_text diff
    if not entities and 'masked_text' in sample and 'source_text' in sample:
        # This is harder - would need to align masked vs source
        pass

    return entities


def check_entity_detected(entity_text: str, redacted_text: str) -> bool:
    """Check if entity was redacted (no longer appears in output)."""
    # Simple check: if the exact text doesn't appear, it was redacted
    return entity_text not in redacted_text


def run_benchmark(
    samples: int = 5000,
    seed: int = 42,
    pin: str = "642864",
) -> Dict:
    """Run benchmark against AI4Privacy dataset."""

    print(f"Loading AI4Privacy dataset...")
    # Load the dataset
    try:
        dataset = load_dataset("ai4privacy/pii-masking-400k", split="train")
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        print("Trying alternative dataset...")
        try:
            dataset = load_dataset("ai4privacy/pii-masking-200k", split="train")
        except Exception as e2:
            print(f"Failed to load alternative: {e2}")
            return {}

    print(f"Dataset size: {len(dataset)}")

    # Random sample
    random.seed(seed)
    indices = random.sample(range(len(dataset)), min(samples, len(dataset)))
    sampled = [dataset[i] for i in indices]
    print(f"Sampled {len(sampled)} records")

    # Initialize ScrubIQ
    print("Initializing ScrubIQ...")
    config = Config()
    cr = ScrubIQ(config, pin=pin)

    # Wait for models
    start = time.time()
    while not cr.is_models_ready() and (time.time() - start) < 120:
        time.sleep(0.1)

    if not cr.is_models_ready():
        if ScrubIQ._preloaded_detectors:
            cr._detectors = ScrubIQ._preloaded_detectors
            cr._models_loading = False

    if not cr.is_models_ready():
        print("ERROR: Models not ready")
        return {}

    print("Models ready. Running benchmark...")

    # Track results
    results_by_type = defaultdict(lambda: {"total": 0, "detected": 0, "missed": []})
    total_entities = 0
    total_detected = 0
    errors = 0

    start_time = time.time()

    for i, sample in enumerate(sampled):
        if (i + 1) % 500 == 0:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed
            print(f"  Processed {i + 1}/{len(sampled)} ({rate:.1f}/sec)")

        # Get source text
        text = sample.get('source_text', sample.get('text', ''))
        if not text:
            continue

        # Extract expected entities
        expected = extract_entities_from_ai4(sample)
        if not expected:
            continue

        try:
            result = cr.redact(text)
            redacted = result.redacted
        except Exception as e:
            errors += 1
            continue

        # Check each expected entity
        for entity in expected:
            entity_type = normalize_entity_type(entity['type'])
            if entity_type is None:
                continue  # Skip types we don't detect

            entity_text = entity['text']
            if not entity_text or len(entity_text) < 2:
                continue

            total_entities += 1
            results_by_type[entity_type]["total"] += 1

            if check_entity_detected(entity_text, redacted):
                total_detected += 1
                results_by_type[entity_type]["detected"] += 1
            else:
                results_by_type[entity_type]["missed"].append({
                    "text": entity_text,
                    "context": text[max(0, entity['start']-20):entity['end']+20]
                })

    elapsed = time.time() - start_time

    # Calculate overall recall
    overall_recall = total_detected / total_entities if total_entities else 0

    # Print results
    print("\n" + "=" * 70)
    print("AI4PRIVACY BENCHMARK RESULTS")
    print("=" * 70)
    print(f"Samples: {len(sampled)}")
    print(f"Total entities: {total_entities}")
    print(f"Detected: {total_detected}")
    print(f"Overall Recall: {overall_recall:.2%}")
    print(f"Time: {elapsed:.1f}s ({len(sampled)/elapsed:.1f} samples/sec)")
    print(f"Errors: {errors}")

    print("\n" + "-" * 70)
    print("RECALL BY ENTITY TYPE")
    print("-" * 70)

    for etype in sorted(results_by_type.keys(), key=lambda x: -results_by_type[x]["total"]):
        r = results_by_type[etype]
        if r["total"] == 0:
            continue
        recall = r["detected"] / r["total"]
        print(f"{etype:20} {recall:6.2%}  ({r['detected']:4}/{r['total']:4})")

    print("\n" + "-" * 70)
    print("TOP MISSES BY TYPE (first 3 each)")
    print("-" * 70)

    for etype in sorted(results_by_type.keys(), key=lambda x: -len(results_by_type[x]["missed"])):
        missed = results_by_type[etype]["missed"]
        if not missed:
            continue
        print(f"\n{etype}: {len(missed)} misses")
        for m in missed[:3]:
            print(f"  '{m['text']}'")
            print(f"    ...{m['context']}...")

    cr.lock()

    return {
        "samples": len(sampled),
        "total_entities": total_entities,
        "detected": total_detected,
        "recall": overall_recall,
        "by_type": {k: {"total": v["total"], "detected": v["detected"]}
                    for k, v in results_by_type.items()},
        "errors": errors,
        "elapsed": elapsed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark ScrubIQ against AI4Privacy")
    parser.add_argument("--samples", type=int, default=5000, help="Number of samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--pin", type=str, default="642864", help="ScrubIQ PIN")
    parser.add_argument("--output", type=str, help="Save results to JSON file")

    args = parser.parse_args()

    results = run_benchmark(
        samples=args.samples,
        seed=args.seed,
        pin=args.pin,
    )

    if args.output and results:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")
