"""Dump false positives with detector source."""
import json
import sys
import time
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass

sys.path.insert(0, str(Path(__file__).parent))

from chief_resident.core import ChiefResident

@dataclass
class EntitySpan:
    start: int
    end: int
    text: str
    entity_type: str
    category: str = "unknown"

def span_iou(s1_start, s1_end, s2_start, s2_end):
    inter_start = max(s1_start, s2_start)
    inter_end = min(s1_end, s2_end)
    inter = max(0, inter_end - inter_start)
    union = (s1_end - s1_start) + (s2_end - s2_start) - inter
    return inter / union if union > 0 else 0.0

# Type compatibility groups - detected type matches ground truth if in same group
TYPE_COMPAT = {
    "NAME": [
        "NAME", "NAME_PATIENT", "NAME_PROVIDER", "NAME_FAMILY", "NAME_RELATIVE",
        "PATIENT", "PROVIDER"
    ],
    "PHONE": [
        "PHONE", "FAX", "PHONE_MOBILE", "PHONE_HOME", "PHONE_WORK", "CONTACT_PHONE"
    ],
    "GEOGRAPHIC": [
        "ADDRESS", "STREET", "STREET_ADDRESS", "CITY", "STATE", "ZIP", "ZIP_CODE",
        "COUNTRY", "LOCATION", "GEOGRAPHIC"
    ],
    "DATE": [
        "DATE", "DOB", "DATE_DOB", "DATE_ADMISSION", "DATE_DISCHARGE",
        "DATE_SERVICE", "BIRTHDATE"
    ],
    "ID": [
        "SSN", "MRN", "ACCOUNT", "BENEFICIARY", "LICENSE", "IDENTIFIER",
        "PATIENT_ID", "MEDICAL_RECORD", "ID_NUMBER", "HEALTH_PLAN_ID",
        "ENCOUNTER_ID", "ACCESSION_ID", "ACCOUNT_NUMBER", "DOCUMENT_ID"
    ],
    "PROVIDER_ID": [
        "NPI", "DEA", "PROVIDER_ID"
    ],
    "FINANCIAL": [
        "CREDIT_CARD", "ACCOUNT_NUMBER", "BANK_ACCOUNT"
    ],
    "AGE": [
        "AGE"
    ],
    "ROOM": [
        "ROOM", "BED", "ROOM_BED"
    ],
}

def types_compatible(t1, t2):
    """Check if two entity types are compatible (same semantic category)."""
    # Exact match
    if t1 == t2:
        return True
    # Prefix match (e.g., NAME matches NAME_PATIENT)
    if t1.startswith(t2) or t2.startswith(t1):
        return True
    # Check compatibility groups
    for group in TYPE_COMPAT.values():
        if t1 in group and t2 in group:
            return True
    return False

def main():
    corpus_file = Path("tests/fixtures/ground_truth/corpus.json")
    with open(corpus_file) as f:
        data = json.load(f)
    
    samples = []
    for item in data["samples"]:
        entities = [
            EntitySpan(start=e["start"], end=e["end"], text=e["text"],
                      entity_type=e["entity_type"], category=e.get("category", "unknown"))
            for e in item["entities"]
        ]
        samples.append({"id": item["id"], "text": item["text"], "entities": entities})
    
    print(f"Loaded {len(samples)} samples")
    
    cr = ChiefResident()
    cr.unlock("642864")
    while cr.is_models_loading():
        time.sleep(1)
    
    print("Running detection...")
    false_positives = []
    false_negatives = []
    
    for i, sample in enumerate(samples):
        if i % 100 == 0:
            print(f"  {i}/{len(samples)}...")
        
        result = cr.redact(sample["text"])
        
        # Find false positives (detected but not in ground truth)
        for det in result.spans:
            matched = False
            for exp in sample["entities"]:
                iou = span_iou(det.start, det.end, exp.start, exp.end)
                if iou >= 0.5 and types_compatible(det.entity_type, exp.entity_type):
                    matched = True
                    break
            
            if not matched:
                ctx_start = max(0, det.start - 40)
                ctx_end = min(len(sample["text"]), det.end + 40)
                false_positives.append({
                    "sample_id": sample["id"],
                    "detected_text": det.text,
                    "detected_type": det.entity_type,
                    "detector": getattr(det, 'detector', 'unknown'),
                    "tier": str(getattr(det, 'tier', 'unknown')),
                    "confidence": getattr(det, 'confidence', 0),
                    "start": det.start,
                    "end": det.end,
                    "context": sample["text"][ctx_start:ctx_end],
                })
        
        # Find false negatives (in ground truth but not detected)
        for exp in sample["entities"]:
            matched = False
            for det in result.spans:
                iou = span_iou(det.start, det.end, exp.start, exp.end)
                if iou >= 0.5 and types_compatible(det.entity_type, exp.entity_type):
                    matched = True
                    break
            
            if not matched:
                ctx_start = max(0, exp.start - 40)
                ctx_end = min(len(sample["text"]), exp.end + 40)
                false_negatives.append({
                    "sample_id": sample["id"],
                    "expected_text": exp.text,
                    "expected_type": exp.entity_type,
                    "start": exp.start,
                    "end": exp.end,
                    "context": sample["text"][ctx_start:ctx_end],
                })
    
    # Write results
    outpath = Path("tests/reports/accuracy/false_positives_v2.json")
    outpath.parent.mkdir(parents=True, exist_ok=True)
    with open(outpath, "w") as f:
        json.dump(false_positives, f, indent=2)
    
    fn_path = Path("tests/reports/accuracy/false_negatives_v2.json")
    with open(fn_path, "w") as f:
        json.dump(false_negatives, f, indent=2)
    
    print(f"\nWrote {len(false_positives)} FPs to {outpath}")
    print(f"Wrote {len(false_negatives)} FNs to {fn_path}")
    
    # Calculate precision/recall
    total_detected = sum(len(cr.redact(s["text"]).spans) for s in samples[:10])  # Sample
    total_expected = sum(len(s["entities"]) for s in samples)
    
    tp = total_expected - len(false_negatives)
    fp = len(false_positives)
    fn = len(false_negatives)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"\n=== METRICS ===")
    print(f"True Positives:  {tp}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"Precision: {precision:.1%}")
    print(f"Recall:    {recall:.1%}")
    print(f"F1 Score:  {f1:.1%}")
    
    # Summary by detector + type
    by_detector = defaultdict(lambda: defaultdict(list))
    for fp_item in false_positives:
        by_detector[fp_item["detector"]][fp_item["detected_type"]].append(fp_item)
    
    print("\n=== FPs by DETECTOR -> TYPE ===")
    for detector in sorted(by_detector.keys()):
        print(f"\n--- {detector} ---")
        for etype, fps in sorted(by_detector[detector].items(), key=lambda x: -len(x[1])):
            print(f"  {etype}: {len(fps)}")
            for ex in fps[:2]:
                text_preview = ex['detected_text'][:40] + '...' if len(ex['detected_text']) > 40 else ex['detected_text']
                print(f"    '{text_preview}' (conf={ex['confidence']:.2f})")
    
    # Summary of false negatives by type
    fn_by_type = defaultdict(list)
    for fn_item in false_negatives:
        fn_by_type[fn_item["expected_type"]].append(fn_item)
    
    print("\n=== FNs by TYPE ===")
    for etype, fns in sorted(fn_by_type.items(), key=lambda x: -len(x[1])):
        print(f"  {etype}: {len(fns)}")
        for ex in fns[:2]:
            text_preview = ex['expected_text'][:40] + '...' if len(ex['expected_text']) > 40 else ex['expected_text']
            print(f"    '{text_preview}'")
    
    cr.lock()
    cr.close()

if __name__ == "__main__":
    main()
