#!/usr/bin/env python3
"""Quick test to verify ML models load and detect correctly."""

import os
import sys
from pathlib import Path

# Set data directory to where models actually are
os.environ["CHIEF_RESIDENT_HOME"] = "/mnt/d/chief_resident/.chief_resident"

# Add package to path
sys.path.insert(0, str(Path(__file__).parent))

from chief_resident.config import Config
from chief_resident.detectors.ml import PHIBertDetector, PIIBertDetector


def test_models():
    config = Config()
    
    print("=" * 60)
    print("CHIEF RESIDENT - ML MODEL TEST")
    print("=" * 60)
    print(f"\nModel paths:")
    print(f"  PHI-BERT: {config.phi_bert_path}")
    print(f"  PII-BERT: {config.pii_bert_path}")
    
    # Test text with various PII/PHI
    test_text = """
    Patient John Smith (DOB: 03/15/1980) was seen today.
    His SSN is 123-45-6789 and phone is (555) 867-5309.
    Dr. Jane Wilson prescribed Lisinopril 10mg daily.
    Email: jsmith@example.com, IP: 192.168.1.100
    """
    
    print(f"\nTest text:\n{test_text.strip()}")
    print("\n" + "=" * 60)
    
    # Test PHI-BERT (Stanford)
    print("\n[PHI-BERT - Stanford Clinical]")
    print("-" * 40)
    
    if config.phi_bert_path.exists():
        phi_detector = PHIBertDetector(config.phi_bert_path)
        if phi_detector.is_available():
            print("✓ Model loaded successfully")
            spans = phi_detector.detect(test_text)
            print(f"✓ Found {len(spans)} entities:")
            for s in spans:
                print(f"    [{s.start:3d}:{s.end:3d}] {s.entity_type:15} {s.confidence:.2f}  \"{s.text}\"")
        else:
            print("✗ Model failed to load")
    else:
        print(f"✗ Model path not found: {config.phi_bert_path}")
    
    # Test PII-BERT (Custom trained)
    print("\n[PII-BERT - Custom Trained]")
    print("-" * 40)
    
    if config.pii_bert_path.exists():
        pii_detector = PIIBertDetector(config.pii_bert_path)
        if pii_detector.is_available():
            print("✓ Model loaded successfully")
            spans = pii_detector.detect(test_text)
            print(f"✓ Found {len(spans)} entities:")
            for s in spans:
                print(f"    [{s.start:3d}:{s.end:3d}] {s.entity_type:15} {s.confidence:.2f}  \"{s.text}\"")
        else:
            print("✗ Model failed to load")
    else:
        print(f"✗ Model path not found: {config.pii_bert_path}")
    
    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    test_models()
