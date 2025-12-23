#!/usr/bin/env python3
"""End-to-end pipeline test for Chief Resident."""

import os
import sys
from pathlib import Path

# Set data directory to where models actually are
os.environ["CHIEF_RESIDENT_HOME"] = "/mnt/d/chief_resident/.chief_resident"

sys.path.insert(0, str(Path(__file__).parent))

from chief_resident.core import ChiefResident
from chief_resident.types import PrivacyMode


def test_pipeline():
    print("=" * 60)
    print("CHIEF RESIDENT - END-TO-END PIPELINE TEST")
    print("=" * 60)
    
    # Test text with various PII/PHI
    test_text = """
Patient John Smith (DOB: 03/15/1980) was admitted on 12/01/2024.
His SSN is 123-45-6789 and phone is (555) 867-5309.
Dr. Jane Wilson at Memorial Hospital prescribed Lisinopril 10mg daily.
Contact: jsmith@example.com
Credit Card: 4111-1111-1111-1111
"""
    
    print(f"\nInput text:\n{test_text.strip()}")
    print("\n" + "-" * 60)
    
    # Initialize with a test PIN
    print("\n[1] Initializing ChiefResident...")
    cr = ChiefResident(pin="847291")
    print(f"    Session ID: {cr.session_id[:16]}...")
    print(f"    Unlocked: {cr.is_unlocked}")
    
    # Redact
    print("\n[2] Running redaction pipeline...")
    result = cr.redact(test_text)
    
    print(f"    Processing time: {result.processing_time_ms:.1f}ms")
    print(f"    Spans detected: {len(result.spans)}")
    print(f"    Tokens created: {len(result.tokens_created)}")
    
    print("\n    Detected entities:")
    for s in result.spans:
        print(f"      [{s.start:3d}:{s.end:3d}] {s.entity_type:15} {s.confidence:.2f} (tier {s.tier.value}) \"{s.text}\"")
    
    print(f"\n    Redacted text:\n{result.redacted}")
    
    # Restore
    print("\n[3] Testing restoration...")
    
    # Safe Harbor mode
    restored_sh = cr.restore(result.redacted, mode=PrivacyMode.SAFE_HARBOR)
    print(f"    Safe Harbor mode:\n{restored_sh.restored}")
    
    # Research mode (full PHI)
    restored_full = cr.restore(result.redacted, mode=PrivacyMode.RESEARCH)
    print(f"\n    Research mode:\n{restored_full.restored}")
    
    # Verify audit chain
    print("\n[4] Verifying audit chain...")
    valid, errors = cr.verify_audit_chain()
    print(f"    Chain valid: {valid}")
    if errors:
        for e in errors:
            print(f"    Error: {e}")
    
    # Token summary
    print("\n[5] Token summary:")
    for t in cr.get_tokens():
        print(f"    {t['token']:20} -> {t['type']:15} (safe: {t.get('safe_harbor', 'N/A')})")
    
    # Cleanup
    cr.close()
    
    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    test_pipeline()
