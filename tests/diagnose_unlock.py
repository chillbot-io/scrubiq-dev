#!/usr/bin/env python3
"""
Diagnose slow unlock - run this to find where time is spent.

Usage:
    python diagnose_unlock.py
"""

import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

def main():
    print("=" * 60)
    print("UNLOCK TIMING DIAGNOSTICS")
    print("=" * 60)
    print()
    
    print("1. Timing imports...")
    start = time.time()
    from chief_resident.config import Config
    from chief_resident.storage.database import Database
    from chief_resident.crypto.kdf import derive_key, SCRYPT_N_MAX, SCRYPT_N_LEGACY
    print(f"   Imports: {time.time() - start:.2f}s")
    
    print("\n2. Checking database...")
    config = Config()
    print(f"   DB path: {config.db_path}")
    print(f"   DB exists: {config.db_path.exists()}")
    
    db = Database(config.db_path)
    db.open()
    
    print("\n3. Checking stored KDF parameters...")
    stored_n = db.get_stored_scrypt_n()
    print(f"   Stored scrypt_n: {stored_n}")
    
    if stored_n is None:
        print("   🔴 No scrypt_n stored - will use legacy slow value!")
        print(f"   Legacy n: {SCRYPT_N_LEGACY} (SLOW - ~15s)")
    elif stored_n > SCRYPT_N_MAX:
        print(f"   🔴 Stored n ({stored_n}) > max ({SCRYPT_N_MAX}) - SLOW")
    else:
        print(f"   ✓ Fast params (n <= {SCRYPT_N_MAX})")
    
    print("\n4. Loading stored keys...")
    stored = db.load_keys()
    if stored:
        salt, encrypted_dek, stored_n_from_load = stored
        effective_n = stored_n_from_load if stored_n_from_load else SCRYPT_N_LEGACY
        print(f"   EFFECTIVE scrypt_n: {effective_n}")
        
        print("\n5. Timing KDF derivation...")
        pin = input("   Enter PIN: ")
        
        print(f"\n   Deriving key with n={effective_n}...")
        start = time.time()
        derive_key(pin, salt=salt, memory_mb=config.scrypt_memory_mb, scrypt_n=effective_n)
        elapsed = time.time() - start
        print(f"   KDF took: {elapsed:.2f}s")
        
        if elapsed > 2:
            print(f"\n   🔴 SLOW! Delete {config.db_path} and start fresh.")
    else:
        print("   No keys stored (new vault - will be fast)")
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
