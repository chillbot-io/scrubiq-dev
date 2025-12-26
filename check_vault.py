#!/usr/bin/env python3
"""Check vault status and optionally reset it for fast unlocks.

Run from the chief-resident-main directory:
    python check_vault.py
    python check_vault.py --reset
"""

import argparse
import sys
import time
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description='Check or reset Chief Resident vault')
    parser.add_argument('--reset', action='store_true', help='Delete existing vault for fresh start')
    args = parser.parse_args()
    
    # Find the vault
    config_dir = Path.home() / ".chief_resident"
    db_path = config_dir / "chief_resident.db"
    
    print("=" * 60)
    print("CHIEF RESIDENT VAULT DIAGNOSTICS")
    print("=" * 60)
    print()
    print(f"Vault location: {db_path}")
    print()
    
    if not db_path.exists():
        print("✓ No vault exists - will create fresh with fast KDF on first unlock")
        return
    
    if args.reset:
        print("Resetting vault...")
        db_path.unlink()
        print("✓ Vault deleted. Next unlock will create fresh vault with fast KDF.")
        print()
        print("NOTE: This deletes all stored data. PIN will be set on next unlock.")
        return
    
    # Check vault parameters
    print("Checking vault parameters...")
    
    try:
        import sqlite3
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        
        # Check for scrypt_n in metadata
        cursor.execute("SELECT value FROM metadata WHERE key = 'scrypt_n'")
        row = cursor.fetchone()
        
        if row:
            scrypt_n = int(row[0])
            if scrypt_n > 32768:
                print(f"⚠️  Vault has LEGACY slow KDF (scrypt_n={scrypt_n})")
                print("   First unlock will take ~15s, then it auto-upgrades.")
                print()
                print("   Options:")
                print("   1. Do one slow unlock to trigger auto-upgrade")
                print("   2. Run: python check_vault.py --reset")
            else:
                print(f"✓ Vault has FAST KDF (scrypt_n={scrypt_n})")
                print("   Unlocks should take <1s")
        else:
            print("⚠️  Vault has NO scrypt_n stored (very old format)")
            print("   Will assume legacy params. Consider reset.")
        
        conn.close()
        
    except Exception as e:
        print(f"Error reading vault: {e}")
        print("Vault may be corrupted or encrypted. Consider reset.")
    
    print()
    print("To reset: python check_vault.py --reset")


if __name__ == '__main__':
    main()
