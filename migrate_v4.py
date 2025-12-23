#!/usr/bin/env python3
"""
One-time migration script: v3 → v4
Adds spans_json column to messages table.

Run once:
    python migrate_v4.py

Or with custom path:
    python migrate_v4.py /path/to/vault.db
"""

import sqlite3
import sys
from pathlib import Path


def get_default_db_path() -> Path:
    """Get default vault.db location."""
    return Path.home() / ".chief_resident" / "vault.db"


def migrate(db_path: Path) -> None:
    """Run the v3 → v4 migration."""
    
    if not db_path.exists():
        print(f"❌ Database not found: {db_path}")
        sys.exit(1)
    
    print(f"📂 Database: {db_path}")
    
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    # Check current version
    cursor.execute("SELECT version FROM schema_version")
    row = cursor.fetchone()
    current_version = row["version"] if row else 0
    
    print(f"📊 Current schema version: {current_version}")
    
    if current_version >= 4:
        print("✅ Already at v4 or higher. Nothing to do.")
        conn.close()
        return
    
    # Check if column already exists (partial migration)
    cursor.execute("PRAGMA table_info(messages)")
    columns = [col["name"] for col in cursor.fetchall()]
    
    if "spans_json" in columns:
        print("✅ spans_json column already exists.")
        # Just update version number
        cursor.execute("UPDATE schema_version SET version = 4")
        conn.commit()
        print("✅ Updated schema version to 4.")
        conn.close()
        return
    
    # Run migration
    print("🔄 Adding spans_json column to messages table...")
    cursor.execute("ALTER TABLE messages ADD COLUMN spans_json TEXT")
    cursor.execute("UPDATE schema_version SET version = 4")
    conn.commit()
    
    print("✅ Migration complete. Schema is now v4.")
    
    # Verify
    cursor.execute("PRAGMA table_info(messages)")
    columns = [col["name"] for col in cursor.fetchall()]
    print(f"📋 Messages columns: {', '.join(columns)}")
    
    conn.close()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        db_path = Path(sys.argv[1])
    else:
        db_path = get_default_db_path()
    
    migrate(db_path)
