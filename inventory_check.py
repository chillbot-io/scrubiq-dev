#!/usr/bin/env python3
"""
Chief Resident File Inventory Check

Compares two directory trees and reports:
- Files that differ (hash mismatch)
- Files missing from target
- Files extra in target (not in source)

Usage:
    python inventory_check.py /path/to/source /path/to/target
    
Example:
    python inventory_check.py ./claude_copy ./your_install
"""

import sys
import hashlib
from pathlib import Path
from typing import Dict, Set, Tuple

# Files/dirs to skip
SKIP_DIRS = {'__pycache__', '.git', 'node_modules', '.venv', 'venv', '.pytest_cache', 'dist', 'build'}
SKIP_FILES = {'.DS_Store', '*.pyc', '*.pyo'}


def hash_file(path: Path) -> str:
    """Compute SHA256 hash of file."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()[:16]  # Short hash for readability


def collect_files(root: Path, extensions: Set[str] = {'.py'}) -> Dict[str, Tuple[Path, str]]:
    """
    Collect files with their relative paths and hashes.
    
    Returns: {relative_path: (absolute_path, hash)}
    """
    files = {}
    
    for path in root.rglob('*'):
        # Skip directories in skip list
        if any(skip in path.parts for skip in SKIP_DIRS):
            continue
        
        # Only files with matching extensions
        if path.is_file() and path.suffix in extensions:
            rel_path = str(path.relative_to(root))
            files[rel_path] = (path, hash_file(path))
    
    return files


def compare_trees(source_root: Path, target_root: Path, extensions: Set[str] = {'.py'}):
    """Compare two directory trees."""
    
    print(f"\n{'='*60}")
    print(f"SOURCE: {source_root}")
    print(f"TARGET: {target_root}")
    print(f"{'='*60}\n")
    
    # Collect files
    print("Scanning source...")
    source_files = collect_files(source_root, extensions)
    print(f"  Found {len(source_files)} files")
    
    print("Scanning target...")
    target_files = collect_files(target_root, extensions)
    print(f"  Found {len(target_files)} files\n")
    
    # Compare
    source_keys = set(source_files.keys())
    target_keys = set(target_files.keys())
    
    missing = source_keys - target_keys
    extra = target_keys - source_keys
    common = source_keys & target_keys
    
    # Check for differences in common files
    different = []
    same = []
    for rel_path in sorted(common):
        source_hash = source_files[rel_path][1]
        target_hash = target_files[rel_path][1]
        if source_hash != target_hash:
            different.append((rel_path, source_hash, target_hash))
        else:
            same.append(rel_path)
    
    # Report
    print(f"{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"  ✓ Identical:  {len(same)}")
    print(f"  ✗ Different:  {len(different)}")
    print(f"  - Missing:    {len(missing)} (in source, not in target)")
    print(f"  + Extra:      {len(extra)} (in target, not in source)")
    
    if different:
        print(f"\n{'='*60}")
        print("FILES THAT DIFFER (need sync)")
        print(f"{'='*60}")
        for rel_path, src_hash, tgt_hash in different:
            print(f"  {rel_path}")
            print(f"    source: {src_hash}  target: {tgt_hash}")
    
    if missing:
        print(f"\n{'='*60}")
        print("MISSING FROM TARGET")
        print(f"{'='*60}")
        for rel_path in sorted(missing):
            print(f"  {rel_path}")
    
    if extra:
        print(f"\n{'='*60}")
        print("EXTRA IN TARGET (not in source)")
        print(f"{'='*60}")
        for rel_path in sorted(extra):
            print(f"  {rel_path}")
    
    if same and len(same) <= 20:
        print(f"\n{'='*60}")
        print("IDENTICAL FILES")
        print(f"{'='*60}")
        for rel_path in sorted(same):
            print(f"  ✓ {rel_path}")
    
    # Return counts for automation
    return {
        'same': len(same),
        'different': len(different),
        'missing': len(missing),
        'extra': len(extra),
        'different_files': [d[0] for d in different],
        'missing_files': list(missing),
    }


def main():
    if len(sys.argv) < 3:
        # Default paths for Chief Resident
        print("Usage: python inventory_check.py <source_dir> <target_dir>")
        print("\nNo paths provided. Using defaults for local test...")
        source = Path("/home/claude/chief-resident-main/chief_resident")
        target = Path("/mnt/d/chief_resident/chief_resident")
    else:
        source = Path(sys.argv[1])
        target = Path(sys.argv[2])
    
    if not source.exists():
        print(f"ERROR: Source not found: {source}")
        sys.exit(1)
    
    if not target.exists():
        print(f"ERROR: Target not found: {target}")
        sys.exit(1)
    
    results = compare_trees(source, target)
    
    # Exit code: 0 if all same, 1 if differences
    if results['different'] or results['missing']:
        print(f"\n⚠️  ACTION NEEDED: {results['different']} files differ, {results['missing']} missing")
        sys.exit(1)
    else:
        print(f"\n✓ All {results['same']} files are in sync!")
        sys.exit(0)


if __name__ == "__main__":
    main()
