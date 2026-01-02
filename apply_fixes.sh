#!/bin/bash
# Chief Resident v2.8.0 - Apply Fixes Script
# Run from project root: ./apply_fixes.sh

set -e

echo "=== Chief Resident v2.8.0 Fixes ==="
echo ""

# Check we're in the right directory
if [ ! -f "pyproject.toml" ] || [ ! -d "chief_resident" ]; then
    echo "ERROR: Run this script from the project root (where pyproject.toml is)"
    exit 1
fi

echo "1. Deleting duplicate/dead files..."
rm -f chief_resident/pipeline_coref.py
rm -f chief_resident/pipeline_tokenizer.py
rm -f chief_resident/storage_tokens.py
rm -f chief_resident/diagnose_entity_tracking.py
rm -f chief_resident/canary.py
echo "   ✓ Deleted 5 files"

echo ""
echo "2. Installing new dependencies..."
pip install pyahocorasick intervaltree --quiet
echo "   ✓ Installed pyahocorasick, intervaltree"

echo ""
echo "3. Patching core.py (moving hashlib import)..."
# Add hashlib to top imports if not already there
if ! grep -q "^import hashlib" chief_resident/core.py; then
    sed -i 's/^import logging/import hashlib\nimport logging/' chief_resident/core.py
fi
# Remove the inline import
sed -i '/^        import hashlib$/d' chief_resident/core.py
echo "   ✓ Patched core.py"

echo ""
echo "=== Manual Steps Required ==="
echo ""
echo "Copy these files from the fixes package:"
echo "  - requirements.txt"
echo "  - pyproject.toml"
echo "  - chief_resident/detectors/dictionaries.py"
echo "  - chief_resident/pipeline/merger.py"
echo "  - tests/test_hardening.py"
echo ""
echo "Then run: pytest tests/test_hardening.py -v"
echo ""
echo "Done!"
