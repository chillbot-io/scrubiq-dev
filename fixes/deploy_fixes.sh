#!/bin/bash
# Deploy all security fixes for Chief Resident
# Run from project root: bash deploy_fixes.sh

set -e

echo "Deploying security fixes..."

# Critical fixes (#1-3)
echo "  → validators.py (magic byte validation)"
cp fixes/validators.py chief_resident/files/validators.py

echo "  → tokens.py (race condition fix)"
cp fixes/tokens.py chief_resident/storage/tokens.py

echo "  → database.py (SQLCipher production enforcement)"
cp fixes/database.py chief_resident/storage/database.py

# Medium fixes (#4-7)
echo "  → rate_limiter.py (persistent rate limiting)"
cp fixes/rate_limiter.py chief_resident/rate_limiter.py

echo "  → logging_utils.py (DEBUG_PHI blocked in prod)"
cp fixes/logging_utils.py chief_resident/logging_utils.py

echo "  → pin.py (UTC datetime)"
cp fixes/pin.py chief_resident/auth/pin.py

echo "  → app.py (rate limiter init + exception handler fix)"
cp fixes/app.py chief_resident/api/app.py

echo "  → routes.py (persistent rate limiting + magic byte integration)"
cp fixes/routes.py chief_resident/api/routes.py

echo ""
echo "✅ All fixes deployed!"
echo ""
echo "Run tests:"
echo "  python fixes/test_magic_byte_validation.py"
echo "  python fixes/test_medium_fixes.py"
echo "  pytest tests/ -v"
