#!/bin/bash
# Chief Resident CI Test Runner
# 
# Usage:
#   ./ci_test.sh              # Full CI suite (blocking tests)
#   ./ci_test.sh quick        # Fast smoke test
#   ./ci_test.sh security     # Security only
#   ./ci_test.sh all          # Everything including non-blocking

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

case "${1:-ci}" in
    quick)
        echo -e "${YELLOW}Running quick smoke test...${NC}"
        pytest test_chief_resident.py -m "unit" -x -q --tb=line
        ;;
    security)
        echo -e "${YELLOW}Running security tests...${NC}"
        pytest test_chief_resident.py -m "security" -v --tb=short
        ;;
    recall)
        echo -e "${YELLOW}Running recall tests...${NC}"
        pytest test_chief_resident.py -m "recall" -v --tb=short
        ;;
    roundtrip)
        echo -e "${YELLOW}Running roundtrip tests...${NC}"
        pytest test_chief_resident.py -m "roundtrip" -v --tb=short
        ;;
    ci)
        echo -e "${YELLOW}Running CI suite (blocking tests)...${NC}"
        pytest test_chief_resident.py -m "security or recall or roundtrip or unit" -v --tb=short
        ;;
    all)
        echo -e "${YELLOW}Running ALL tests...${NC}"
        pytest test_chief_resident.py -v --tb=short
        ;;
    *)
        echo "Usage: $0 {quick|security|recall|roundtrip|ci|all}"
        exit 1
        ;;
esac

echo -e "${GREEN}Tests passed!${NC}"
