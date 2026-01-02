#!/bin/bash
# Chief Resident Hardening Test Runner
#
# Run before any release to validate production readiness.
# Expected runtime: 5-15 minutes
#
# Usage:
#   ./run_hardening.sh              # Full hardening suite
#   ./run_hardening.sh security     # Security only
#   ./run_hardening.sh chaos        # Chaos/resilience only
#   ./run_hardening.sh performance  # Performance only
#   ./run_hardening.sh quick        # Fast subset for dev

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

echo -e "${CYAN}"
echo "╔════════════════════════════════════════════════════════════╗"
echo "║         CHIEF RESIDENT HARDENING TEST SUITE                ║"
echo "║                                                            ║"
echo "║  These tests must pass before release.                     ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo -e "${NC}"

case "${1:-all}" in
    security)
        echo -e "${YELLOW}Running security hardening tests...${NC}"
        pytest test_hardening.py -m security_hardening -v --tb=short
        ;;
    chaos)
        echo -e "${YELLOW}Running chaos/resilience tests...${NC}"
        pytest test_hardening.py -m chaos -v --tb=short
        ;;
    performance)
        echo -e "${YELLOW}Running performance benchmarks...${NC}"
        pytest test_hardening.py -m performance -v --tb=short -s
        ;;
    quick)
        echo -e "${YELLOW}Running quick hardening subset...${NC}"
        # Just the fast security tests, skip fuzzing and stress tests
        pytest test_hardening.py -m security_hardening -v --tb=short \
            -k "not fuzzing and not stress" --timeout=60
        ;;
    all)
        echo -e "${YELLOW}Running FULL hardening suite...${NC}"
        echo "This will take 5-15 minutes."
        echo ""
        
        # Run in order of importance
        echo -e "\n${CYAN}[1/3] Security Hardening Tests${NC}"
        pytest test_hardening.py -m security_hardening -v --tb=short || FAILED=1
        
        echo -e "\n${CYAN}[2/3] Chaos/Resilience Tests${NC}"
        pytest test_hardening.py -m chaos -v --tb=short || FAILED=1
        
        echo -e "\n${CYAN}[3/3] Performance Tests${NC}"
        pytest test_hardening.py -m performance -v --tb=short -s || FAILED=1
        
        if [ -n "$FAILED" ]; then
            echo -e "\n${RED}╔════════════════════════════════════════════════════════════╗"
            echo "║  ❌ HARDENING TESTS FAILED - DO NOT RELEASE                 ║"
            echo -e "╚════════════════════════════════════════════════════════════╝${NC}"
            exit 1
        fi
        ;;
    *)
        echo "Usage: $0 {all|security|chaos|performance|quick}"
        echo ""
        echo "  all         - Full hardening suite (5-15 min)"
        echo "  security    - Injection, auth, token security"
        echo "  chaos       - Concurrent access, failure recovery"
        echo "  performance - Latency, throughput, memory"
        echo "  quick       - Fast security subset for dev"
        exit 1
        ;;
esac

echo -e "\n${GREEN}╔════════════════════════════════════════════════════════════╗"
echo "║  ✅ HARDENING TESTS PASSED - OK TO RELEASE                  ║"
echo -e "╚════════════════════════════════════════════════════════════╝${NC}"
