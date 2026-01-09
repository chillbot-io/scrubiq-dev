#!/bin/bash
# sync_to_lambda.sh - Run from local machine to sync code to Lambda
# Usage: ./sync_to_lambda.sh [setup|sync|test|ssh]
#
# Configuration via environment variables:
#   LAMBDA_HOST - SSH host (default: ubuntu@129.159.107.44)
#   LAMBDA_DIR  - Remote directory (default: ~/chief-resident)
#   LOCAL_DIR   - Local directory (default: auto-detect from script location)

# Auto-detect local directory (script is in scripts/, go up one level)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_LOCAL_DIR="$(dirname "$SCRIPT_DIR")"

# Allow override via environment variables
LAMBDA_HOST="${LAMBDA_HOST:-ubuntu@129.159.107.44}"
LAMBDA_DIR="${LAMBDA_DIR:-~/chief-resident}"
LOCAL_DIR="${LOCAL_DIR:-$DEFAULT_LOCAL_DIR}"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

sync_code() {
    echo -e "${YELLOW}Syncing code to Lambda...${NC}"
    rsync -avz --progress -e "ssh -T" \
        --exclude='__pycache__' \
        --exclude='.git' \
        --exclude='ui/node_modules' \
        --exclude='venv' \
        --exclude='.venv' \
        --exclude='*.bin' \
        --exclude='*.pt' \
        --exclude='*.pth' \
        --exclude='*.safetensors' \
        --exclude='*.jpg' \
        --exclude='*.png' \
        --exclude='docs' \
        --exclude='htmlcov' \
        --exclude='.coverage' \
        --exclude='*.egg-info' \
        "$LOCAL_DIR/" "$LAMBDA_HOST:$LAMBDA_DIR/"
    echo -e "${GREEN}Sync complete!${NC}"
}

run_setup() {
    echo -e "${YELLOW}Running setup on Lambda...${NC}"
    ssh -T "$LAMBDA_HOST" "cd $LAMBDA_DIR && bash scripts/lambda_setup.sh"
}

run_tests() {
    echo -e "${YELLOW}Running tests on Lambda...${NC}"
    shift  # Remove 'test' from args
    TEST_ARGS="${@:-tests/}"
    # Activate venv and use python -m pytest for proper module resolution
    ssh -T "$LAMBDA_HOST" "cd $LAMBDA_DIR && source venv/bin/activate && python -m pytest $TEST_ARGS -v --tb=short"
}

open_ssh() {
    echo -e "${YELLOW}Connecting to Lambda...${NC}"
    # Activate venv automatically when opening SSH session
    ssh "$LAMBDA_HOST" -t "cd $LAMBDA_DIR && source venv/bin/activate 2>/dev/null; bash"
}

case "${1:-sync}" in
    setup)
        sync_code
        run_setup
        ;;
    sync)
        sync_code
        ;;
    test)
        sync_code
        run_tests "$@"
        ;;
    ssh)
        open_ssh
        ;;
    full)
        sync_code
        run_setup
        run_tests "$@"
        ;;
    *)
        echo "Usage: $0 [setup|sync|test|ssh|full]"
        echo ""
        echo "Commands:"
        echo "  setup  - Sync code and run environment setup"
        echo "  sync   - Just sync code (default)"
        echo "  test   - Sync and run tests (pass pytest args after)"
        echo "  ssh    - Open SSH session to Lambda"
        echo "  full   - Sync, setup, and test"
        echo ""
        echo "Examples:"
        echo "  $0 sync"
        echo "  $0 test tests/test_chief_resident.py -v"
        echo "  $0 test -k 'test_redact' --tb=short"
        ;;
esac
