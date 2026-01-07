#!/bin/bash
# sync_to_lambda.sh - Run from local machine to sync code to Lambda
# Usage: ./sync_to_lambda.sh [setup|sync|test|ssh]

LAMBDA_HOST="ubuntu@132.145.129.134"
LAMBDA_DIR="~/chief_resident"
LOCAL_DIR="/mnt/d/chief_resident"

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
    ssh -T "$LAMBDA_HOST" "cd $LAMBDA_DIR && pytest $TEST_ARGS -v --tb=short"
}

open_ssh() {
    echo -e "${YELLOW}Connecting to Lambda...${NC}"
    ssh "$LAMBDA_HOST" -t "cd $LAMBDA_DIR && bash"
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
