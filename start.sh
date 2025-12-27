#!/bin/bash
# Chief Resident Startup Script
# Usage: ./start.sh [--dev]
#   --dev  : Run in development mode (frontend on Vite dev server)
#   (default): Run in production mode (FastAPI serves everything)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}Chief Resident${NC} - Healthcare AI Privacy Infrastructure"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}Error: Python 3 is required but not installed.${NC}"
    exit 1
fi

PYTHON_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1,2)
echo -e "Python: ${GREEN}$PYTHON_VERSION${NC}"

# Check for virtual environment
if [ -d "venv" ]; then
    source venv/bin/activate
    echo -e "Virtual env: ${GREEN}activated${NC}"
elif [ -d ".venv" ]; then
    source .venv/bin/activate
    echo -e "Virtual env: ${GREEN}activated${NC}"
else
    echo -e "${YELLOW}Warning: No virtual environment found. Using system Python.${NC}"
fi

# Check required packages
if ! python3 -c "import fastapi" 2>/dev/null; then
    echo -e "${RED}Error: FastAPI not installed. Run: pip install -r requirements.txt${NC}"
    exit 1
fi

# Check for .env file
if [ ! -f ".env" ]; then
    if [ -f ".env.example" ]; then
        echo -e "${YELLOW}Warning: No .env file found. Copy .env.example to .env and add your API key.${NC}"
    fi
fi

# Check for ANTHROPIC_API_KEY
if [ -z "$ANTHROPIC_API_KEY" ]; then
    if [ -f ".env" ]; then
        export $(grep -v '^#' .env | xargs)
    fi
    if [ -z "$ANTHROPIC_API_KEY" ]; then
        echo -e "${YELLOW}Warning: ANTHROPIC_API_KEY not set. LLM features will be disabled.${NC}"
    fi
fi

# Development or Production mode
if [ "$1" == "--dev" ]; then
    echo ""
    echo -e "${YELLOW}Starting in DEVELOPMENT mode...${NC}"
    echo "Backend: http://127.0.0.1:8741"
    echo "Frontend: http://localhost:5173 (Vite dev server)"
    echo ""
    echo -e "${YELLOW}Run 'cd ui && npm run dev' in another terminal for frontend.${NC}"
    echo ""
    
    # Start backend only
    python3 -m uvicorn chief_resident.api.app:app --host 127.0.0.1 --port 8741 --reload
else
    # Production mode - check for built frontend
    if [ ! -d "ui/dist" ]; then
        echo ""
        echo -e "${YELLOW}Building frontend...${NC}"
        
        # Check for npm
        if ! command -v npm &> /dev/null; then
            echo -e "${RED}Error: npm is required to build frontend.${NC}"
            echo "Install Node.js or run with --dev flag to use Vite dev server."
            exit 1
        fi
        
        cd ui
        npm install
        npm run build
        cd ..
        
        echo -e "${GREEN}Frontend built successfully.${NC}"
    fi
    
    echo ""
    echo -e "${GREEN}Starting in PRODUCTION mode...${NC}"
    echo "Application: http://127.0.0.1:8741"
    echo ""
    
    # Open browser (platform-specific)
    sleep 2 && {
        if command -v xdg-open &> /dev/null; then
            xdg-open "http://127.0.0.1:8741" 2>/dev/null &
        elif command -v open &> /dev/null; then
            open "http://127.0.0.1:8741" 2>/dev/null &
        elif command -v start &> /dev/null; then
            start "http://127.0.0.1:8741" 2>/dev/null &
        fi
    } &
    
    # Start backend (serves both API and static files)
    python3 -m uvicorn chief_resident.api.app:app --host 127.0.0.1 --port 8741
fi
