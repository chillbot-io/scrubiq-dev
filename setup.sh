#!/bin/bash
# Chief Resident - Development Setup
# Run: chmod +x setup.sh && ./setup.sh

set -e  # Exit on error

echo "=== Chief Resident Setup ==="
echo ""

# Detect OS
if [[ "$OSTYPE" == "linux-gnu"* ]] || grep -q Microsoft /proc/version 2>/dev/null; then
    echo "[1/4] Installing system dependencies (requires sudo)..."
    sudo apt update
    sudo apt install -y libsqlcipher-dev python3-venv
    echo "✓ System dependencies installed"
elif [[ "$OSTYPE" == "darwin"* ]]; then
    echo "[1/4] Installing system dependencies via Homebrew..."
    brew install sqlcipher
    echo "✓ System dependencies installed"
else
    echo "[1/4] Skipping system deps (Windows without WSL)"
    echo "  Note: SQLCipher may not work natively on Windows"
fi

echo ""
echo "[2/4] Creating Python virtual environment..."
cd "$(dirname "$0")"
python3 -m venv venv
source venv/bin/activate
echo "✓ Virtual environment created"

echo ""
echo "[3/4] Installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt
echo "✓ Python dependencies installed"

echo ""
echo "[4/4] Verifying installation..."
python3 -c "import sqlcipher3; print('✓ SQLCipher OK')"
python3 -c "import onnxruntime; print('✓ ONNX Runtime OK')"
python3 -c "import transformers; print('✓ Transformers OK')"
python3 -c "import fastapi; print('✓ FastAPI OK')"
python3 -c "from chief_resident.core import ChiefResident; print('✓ Chief Resident OK')"

echo ""
echo "=== Setup Complete ==="
echo ""
echo "To start:"
echo "  source venv/bin/activate"
echo "  python3 -m uvicorn chief_resident.api.app:app --host 127.0.0.1 --port 8741"
echo ""
echo "Don't forget to create .env with your API keys:"
echo "  OPENAI_API_KEY=sk-..."
echo "  ANTHROPIC_API_KEY=sk-ant-..."
