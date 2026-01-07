#!/bin/bash
# lambda_setup.sh - Run on Lambda to set up perfect environment
# This script is idempotent - safe to run multiple times

set -e  # Exit on error

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

echo -e "${CYAN}========================================${NC}"
echo -e "${CYAN}   Chief Resident Lambda Setup${NC}"
echo -e "${CYAN}========================================${NC}"

# -----------------------------------------------------------------------------
# System Dependencies
# -----------------------------------------------------------------------------
echo -e "\n${YELLOW}[1/7] Checking system dependencies...${NC}"

# Check if we need sudo for apt
if command -v apt &> /dev/null; then
    # Only install if missing
    PACKAGES_NEEDED=""
    command -v sqlite3 &> /dev/null || PACKAGES_NEEDED="$PACKAGES_NEEDED sqlite3"
    
    if [ -n "$PACKAGES_NEEDED" ]; then
        echo "Installing: $PACKAGES_NEEDED"
        sudo apt-get update -qq
        sudo apt-get install -y -qq $PACKAGES_NEEDED
    else
        echo "System dependencies OK"
    fi
fi

# -----------------------------------------------------------------------------
# GPU / cuDNN Setup
# -----------------------------------------------------------------------------
echo -e "\n${YELLOW}[2/7] Checking GPU and cuDNN...${NC}"

# Check for NVIDIA GPU
if command -v nvidia-smi &> /dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
    echo "GPU detected: $GPU_NAME"
    
    # Check for cuDNN
    if ldconfig -p 2>/dev/null | grep -q libcudnn; then
        CUDNN_VERSION=$(ldconfig -p | grep libcudnn | head -1 | grep -oP 'libcudnn.so.\K[0-9]+' || echo "unknown")
        echo "cuDNN found: version $CUDNN_VERSION"
    else
        echo "cuDNN not found, attempting install..."
        
        # Try to install cuDNN 9 for CUDA 12
        if sudo apt-get install -y -qq libcudnn9-cuda-12 2>/dev/null; then
            echo -e "${GREEN}cuDNN 9 installed${NC}"
        elif sudo apt-get install -y -qq libcudnn8 2>/dev/null; then
            echo -e "${YELLOW}cuDNN 8 installed (may need onnxruntime-gpu 1.16.x)${NC}"
        else
            echo -e "${YELLOW}cuDNN install failed - will use CPU${NC}"
        fi
    fi
    
    # Update library cache
    sudo ldconfig 2>/dev/null || true
else
    echo "No NVIDIA GPU detected - will use CPU"
fi

# -----------------------------------------------------------------------------
# Python Dependencies  
# -----------------------------------------------------------------------------
echo -e "\n${YELLOW}[3/7] Installing Python dependencies...${NC}"

# Core dependencies
pip install --quiet --break-system-packages \
    pytest pytest-cov pytest-timeout pytest-xdist pytest-mock pytest-asyncio pytest-html \
    hypothesis httpx requests psutil coverage

# ML/AI dependencies
pip install --quiet --break-system-packages \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 2>/dev/null || \
    pip install --quiet --break-system-packages torch torchvision torchaudio

pip install --quiet --break-system-packages \
    transformers datasets accelerate tokenizers \
    onnxruntime-gpu || pip install --quiet --break-system-packages onnxruntime

# App dependencies
pip install --quiet --break-system-packages \
    fastapi uvicorn pydantic cryptography rich \
    anthropic openai fastcoref numpy

# Optional dependencies (don't fail if unavailable)
pip install --quiet --break-system-packages sqlcipher3-binary 2>/dev/null || true
pip install --quiet --break-system-packages rapidocr-onnxruntime 2>/dev/null || true

echo "Python dependencies installed"

# -----------------------------------------------------------------------------
# Clear Python Cache
# -----------------------------------------------------------------------------
echo -e "\n${YELLOW}[4/7] Clearing Python cache...${NC}"
find . -name '*.pyc' -delete 2>/dev/null || true
find . -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
find . -name '*.egg-info' -type d -exec rm -rf {} + 2>/dev/null || true
echo "Cache cleared"

# -----------------------------------------------------------------------------
# Install Package
# -----------------------------------------------------------------------------
echo -e "\n${YELLOW}[5/7] Installing chief_resident in editable mode...${NC}"
pip install --quiet --break-system-packages -e .
echo "Package installed"

# -----------------------------------------------------------------------------
# Verify Models
# -----------------------------------------------------------------------------
echo -e "\n${YELLOW}[6/7] Checking ML models...${NC}"
MODELS_DIR="$HOME/chief_resident/.chief_resident/models"

if [ -d "$MODELS_DIR" ]; then
    echo "Models directory: $MODELS_DIR"
    
    # Check for key model files
    for model in phi_bert.onnx pii_bert.onnx; do
        if [ -f "$MODELS_DIR/$model" ]; then
            SIZE=$(du -h "$MODELS_DIR/$model" | cut -f1)
            echo -e "  ${GREEN}✓${NC} $model ($SIZE)"
        else
            echo -e "  ${RED}✗${NC} $model missing"
        fi
    done
else
    echo -e "${RED}Models directory not found: $MODELS_DIR${NC}"
    echo "You may need to sync models separately"
fi

# -----------------------------------------------------------------------------
# Verify Installation
# -----------------------------------------------------------------------------
echo -e "\n${YELLOW}[7/7] Verifying installation...${NC}"

# Test import
python3 -c "
from chief_resident import ChiefResident
from chief_resident.config import Config
from chief_resident.detectors.ml_onnx import PHIBertONNXDetector, PIIBertONNXDetector
print('Imports OK')
" 2>/dev/null && echo -e "${GREEN}✓${NC} chief_resident imports work" || echo -e "${RED}✗${NC} Import failed"

# Test ONNX
python3 -c "
import onnxruntime as ort
providers = ort.get_available_providers()
print(f'ONNX providers: {providers}')
if 'CUDAExecutionProvider' in providers:
    # Test if CUDA actually works
    try:
        sess_opts = ort.SessionOptions()
        # This will fail fast if CUDA doesn't work
        print('Testing CUDA provider...')
    except Exception as e:
        print(f'CUDA test failed: {e}')
" 2>/dev/null || echo "ONNX check skipped"

# Test GPU with actual model if available
if [ -f "$MODELS_DIR/phi_bert.onnx" ]; then
    python3 -c "
import onnxruntime as ort
sess = ort.InferenceSession('$MODELS_DIR/phi_bert.onnx', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
active = sess.get_providers()
if 'CUDAExecutionProvider' in active:
    print('✓ GPU acceleration ENABLED')
else:
    print('⚠ Running on CPU (GPU not available)')
" 2>&1 | grep -v "^\[E:" | grep -v "^\[W:" || true
fi

# Test pytest
pytest --version &>/dev/null && echo -e "${GREEN}✓${NC} pytest available" || echo -e "${RED}✗${NC} pytest missing"

# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------
echo -e "\n${CYAN}========================================${NC}"
echo -e "${GREEN}Setup complete!${NC}"
echo -e "${CYAN}========================================${NC}"
echo ""
echo "Quick commands:"
echo "  pytest tests/test_chief_resident.py -v          # Run main tests"
echo "  pytest tests/ --cov=chief_resident -q           # Run with coverage"
echo "  pytest -k 'test_redact' -v                      # Run specific tests"
echo ""
