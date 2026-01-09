#!/bin/bash
# lambda_setup.sh - Run on Lambda to set up perfect environment
# This script is idempotent - safe to run multiple times
#
# Usage: ./scripts/lambda_setup.sh [--no-venv] [--cpu-only]
#
# Run from the repo root: ~/chief-resident/

set -e  # Exit on error

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

# Parse args
USE_VENV=true
GPU_MODE=false  # Default to CPU - faster for single requests, no cuDNN hassle
for arg in "$@"; do
    case $arg in
        --no-venv) USE_VENV=false ;;
        --cpu-only) GPU_MODE=false ;;
        --gpu) GPU_MODE=true ;;  # Opt-in to GPU mode
    esac
done

# Detect repo root (script is in scripts/, so go up one level)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

echo -e "${CYAN}========================================${NC}"
echo -e "${CYAN}   Chief Resident Lambda Setup${NC}"
echo -e "${CYAN}========================================${NC}"
echo -e "Repo root: $REPO_ROOT"
echo -e "GPU mode: $GPU_MODE"
echo -e "Using venv: $USE_VENV"

# -----------------------------------------------------------------------------
# System Dependencies
# -----------------------------------------------------------------------------
echo -e "\n${YELLOW}[1/8] Checking system dependencies...${NC}"

if command -v apt &> /dev/null; then
    PACKAGES_NEEDED=""
    command -v sqlite3 &> /dev/null || PACKAGES_NEEDED="$PACKAGES_NEEDED sqlite3"
    dpkg -s libsqlcipher-dev &>/dev/null || PACKAGES_NEEDED="$PACKAGES_NEEDED libsqlcipher-dev"
    dpkg -s libmagic1 &>/dev/null || PACKAGES_NEEDED="$PACKAGES_NEEDED libmagic1"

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
echo -e "\n${YELLOW}[2/8] Checking GPU and cuDNN...${NC}"

HAS_GPU=false
if [ "$GPU_MODE" = true ] && command -v nvidia-smi &> /dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
    DRIVER_VERSION=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
    echo "GPU detected: $GPU_NAME"
    echo "Driver: $DRIVER_VERSION"
    HAS_GPU=true

    # Check CUDA version from nvcc
    CUDA_MAJOR=""
    if command -v nvcc &> /dev/null; then
        NVCC_VERSION=$(nvcc --version | grep "release" | sed 's/.*release //' | sed 's/,.*//')
        CUDA_MAJOR=$(echo "$NVCC_VERSION" | cut -d. -f1)
        echo "CUDA toolkit: $NVCC_VERSION"
    fi

    # Check for cuDNN 9 specifically - required for onnxruntime-gpu with CUDA 12
    CUDNN_OK=false
    if ldconfig -p 2>/dev/null | grep -q "libcudnn.so.9"; then
        echo -e "${GREEN}cuDNN 9 found${NC}"
        CUDNN_OK=true
    elif ldconfig -p 2>/dev/null | grep -q libcudnn; then
        CUDNN_VERSION=$(ldconfig -p | grep libcudnn | head -1 | grep -oP 'libcudnn.so.\K[0-9]+' || echo "?")
        echo -e "${YELLOW}cuDNN $CUDNN_VERSION found (need v9 for onnxruntime-gpu)${NC}"
    fi

    if [ "$CUDNN_OK" = false ]; then
        echo "Installing cuDNN 9 for CUDA 12..."

        # Add NVIDIA CUDA repo for Ubuntu (needed for cuDNN 9)
        if [ ! -f /etc/apt/sources.list.d/cuda-ubuntu2204-x86_64.list ] && \
           [ ! -f /usr/share/keyrings/cuda-archive-keyring.gpg ]; then
            echo "Adding NVIDIA CUDA repository..."
            wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb -O /tmp/cuda-keyring.deb
            sudo dpkg -i /tmp/cuda-keyring.deb 2>/dev/null || true
            rm -f /tmp/cuda-keyring.deb
            sudo apt-get update -qq
        fi

        # Try to install cuDNN 9 for CUDA 12
        if sudo apt-get install -y -qq libcudnn9-cuda-12 2>/dev/null; then
            echo -e "${GREEN}cuDNN 9 installed from NVIDIA repo${NC}"
            CUDNN_OK=true
        elif sudo apt-get install -y -qq libcudnn9-dev-cuda-12 2>/dev/null; then
            echo -e "${GREEN}cuDNN 9 dev installed${NC}"
            CUDNN_OK=true
        else
            echo -e "${YELLOW}cuDNN 9 not available in repos${NC}"
            echo "Try manually: sudo apt-get install libcudnn9-cuda-12"
        fi
        sudo ldconfig 2>/dev/null || true
    fi
else
    echo "GPU mode disabled or no NVIDIA GPU detected - will use CPU"
fi

# -----------------------------------------------------------------------------
# Virtual Environment Setup
# -----------------------------------------------------------------------------
echo -e "\n${YELLOW}[3/8] Setting up Python virtual environment...${NC}"

VENV_DIR="$REPO_ROOT/venv"
if [ "$USE_VENV" = true ]; then
    if [ ! -d "$VENV_DIR" ]; then
        echo "Creating venv at $VENV_DIR"
        python3 -m venv "$VENV_DIR"
    else
        echo "Using existing venv at $VENV_DIR"
    fi
    source "$VENV_DIR/bin/activate"
    PIP="pip"
else
    PIP="pip install --break-system-packages"
fi

# Upgrade pip
$PIP install --quiet --upgrade pip

# -----------------------------------------------------------------------------
# Python Dependencies
# -----------------------------------------------------------------------------
echo -e "\n${YELLOW}[4/8] Installing Python dependencies...${NC}"

# Install from requirements.txt first (gets most dependencies)
if [ -f "$REPO_ROOT/requirements.txt" ]; then
    echo "Installing from requirements.txt..."
    $PIP install --quiet -r "$REPO_ROOT/requirements.txt" || true
fi

# -----------------------------------------------------------------------------
# ONNX Runtime (GPU vs CPU)
# -----------------------------------------------------------------------------
echo -e "\n${YELLOW}[5/8] Setting up ONNX Runtime...${NC}"

# CRITICAL: Remove any existing onnxruntime to avoid conflicts
$PIP uninstall -y onnxruntime onnxruntime-gpu 2>/dev/null || true

# Clear pip cache to avoid stale packages
$PIP cache purge 2>/dev/null || true

if [ "$HAS_GPU" = true ]; then
    echo "Installing onnxruntime-gpu for CUDA..."
    $PIP install --force-reinstall onnxruntime-gpu
else
    echo "Installing onnxruntime (CPU)..."
    $PIP install --force-reinstall onnxruntime
fi

echo "ONNX Runtime installed"

# -----------------------------------------------------------------------------
# Clear Python Cache
# -----------------------------------------------------------------------------
echo -e "\n${YELLOW}[6/8] Clearing Python cache...${NC}"
find "$REPO_ROOT" -name '*.pyc' -delete 2>/dev/null || true
find "$REPO_ROOT" -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
find "$REPO_ROOT" -name '*.egg-info' -type d -exec rm -rf {} + 2>/dev/null || true
echo "Cache cleared"

# -----------------------------------------------------------------------------
# Install Package
# -----------------------------------------------------------------------------
echo -e "\n${YELLOW}[7/8] Installing chief_resident in editable mode...${NC}"
$PIP install --quiet -e "$REPO_ROOT"
echo "Package installed"

# -----------------------------------------------------------------------------
# Verify Models
# -----------------------------------------------------------------------------
echo -e "\n${YELLOW}[8/8] Checking ML models...${NC}"

# Try multiple possible locations for models
MODELS_DIR=""
for candidate in \
    "$REPO_ROOT/.chief_resident/models" \
    "$HOME/chief-resident/.chief_resident/models" \
    "$HOME/.chief_resident/models"; do
    if [ -d "$candidate" ]; then
        MODELS_DIR="$candidate"
        break
    fi
done

# If models found in repo but not in ~/.chief_resident, symlink it
if [ -n "$MODELS_DIR" ] && [ "$MODELS_DIR" != "$HOME/.chief_resident/models" ]; then
    REPO_CR_DIR="$REPO_ROOT/.chief_resident"
    if [ -d "$REPO_CR_DIR" ] && [ ! -L "$HOME/.chief_resident" ]; then
        echo "Symlinking ~/.chief_resident -> $REPO_CR_DIR"
        rm -rf "$HOME/.chief_resident" 2>/dev/null || true
        ln -sf "$REPO_CR_DIR" "$HOME/.chief_resident"
    fi
fi

if [ -n "$MODELS_DIR" ]; then
    echo "Models directory: $MODELS_DIR"

    # Check for key model files
    MODELS_OK=true
    for model in phi_bert.onnx pii_bert.onnx; do
        if [ -f "$MODELS_DIR/$model" ]; then
            SIZE=$(du -h "$MODELS_DIR/$model" | cut -f1)
            echo -e "  ${GREEN}✓${NC} $model ($SIZE)"
        else
            echo -e "  ${RED}✗${NC} $model missing"
            MODELS_OK=false
        fi
    done
else
    echo -e "${YELLOW}Models directory not found${NC}"
    echo "Checked:"
    echo "  - $REPO_ROOT/.chief_resident/models"
    echo "  - $HOME/chief-resident/.chief_resident/models"
    echo "  - $HOME/.chief_resident/models"
    echo ""
    echo "You may need to sync models separately"
    MODELS_OK=false
fi

# -----------------------------------------------------------------------------
# Verify Installation
# -----------------------------------------------------------------------------
echo -e "\n${CYAN}========================================${NC}"
echo -e "${CYAN}   Verifying Installation${NC}"
echo -e "${CYAN}========================================${NC}"

# Test import
echo -n "Testing imports... "
python3 -c "
from chief_resident import ChiefResident
from chief_resident.config import Config
from chief_resident.sdk import Redactor
print('OK')
" 2>/dev/null && echo -e "${GREEN}✓${NC} chief_resident imports work" || echo -e "${RED}✗${NC} Import failed"

# Test ONNX providers
echo -n "Testing ONNX Runtime... "
ONNX_RESULT=$(python3 -c "
import onnxruntime as ort
providers = ort.get_available_providers()
print(','.join(providers))
" 2>/dev/null)

if [ -n "$ONNX_RESULT" ]; then
    echo "$ONNX_RESULT"
    if echo "$ONNX_RESULT" | grep -q "CUDAExecutionProvider"; then
        echo -e "${GREEN}✓${NC} CUDA provider available"
    else
        echo -e "${YELLOW}⚠${NC} CUDA provider not available (CPU only)"
    fi
else
    echo -e "${RED}✗${NC} ONNX Runtime not working"
fi

# Test GPU with actual model if available
if [ -n "$MODELS_DIR" ] && [ -f "$MODELS_DIR/phi_bert.onnx" ]; then
    echo -n "Testing model loading... "
    GPU_TEST=$(python3 -c "
import onnxruntime as ort
import warnings
warnings.filterwarnings('ignore')
sess = ort.InferenceSession('$MODELS_DIR/phi_bert.onnx', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
active = sess.get_providers()
if 'CUDAExecutionProvider' in active:
    print('GPU')
else:
    print('CPU')
" 2>&1 | grep -E "^(GPU|CPU)$" | head -1)

    if [ "$GPU_TEST" = "GPU" ]; then
        echo -e "${GREEN}✓ GPU acceleration ENABLED${NC}"
    else
        echo -e "${YELLOW}⚠ Running on CPU${NC}"
    fi
fi

# Test pytest
echo -n "Testing pytest... "
python3 -m pytest --version &>/dev/null && echo -e "${GREEN}✓${NC} pytest available" || echo -e "${RED}✗${NC} pytest missing"

# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------
echo -e "\n${CYAN}========================================${NC}"
echo -e "${GREEN}Setup complete!${NC}"
echo -e "${CYAN}========================================${NC}"
echo ""
if [ "$USE_VENV" = true ]; then
    echo -e "${YELLOW}Activate venv with:${NC}"
    echo "  source $VENV_DIR/bin/activate"
    echo ""
fi
echo "Quick commands:"
echo "  python -m pytest tests/test_detection_hardcore.py -v  # Hardcore PHI tests"
echo "  python -m pytest tests/ -v --tb=short                 # All tests"
echo "  python -m pytest tests/ --cov=chief_resident -q       # With coverage"
echo ""
if [ "$HAS_GPU" = true ]; then
    echo -e "${CYAN}GPU Status:${NC} A10 detected"
    if [ "$GPU_TEST" = "GPU" ]; then
        echo -e "${GREEN}ONNX is using GPU acceleration${NC}"
    else
        echo -e "${YELLOW}ONNX falling back to CPU - check cuDNN installation${NC}"
    fi
fi
echo ""
