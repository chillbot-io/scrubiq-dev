#!/bin/bash
# =============================================================================
# YOLOX Signature Detection Training Script
# License: Apache 2.0 (clean for pip distribution)
# 
# Run this on a fresh Lambda GPU instance
# Estimated time: ~2 hours on A10/A100
# =============================================================================

set -e  # Exit on error

echo "=========================================="
echo "YOLOX Signature Detection Training Setup"
echo "=========================================="

# Create working directory
WORK_DIR=~/signature_training
mkdir -p $WORK_DIR
cd $WORK_DIR

# =============================================================================
# 1. SYSTEM DEPENDENCIES
# =============================================================================
echo "[1/7] Installing system dependencies..."
sudo apt-get update
sudo apt-get install -y unzip wget git

# =============================================================================
# 2. PYTHON ENVIRONMENT
# =============================================================================
echo "[2/7] Setting up Python environment..."
python3 -m venv venv
source venv/bin/activate

pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install onnx onnxsim onnxruntime-gpu
pip install opencv-python pycocotools loguru tabulate tqdm

# =============================================================================
# 3. CLONE YOLOX
# =============================================================================
echo "[3/7] Cloning YOLOX..."
if [ ! -d "YOLOX" ]; then
    git clone https://github.com/Megvii-BaseDetection/YOLOX.git
fi
cd YOLOX
pip install -e .

# Download pretrained nano weights
echo "Downloading YOLOX-nano pretrained weights..."
if [ ! -f "yolox_nano.pth" ]; then
    wget https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth
fi

# =============================================================================
# 4. DOWNLOAD TOBACCO-800 DATASET
# =============================================================================
echo "[4/7] Downloading Tobacco-800 signature dataset..."
cd $WORK_DIR

# Using Roboflow's pre-formatted version (COCO format, already annotated)
# This is the cleanest source with proper bounding box annotations
if [ ! -d "tobacco800_signatures" ]; then
    # Download from Roboflow (public dataset)
    pip install roboflow
    python3 << 'EOF'
from roboflow import Roboflow
import os

# This is a public dataset - no API key needed for download
rf = Roboflow()
project = rf.workspace("trainsignature").project("tobacco800-signatures")
dataset = project.version(1).download("coco", location="tobacco800_signatures")
print(f"Dataset downloaded to: {os.path.abspath('tobacco800_signatures')}")
EOF
fi

# =============================================================================
# 5. CONVERT TO YOLOX FORMAT
# =============================================================================
echo "[5/7] Converting dataset to YOLOX format..."

# Create COCO-style directory structure
mkdir -p coco_signature/annotations
mkdir -p coco_signature/train2017
mkdir -p coco_signature/val2017

python3 << 'EOF'
import json
import shutil
import os
from pathlib import Path

# Roboflow downloads to a specific structure
base_dir = Path("tobacco800_signatures")

# Find the actual data directories (Roboflow nests them)
train_dir = None
valid_dir = None
for p in base_dir.rglob("train"):
    if p.is_dir():
        train_dir = p
        break
for p in base_dir.rglob("valid"):
    if p.is_dir():
        valid_dir = p
        break

if not train_dir:
    # Try alternate structure
    train_dir = base_dir / "train"
    valid_dir = base_dir / "valid"

print(f"Train dir: {train_dir}")
print(f"Valid dir: {valid_dir}")

def convert_split(src_dir, dst_img_dir, split_name):
    """Convert a split to COCO format."""
    if not src_dir.exists():
        print(f"Warning: {src_dir} does not exist")
        return None
    
    # Find annotation file
    ann_file = None
    for f in src_dir.glob("*.json"):
        if "annotation" in f.name.lower() or f.name == "_annotations.coco.json":
            ann_file = f
            break
    
    if not ann_file:
        print(f"Warning: No annotation file found in {src_dir}")
        return None
    
    print(f"Using annotation file: {ann_file}")
    
    # Load and copy images
    with open(ann_file) as f:
        coco_data = json.load(f)
    
    # Copy images
    for img_info in coco_data.get("images", []):
        src_img = src_dir / img_info["file_name"]
        if src_img.exists():
            shutil.copy(src_img, dst_img_dir / img_info["file_name"])
    
    # Ensure categories are correct (single class: signature)
    coco_data["categories"] = [{"id": 0, "name": "signature", "supercategory": ""}]
    
    # Update category_id in annotations to 0
    for ann in coco_data.get("annotations", []):
        ann["category_id"] = 0
    
    return coco_data

# Convert train split
train_coco = convert_split(train_dir, Path("coco_signature/train2017"), "train")
if train_coco:
    with open("coco_signature/annotations/instances_train2017.json", "w") as f:
        json.dump(train_coco, f)
    print(f"Train: {len(train_coco.get('images', []))} images, {len(train_coco.get('annotations', []))} annotations")

# Convert val split  
val_coco = convert_split(valid_dir, Path("coco_signature/val2017"), "val")
if val_coco:
    with open("coco_signature/annotations/instances_val2017.json", "w") as f:
        json.dump(val_coco, f)
    print(f"Val: {len(val_coco.get('images', []))} images, {len(val_coco.get('annotations', []))} annotations")

print("Dataset conversion complete!")
EOF

# =============================================================================
# 6. CREATE TRAINING CONFIG
# =============================================================================
echo "[6/7] Creating training configuration..."

cd $WORK_DIR/YOLOX

cat > exps/signature_exp.py << 'EXPEOF'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOX-nano configuration for signature detection.
Single class (signature), optimized for document images.
"""

import os
from yolox.exp import Exp as MyExp


class Exp(MyExp):
    def __init__(self):
        super(Exp, self).__init__()
        
        # Model architecture - YOLOX-nano (smallest, fastest)
        self.depth = 0.33
        self.width = 0.25
        self.num_classes = 1  # Just "signature"
        
        # Input size
        self.input_size = (640, 640)
        self.test_size = (640, 640)
        self.random_size = (10, 20)  # Multi-scale training range
        
        # Training parameters
        self.max_epoch = 50
        self.warmup_epochs = 3
        self.basic_lr_per_img = 0.01 / 64.0
        self.weight_decay = 5e-4
        self.momentum = 0.9
        
        # Batch size - adjust based on GPU memory
        self.data_num_workers = 4
        
        # Data augmentation
        self.mosaic_prob = 0.5  # Lower for document images
        self.mixup_prob = 0.5
        self.hsv_prob = 0.0  # Disable color aug for documents
        self.flip_prob = 0.0  # Don't flip signatures
        self.degrees = 5.0  # Slight rotation only
        self.translate = 0.1
        self.mosaic_scale = (0.5, 1.5)
        self.mixup_scale = (0.5, 1.5)
        self.shear = 0.0
        
        # Enable mixed precision
        self.fp16 = True
        
        # Evaluation
        self.eval_interval = 5
        self.save_history_ckpt = False
        
        # Experiment name
        self.exp_name = "yolox_signature"
        
        # Dataset paths (relative to YOLOX dir)
        self.data_dir = "../coco_signature"
        self.train_ann = "instances_train2017.json"
        self.val_ann = "instances_val2017.json"
    
    def get_data_loader(self, batch_size, is_distributed, no_aug=False, cache_img=False):
        from yolox.data import COCODataset, TrainTransform, YoloBatchSampler, DataLoader, InfiniteSampler
        
        dataset = COCODataset(
            data_dir=self.data_dir,
            json_file=self.train_ann,
            img_size=self.input_size,
            preproc=TrainTransform(
                max_labels=50,
                flip_prob=self.flip_prob,
                hsv_prob=self.hsv_prob
            ),
            cache=cache_img,
        )
        
        self.dataset = dataset
        
        if is_distributed:
            batch_size = batch_size // dist.get_world_size()
        
        sampler = InfiniteSampler(len(self.dataset), seed=self.seed if self.seed else 0)
        
        batch_sampler = YoloBatchSampler(
            sampler=sampler,
            batch_size=batch_size,
            drop_last=False,
            mosaic=not no_aug,
        )
        
        dataloader_kwargs = {
            "num_workers": self.data_num_workers,
            "pin_memory": True,
            "batch_sampler": batch_sampler,
        }
        
        train_loader = DataLoader(self.dataset, **dataloader_kwargs)
        
        return train_loader
    
    def get_eval_loader(self, batch_size, is_distributed, testdev=False, legacy=False):
        from yolox.data import COCODataset, ValTransform
        
        valdataset = COCODataset(
            data_dir=self.data_dir,
            json_file=self.val_ann,
            img_size=self.test_size,
            preproc=ValTransform(legacy=legacy),
        )
        
        if is_distributed:
            batch_size = batch_size // dist.get_world_size()
            sampler = torch.utils.data.distributed.DistributedSampler(valdataset, shuffle=False)
        else:
            sampler = torch.utils.data.SequentialSampler(valdataset)
        
        dataloader_kwargs = {
            "num_workers": self.data_num_workers,
            "pin_memory": True,
            "sampler": sampler,
            "batch_size": batch_size,
        }
        
        val_loader = torch.utils.data.DataLoader(valdataset, **dataloader_kwargs)
        
        return val_loader
    
    def get_evaluator(self, batch_size, is_distributed, testdev=False, legacy=False):
        from yolox.evaluators import COCOEvaluator
        
        val_loader = self.get_eval_loader(batch_size, is_distributed, testdev, legacy)
        evaluator = COCOEvaluator(
            dataloader=val_loader,
            img_size=self.test_size,
            confthre=self.test_conf,
            nmsthre=self.nmsthre,
            num_classes=self.num_classes,
            testdev=testdev,
        )
        return evaluator
EXPEOF

# =============================================================================
# 7. START TRAINING
# =============================================================================
echo "[7/7] Starting training..."

cd $WORK_DIR/YOLOX
source ../venv/bin/activate

# Detect GPU and set batch size
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$GPU_MEM" -gt 40000 ]; then
    BATCH_SIZE=64  # A100
elif [ "$GPU_MEM" -gt 20000 ]; then
    BATCH_SIZE=32  # A10
else
    BATCH_SIZE=16  # Smaller GPU
fi

echo "Detected GPU memory: ${GPU_MEM}MB, using batch size: ${BATCH_SIZE}"

# Run training
python tools/train.py \
    -f exps/signature_exp.py \
    -d 1 \
    -b $BATCH_SIZE \
    -c yolox_nano.pth \
    --fp16 \
    -o \
    2>&1 | tee training_log.txt

echo ""
echo "=========================================="
echo "Training complete!"
echo "=========================================="
echo ""
echo "To export ONNX model, run:"
echo ""
echo "cd $WORK_DIR/YOLOX"
echo "source ../venv/bin/activate"
echo "python tools/export_onnx.py \\"
echo "    --output-name yolox_signature.onnx \\"
echo "    -n yolox-nano \\"
echo "    -c YOLOX_outputs/yolox_signature/best_ckpt.pth \\"
echo "    -f exps/signature_exp.py"
echo ""
echo "python -m onnxsim yolox_signature.onnx yolox_signature.onnx"
echo ""
echo "Then download: scp user@host:$WORK_DIR/YOLOX/yolox_signature.onnx ./models/signature_detection/"
