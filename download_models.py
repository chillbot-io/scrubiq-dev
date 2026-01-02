#!/usr/bin/env python3
"""
Download and convert barcode and handwriting detection models to ONNX.
Run: python download_models.py
"""

import subprocess
import sys

# Install dependencies
subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics", "huggingface_hub", "-q"])

from ultralytics import YOLO
from huggingface_hub import hf_hub_download
from pathlib import Path
import shutil

OUTPUT_DIR = Path("/mnt/d/chief_resident/models")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("Downloading and converting 2 models...")
print("=" * 60)

# 1. Barcode/QR Detection
print("\n[1/2] Barcode/QR Detection (YOLOv8s)")
barcode_pt = hf_hub_download(
    repo_id="Piero2411/YOLOV8s-Barcode-Detection",
    filename="YOLOV8s_Barcode_Detection.pt"
)
print(f"  Downloaded: {barcode_pt}")
model = YOLO(barcode_pt)
export_path = model.export(format="onnx", imgsz=640)
shutil.copy(export_path, OUTPUT_DIR / "yolov8s_barcode.onnx")
print(f"  Saved: {OUTPUT_DIR / 'yolov8s_barcode.onnx'}")

# 2. Handwriting Detection
print("\n[2/2] Handwriting Detection (YOLOv8n)")
hw_pt = hf_hub_download(
    repo_id="armvectores/yolov8n_handwritten_text_detection",
    filename="best.pt"
)
print(f"  Downloaded: {hw_pt}")
model = YOLO(hw_pt)
export_path = model.export(format="onnx", imgsz=640)
shutil.copy(export_path, OUTPUT_DIR / "yolov8n_handwriting.onnx")
print(f"  Saved: {OUTPUT_DIR / 'yolov8n_handwriting.onnx'}")

# Summary
print("\n" + "=" * 60)
print("DONE! Models saved to:", OUTPUT_DIR)
print("=" * 60)
for f in sorted(OUTPUT_DIR.glob("*.onnx")):
    size_mb = f.stat().st_size / (1024 * 1024)
    print(f"  {f.name}: {size_mb:.1f} MB")

print("\nCopy to your models folder:")
print(f"  cp {OUTPUT_DIR}/*.onnx ~/chief_resident/.chief_resident/models/")