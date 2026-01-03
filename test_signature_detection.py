#!/usr/bin/env python3
"""
Diagnostic script for signature detection.
Run this with an ID card image to verify detection is working.

Usage:
    python test_signature_detection.py <image_path> [--debug] [--threshold 0.3]
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

def main():
    parser = argparse.ArgumentParser(description="Test signature detection")
    parser.add_argument("image_path", help="Path to test image")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    parser.add_argument("--threshold", type=float, default=0.3, help="Confidence threshold (default: 0.3)")
    parser.add_argument("--models-dir", type=str, help="Models directory (default: ~/.chief_resident/models)")
    parser.add_argument("--save-viz", action="store_true", help="Save visualization of detections")
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(name)s - %(levelname)s - %(message)s"
    )
    logger = logging.getLogger(__name__)
    
    # Load image
    import cv2
    image_path = Path(args.image_path)
    if not image_path.exists():
        print(f"Error: Image not found: {image_path}")
        sys.exit(1)
    
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Error: Could not load image: {image_path}")
        sys.exit(1)
    
    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    print(f"Loaded image: {image_path.name} ({image.shape[1]}x{image.shape[0]})")
    
    # Find models directory
    if args.models_dir:
        models_dir = Path(args.models_dir)
    else:
        models_dir = Path.home() / ".chief_resident" / "models"
    
    model_path = models_dir / "yolox_signature.onnx"
    print(f"Looking for model at: {model_path}")
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Make sure yolox_signature.onnx is in your models directory")
        sys.exit(1)
    
    print(f"Model found: {model_path.stat().st_size / 1024 / 1024:.1f} MB")
    
    # Load and inspect model
    import onnxruntime as ort
    
    session = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
    
    print("\n=== Model Info ===")
    for inp in session.get_inputs():
        print(f"Input: {inp.name}, shape: {inp.shape}, dtype: {inp.type}")
    for out in session.get_outputs():
        print(f"Output: {out.name}, shape: {out.shape}, dtype: {out.type}")
    
    # Run detection
    from chief_resident.image_protection.signature_detection import SignatureDetector
    
    detector = SignatureDetector(
        models_dir=models_dir,
        confidence_threshold=args.threshold
    )
    
    print(f"\n=== Running Detection (threshold={args.threshold}) ===")
    
    # Run with debug output
    detector._ensure_initialized()
    
    # Preprocess
    input_tensor, scale, pad_w, pad_h = detector._preprocess(image_rgb)
    print(f"Preprocessed: input shape {input_tensor.shape}, scale={scale:.3f}, pad=({pad_w}, {pad_h})")
    
    # Inference
    input_name = detector._session.get_inputs()[0].name
    outputs = detector._session.run(None, {input_name: input_tensor})
    
    raw_output = outputs[0]
    print(f"Raw output shape: {raw_output.shape}")
    
    if len(raw_output.shape) == 3:
        boxes = raw_output[0]
        print(f"Boxes shape: {boxes.shape}")
        if len(boxes) > 0:
            print(f"First box values: {boxes[0]}")
            print(f"Box value ranges:")
            print(f"  x_center: {boxes[:, 0].min():.1f} - {boxes[:, 0].max():.1f}")
            print(f"  y_center: {boxes[:, 1].min():.1f} - {boxes[:, 1].max():.1f}")
            print(f"  width:    {boxes[:, 2].min():.1f} - {boxes[:, 2].max():.1f}")
            print(f"  height:   {boxes[:, 3].min():.1f} - {boxes[:, 3].max():.1f}")
            if boxes.shape[1] > 4:
                print(f"  obj_conf: {boxes[:, 4].min():.4f} - {boxes[:, 4].max():.4f}")
            if boxes.shape[1] > 5:
                print(f"  cls_conf: {boxes[:, 5].min():.4f} - {boxes[:, 5].max():.4f}")
                # Calculate combined confidence
                combined_conf = boxes[:, 4] * boxes[:, 5]
                print(f"  combined: {combined_conf.min():.4f} - {combined_conf.max():.4f}")
                
                # Show top candidates
                top_indices = np.argsort(combined_conf)[-10:][::-1]
                print(f"\nTop 10 candidates by confidence:")
                for i, idx in enumerate(top_indices):
                    conf = combined_conf[idx]
                    print(f"  {i+1}. conf={conf:.4f} (obj={boxes[idx, 4]:.4f}, cls={boxes[idx, 5]:.4f})")
    
    # Run full detection pipeline
    detections = detector.detect(image_rgb, conf_threshold=args.threshold)
    
    print(f"\n=== Results ===")
    print(f"Detections found: {len(detections)}")
    
    for i, det in enumerate(detections):
        print(f"  {i+1}. Box: ({det.x}, {det.y}, {det.width}x{det.height}), conf={det.confidence:.4f}")
    
    # Save visualization if requested
    if args.save_viz or detections:
        output_path = image_path.parent / f"{image_path.stem}_signature_viz.jpg"
        viz_image = image.copy()
        
        for det in detections:
            cv2.rectangle(viz_image, (det.x, det.y), (det.x2, det.y2), (0, 255, 0), 2)
            label = f"sig: {det.confidence:.2f}"
            cv2.putText(viz_image, label, (det.x, det.y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        cv2.imwrite(str(output_path), viz_image)
        print(f"\nSaved visualization to: {output_path}")
    
    if not detections:
        print("\nNo signatures detected. Try:")
        print("  1. Lower the threshold: --threshold 0.2")
        print("  2. Check the model was trained correctly")
        print("  3. Verify the image contains a visible signature")

if __name__ == "__main__":
    main()
