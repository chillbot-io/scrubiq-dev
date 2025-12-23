#!/usr/bin/env python3
"""Convert PyTorch NER models to ONNX format.

Run once to convert your models:
    python convert_to_onnx.py

This will convert:
    ~/.chief_resident/models/phi_bert → phi_bert.onnx
    ~/.chief_resident/models/pii_bert → pii_bert.onnx

Benefits:
    - Load time: ~30s instead of 3 minutes
    - Inference: 2-3x faster
    - Size: ~200MB instead of ~800MB (with INT8 quantization)
"""

import argparse
import sys
from pathlib import Path


def convert_model(model_path: Path, output_path: Path, quantize: bool = True) -> bool:
    """Convert a HuggingFace NER model to ONNX.
    
    Args:
        model_path: Path to HuggingFace model directory
        output_path: Path for output ONNX file
        quantize: Whether to apply INT8 quantization (recommended)
    
    Returns:
        True if successful
    """
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForTokenClassification
    except ImportError:
        print("ERROR: Install transformers and torch first:")
        print("  pip install transformers torch")
        return False
    
    try:
        import onnx
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except ImportError:
        print("ERROR: Install ONNX runtime first:")
        print("  pip install onnx onnxruntime")
        return False
    
    print(f"Loading model from {model_path}...")
    
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForTokenClassification.from_pretrained(str(model_path))
    model.eval()
    
    # Get model config for export
    config = model.config
    num_labels = config.num_labels
    id2label = config.id2label if hasattr(config, 'id2label') else {}
    
    print(f"Model has {num_labels} labels: {list(id2label.values())[:5]}...")
    
    # Create dummy input
    dummy_text = "John Smith was born on 01/15/1980 and his SSN is 123-45-6789."
    inputs = tokenizer(
        dummy_text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=512,
    )
    
    # Export to ONNX
    onnx_path = output_path.with_suffix('.onnx')
    onnx_path_fp32 = output_path.with_suffix('.fp32.onnx') if quantize else onnx_path
    
    print(f"Exporting to ONNX...")
    
    torch.onnx.export(
        model,
        (inputs['input_ids'], inputs['attention_mask']),
        str(onnx_path_fp32),
        input_names=['input_ids', 'attention_mask'],
        output_names=['logits'],
        dynamic_axes={
            'input_ids': {0: 'batch', 1: 'sequence'},
            'attention_mask': {0: 'batch', 1: 'sequence'},
            'logits': {0: 'batch', 1: 'sequence'},
        },
        opset_version=14,
        do_constant_folding=True,
    )
    
    print(f"Exported to {onnx_path_fp32}")
    
    # Quantize to INT8
    if quantize:
        print("Quantizing to INT8...")
        quantize_dynamic(
            str(onnx_path_fp32),
            str(onnx_path),
            weight_type=QuantType.QUInt8,
        )
        
        # Remove FP32 version
        onnx_path_fp32.unlink()
        print(f"Quantized model saved to {onnx_path}")
    
    # Save tokenizer alongside ONNX model
    tokenizer_path = output_path.parent / f"{output_path.stem}_tokenizer"
    tokenizer.save_pretrained(str(tokenizer_path))
    print(f"Tokenizer saved to {tokenizer_path}")
    
    # Save label map
    import json
    label_map_path = output_path.with_suffix('.labels.json')
    with open(label_map_path, 'w') as f:
        json.dump({
            'id2label': id2label,
            'label2id': {v: k for k, v in id2label.items()} if id2label else {},
            'num_labels': num_labels,
        }, f, indent=2)
    print(f"Label map saved to {label_map_path}")
    
    # Verify
    print("Verifying ONNX model...")
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    print("✓ ONNX model is valid")
    
    # Test inference
    print("Testing inference...")
    import onnxruntime as ort
    
    session = ort.InferenceSession(str(onnx_path))
    outputs = session.run(
        None,
        {
            'input_ids': inputs['input_ids'].numpy(),
            'attention_mask': inputs['attention_mask'].numpy(),
        }
    )
    print(f"✓ Inference works, output shape: {outputs[0].shape}")
    
    # Report sizes
    original_size = sum(f.stat().st_size for f in model_path.glob('*') if f.is_file())
    onnx_size = onnx_path.stat().st_size
    print(f"\nSize comparison:")
    print(f"  Original: {original_size / 1024 / 1024:.1f} MB")
    print(f"  ONNX:     {onnx_size / 1024 / 1024:.1f} MB")
    print(f"  Reduction: {(1 - onnx_size / original_size) * 100:.0f}%")
    
    return True


def main():
    parser = argparse.ArgumentParser(description="Convert NER models to ONNX")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path.home() / ".chief_resident" / "models",
        help="Directory containing phi_bert and pii_bert folders",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: same as models-dir)",
    )
    parser.add_argument(
        "--no-quantize",
        action="store_true",
        help="Skip INT8 quantization (not recommended)",
    )
    parser.add_argument(
        "--model",
        choices=["phi_bert", "pii_bert", "both"],
        default="both",
        help="Which model to convert",
    )
    
    args = parser.parse_args()
    
    output_dir = args.output_dir or args.models_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    models_to_convert = []
    if args.model in ("phi_bert", "both"):
        models_to_convert.append("phi_bert")
    if args.model in ("pii_bert", "both"):
        models_to_convert.append("pii_bert")
    
    success = True
    for model_name in models_to_convert:
        model_path = args.models_dir / model_name
        if not model_path.exists():
            print(f"\nSkipping {model_name}: {model_path} not found")
            continue
        
        print(f"\n{'='*60}")
        print(f"Converting {model_name}")
        print('='*60)
        
        output_path = output_dir / f"{model_name}"
        if not convert_model(model_path, output_path, quantize=not args.no_quantize):
            success = False
    
    if success:
        print("\n" + "="*60)
        print("✓ Conversion complete!")
        print("="*60)
        print("\nONNX models will be loaded automatically on next startup.")
    else:
        print("\n✗ Some conversions failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
