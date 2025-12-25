"""
Export HuggingFace tokenizers to standalone tokenizer.json files.

Run this ONCE on your dev machine to create tokenizer.json files
that can be loaded without the transformers library.

Usage:
    python export_tokenizers.py /path/to/models

This will convert:
    models/phi_bert_tokenizer/  ->  models/phi_bert.tokenizer.json
    models/pii_bert_tokenizer/  ->  models/pii_bert.tokenizer.json
    models/fastcoref_tokenizer/ ->  models/fastcoref.tokenizer.json
"""

import sys
from pathlib import Path


def export_tokenizer(tokenizer_dir: Path, output_path: Path):
    """Export a HuggingFace tokenizer to standalone JSON."""
    from transformers import AutoTokenizer
    
    print(f"Loading tokenizer from {tokenizer_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    
    # The backend tokenizer is the actual tokenizers.Tokenizer object
    if hasattr(tokenizer, 'backend_tokenizer'):
        tokenizer.backend_tokenizer.save(str(output_path))
        print(f"  ✓ Exported to {output_path}")
    elif hasattr(tokenizer, '_tokenizer'):
        tokenizer._tokenizer.save(str(output_path))
        print(f"  ✓ Exported to {output_path}")
    else:
        # Fallback: save the whole tokenizer and extract
        tokenizer.save_pretrained(str(output_path.parent / "temp_export"))
        temp_json = output_path.parent / "temp_export" / "tokenizer.json"
        if temp_json.exists():
            temp_json.rename(output_path)
            import shutil
            shutil.rmtree(output_path.parent / "temp_export")
            print(f"  ✓ Exported to {output_path}")
        else:
            print(f"  ✗ Failed to export {tokenizer_dir}")
            return False
    
    return True


def main():
    if len(sys.argv) < 2:
        print("Usage: python export_tokenizers.py /path/to/models")
        print("\nWill look for:")
        print("  - phi_bert_tokenizer/")
        print("  - pii_bert_tokenizer/")
        print("  - fastcoref_tokenizer/")
        sys.exit(1)
    
    model_dir = Path(sys.argv[1])
    if not model_dir.exists():
        print(f"Error: {model_dir} does not exist")
        sys.exit(1)
    
    tokenizers_to_export = [
        ("phi_bert_tokenizer", "phi_bert.tokenizer.json"),
        ("pii_bert_tokenizer", "pii_bert.tokenizer.json"),
        ("fastcoref_tokenizer", "fastcoref.tokenizer.json"),
    ]
    
    exported = 0
    for tokenizer_name, output_name in tokenizers_to_export:
        tokenizer_dir = model_dir / tokenizer_name
        output_path = model_dir / output_name
        
        if tokenizer_dir.exists():
            if export_tokenizer(tokenizer_dir, output_path):
                exported += 1
        else:
            print(f"  - Skipping {tokenizer_name} (not found)")
    
    print(f"\nExported {exported} tokenizer(s)")
    print("\nYou can now remove the transformers dependency for inference!")


if __name__ == "__main__":
    main()
