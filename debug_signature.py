#!/usr/bin/env python3
"""Debug script for signature detection issues.

Run from chief-resident directory:
    python debug_signature.py /path/to/test_dl.jpg
"""
import sys
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

def main():
    if len(sys.argv) < 2:
        print("Usage: python debug_signature.py <image_path>")
        print("Example: python debug_signature.py ~/test_dl.jpg")
        sys.exit(1)
    
    image_path = Path(sys.argv[1]).expanduser()
    if not image_path.exists():
        print(f"Error: Image not found: {image_path}")
        sys.exit(1)
    
    from PIL import Image
    from chief_resident.files.ocr import OCREngine
    from chief_resident.detectors.orchestrator import DetectorOrchestrator
    
    # Find models directory
    models_dir = Path.home() / ".chief_resident" / "models"
    if not models_dir.exists():
        models_dir = Path("models")
    if not models_dir.exists():
        print(f"Error: Models directory not found. Tried:")
        print(f"  - {Path.home() / '.chief_resident' / 'models'}")
        print(f"  - {Path.cwd() / 'models'}")
        sys.exit(1)
    
    print(f"Using models from: {models_dir}")
    
    # Load image
    print(f"\nLoading image: {image_path}")
    img = Image.open(image_path)
    print(f"Image size: {img.size}")
    
    # Run OCR
    print("\n" + "="*60)
    print("OCR EXTRACTION")
    print("="*60)
    
    engine = OCREngine(models_dir)
    ocr_result = engine.extract_with_coordinates(img)
    
    print(f"\nFull text length: {len(ocr_result.full_text)}")
    print(f"Number of blocks: {len(ocr_result.blocks)}")
    print(f"Offset map entries: {len(ocr_result.offset_map)}")
    
    print("\n--- OCR BLOCKS ---")
    for i, block in enumerate(ocr_result.blocks):
        rect = block.bounding_rect
        print(f"Block {i:2}: [{rect[0]:4},{rect[1]:4},{rect[2]:4},{rect[3]:4}] '{block.text}'")
    
    print("\n--- OFFSET MAP ---")
    for start, end, block_idx in ocr_result.offset_map:
        block = ocr_result.blocks[block_idx]
        print(f"Chars [{start:3}:{end:3}] -> Block {block_idx:2} '{block.text}'")
    
    print("\n--- FULL OCR TEXT ---")
    print(repr(ocr_result.full_text))
    
    # Find signature
    print("\n" + "="*60)
    print("SIGNATURE ANALYSIS")
    print("="*60)
    
    # Try various signature spellings
    for sig_text in ["Andrew Somple", "Andrew Sample", "Andrew", "Somple", "Sample"]:
        pos = ocr_result.full_text.find(sig_text)
        if pos >= 0:
            print(f"\n'{sig_text}' found at position {pos}")
            print(f"  Context: '...{ocr_result.full_text[max(0,pos-15):pos+len(sig_text)+15]}...'")
            
            # Get blocks for this span
            blocks = ocr_result.get_blocks_for_span(pos, pos + len(sig_text))
            print(f"  Overlapping blocks: {len(blocks)}")
            for b in blocks:
                print(f"    '{b.text}' at {b.bounding_rect}")
        else:
            print(f"\n'{sig_text}' NOT FOUND in OCR text")
    
    # Detection
    print("\n" + "="*60)
    print("PHI DETECTION")
    print("="*60)
    
    orch = DetectorOrchestrator()
    spans = orch.detect(ocr_result.full_text)
    
    print(f"\nTotal spans detected: {len(spans)}")
    
    print("\n--- NAME SPANS ---")
    name_spans = [s for s in spans if 'NAME' in s.entity_type]
    for s in sorted(name_spans, key=lambda x: x.start):
        actual = ocr_result.full_text[s.start:s.end]
        match = "✓" if actual == s.text else f"✗ actual='{actual}'"
        print(f"  [{s.start:3}:{s.end:3}] {s.entity_type:15} '{s.text}' {match}")
        
        # Check if blocks exist for this span
        blocks = ocr_result.get_blocks_for_span(s.start, s.end)
        if blocks:
            print(f"           -> {len(blocks)} block(s) for visual redaction")
        else:
            print(f"           -> NO BLOCKS! Visual redaction will fail!")
    
    print("\n--- DOCUMENT_ID / UNIQUE_ID SPANS ---")
    doc_spans = [s for s in spans if 'DOC' in s.entity_type or 'UNIQUE' in s.entity_type]
    for s in sorted(doc_spans, key=lambda x: x.start):
        print(f"  [{s.start:3}:{s.end:3}] {s.entity_type:15} '{s.text}'")
    
    print("\n--- MRN SPANS (potential false positives) ---")
    mrn_spans = [s for s in spans if 'MRN' in s.entity_type]
    for s in sorted(mrn_spans, key=lambda x: x.start):
        actual = ocr_result.full_text[s.start:s.end]
        print(f"  [{s.start:3}:{s.end:3}] {s.entity_type:15} '{s.text}' detector={s.detector}")


if __name__ == "__main__":
    main()
