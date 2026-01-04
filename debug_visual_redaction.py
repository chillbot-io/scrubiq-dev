#!/usr/bin/env python3
"""Debug script for visual redaction pipeline.

Traces why signature detection isn't resulting in black box on image.

Run from chief-resident directory:
    python debug_visual_redaction.py /path/to/test_dl.jpg
"""
import sys
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

def main():
    if len(sys.argv) < 2:
        print("Usage: python debug_visual_redaction.py <image_path>")
        sys.exit(1)
    
    image_path = Path(sys.argv[1]).expanduser()
    if not image_path.exists():
        print(f"Error: Image not found: {image_path}")
        sys.exit(1)
    
    from PIL import Image, ImageDraw
    import io
    
    from chief_resident.files.ocr import OCREngine
    from chief_resident.detectors.orchestrator import DetectorOrchestrator
    from chief_resident.pipeline.merger import merge_spans
    from chief_resident.pipeline.normalizer import normalize_text
    
    # Find models directory
    models_dir = Path.home() / ".chief_resident" / "models"
    if not models_dir.exists():
        models_dir = Path("models")
    if not models_dir.exists():
        print(f"Error: Models directory not found")
        sys.exit(1)
    
    print(f"Models: {models_dir}")
    print(f"Image: {image_path}")
    
    # Step 1: Load image and run OCR
    print("\n" + "="*60)
    print("STEP 1: OCR")
    print("="*60)
    
    img = Image.open(image_path)
    print(f"Image size: {img.size}")
    
    engine = OCREngine(models_dir)
    ocr_result = engine.extract_with_coordinates(img)
    
    print(f"OCR text length: {len(ocr_result.full_text)}")
    print(f"OCR blocks: {len(ocr_result.blocks)}")
    
    # Step 2: Normalize text (what core.py does)
    print("\n" + "="*60)
    print("STEP 2: NORMALIZE")
    print("="*60)
    
    normalized = normalize_text(ocr_result.full_text)
    print(f"Normalized length: {len(normalized)}")
    print(f"Same as OCR: {normalized == ocr_result.full_text}")
    
    if normalized != ocr_result.full_text:
        print("WARNING: Normalization changed text - positions may shift!")
        for i, (c1, c2) in enumerate(zip(ocr_result.full_text, normalized)):
            if c1 != c2:
                print(f"  Pos {i}: '{c1}' -> '{c2}'")
    
    # Step 3: Detect
    print("\n" + "="*60)
    print("STEP 3: DETECT")
    print("="*60)
    
    orch = DetectorOrchestrator()
    raw_spans = orch.detect(normalized)
    print(f"Raw spans from orchestrator: {len(raw_spans)}")
    
    # Step 4: Merge (what core.py does)
    print("\n" + "="*60)
    print("STEP 4: MERGE")
    print("="*60)
    
    merged = merge_spans(raw_spans, min_confidence=0.5, text=normalized)
    print(f"Merged spans: {len(merged)}")
    
    # Find signature span
    print("\n--- Looking for signature span ---")
    sig_spans = [s for s in merged if 'Andruw' in s.text or 'Somple' in s.text or 'Andrew' in s.text or 'Sample' in s.text]
    print(f"Signature spans found: {len(sig_spans)}")
    for s in sig_spans:
        print(f"  [{s.start}:{s.end}] {s.entity_type} '{s.text}' conf={s.confidence:.2f}")
    
    # Step 5: Check block mapping
    print("\n" + "="*60)
    print("STEP 5: BLOCK MAPPING")
    print("="*60)
    
    print("\nChecking if spans map to OCR blocks:")
    for s in sig_spans:
        # Check against OCR text (not normalized)
        ocr_at_pos = ocr_result.full_text[s.start:s.end] if s.start < len(ocr_result.full_text) else "OUT OF BOUNDS"
        print(f"\nSpan [{s.start}:{s.end}] '{s.text}'")
        print(f"  OCR text at position: '{ocr_at_pos}'")
        print(f"  Match: {ocr_at_pos == s.text}")
        
        blocks = ocr_result.get_blocks_for_span(s.start, s.end)
        print(f"  Overlapping blocks: {len(blocks)}")
        for b in blocks:
            print(f"    Block: '{b.text}' at {b.bounding_rect}")
    
    # Step 6: Simulate what processor does
    print("\n" + "="*60)
    print("STEP 6: SIMULATE PROCESSOR REDACTION")
    print("="*60)
    
    # Load image for drawing
    img_for_redact = Image.open(image_path)
    if img_for_redact.mode != 'RGB':
        img_for_redact = img_for_redact.convert('RGB')
    
    draw = ImageDraw.Draw(img_for_redact)
    padding = 2
    redacted_count = 0
    
    print(f"\nProcessing {len(merged)} spans for visual redaction:")
    
    for span in merged:
        blocks = ocr_result.get_blocks_for_span(span.start, span.end)
        
        if not blocks:
            # Only show if it's a significant span
            if span.entity_type in ('NAME', 'NAME_PATIENT', 'NAME_PROVIDER', 'ADDRESS', 'DOB', 'SSN'):
                print(f"  [{span.start}:{span.end}] {span.entity_type} '{span.text[:20]}' -> NO BLOCKS!")
            continue
        
        for block in blocks:
            rect = block.bounding_rect
            padded_rect = (
                max(0, rect[0] - padding),
                max(0, rect[1] - padding),
                min(img_for_redact.width, rect[2] + padding),
                min(img_for_redact.height, rect[3] + padding),
            )
            draw.rectangle(padded_rect, fill="black")
            redacted_count += 1
            
            # Show what we're redacting
            is_sig = 'ndruw' in span.text or 'omple' in span.text
            marker = " <-- SIGNATURE!" if is_sig else ""
            print(f"  [{span.start}:{span.end}] {span.entity_type} '{span.text[:20]}' -> box at {rect}{marker}")
    
    print(f"\nTotal boxes drawn: {redacted_count}")
    
    # Save debug image
    output_path = Path("debug_redacted.png")
    img_for_redact.save(output_path)
    print(f"\nDebug image saved to: {output_path}")
    
    # Step 7: Check offset map alignment
    print("\n" + "="*60)
    print("STEP 7: OFFSET MAP DETAIL")
    print("="*60)
    
    # Find where signature should be
    sig_text_pos = ocr_result.full_text.find("Andruw")
    if sig_text_pos < 0:
        sig_text_pos = ocr_result.full_text.find("Somple")
    
    if sig_text_pos >= 0:
        print(f"\nSignature text 'Andruw' found at position {sig_text_pos}")
        
        # Find which offset map entry covers this
        print("Offset map entries around signature:")
        for start, end, block_idx in ocr_result.offset_map:
            if start <= sig_text_pos + 13 and end >= sig_text_pos:
                block = ocr_result.blocks[block_idx]
                print(f"  Chars [{start}:{end}] -> Block {block_idx} '{block.text}' at {block.bounding_rect}")
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    if sig_spans:
        s = sig_spans[0]
        blocks = ocr_result.get_blocks_for_span(s.start, s.end)
        if blocks:
            print(f"✓ Signature detected: [{s.start}:{s.end}] '{s.text}'")
            print(f"✓ Block found: '{blocks[0].text}' at {blocks[0].bounding_rect}")
            print(f"✓ Box should be drawn at approximately: {blocks[0].bounding_rect}")
            print(f"\nIf signature still not redacted in app, the issue is AFTER merge_spans")
            print("Check: processor.py -> _redact_image_phi() or span offset adjustments")
        else:
            print(f"✗ Signature detected but NO BLOCK MAPPING")
            print(f"  Span position [{s.start}:{s.end}] doesn't align with OCR offset_map")
    else:
        print("✗ Signature not detected in merged spans")
        print("  Check: patterns.py signature pattern or merge filtering")


if __name__ == "__main__":
    main()
