#!/usr/bin/env python3
"""Debug script that traces processor.py behavior.

Shows exactly what spans reach _redact_image_phi and what adjustments are made.

Run from chief-resident directory:
    python debug_processor_trace.py /path/to/test_dl.jpg
"""
import sys
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

def main():
    if len(sys.argv) < 2:
        print("Usage: python debug_processor_trace.py <image_path>")
        sys.exit(1)
    
    image_path = Path(sys.argv[1]).expanduser()
    if not image_path.exists():
        print(f"Error: Image not found: {image_path}")
        sys.exit(1)
    
    print(f"Image: {image_path}")
    
    # Import what processor uses
    from PIL import Image
    from chief_resident.files.ocr import OCREngine
    from chief_resident.files.extractor import ImageExtractor
    from chief_resident.pipeline.normalizer import normalize_text
    from chief_resident.detectors.orchestrator import DetectorOrchestrator
    from chief_resident.pipeline.merger import merge_spans
    
    # Find models directory
    models_dir = Path.home() / ".chief_resident" / "models"
    if not models_dir.exists():
        models_dir = Path("models")
    
    print(f"Models: {models_dir}")
    
    # Step 1: What does ImageExtractor produce?
    print("\n" + "="*60)
    print("STEP 1: IMAGE EXTRACTOR")
    print("="*60)
    
    ocr_engine = OCREngine(models_dir)
    extractor = ImageExtractor(ocr_engine)
    with open(image_path, 'rb') as f:
        file_bytes = f.read()
    
    extraction = extractor.extract(file_bytes, image_path.name)
    
    print(f"extraction.text length: {len(extraction.text) if extraction.text else 0}")
    print(f"extraction.pages: {extraction.pages}")
    print(f"extraction.needs_ocr: {extraction.needs_ocr}")
    print(f"extraction.confidence: {extraction.confidence}")
    print(f"extraction.document_type: {extraction.document_type}")
    print(f"extraction.is_id_document: {extraction.is_id_document}")
    print(f"extraction.enhanced_text length: {len(extraction.enhanced_text) if extraction.enhanced_text else 'None'}")
    print(f"extraction.page_infos count: {len(extraction.page_infos) if extraction.page_infos else 0}")
    print(f"extraction.ocr_results count: {len(extraction.ocr_results) if extraction.ocr_results else 0}")
    
    if extraction.enhanced_text and extraction.enhanced_text != extraction.text:
        print("\n*** ENHANCED TEXT DIFFERS FROM RAW TEXT ***")
        print(f"extraction.text length: {len(extraction.text)}")
        print(f"extraction.enhanced_text length: {len(extraction.enhanced_text)}")
    
    if extraction.text:
        print(f"\nextraction.text (first 500 chars):")
        print(repr(extraction.text[:500]))
    
    # Step 2: Check OCR results from extraction
    print("\n" + "="*60)
    print("STEP 2: OCR RESULTS FROM EXTRACTION")
    print("="*60)
    
    print(f"extraction.ocr_results count: {len(extraction.ocr_results)}")
    
    if extraction.ocr_results:
        ocr_result = extraction.ocr_results[0]  # First page
        print(f"ocr_result.full_text length: {len(ocr_result.full_text)}")
        print(f"ocr_result.blocks count: {len(ocr_result.blocks)}")
        print(f"Same as extraction.text: {extraction.text == ocr_result.full_text}")
        
        if extraction.text != ocr_result.full_text:
            print("\nWARNING: extraction.text differs from ocr_result.full_text!")
            print(f"extraction.text length: {len(extraction.text) if extraction.text else 0}")
            print(f"ocr_result.full_text length: {len(ocr_result.full_text)}")
            
            # Find differences
            if extraction.text:
                for i in range(min(len(extraction.text), len(ocr_result.full_text))):
                    if extraction.text[i] != ocr_result.full_text[i]:
                        print(f"First difference at position {i}:")
                        print(f"  extraction: '{extraction.text[max(0,i-10):i+20]}'")
                        print(f"  ocr_result: '{ocr_result.full_text[max(0,i-10):i+20]}'")
                        break
    else:
        print("No OCR results in extraction - running direct OCR")
        img = Image.open(image_path)
        ocr_result = ocr_engine.extract_with_coordinates(img)
    
    # Step 3: What core.detect_for_visual_redaction does
    print("\n" + "="*60)
    print("STEP 3: DETECTION (as processor does it)")
    print("="*60)
    
    # This is what processor calls: self.cr.detect_for_visual_redaction(extraction.text)
    text_to_detect = extraction.text or ""
    normalized = normalize_text(text_to_detect)
    
    print(f"Text to detect length: {len(text_to_detect)}")
    print(f"Normalized length: {len(normalized)}")
    
    orch = DetectorOrchestrator()
    raw_spans = orch.detect(normalized)
    detection_spans = merge_spans(raw_spans, min_confidence=0.5, text=normalized)
    
    print(f"Detection spans: {len(detection_spans)}")
    
    # Find signature
    sig_spans = [s for s in detection_spans if 'ndruw' in s.text or 'omple' in s.text]
    print(f"Signature spans in detection: {len(sig_spans)}")
    for s in sig_spans:
        print(f"  [{s.start}:{s.end}] '{s.text}'")
    
    # Step 4: Simulate processor's page offset logic
    print("\n" + "="*60)
    print("STEP 4: PAGE OFFSET ADJUSTMENT (processor logic)")
    print("="*60)
    
    # For single image, page_text_offset should be 0
    page_text_offset = 0
    page_text_len = len(ocr_result.full_text)
    
    print(f"page_text_offset: {page_text_offset}")
    print(f"page_text_len: {page_text_len}")
    
    # Filter spans for this page
    page_spans = [
        s for s in detection_spans
        if page_text_offset <= s.start < page_text_offset + page_text_len
    ]
    
    print(f"Spans after page filter: {len(page_spans)}")
    
    # Check signature
    sig_in_page = [s for s in page_spans if 'ndruw' in s.text or 'omple' in s.text]
    print(f"Signature in page_spans: {len(sig_in_page)}")
    
    # Adjust offsets (what processor does)
    print("\n--- Adjusted spans ---")
    adjusted_spans = []
    for s in page_spans:
        from chief_resident.types import Span
        adjusted = Span(
            start=s.start - page_text_offset,
            end=s.end - page_text_offset,
            text=s.text,
            entity_type=s.entity_type,
            confidence=s.confidence,
            detector=s.detector,
            tier=s.tier,
        )
        adjusted_spans.append(adjusted)
        
        # Show signature specifically
        if 'ndruw' in s.text or 'omple' in s.text:
            print(f"  Signature: [{s.start}:{s.end}] -> [{adjusted.start}:{adjusted.end}] '{s.text}'")
    
    # Step 5: Check block mapping with adjusted spans
    print("\n" + "="*60)
    print("STEP 5: BLOCK MAPPING WITH ADJUSTED SPANS")
    print("="*60)
    
    sig_adjusted = [s for s in adjusted_spans if 'ndruw' in s.text or 'omple' in s.text]
    
    for s in sig_adjusted:
        blocks = ocr_result.get_blocks_for_span(s.start, s.end)
        print(f"Span [{s.start}:{s.end}] '{s.text}'")
        print(f"  Blocks found: {len(blocks)}")
        for b in blocks:
            print(f"    '{b.text}' at {b.bounding_rect}")
        
        # What text is at this position in OCR?
        ocr_at_pos = ocr_result.full_text[s.start:s.end] if s.start < len(ocr_result.full_text) else "OUT OF BOUNDS"
        print(f"  OCR text at [{s.start}:{s.end}]: '{ocr_at_pos}'")
    
    # Step 6: The critical check - does extraction.text position match ocr position?
    print("\n" + "="*60)
    print("STEP 6: POSITION ALIGNMENT CHECK")
    print("="*60)
    
    # Where is signature in each text source?
    ext_sig_pos = extraction.text.find("Andruw") if extraction.text else -1
    enhanced_sig_pos = extraction.enhanced_text.find("Andruw") if extraction.enhanced_text else -1
    ocr_sig_pos = ocr_result.full_text.find("Andruw") if ocr_result else -1
    
    print(f"'Andruw' position in extraction.text: {ext_sig_pos}")
    print(f"'Andruw' position in extraction.enhanced_text: {enhanced_sig_pos}")
    print(f"'Andruw' position in ocr_result.full_text: {ocr_sig_pos}")
    
    # Check what text processor actually uses for detection
    # It should use extraction.text
    detection_text = extraction.text or ""
    detect_sig_pos = detection_text.find("Andruw")
    print(f"\nDetection runs on extraction.text, signature at: {detect_sig_pos}")
    
    # Check what text block mapping uses
    # It should use ocr_result.full_text
    if ocr_result:
        print(f"Block mapping uses ocr_result.full_text, signature at: {ocr_sig_pos}")
    
    if detect_sig_pos != ocr_sig_pos and detect_sig_pos >= 0 and ocr_sig_pos >= 0:
        print("\n!!! POSITION MISMATCH FOUND !!!")
        print("Detection finds signature at different position than OCR block mapping")
        print(f"\nDetection position: {detect_sig_pos}")
        print(f"OCR block position: {ocr_sig_pos}")
        print(f"Offset: {detect_sig_pos - ocr_sig_pos}")
        print("\nThis means get_blocks_for_span() will look at wrong position!")
    elif detect_sig_pos == ocr_sig_pos:
        print("\n✓ Positions match between detection and OCR block mapping")
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    detection_text = extraction.text or ""
    detect_sig_pos = detection_text.find("Andruw")
    ocr_sig_pos = ocr_result.full_text.find("Andruw") if ocr_result else -1
    
    if detect_sig_pos == ocr_sig_pos and detect_sig_pos >= 0:
        print("✓ Text positions align")
        print("  Detection and block mapping use consistent positions")
        print("  If signature still not redacted, check processor._redact_image_phi()")
    elif detect_sig_pos != ocr_sig_pos and detect_sig_pos >= 0 and ocr_sig_pos >= 0:
        print("✗ TEXT POSITION MISMATCH!")
        print(f"  Detection text has signature at: {detect_sig_pos}")
        print(f"  OCR result has signature at: {ocr_sig_pos}")
        print(f"  Offset: {detect_sig_pos - ocr_sig_pos}")
        print("\n  FIX NEEDED: processor.py must use same text for both")
        print("  detection and block mapping, OR adjust span positions")
    elif detect_sig_pos < 0:
        print("✗ Signature 'Andruw' not found in detection text!")
        print("  Check extraction.text content")
    elif ocr_sig_pos < 0:
        print("✗ Signature 'Andruw' not found in OCR result!")
        print("  OCR may not have recognized signature text")
    
    print("\n--- Key files involved ---")
    print("  processor.py: _redact_image_phi() draws boxes")
    print("  extractor.py: ImageExtractor produces extraction.text and ocr_results")
    print("  ocr.py: get_blocks_for_span() maps positions to bounding boxes")


if __name__ == "__main__":
    main()
