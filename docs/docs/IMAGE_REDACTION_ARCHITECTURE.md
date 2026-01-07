# Image PHI Redaction Architecture

## Overview

This document describes how to implement visual PHI redaction for images in Chief Resident. The goal is Safe Harbor compliance for images — redacting PHI not just from extracted text, but burning redactions into the image itself so users can view/export de-identified images.

## Current State (The Problem)

The current pipeline:

```
Image → Strip metadata → Blur faces → OCR → Text → PHI detection → Redacted text
                                       ↓
                                 (image thrown away)
```

**Issues:**
1. Face blur happens but the blurred image is discarded
2. OCR extracts text but throws away bounding box coordinates
3. PHI is detected in text but never mapped back to image locations
4. Users cannot see or export a redacted image
5. Text visible in images (SSN, DOB, addresses) is not visually redacted

## Target Architecture

```
Image 
  → Strip metadata 
  → Blur faces 
  → OCR (keep bounding boxes)
  → Build text + offset map
  → PHI detection on text
  → Map PHI spans → bounding boxes
  → Draw black rectangles over PHI regions
  → Store redacted image + redacted text
  → Serve both to user
```

## Data Structures

### OCRBlock
Represents a single text block detected by OCR with its location.

```python
# In chief_resident/files/ocr.py

@dataclass
class OCRBlock:
    """A single text block from OCR with coordinates."""
    text: str
    bbox: List[List[float]]  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] quadrilateral
    confidence: float
    
    @property
    def bounding_rect(self) -> Tuple[int, int, int, int]:
        """Convert quadrilateral to axis-aligned rectangle (x1, y1, x2, y2)."""
        xs = [p[0] for p in self.bbox]
        ys = [p[1] for p in self.bbox]
        return (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
```

### OCRResult
Contains the full text, original blocks, and the critical offset map that links character positions back to blocks.

```python
# In chief_resident/files/ocr.py

@dataclass
class OCRResult:
    """Complete OCR result with text-to-coordinate mapping."""
    full_text: str                              # All blocks joined with newlines
    blocks: List[OCRBlock]                      # Original blocks with coordinates
    offset_map: List[Tuple[int, int, int]]      # (start_char, end_char, block_index)
    confidence: float                           # Average confidence
    
    def get_blocks_for_span(self, start: int, end: int) -> List[OCRBlock]:
        """Find all OCR blocks that overlap with a character span."""
        overlapping = []
        for (block_start, block_end, block_idx) in self.offset_map:
            # Check if span overlaps this block's character range
            if start < block_end and end > block_start:
                overlapping.append(self.blocks[block_idx])
        return overlapping
```

### How the offset_map works

When OCR returns blocks, we join them into a single string but track where each block's characters live:

```
Block 0: "SAMPLE"        chars 0-5
Block 1: "ANDREW JASON"  chars 7-18   (char 6 is newline)
Block 2: "01/07/1973"    chars 20-29  (char 19 is newline)
```

offset_map = [(0, 6, 0), (7, 19, 1), (20, 30, 2)]

When PHI detection finds "01/07/1973" at chars 20-30, we look up offset_map and find it maps to block_idx=2, which has bounding box coordinates.

## File Changes

### 1. ocr.py

**Current:** Returns plain text string, discards coordinates.

**Changes:**
- Add `OCRBlock` and `OCRResult` dataclasses
- New method `extract_with_coordinates()` that returns `OCRResult`
- Keep existing `extract_text()` for backward compatibility (can wrap new method)

```python
def extract_with_coordinates(
    self,
    image: Union[str, Path, "np.ndarray", "Image.Image"],
) -> OCRResult:
    """
    Extract text with bounding box coordinates.
    
    Returns OCRResult with full_text, blocks, and offset_map for
    mapping PHI spans back to image coordinates.
    """
    self._ensure_initialized()
    
    if isinstance(image, Path):
        image = str(image)
    
    result, _ = self._ocr(image)
    
    if not result:
        return OCRResult(
            full_text="",
            blocks=[],
            offset_map=[],
            confidence=0.0,
        )
    
    # Sort by reading order (top-to-bottom, left-to-right)
    def sort_key(item):
        bbox = item[0]
        y_top = min(p[1] for p in bbox)
        x_left = min(p[0] for p in bbox)
        line_group = int(y_top / 20)  # Group into ~20px lines
        return (line_group, x_left)
    
    result.sort(key=sort_key)
    
    # Build blocks and offset map
    blocks = []
    offset_map = []
    text_parts = []
    current_offset = 0
    confidences = []
    
    for i, (bbox, text, conf) in enumerate(result):
        blocks.append(OCRBlock(
            text=text,
            bbox=bbox,
            confidence=conf,
        ))
        
        start = current_offset
        end = current_offset + len(text)
        offset_map.append((start, end, i))
        
        text_parts.append(text)
        current_offset = end + 1  # +1 for newline separator
        confidences.append(conf)
    
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
    
    return OCRResult(
        full_text="\n".join(text_parts),
        blocks=blocks,
        offset_map=offset_map,
        confidence=avg_confidence,
    )
```

### 2. extractor.py

**Current:** `ImageExtractor.extract()` returns `ExtractionResult` with just text.

**Changes:**
- Add optional `ocr_result: OCRResult` field to `ExtractionResult`
- `ImageExtractor` stores the OCRResult when processing images

```python
# In ExtractionResult dataclass, add:
@dataclass
class ExtractionResult:
    text: str
    pages: int = 1
    needs_ocr: bool = False
    ocr_pages: List[int] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    confidence: float = 1.0
    ocr_result: Optional["OCRResult"] = None  # NEW: Full OCR data with coordinates
```

```python
# In ImageExtractor.extract(), change to use new method:
def extract(self, content: bytes, filename: str) -> ExtractionResult:
    # ... existing validation code ...
    
    img = Image.open(io.BytesIO(content))
    
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    
    # Use new method that preserves coordinates
    ocr_result = self.ocr_engine.extract_with_coordinates(img)
    
    return ExtractionResult(
        text=ocr_result.full_text,
        pages=1,
        needs_ocr=True,
        ocr_pages=[0],
        confidence=ocr_result.confidence,
        ocr_result=ocr_result,  # Preserve full OCR data
    )
```

### 3. processor.py

**Current:** Runs face detection, runs OCR, runs PHI detection, stores text results.

**Changes:**
- After PHI detection, map spans to bounding boxes
- Draw redaction rectangles on image
- Store redacted image bytes in job

```python
# New helper function in processor.py:

def _redact_image_phi(
    self,
    image_bytes: bytes,
    ocr_result: "OCRResult",
    phi_spans: List["Span"],
) -> bytes:
    """
    Draw black rectangles over PHI regions in image.
    
    Args:
        image_bytes: Original (face-blurred) image bytes
        ocr_result: OCR result with bounding boxes
        phi_spans: Detected PHI spans from pipeline
        
    Returns:
        Redacted image as bytes
    """
    from PIL import Image, ImageDraw
    import io
    
    # Load image
    img = Image.open(io.BytesIO(image_bytes))
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    draw = ImageDraw.Draw(img)
    
    # For each PHI span, find overlapping OCR blocks and redact
    for span in phi_spans:
        blocks = ocr_result.get_blocks_for_span(span.start, span.end)
        for block in blocks:
            rect = block.bounding_rect
            # Add small padding (2px)
            padded_rect = (
                max(0, rect[0] - 2),
                max(0, rect[1] - 2),
                rect[2] + 2,
                rect[3] + 2,
            )
            draw.rectangle(padded_rect, fill="black")
    
    # Save to bytes
    output = io.BytesIO()
    img.save(output, format='PNG')  # Use PNG to avoid JPEG artifacts on redaction boxes
    return output.getvalue()
```

**In `_process_job()` method, after PHI detection:**

```python
# After: redaction_result = self.cr.redact(extraction.text)

# If this is an image with OCR data, redact PHI in the image itself
redacted_image_bytes = None
if is_image and extraction.ocr_result and redaction_result.spans:
    try:
        redacted_image_bytes = self._redact_image_phi(
            content,  # This is the face-blurred image bytes
            extraction.ocr_result,
            redaction_result.spans,
        )
        logger.info(f"Redacted {len(redaction_result.spans)} PHI regions in image")
    except Exception as e:
        logger.error(f"Image PHI redaction failed: {e}")
        # Continue without image redaction

# Update complete_job call to include image bytes
self.job_manager.complete_job(
    job.id,
    extracted_text=extraction.text,
    redacted_text=redaction_result.redacted,
    spans=redaction_result.spans,
    processing_time_ms=processing_time,
    ocr_confidence=extraction.confidence if extraction.needs_ocr else None,
    redacted_image=redacted_image_bytes,  # NEW
)
```

### 4. jobs.py

**Current:** `FileJob` stores text results only.

**Changes:**
- Add `redacted_image: Optional[bytes]` field to `FileJob`
- Update `complete_job()` to accept image bytes

```python
# In FileJob dataclass, add:
redacted_image: Optional[bytes] = None  # Redacted image for Safe Harbor compliance

# In JobManager.complete_job(), add parameter and assignment:
def complete_job(
    self,
    job_id: str,
    extracted_text: str,
    redacted_text: str,
    spans: List["Span"],
    processing_time_ms: float,
    ocr_confidence: Optional[float] = None,
    redacted_image: Optional[bytes] = None,  # NEW
) -> Optional[FileJob]:
    with self._lock:
        job = self._jobs.get(job_id)
        if not job:
            return None
        
        job.status = JobStatus.COMPLETE
        job.progress = 1.0
        job.extracted_text = extracted_text
        job.redacted_text = redacted_text
        job.spans = spans
        job.phi_count = len(spans) if spans else 0
        job.processing_time_ms = processing_time_ms
        job.ocr_confidence = ocr_confidence
        job.redacted_image = redacted_image  # NEW
        job.updated_at = datetime.utcnow()
        
        return job
```

### 5. routes.py

**Current:** No endpoint for redacted images.

**Changes:**
- Add `GET /uploads/{job_id}/image` endpoint

```python
from fastapi.responses import Response

@router.get("/uploads/{job_id}/image")
def get_upload_image(
    job_id: str,
    cr: ChiefResident = Depends(get_chief_resident),
):
    """
    Get redacted image for completed upload.
    
    Returns the image with faces blurred and PHI text redacted.
    Only available for image uploads that have completed processing.
    """
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")
    
    job = cr.get_upload_job(job_id)
    if not job:
        raise HTTPException(404, "Upload not found")
    
    if job.status != "complete":
        raise HTTPException(400, "Upload not complete")
    
    if not job.redacted_image:
        raise HTTPException(404, "No redacted image available (not an image upload)")
    
    return Response(
        content=job.redacted_image,
        media_type="image/png",
        headers={
            "Content-Disposition": f'inline; filename="redacted_{job.filename}"'
        }
    )
```

Also update `UploadResultResponse` schema:

```python
class UploadResultResponse(BaseModel):
    job_id: str
    filename: str
    redacted_text: str
    spans: List[SpanInfo]
    pages: int
    processing_time_ms: float
    ocr_confidence: Optional[float] = None
    has_redacted_image: bool = False  # NEW: Indicates if image endpoint is available
```

And update the `get_upload_result` endpoint to include the flag:

```python
return UploadResultResponse(
    # ... existing fields ...
    has_redacted_image=result.get("redacted_image") is not None,
)
```

### 6. UI Changes (ChatArea.tsx / FileChip.tsx)

**Changes:**
- When upload completes and `has_redacted_image` is true, show preview/download link
- Add image modal or inline preview component

```typescript
// In api.ts, update UploadResultResponse:
export interface UploadResultResponse {
  job_id: string;
  filename: string;
  redacted_text: string;
  spans: SpanInfo[];
  pages: number;
  processing_time_ms: number;
  ocr_confidence: number | null;
  has_redacted_image: boolean;  // NEW
}

// Helper to get image URL:
export function getRedactedImageUrl(jobId: string): string {
  return `${API_BASE}/uploads/${jobId}/image`;
}
```

```tsx
// In FileChip.tsx or ChatArea.tsx, when showing completed image upload:
{result?.has_redacted_image && (
  <a 
    href={getRedactedImageUrl(attachment.jobId)} 
    target="_blank"
    className="view-redacted-image"
  >
    View Redacted Image
  </a>
)}
```

## Implementation Order

1. **ocr.py** — Add dataclasses and `extract_with_coordinates()` method
2. **extractor.py** — Update `ExtractionResult` and `ImageExtractor` to use new method
3. **jobs.py** — Add `redacted_image` field and update `complete_job()`
4. **processor.py** — Add `_redact_image_phi()` and wire it into `_process_job()`
5. **routes.py** — Add image endpoint and update response schema
6. **UI** — Add image preview/link

## Testing

### Unit test for offset mapping:
```python
def test_ocr_result_span_mapping():
    ocr_result = OCRResult(
        full_text="SAMPLE\nANDREW JASON\n01/07/1973",
        blocks=[
            OCRBlock("SAMPLE", [[0,0], [50,0], [50,20], [0,20]], 0.99),
            OCRBlock("ANDREW JASON", [[0,25], [100,25], [100,45], [0,45]], 0.98),
            OCRBlock("01/07/1973", [[0,50], [80,50], [80,70], [0,70]], 0.97),
        ],
        offset_map=[(0, 6, 0), (7, 19, 1), (20, 30, 2)],
        confidence=0.98,
    )
    
    # DOB span should map to block 2
    blocks = ocr_result.get_blocks_for_span(20, 30)
    assert len(blocks) == 1
    assert blocks[0].text == "01/07/1973"
```

### Integration test:
```python
def test_image_phi_redaction(tmp_path):
    # Create test image with text
    # Process through pipeline
    # Verify redacted_image bytes are present
    # Verify black rectangles are drawn at expected locations
```

## Notes

- **Block-level redaction:** This implementation redacts entire OCR blocks, not individual words. If a block contains "DOB: 01/07/1973", the whole block gets a black box. This is more conservative (redacts more) which is appropriate for Safe Harbor compliance.

- **Word-level redaction (future):** For finer-grained redaction, you'd need word-level bounding boxes. Options include Tesseract with hOCR output or PaddleOCR's word segmentation mode. Not needed for MVP.

- **Image format:** Redacted images are saved as PNG to avoid JPEG compression artifacts around the sharp edges of redaction boxes.

- **Memory consideration:** Storing `redacted_image` bytes in `FileJob` means keeping potentially large images in memory. For production with many concurrent uploads, consider writing to temp files or a cache instead.

- **Face blur + PHI redaction:** Both happen on the same image. Face blur happens first (in current code), then PHI text redaction happens after OCR. The final image has both.
