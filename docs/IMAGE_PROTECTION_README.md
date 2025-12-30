# Image Protection for Chief Resident

This module provides HIPAA Safe Harbor compliant image protection through:

1. **Metadata Stripping** - Removes all EXIF, XMP, IPTC, and document metadata
2. **Face Detection & Redaction** - Detects and blurs faces in images

## Why This Matters

### Metadata Contains PHI

| Metadata Field | PHI Risk |
|----------------|----------|
| GPS Coordinates | Reveals patient location |
| Author/Artist | Contains names |
| Device Serial Number | Unique identifier |
| Timestamps | Can be linked to medical events |
| **EXIF Thumbnail** | **May contain original UNREDACTED image** |

The thumbnail issue is critical: when you blur a face in an image, the EXIF thumbnail may still contain the original unblurred face. This module removes thumbnails along with all other metadata.

### Safe Harbor Requirements

HIPAA Safe Harbor (45 CFR § 164.514(b)(2)) requires removal of:
- **#16**: Biometric identifiers (fingerprints, voiceprints)
- **#17**: Full-face photographs and comparable images

This module addresses #17 by detecting and redacting faces.

## Installation

### Core Dependencies

```bash
pip install pillow numpy opencv-python-headless
```

### For PDF Metadata Stripping

```bash
pip install pikepdf
```

### For Office Document Stripping

```bash
pip install python-docx openpyxl
```

### For EXIF Manipulation (Testing)

```bash
pip install piexif
```

## Face Detection Models

Face detection requires ONNX models. Download and place in `{data_dir}/models/face_detection/`:

### Option 1: YOLOv8-face (Recommended)

Fast and accurate. ~6MB.

```bash
# Download from:
# https://github.com/akanametov/yolov8-face/releases

# Place as:
# {data_dir}/models/face_detection/yolov8n-face.onnx
```

### Option 2: SCRFD

High accuracy, good for small faces. ~30MB.

```bash
# Download from InsightFace:
# https://github.com/deepinsight/insightface/tree/master/detection/scrfd

# Place as:
# {data_dir}/models/face_detection/scrfd_10g_bnkps.onnx
```

### Option 3: UltraFace

Ultralight fallback. ~1MB.

```bash
# Download from:
# https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB

# Place as:
# {data_dir}/models/face_detection/ultraface_slim.onnx
```

**Recommendation**: Install at least YOLOv8-face. For maximum recall, install all three - the detector uses an ensemble approach and will use all available models.

## Usage

### Basic Metadata Stripping

```python
from chief_resident.files import MetadataStripper

stripper = MetadataStripper()

# Strip metadata from any supported file
with open("patient_photo.jpg", "rb") as f:
    data = f.read()

clean_data, result = stripper.strip(data, "patient_photo.jpg")

# Check what was removed
print(f"Removed {result.total_fields_removed} metadata fields")
print(f"Had GPS: {result.had_gps}")
print(f"Had Thumbnail: {result.had_thumbnail}")
print(f"Had Author: {result.had_author}")

# Save clean file
with open("patient_photo_clean.jpg", "wb") as f:
    f.write(clean_data)
```

### Face Detection and Redaction

```python
from chief_resident.files import FaceProtector
from pathlib import Path
import numpy as np
from PIL import Image

# Initialize with models directory
protector = FaceProtector(
    models_dir=Path("~/.chief_resident/models").expanduser(),
    method="blur",  # or "pixelate" or "fill"
)

# Load image
img = Image.open("patient_photo.jpg")
img_array = np.array(img)

# Process
result, redacted_array = protector.process(img_array)

print(f"Detected {result.faces_detected} faces")
print(f"Redaction applied: {result.redaction_applied}")

# Save redacted image
redacted_img = Image.fromarray(redacted_array)
redacted_img.save("patient_photo_redacted.jpg")
```

### Full Pipeline (Recommended)

```python
from chief_resident.files import MetadataStripper, FaceProtector
from pathlib import Path
import numpy as np
from PIL import Image
import io

def protect_image(data: bytes, filename: str, models_dir: Path) -> bytes:
    """
    Full image protection: metadata stripping + face redaction.
    
    CRITICAL: Order matters - strip metadata FIRST to remove thumbnails
    that may contain unredacted faces.
    """
    # Step 1: Strip ALL metadata (including thumbnails)
    stripper = MetadataStripper()
    clean_data, meta_result = stripper.strip(data, filename)
    
    if meta_result.had_thumbnail:
        print("WARNING: Removed EXIF thumbnail that may have contained unredacted image")
    
    # Step 2: Detect and redact faces
    protector = FaceProtector(models_dir=models_dir, method="blur")
    
    img = Image.open(io.BytesIO(clean_data))
    img_array = np.array(img)
    
    face_result, redacted_array = protector.process(img_array)
    
    if face_result.redaction_applied:
        print(f"Redacted {face_result.faces_detected} faces")
        
        # Save back to bytes
        redacted_img = Image.fromarray(redacted_array)
        output = io.BytesIO()
        
        if filename.lower().endswith('.jpg') or filename.lower().endswith('.jpeg'):
            redacted_img.save(output, format='JPEG', quality=95)
        else:
            redacted_img.save(output, format='PNG')
        
        return output.getvalue()
    
    return clean_data

# Usage
with open("patient_photo.jpg", "rb") as f:
    original = f.read()

protected = protect_image(
    original, 
    "patient_photo.jpg",
    Path("~/.chief_resident/models").expanduser()
)

with open("patient_photo_protected.jpg", "wb") as f:
    f.write(protected)
```

## Supported File Types

### Metadata Stripping

| Format | Metadata Removed |
|--------|------------------|
| JPEG | EXIF, XMP, IPTC, ICC, Comments, **Thumbnails** |
| PNG | tEXt, iTXt, zTXt, tIME, eXIf chunks |
| TIFF | EXIF, XMP |
| WebP | EXIF, XMP |
| GIF | Comments, Application extensions |
| BMP | (minimal metadata, re-encoded) |
| PDF | /Info dictionary, XMP, custom properties |
| DOCX | core.xml, app.xml, custom.xml, comments, revisions |
| XLSX | core.xml, app.xml, custom.xml, comments |
| PPTX | core.xml, app.xml, custom.xml, comments |

### Face Detection

| Format | Supported |
|--------|-----------|
| JPEG | ✅ |
| PNG | ✅ |
| TIFF | ✅ |
| WebP | ✅ |
| BMP | ✅ |
| GIF | ⚠️ First frame only |
| PDF | ❌ (extract images first) |

## Configuration

### Face Detection Threshold

```python
# More aggressive (catches more faces, more false positives)
protector = FaceProtector(models_dir, confidence_threshold=0.3)

# Balanced (default)
protector = FaceProtector(models_dir, confidence_threshold=0.4)

# Conservative (fewer false positives, may miss some faces)
protector = FaceProtector(models_dir, confidence_threshold=0.6)
```

For HIPAA compliance, we recommend the aggressive setting (0.3) - it's better to blur a non-face than miss a face.

### Redaction Methods

```python
# Gaussian blur (default) - clearly indicates redaction
protector = FaceProtector(models_dir, method="blur")

# Pixelation - visible but anonymized  
protector = FaceProtector(models_dir, method="pixelate")

# Solid black fill - maximum privacy
protector = FaceProtector(models_dir, method="fill")
```

## DICOM Warning

DICOM files require specialized de-identification tools:

- [RSNA Clinical Trial Processor (CTP)](https://www.rsna.org/practice-tools/clinical-trial-processor)
- [deid](https://pydicom.github.io/deid/)
- [DicomCleaner](https://www.dclunie.com/dicom3tools.html)

This module will detect DICOM files and warn that specialized handling is required.

## Testing

```bash
# Run all image protection tests
pytest tests/unit/files/test_image_protection.py -v

# Run just security tests
pytest tests/unit/files/test_image_protection.py -v -k "Security"

# Run performance tests
pytest tests/unit/files/test_image_protection.py -v -m "performance"
```

## Audit Logging

Both modules provide audit-safe output that doesn't contain PHI:

```python
# Metadata stripping audit
result.to_audit_dict()
# {
#     "original_hash": "a1b2c3d4...",
#     "stripped_hash": "e5f6g7h8...",
#     "total_fields_removed": 15,
#     "had_thumbnail": True,
#     "had_gps": True,
#     "had_author": True,
#     ...
# }

# Face detection audit  
face_result.to_audit_dict()
# {
#     "original_hash": "a1b2c3d4...",
#     "faces_detected": 2,
#     "redaction_applied": True,
#     "redaction_method": "blur",
#     "detectors_used": ["yolov8-face", "scrfd"],
#     ...
# }
```

Note: Face coordinates are NOT included in audit output to prevent re-identification.

## Performance

| Operation | Typical Time | Notes |
|-----------|--------------|-------|
| Metadata strip (JPEG) | 20-50ms | Depends on metadata size |
| Metadata strip (4K JPEG) | 200-500ms | Large images |
| Face detection (YOLOv8) | 50-150ms | Per image |
| Face detection (ensemble) | 100-300ms | All models |
| Full pipeline | 150-500ms | Strip + detect + redact |

First call is slower due to model loading. Use `warm_up()` after application start.
