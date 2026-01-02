# Code Cleanup Summary

## Files Deleted (Dead Code)
```
- chief_resident/pipeline_coref.py      (29KB) - Duplicate of pipeline/coref.py
- chief_resident/pipeline_tokenizer.py  (8KB)  - Duplicate of pipeline/tokenizer.py  
- chief_resident/storage_tokens.py      (11KB) - Duplicate of storage/tokens.py
- chief_resident/diagnose_entity_tracking.py (22KB) - Debug script, unused
```
**Total removed: ~70KB**

## Critical Bug Fixed
**File:** `chief_resident/files/ocr.py`
```python
# BEFORE (broken):
from typing import List, Optional, Tuple, Union
# Image.Image used in type hints but PIL never imported

# AFTER (fixed):
from typing import List, Optional, Tuple, Union, TYPE_CHECKING
if TYPE_CHECKING:
    from PIL import Image
```

## Import Cleanup (62 warnings fixed)

### Files with import fixes:
| File | Removed Imports |
|------|-----------------|
| core.py | GatewayResponse, duplicate AnthropicClient |
| canary.py | hashlib, datetime, Optional |
| llm_client.py | field, Any |
| server.py | Optional |
| sdk.py | Union, Path |
| logging_utils.py | Optional |
| storage/conversations.py | Any |
| api/settings.py | Config |
| files/processor.py | asyncio, hashlib, as_completed, Tuple, ExtractionResult, PageInfo |
| image_protection/metadata_stripper.py | Dict, Set, Union |
| image_protection/image_phi_processor.py | Union |
| image_protection/signature_detection.py | Union |
| image_protection/barcode_detection.py | Union |

## Remaining Warnings (32 - safe to ignore)

Most remaining warnings are:
1. **Conditional imports** - `sqlcipher3`, `torch` imported in try/except blocks
2. **F-strings without placeholders** - Should be regular strings, cosmetic issue
3. **Loop variable shadowing** - Variable named `Span` shadows import, safe but flagged
4. **Unused variables in error handlers** - Assigned in try blocks for error cases

## Still Needs Attention

### Replace AGPL Signature Detector
The file `chief_resident/image_protection/signature_detection.py` still references the AGPL-licensed YOLOv8 model. Replace with the YOLOX version once training completes:

```bash
mv chief_resident/image_protection/signature_detection.py \
   chief_resident/image_protection/signature_detection_agpl_backup.py
# Copy signature_detection_yolox.py as signature_detection.py
```

## Metrics

| Metric | Before | After | Change |
|--------|--------|-------|--------|
| Python files | 72 | 68 | -4 |
| Pyflakes warnings | 94 | 32 | -62 |
| Dead code | 70KB | 0 | -70KB |
| Critical bugs | 1 | 0 | -1 |
