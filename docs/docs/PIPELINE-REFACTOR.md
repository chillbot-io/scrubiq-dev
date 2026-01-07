# Pipeline Refactor Summary

## The Problem

Previously, image files went through the full redaction pipeline at **upload time**, including:
- Detection
- Coreference resolution
- Tokenization

Then at **chat time**, the pre-tokenized text was combined with user's query and the pipeline ran **again**, causing:
1. **Coref couldn't link names** - it saw `[NAME_1]` tokens, not actual names
2. **Duplicate/inconsistent tokens** - "SAMPLE" and "ANDREW JASON" got separate tokens
3. **No linking across file + user content** - coref only ran on already-tokenized text

## The Fix

### New Architecture

**Upload time (visual redaction only):**
1. OCR → raw text + bounding boxes
2. `detect_for_visual_redaction()` → detection + merge only
3. Draw black boxes on image using detection spans
4. Store:
   - `extracted_text`: RAW OCR text (not tokenized)
   - `spans`: detection spans (for reference)
   - `redacted_image`: image with black boxes

**Chat time (full pipeline):**
1. Get raw `extracted_text` from file
2. Combine: `"[filename]\n{raw_text}\n\n---\n\nQuery: {user_query}"`
3. Run full pipeline **ONCE** on combined text:
   - Detection → Merge → **Coref** → Safe Harbor → Allowlist → Tokenize
4. Coref now sees actual names and can link them across file + user content
5. Single tokenization = consistent tokens

### Result

- "SAMPLE" and "ANDREW JASON" → same `[NAME_1]` token (coref links them)
- Names in file content linked to names in user's query
- Proper pronoun resolution ("he", "she", "they")

---

## Files Changed

### Backend

| File | Changes |
|------|---------|
| `chief_resident/core.py` | Added `detect_for_visual_redaction()` method |
| `chief_resident/files/processor.py` | Use detection-only for visual redaction, store raw text |
| `chief_resident/files/jobs.py` | Added `extracted_text` to result dict |
| `chief_resident/api/routes.py` | Use raw `extracted_text`, run pipeline once |

### Additional (from earlier session)

| File | Changes |
|------|---------|
| `chief_resident/detectors/patterns.py` | ID card address patterns, signature detection |
| `chief_resident/pipeline/coref.py` | `_link_partial_names()` for same-message linking |
| `chief_resident/pipeline/tokenizer.py` | NAME token pre-loading |
| `chief_resident/storage/tokens.py` | `get_name_token_mappings()` |
| `tests/conftest.py` | Containment matching for ADDRESS recall |
| `tests/accuracy/*.py` | Module-scoped fixtures (OOM fix) |

### Frontend

| File | Changes |
|------|---------|
| `src/api.ts` | Added `assistant_spans` type |
| `src/components/ChatArea.tsx` | Pass assistant spans for highlighting |
| `src/components/Header.tsx` | Model name formatting, font size |
| `src/components/ImagePreviewModal.tsx` | React Portal fix |
| `src/components/FileChip.tsx` | Thumbnail constraint fix |

---

## Installation

```bash
# Backend
cp backend/chief_resident/api/routes.py /path/to/chief_resident/api/
cp backend/chief_resident/core.py /path/to/chief_resident/
cp backend/chief_resident/files/processor.py /path/to/chief_resident/files/
cp backend/chief_resident/files/jobs.py /path/to/chief_resident/files/
cp backend/chief_resident/detectors/patterns.py /path/to/chief_resident/detectors/
cp backend/chief_resident/pipeline/coref.py /path/to/chief_resident/pipeline/
cp backend/chief_resident/pipeline/tokenizer.py /path/to/chief_resident/pipeline/
cp backend/chief_resident/storage/tokens.py /path/to/chief_resident/storage/

# Tests
cp backend/tests/conftest.py /path/to/tests/
cp backend/tests/accuracy/*.py /path/to/tests/accuracy/
cp backend/tests/security/*.py /path/to/tests/security/

# Frontend
cp frontend/src/api.ts /path/to/frontend/src/
cp frontend/src/components/*.tsx /path/to/frontend/src/components/
```

---

## Testing

After applying changes:

1. **Upload an image with names** (e.g., driver's license)
2. **Send a message referencing the person** (e.g., "What is this person's address?")
3. **Check:**
   - Same person gets same `[NAME_1]` token throughout
   - Coref links "SAMPLE" and "ANDREW JASON" 
   - No duplicate NAME tokens for same person
   - Image shows black boxes over detected PHI

---

## Visual Redaction Note

The visual redaction (black boxes on image) uses `detect_for_visual_redaction()` which runs detection + merge only. This may detect slightly different spans than the final tokenization (which includes coref, safe harbor, etc.).

This is intentional - **over-redacting the image is safe**. The important thing is that the text going to the LLM has proper coref linking.
