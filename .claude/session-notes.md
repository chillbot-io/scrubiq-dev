# Claude Code Session Notes

## Latest Session: Image Protection Test Coverage (Jan 2026)

### What We Accomplished

Built comprehensive test suite for `chief_resident/image_protection/` module (~3,063 lines, previously zero tests):

**Test Files Created:**
- `tests/test_image_protection/test_metadata_stripper.py` - 55 tests
- `tests/test_image_protection/test_barcode_detection.py` - 47 tests
- `tests/test_image_protection/test_face_detection.py` - ~40 tests
- `tests/test_image_protection/test_signature_detection.py` - ~30 tests
- `tests/test_image_protection/test_image_phi_processor.py` - ~60 tests (orchestrator + E2E)
- `tests/fixtures/generate_samples.py` - Generates synthetic test fixtures

**Bugs Found & Fixed:**
1. `metadata_stripper.py` - `had_author`/`had_device_id` used exact match instead of substring match
2. `barcode_detection.py` - Bool array handling for 1-bit QR images (PIL mode '1')
3. `barcode_detection.py` - Blur redaction broke on grayscale images
4. `image_phi_processor.py` - Wrong relative imports, wrong model path

**Current Test Results:** 110+ passed, ~60 skipped (graceful skips when optional deps missing)

---

## User's Workflow & Preferences

### Development Setup
- **Local:** Windows/WSL at `/mnt/d/chief_resident/` - uses `python3`
- **Server:** `scrubiq` at `/root/chief-resident/` - uses `python` (in `.venv`)
- **Sync method:** Prefers rsync for quick iterations, git for commits
- **Watch out:** Server may be on different git branch than expected!

### Git Branches
- Test coverage work done on: `claude/fix-hetzner-ssh-auth-3U7pT`
- Server was previously on: `claude/general-session-cD4kZ`
- Always verify branch with `git branch` before assuming code is synced

### Models Location
Models are at **project root** in `.chief_resident/models/` (NOT inside package):
```
chief-resident/.chief_resident/models/
├── face_detection_yunet_2023mar.onnx  # YuNet face detection (228KB)
├── yolox_signature.onnx               # Signature detection (8.8MB)
├── phi_bert.onnx                      # PHI detection
├── pii_bert.onnx                      # PII detection
└── ...
```

### User Preferences
- Likes planful, methodical approach - discuss strategy before diving in
- Appreciates documentation (deps in requirements.txt, comments explaining why)
- Prefers fixing technical debt when encountered rather than leaving it
- Values tests that gracefully skip when optional deps unavailable
- Wants both "defensive" (don't break) and "offensive" (find bugs) tests
- Commit messages should be descriptive

---

## Key File Locations

```
chief-resident/
├── .chief_resident/models/          # ONNX models (gitignored)
├── chief_resident/image_protection/ # Production code
│   ├── metadata_stripper.py         # EXIF/PNG/PDF/Office metadata
│   ├── barcode_detection.py         # pyzbar QR/barcode detection
│   ├── face_detection.py            # YuNet face detection
│   ├── signature_detection.py       # YOLOX signature detection
│   └── image_phi_processor.py       # Orchestrator for all detectors
├── tests/test_image_protection/     # Test suite
│   ├── test_metadata_stripper.py
│   ├── test_barcode_detection.py
│   ├── test_face_detection.py
│   ├── test_signature_detection.py
│   └── test_image_phi_processor.py
└── tests/fixtures/                  # Test data
    ├── generate_samples.py          # Run to create fixtures
    ├── images/barcodes/             # QR codes, CODE128, etc.
    ├── images/faces/                # Placeholder - needs real faces
    ├── images/signatures/           # Synthetic signatures
    └── metadata/                    # JPEG, PNG, PDF, Office files
```

---

## What's Left / Future Work

1. **Real face/signature samples** - Current fixtures are placeholders; add real images for actual detection testing
2. **Handwriting detection** - Marked TODO in code, YOLOX model not trained yet
3. **CI/CD integration** - Tests designed to skip gracefully on minimal environments
4. **Coverage metrics** - Target was 75-80% for image_protection module

---

## Common Issues & Solutions

### "dubious ownership" git error on server
```bash
git config --global --add safe.directory /root/chief-resident
```

### pyzbar not detecting QR codes
- QR images from `qrcode` library are mode '1' (1-bit bool)
- Fixed in `barcode_detection.py` to convert bool arrays properly
- Regenerate fixtures: `python tests/fixtures/generate_samples.py`

### Tests skipping unexpectedly
- Check if dependencies installed: `cv2`, `pyzbar`, `pikepdf`
- Check if models present in `.chief_resident/models/`
- Run fixture generator if images missing

### Server on wrong branch
```bash
git fetch origin
git checkout claude/fix-hetzner-ssh-auth-3U7pT
# or merge: git merge origin/claude/fix-hetzner-ssh-auth-3U7pT
```
