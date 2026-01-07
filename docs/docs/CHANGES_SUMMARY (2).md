# Chief Resident - Fix Summary

## Changes Made (December 27, 2025)

### Phase 1: Critical Fixes

#### 1.1 PHI Debug Logging Removed ✅
**Files changed:**
- `chief_resident/core.py` - Replaced direct PHI logging with PHI-safe logger
- `chief_resident/api/routes.py` - Removed timing debug prints from unlock endpoint
- `ui/src/App.tsx` - Removed `[DEBUG]` console.logs
- `ui/src/components/Sidebar.tsx` - Removed `[DEBUG]` console.logs

**New file:**
- `chief_resident/logging_utils.py` - PHI-safe logging utilities

The new `PHISafeLogger` class automatically sanitizes potential PHI patterns before logging:
```python
from .logging_utils import get_phi_safe_logger

logger = get_phi_safe_logger(__name__)
logger.info("Processing", text=user_input)  # Auto-sanitized
logger.info_safe("Stats", tokens_created=5)  # Known-safe data
```

#### 1.2 File Upload Fix ✅
**Root cause:** `RuntimeError` from `process_file_async()` was not caught, resulting in:
- 500 error without proper CORS headers
- Browser couldn't read error body
- Frontend showed generic "Upload failed"

**Fix in `chief_resident/api/routes.py`:**
```python
try:
    job_id = cr.process_file_async(...)
except RuntimeError as e:
    if "MODELS_LOADING" in str(e):
        raise HTTPException(503, "File processing is initializing...")
    elif "not initialized" in str(e):
        raise HTTPException(503, "File processor not available...")
```

**Fix in `chief_resident/api/app.py`:**
- Added global exception handler that returns proper JSON with CORS
- Added origins for localhost:8741 (production mode)
- Added PATCH to allowed methods

#### 1.3 ADDRESS Collision - Regression Tests Added ✅
The bug was already fixed (word boundary `\b` after street suffix). Added regression tests:
- `test_mg_stat_not_address` - "325 mg stat" should not match
- `test_drinks_not_address` - "2-3 drinks" should not match
- `test_dosage_with_street_suffix` - Various dosages
- `test_valid_address_still_detected` - Real addresses still work

### Phase 2: Production Build

#### 2.1 Static File Serving ✅
**File changed:** `chief_resident/api/app.py`

FastAPI now serves static files from `ui/dist/` when it exists:
```python
if ui_dist.exists():
    app.mount("/assets", StaticFiles(directory=assets_dir))
    
    @app.get("/{path:path}")
    async def serve_spa(path: str):
        # Returns index.html for SPA routing
```

#### 2.2 API Path Consistency ✅
**Files changed:**
- `ui/vite.config.ts` - Removed rewrite rule, `/api/*` proxies directly
- `chief_resident/api/app.py` - Routes mounted at `/api` prefix only

Both dev and prod now use `/api/*` endpoints consistently.

#### 2.3 Startup Scripts ✅
**New files:**
- `start.sh` - Unix/Linux/macOS startup script
- `start.bat` - Windows startup script

Usage:
```bash
./start.sh        # Production mode (builds frontend if needed, opens browser)
./start.sh --dev  # Development mode (run npm dev separately)
```

#### 2.4 Environment Configuration ✅
**New file:** `.env.example`

Template with all configuration options documented.

---

## Files Modified

| File | Change Type |
|------|-------------|
| `chief_resident/logging_utils.py` | **NEW** - PHI-safe logging |
| `chief_resident/core.py` | Modified - Safe logging |
| `chief_resident/api/app.py` | Modified - Exception handler, static files, CORS |
| `chief_resident/api/routes.py` | Modified - Upload error handling, timing removed |
| `ui/src/App.tsx` | Modified - Debug logs removed |
| `ui/src/api.ts` | Modified - Updated comments |
| `ui/src/components/Sidebar.tsx` | Modified - Debug logs removed |
| `ui/vite.config.ts` | Modified - Proxy simplified |
| `tests/test_unit.py` | Modified - Regression tests added |
| `.env.example` | **NEW** - Config template |
| `start.sh` | **NEW** - Unix startup |
| `start.bat` | **NEW** - Windows startup |

---

## Testing

After applying changes:

```bash
# Run unit tests
pytest tests/test_unit.py -v

# Run regression tests only
pytest tests/test_unit.py -v -k "Regression"

# Test production mode
./start.sh  # or start.bat on Windows

# Test development mode
./start.sh --dev
# (then in another terminal: cd ui && npm run dev)
```

## File Upload Testing

1. Start the app
2. Wait for models to load (check `/api/status` - `models_ready: true`)
3. Try uploading a file
4. Should now show proper error message if models still loading

---

## Remaining Checklist Items (Not Implemented)

- [ ] Security headers middleware (Phase 3.1)
- [ ] Rate limiting on /unlock endpoint (Phase 3.3)
- [ ] API docs disabled in production (Phase 3.4)
- [ ] Request ID tracking (Phase 3.5)
- [ ] Full test infrastructure (Phase 4)
- [ ] SDK (Phase 5)
- [ ] UX polish (Phase 6)
