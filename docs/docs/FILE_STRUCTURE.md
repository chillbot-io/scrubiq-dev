# Chief Resident - File Structure

```
chief-resident-main/
├── check_vault.py                     # ✏️ NEW: Vault diagnostic/reset script
│
├── chief_resident/                    # Python backend
│   ├── api/
│   │   └── routes.py                  # ✏️ MODIFIED: Added /chat/stream SSE endpoint
│   │
│   ├── files/
│   │   └── __init__.py                # ✏️ MODIFIED: Lazy imports via __getattr__
│   │
│   ├── core.py                        # ✏️ MODIFIED: Lazy imports, background model loading
│   └── llm_client.py                  # ✏️ MODIFIED: Added chat_stream() methods
│
└── ui/src/                            # React/TypeScript frontend
    ├── App.tsx                        # ✏️ MODIFIED: Added handleUpdateMessage
    ├── api.ts                         # ✏️ MODIFIED: Added isPending, chatStream()
    ├── styles.css                     # ✏️ MODIFIED: Pending state, alignment fixes
    └── components/
        ├── ChatArea.tsx               # ✏️ MODIFIED: Streaming UI, pending state
        └── VaultScreen.tsx            # ✏️ MODIFIED: Removed provider selector
```

## Key Changes

| File | Purpose |
|------|---------|
| `check_vault.py` | Diagnose slow unlocks, reset vault for fast KDF |
| `files/__init__.py` | Lazy import OCREngine, FileProcessor (avoids loading at startup) |
| `core.py` | Heavy imports moved to background thread |
| `llm_client.py` | Streaming support for Claude API |
| `routes.py` | `/chat/stream` SSE endpoint |
| `ChatArea.tsx` | Real-time streaming UI, user message shows immediately |

## Usage

```bash
# If unlock is slow (legacy vault):
python check_vault.py --reset

# Then start normally:
uvicorn chief_resident.api.app:app --port 8741
cd ui && npm run dev
```
