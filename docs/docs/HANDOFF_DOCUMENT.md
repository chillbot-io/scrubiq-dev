# Chief Resident - Session Handoff Document
## December 25, 2025

---

## PROJECT OVERVIEW

Chief Resident is a HIPAA-compliant PHI/PII detection and redaction system for healthcare AI applications. Desktop app using Tauri/Electron with React frontend and FastAPI Python backend.

**Stack:**
- Frontend: React + TypeScript + Vite (port 5173 dev)
- Backend: FastAPI + Uvicorn (port 8741)
- ML: ONNX models (PHI-BERT, PII-BERT, FastCoref)
- Database: SQLite + SQLCipher (encrypted)
- OCR: RapidOCR

**Key Directories:**
```
/mnt/d/chief_resident/
├── chief_resident/          # Python backend
│   ├── api/                 # FastAPI routes
│   │   ├── app.py          # App factory, lifespan
│   │   ├── routes.py       # All endpoints
│   │   └── dependencies.py # Singleton ChiefResident
│   ├── core.py             # Main orchestrator (THE PROBLEM FILE)
│   ├── pipeline/           # Detection pipeline
│   │   ├── coref.py        # Coreference (imports numpy)
│   │   ├── allowlist.py    # False positive filtering
│   │   └── ...
│   ├── detectors/
│   │   └── orchestrator.py # ML model loading (imports ONNX)
│   ├── files/              # File processing
│   │   └── __init__.py     # OCREngine, FileProcessor
│   └── llm_client.py       # Multi-provider LLM client
├── ui/                      # React frontend
│   └── src/
│       ├── App.tsx
│       ├── api.ts
│       ├── styles.css
│       └── components/
│           ├── ChatArea.tsx
│           ├── VaultScreen.tsx
│           ├── Sidebar.tsx
│           ├── RedactionPanel.tsx
│           └── FileChip.tsx
└── requirements.txt
```

---

## COMPLETED THIS SESSION

### 1. Transformers → Tokenizers Migration
- Removed `transformers` library (8MB, PyTorch warnings)
- Using standalone `tokenizers` library with JSON tokenizer files
- Files delivered: `ml_onnx.py`, `coref.py`, `export_tokenizers.py`

### 2. Clinical Labels False Positive Fix
- PHI-BERT was detecting "SSN" label as NAME entity
- Added `CLINICAL_LABELS` frozenset to `allowlist.py`
- Labels like "SSN", "DOB", "MRN" now filtered when detected as NAME type

### 3. File Upload Architecture Fix
- Problem: Frontend was concatenating file content into message, causing double-tokenization
- Solution: Backend accepts `file_ids` parameter, fetches file content internally
- Files updated: `routes.py`, `api.ts`, `ChatArea.tsx`

### 4. Lazy `__init__.py`
- Changed from eager imports to `__getattr__` lazy loading
- `from chief_resident.config import Config` no longer loads entire package

---

## CRITICAL ISSUE: 15-SECOND UNLOCK

### Root Cause
`core.py` has heavy imports at module level (lines 16-28):

```python
from .pipeline.coref import resolve_coreferences  # → numpy (2s)
from .detectors.orchestrator import DetectorOrchestrator  # → ONNX (6s)
from .files import FileProcessor, OCREngine  # → OCR (5s)
```

When `/unlock` API is called:
1. FastAPI imports `core.py`
2. All heavy modules load SYNCHRONOUSLY
3. Only THEN does `unlock()` run
4. Only THEN does background thread start

### Proof (timing test without backend running):
```
1. Import ChiefResident: 2.04s  ← Heavy imports here
2. Create instance: 0.08s
3. Unlock: 0.70s
   models_loading=True  ← Background thread starts, but damage done
```

### API timing (with backend):
```
POST /unlock: 15.443s  ← BLOCKED on imports
GET /status:  0.013s   ← Fast after loaded
```

### Solution: Lazy Imports in core.py

**Step 1: Remove heavy imports from top of file**

```python
# REMOVE these lines (around 16-28):
# from .pipeline.coref import resolve_coreferences
# from .detectors.orchestrator import DetectorOrchestrator  
# from .files import FileProcessor, OCREngine
```

**Step 2: Lazy import in background thread**

```python
def _load_detectors_background(self):
    """Load ML models in background thread."""
    # LAZY IMPORTS - only load when background thread runs
    from .detectors.orchestrator import DetectorOrchestrator
    from .files import OCREngine
    from .pipeline.coref import resolve_coreferences  # Pre-cache for later
    
    import logging
    logger = logging.getLogger(__name__)
    
    try:
        self._detectors = DetectorOrchestrator(self.config)
    except Exception as e:
        logger.error(f"Detector loading failed: {e}")
    
    # Initialize OCR here instead of unlock()
    try:
        self._ocr_engine = OCREngine(self.config.models_dir)
        if self._ocr_engine.is_available:
            logger.info("Pre-warming OCR engine...")
            self._ocr_engine.warm_up()
    except Exception as e:
        logger.warning(f"OCR warm-up failed: {e}")
    
    # Import FileProcessor after OCR ready
    from .files import FileProcessor
    self._file_processor = FileProcessor(
        chief_resident=self,
        ocr_engine=self._ocr_engine,
    )
    
    self._models_loading = False
```

**Step 3: Move OCR/FileProcessor init out of unlock()**

In `unlock()` around line 366, REMOVE:
```python
# DELETE these lines from unlock():
# self._ocr_engine = OCREngine(self.config.models_dir)
# self._file_processor = FileProcessor(...)
```

Initialize them as None in `__init__`:
```python
self._ocr_engine = None
self._file_processor = None
```

**Step 4: Lazy import coref in redact()**

In `redact()` method, add at top:
```python
def redact(self, text: str) -> RedactionResult:
    from .pipeline.coref import resolve_coreferences  # Lazy, cached after first call
    # ... rest of method
```

**Step 5: Guard file processor access**

Any method using `self._file_processor` needs a guard:
```python
def process_file_async(self, ...):
    if self._file_processor is None:
        raise RuntimeError("MODELS_LOADING: File processing not ready yet")
    # ...
```

### Expected Result After Fix
```
POST /unlock: ~0.7s (just KDF)
Background thread: 13s (user doesn't wait)
GET /status: 0.01s (immediate)
```

---

## UI ISSUES TO FIX

### 1. Chat Input Alignment

**Problem:** Input box at bottom of screen, content floats. Should be like Claude - input at bottom, content grows from top.

**Current (wrong):**
```
┌─────────────────────┐
│                     │
│                     │
│      [empty]        │
│                     │
│  ┌───────────────┐  │
│  │ Input box     │  │
│  └───────────────┘  │
└─────────────────────┘
```

**Desired:**
```
┌─────────────────────┐
│  [greeting/content] │
│                     │
│                     │
│                     │
│  ┌───────────────┐  │
│  │ Input box     │  │
│  └───────────────┘  │
└─────────────────────┘
```

**Fix in styles.css:**
```css
.chat-area {
  display: flex;
  flex-direction: column;
  height: 100%;
}

.chat-messages {
  flex: 1;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  /* Content aligns to top, scrolls when full */
}

.empty-state {
  /* Should be at top of chat-messages, not centered vertically */
  margin-top: 2rem;
  /* Remove any: align-self: center, justify-content: center on parent */
}

.chat-input-area {
  flex-shrink: 0;
  /* Remove any margin-top: auto */
}
```

### 2. User-Side Loading State

**Problem:** When models loading and user sends message, we show a fake assistant message with spinner. Wrong.

**Desired:** Show user's message immediately with a status indicator below it.

**In ChatArea.tsx, modify handleSubmit:**

```tsx
async function handleSubmit(e: React.FormEvent) {
  e.preventDefault();
  if (!input.trim() || isProcessing) return;

  const userText = input.trim();
  setInput('');
  
  // Create user message immediately with pending state
  const userMessage: Message = {
    id visiblecrypto.randomUUID(),
    role: 'user',
    content: userText,
    timestamp: new Date(),
    isPending: true,  // NEW: Track pending state
  };
  onNewMessage(userMessage, []);
  
  setLoadingStage('processing');
  
  try {
    const result = await chat(...);
    
    // Update user message with redaction info, clear pending
    onUpdateMessage(userMessage.id, {
      redacted_content: result.user_redacted,
      normalized_content: result.user_normalized,
      spans: result.spans,
      isPending: false,
    }, result.spans, result.conversation_id);
    
    // Add assistant message
    // ...
  }
}
```

**Render pending state on user message:**
```tsx
{messages.map((message) => (
  <div key={message.id} className={`message ${message.role}`}>
    <div className="message-content">
      {renderContent(message)}
    </div>
    {message.isPending && (
      <div className="message-pending">
        <ShieldIcon className="spin" />
        <span>Initializing secure conversation...</span>
      </div>
    )}
    {/* ... rest of message */}
  </div>
))}
```

**CSS for pending state:**
```css
.message-pending {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  margin-top: 0.5rem;
  font-size: 0.85rem;
  color: var(--text-muted);
}

.message-pending svg {
  width: 16px;
  height: 16px;
  animation: spin 1s linear infinite;
}

@keyframes spin {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}
```

### 3. Force Anthropic for Demo

**VaultScreen.tsx - Remove provider selector:**
```tsx
// DELETE the provider <select> and form-group
// Or hide it / hardcode
```

**ChatArea.tsx - Hardcode Claude:**
```tsx
// Remove PROVIDERS object or simplify to:
const MODEL = 'claude-3-5-haiku-20241022';  // Fast, cheap
// or
const MODEL = 'claude-sonnet-4-20250514';   // Smarter

// In handleSubmit:
const result = await chat(messageText, MODEL, 'anthropic', conversationId, fileIds);

// Remove provider selector from header
// Change footer to just show "Claude" instead of provider name
```

**api.ts - Update chat function call:**
```tsx
// Signature stays same, just always pass anthropic
chat(text, 'claude-3-5-haiku-20241022', 'anthropic', conversationId, fileIds)
```

### 4. Streaming Responses

**Backend (routes.py) - Add streaming endpoint:**
```python
from fastapi.responses import StreamingResponse
import asyncio

@router.post("/chat/stream")
async def chat_stream(
    req: ChatRequest, 
    cr: ChiefResident = Depends(get_chief_resident)
):
    """Streaming chat - returns SSE."""
    if not cr.is_unlocked:
        raise HTTPException(401, "Session not unlocked")
    
    async def generate():
        # Redact first (synchronous)
        message = req.text
        if req.file_ids:
            # ... build message with file content
            pass
        
        redaction = cr.redact(message)
        
        # Send redaction info first
        yield f"data: {json.dumps({'type': 'redaction', 'spans': [...], 'redacted': redaction.redacted})}\n\n"
        
        # Stream from LLM
        async for chunk in cr.chat_stream(redaction.redacted, req.model):
            yield f"data: {json.dumps({'type': 'token', 'text': chunk})}\n\n"
        
        yield f"data: {json.dumps({'type': 'done'})}\n\n"
    
    return StreamingResponse(generate(), media_type="text/event-stream")
```

**llm_client.py - Add streaming method:**
Need to check if MultiLLMClient has streaming support. Anthropic SDK supports:
```python
with client.messages.stream(...) as stream:
    for text in stream.text_stream:
        yield text
```

**Frontend (ChatArea.tsx) - Consume stream:**
```tsx
async function handleSubmitStreaming() {
  // ... create user message ...
  
  const response = await fetch('/api/chat/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, model, conversation_id, file_ids }),
  });
  
  const reader = response.body!.getReader();
  const decoder = new TextDecoder();
  
  let assistantMessage: Message = {
    id: crypto.randomUUID(),
    role: 'assistant',
    content: '',
    timestamp: new Date(),
  };
  onNewMessage(assistantMessage, []);
  
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    
    const chunk = decoder.decode(value);
    const lines = chunk.split('\n');
    
    for (const line of lines) {
      if (line.startsWith('data: ')) {
        const data = JSON.parse(line.slice(6));
        
        if (data.type === 'redaction') {
          // Update user message with spans
          onUpdateMessage(userMessage.id, { spans: data.spans, ... });
        } else if (data.type === 'token') {
          // Append to assistant message
          assistantMessage.content += data.text;
          onUpdateMessage(assistantMessage.id, { content: assistantMessage.content });
        }
      }
    }
  }
}
```

---

## FILES THAT NEED CHANGES

| File | Changes |
|------|---------|
| `chief_resident/core.py` | Lazy imports, move OCR/FileProcessor init to background |
| `chief_resident/api/routes.py` | Add `/chat/stream` endpoint (if streaming) |
| `chief_resident/llm_client.py` | Add streaming method for Anthropic |
| `ui/src/styles.css` | Fix chat input alignment |
| `ui/src/components/ChatArea.tsx` | User-side loading state, streaming consumption, remove provider selector |
| `ui/src/components/VaultScreen.tsx` | Remove provider selector |
| `ui/src/api.ts` | Already has `file_ids` support (done this session) |

---

## FILES ALREADY UPDATED THIS SESSION

These were delivered and should be in place:

1. **`chief_resident/__init__.py`** - Lazy imports via `__getattr__`
2. **`chief_resident/pipeline/allowlist.py`** - CLINICAL_LABELS filter
3. **`chief_resident/api/routes.py`** - file_ids support in /chat
4. **`ui/src/api.ts`** - fileIds parameter in chat()
5. **`ui/src/components/ChatArea.tsx`** - Passes file_ids instead of concatenating

---

## COMMANDS REFERENCE

```bash
# Activate venv
source venv/bin/activate

# Start backend
uvicorn chief_resident.api.app:app --host 127.0.0.1 --port 8741 --reload

# Start frontend (separate terminal)
cd ui && npm run dev

# Test unlock timing
python -c "
import time
from chief_resident.core import ChiefResident
t0 = time.time()
cr = ChiefResident()
print(f'Import+Create: {time.time()-t0:.2f}s')
t1 = time.time()
cr.unlock('642864')
print(f'Unlock: {time.time()-t1:.2f}s')
print(f'models_loading: {cr._models_loading}')
"

# Test API timing
curl -X POST -H "Content-Type: application/json" -d '{"pin":"642864"}' -w "\nTime: %{time_total}s\n" http://127.0.0.1:8741/unlock

# Test redaction
python -c "
from chief_resident.core import ChiefResident
cr = ChiefResident()
cr.unlock('642864')
result = cr.redact('Patient John Smith, SSN 123-45-6789')
for s in result.spans:
    print(f'{s.text:20} | {s.entity_type:15} | {s.detector}')
"
```

---

## PRIORITY ORDER

1. **Fix lazy imports in core.py** - Biggest impact, unlocks in <1s
2. **Fix CSS alignment** - Quick win, visible improvement
3. **Hardcode Anthropic** - Quick, simplifies demo
4. **User-side loading state** - Better UX during model loading
5. **Streaming responses** - Most complex, save for last

---

## GOTCHAS / NOTES

- PIN is `642864` for testing
- Database gets locked if backend running - stop uvicorn before running CLI tests
- `--reload` flag can cause re-imports, test without it for accurate timing
- Cross-conversation context disabled this session (set to 0) to debug file upload issue
- `pymupdf>=1.24.0` was added to requirements.txt for PDF support
- Anthropic model names: `claude-3-5-haiku-20241022`, `claude-3-5-sonnet-20241022`, `claude-sonnet-4-20250514`

---

## ORIGINAL REQUIREMENTS RECAP

User's exact words:
> "pin, unlock, after unlock, then start loading dependencies and models with a background process. This background process will block chats being sent... the user will just see the waiting icon on their side say 'Initializing secure conversation...' As soon as the redaction completes, the users redacted (or unredacted if not in private mode) appears. I want to see streaming chat on the chat side once we get a response. I want to switch to haiku or sonnet with anthropic instead of chatgpt/OpenAI. We should be setup for that, but I'm going to force it to be opinionated since it is just a demo."

---

End of handoff document.
