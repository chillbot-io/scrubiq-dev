# Thinking Indicator Fix

This update makes unlock fast and shows a "thinking" animation while models load in background.

## Changes

### Backend (`chief_resident/core.py`)
- **No longer blocks** on model loading during `redact()`
- If models still loading, raises `RuntimeError("MODELS_LOADING")` immediately
- Unlock is now fast (~1s for KDF), models load in background thread

### Frontend (`ui/src/components/ChatArea.tsx`)
- Added `initializing` to LoadingStage type
- Shows "Initializing detection models..." banner when models not ready
- If user tries to send while models loading, shows friendly message
- Updated loading messages:
  - `Securing message...` (during redaction)
  - `[Provider] is thinking...` (waiting for LLM)

### Styles (`ui/src/styles.css`)
- Added `.models-loading-banner` styles for the initializing indicator

## Installation

Copy these files over your existing installation:

```
chief-resident/
├── chief_resident/
│   └── core.py              ← Replace
└── ui/
    └── src/
        ├── styles.css       ← Replace
        └── components/
            └── ChatArea.tsx ← Replace
```

## Expected Behavior

1. **Unlock**: ~1 second (just KDF)
2. **Models loading**: 6-8 seconds in background
3. **During loading**: Banner shows "Initializing detection models..."
4. **If user sends message while loading**: Shows "Still initializing..." message
5. **After models ready**: Normal operation, shield pulse animation during processing
