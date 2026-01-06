# Core.py Refactor — From 1,612 to 585 Lines

## Summary

| File | Before | After |
|------|--------|-------|
| `core.py` | 1,612 | **585** |
| `types.py` | 272 | 341 |
| `prompts.py` | — | 18 |
| `mixins/` | — | 646 |
| **Total** | 1,884 | 1,590 |

## File Structure

```
chief_resident/
├── core.py                    # 585 lines (REPLACED)
├── types.py                   # 341 lines (MODIFIED - added result types)
├── prompts.py                 # 18 lines (NEW)
├── mixins/                    # NEW DIRECTORY
│   ├── __init__.py           # 15 lines
│   ├── chat.py               # 242 lines
│   ├── conversation.py       # 106 lines
│   ├── file.py               # 136 lines
│   ├── llm.py                # 60 lines
│   └── token.py              # 87 lines
└── api/
    └── routes/
        └── core.py           # MODIFIED (import change)
```

## Installation

Copy these files to your `chief_resident/` directory:

```bash
# From the refactored/ folder:
cp core.py /path/to/chief_resident/
cp types.py /path/to/chief_resident/
cp prompts.py /path/to/chief_resident/
cp -r mixins/ /path/to/chief_resident/
cp api_routes/core.py /path/to/chief_resident/api/routes/
```

## What Changed

### 1. `core.py` (585 lines)

Now uses multiple inheritance with mixins:

```python
class ChiefResident(LLMMixin, ChatMixin, ConversationMixin, TokenMixin, FileMixin):
```

**Keeps:**
- `__init__`, properties, `unlock()`, `lock()`
- `redact()`, `restore()`, `detect_for_visual_redaction()`
- Background loaders, `close()`

**Moved to mixins:**
- LLM management → `LLMMixin`
- Chat/title generation → `ChatMixin`
- Conversation CRUD → `ConversationMixin`
- Token/review management → `TokenMixin`
- File processing → `FileMixin`

### 2. `types.py` (341 lines)

Added result dataclasses (moved from core.py):
- `RedactionResult`
- `RestorationResult`
- `ChatResult`

### 3. `prompts.py` (18 lines, NEW)

Contains `SYSTEM_PROMPT` constant.

### 4. `mixins/` (646 lines total, NEW)

| Mixin | Lines | Methods |
|-------|-------|---------|
| `LLMMixin` | 60 | `has_llm`, `list_llm_providers`, `list_llm_models`, `get_llm_client`, `is_llm_ready` |
| `ChatMixin` | 242 | `chat`, `generate_title`, `_build_llm_messages`, `_get_cross_conversation_context` |
| `ConversationMixin` | 106 | `create_conversation`, `list_conversations`, `get_conversation`, `update_conversation`, `delete_conversation`, `set_current_conversation`, `add_message`, `delete_message` |
| `TokenMixin` | 87 | `get_tokens`, `delete_token`, `get_pending_reviews`, `approve_review`, `reject_review`, `verify_audit_chain`, `get_audit_entries` |
| `FileMixin` | 136 | `process_file`, `process_file_async`, `get_upload_job`, `get_upload_result`, `get_redacted_image`, `list_upload_jobs` |

### 5. `api/routes/core.py`

Changed one import:
```python
# Before
from ...core import ChiefResident, SYSTEM_PROMPT

# After
from ...core import ChiefResident
from ...prompts import SYSTEM_PROMPT
```

## Backward Compatibility

All existing imports still work:

```python
# These all work unchanged:
from chief_resident.core import ChiefResident
from chief_resident.core import RedactionResult, RestorationResult, ChatResult
from chief_resident.core import SYSTEM_PROMPT
```

## Input Validation (Bonus Fix)

Added to `redact()`:

```python
if not isinstance(text, str):
    raise TypeError("text must be a string")
if len(text) > MAX_TEXT_LENGTH:
    raise ValueError(f"Text length {len(text):,} exceeds maximum...")
```

This fixes the hanging test `test_phi_not_in_validation_errors`.

## HN Defense

When someone opens `core.py`, they'll see:

1. **585 lines** — clean, focused
2. **Clear composition** — `class ChiefResident(LLMMixin, ChatMixin, ...)`
3. **Single responsibility** — core just does redact/restore/auth
4. **Well-organized mixins** — domain-specific groupings

If challenged: "The mixins handle domain-specific operations (chat, files, tokens). Core handles the security-critical pipeline (detection, tokenization, encryption). This separation makes the security-critical code easier to audit."
