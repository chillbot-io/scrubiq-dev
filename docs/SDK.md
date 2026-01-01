# Chief Resident SDK

> Privacy Infrastructure That Just Works

## Installation

```bash
pip install chief-resident

# With ML models (recommended)
pip install chief-resident[ml]

# Everything
pip install chief-resident[all]
```

## Quick Start

```python
from chief_resident import redact

result = redact("Patient John Smith, SSN 123-45-6789")
print(result.text)  # "Patient [NAME_1], SSN [SSN_1]"
```

That's it. Zero config. It just works.

## Core Verbs

| Verb | What it does | Returns |
|------|--------------|---------|
| `redact(text)` | Detect PHI, replace with tokens | `RedactionResult` |
| `restore(text, mapping)` | Replace tokens with originals | `str` |
| `scan(text)` | Detect only, no tokenization | `ScanResult` |
| `chat(message)` | Redact → LLM → Restore | `ChatResult` |

## Progressive Disclosure

### Level 0: Just works
```python
from chief_resident import redact

safe_text = redact("Patient John Smith")
```

### Level 1: I want control
```python
from chief_resident import Redactor

r = Redactor(confidence_threshold=0.9)
result = r.redact(text)
```

### Level 2: I want everything
```python
from chief_resident import Redactor

r = Redactor(
    confidence_threshold=0.85,
    entity_types=["NAME", "SSN", "DOB"],
    allowlist=["Mayo Clinic", "Tylenol"],
    safe_harbor=True,
    device="cuda",
)
```

## Working with Results

```python
result = redact("Patient John Smith, SSN 123-45-6789")

result.text          # "[NAME_1] has SSN [SSN_1]"
result.spans         # [Span(start=0, end=10, type="NAME", ...)]
result.tokens        # ["[NAME_1]", "[SSN_1]"]
result.mapping       # {"[NAME_1]": "John Smith", "[SSN_1]": "123-45-6789"}
result.stats         # {"detections": 2, "time_ms": 12.5}

# Restore original values
original = restore(result.text, result.mapping)
# "Patient John Smith, SSN 123-45-6789"

# JSON serialization
result.to_dict()
result.to_json()
```

## Scanning Without Tokenization

```python
from chief_resident import scan

result = scan("Patient John Smith")

if result.has_phi:
    print(f"Found: {result.types_found}")  # {"NAME"}
    for span in result.spans:
        print(f"  {span.entity_type}: {span.text}")
```

## Chat with LLM

```python
from chief_resident import chat

# Automatically: redact → send to LLM → restore
result = chat("Summarize John Smith's condition")
print(result.response)  # Response with "John Smith" restored
```

## Configuration

### Via Environment Variables

```bash
export CHIEF_RESIDENT_THRESHOLD=0.9
export CHIEF_RESIDENT_DEVICE=cuda
export CHIEF_RESIDENT_ALLOWLIST="Mayo Clinic,Tylenol"
```

### Via Constructor

```python
r = Redactor(
    # Thresholds
    confidence_threshold=0.85,
    thresholds={"NAME": 0.7, "SSN": 0.99},
    
    # What to detect
    entity_types=["NAME", "SSN", "DOB"],
    exclude_types=["EMAIL"],
    
    # Allowlist
    allowlist=["Tylenol", "Aspirin"],
    allowlist_file="./allowlist.txt",
    
    # Behavior
    safe_harbor=True,
    coreference=True,
    
    # Performance
    device="cuda",
    workers=4,
)
```

### Per-Call Override

```python
# Override just for this call
result = r.redact(
    text,
    confidence_threshold=0.95,
    allowlist=["Dr. House"],
)
```

## Async Support

```python
# Same API, just add 'a' prefix
result = await r.aredact(text)
result = await r.ascan(text)
result = await r.achat(message)
```

## Server Mode

```bash
# Start headless server
chief-resident-server

# With options
chief-resident-server --host 0.0.0.0 --port 8080 --workers 4

# Via environment
CHIEF_RESIDENT_WORKERS=4 chief-resident-server
```

## API Reference

### RedactionResult

| Field | Type | Description |
|-------|------|-------------|
| `text` | `str` | Redacted text with tokens |
| `spans` | `list[Span]` | Detected PHI spans |
| `tokens` | `list[str]` | Tokens created |
| `mapping` | `dict` | Token → original value |
| `stats` | `dict` | Processing statistics |
| `error` | `str?` | Error message if failed |

### ScanResult

| Field | Type | Description |
|-------|------|-------------|
| `spans` | `list[Span]` | Detected PHI spans |
| `has_phi` | `bool` | True if any PHI detected |
| `types_found` | `set[str]` | Entity types found |
| `stats` | `dict` | Processing statistics |

### Span

| Field | Type | Description |
|-------|------|-------------|
| `start` | `int` | Start position in text |
| `end` | `int` | End position in text |
| `text` | `str` | Original text |
| `entity_type` | `str` | Type (NAME, SSN, etc.) |
| `confidence` | `float` | Detection confidence 0-1 |
| `detector` | `str` | Which detector found it |
| `token` | `str?` | Assigned token |

## Error Handling

The SDK never crashes on bad input:

```python
# Empty input → returns empty result with warning
result = redact(None)
# RedactionResult(text="", warning="Empty input")

# Detection fails → returns original with error
result = redact(weird_input)
# RedactionResult(text=weird_input, error="...")
```

## For Persistent Storage

Use `ChiefResident` for token persistence and audit logging:

```python
from chief_resident import ChiefResident

with ChiefResident(pin="1234") as cr:
    result = cr.redact(text)
    # Tokens persist across sessions
    # Audit log maintained
```

## Environment Variables Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `CHIEF_RESIDENT_THRESHOLD` | `0.85` | Confidence threshold |
| `CHIEF_RESIDENT_DEVICE` | `auto` | `auto`, `cuda`, `cpu` |
| `CHIEF_RESIDENT_WORKERS` | `1` | Parallel workers |
| `CHIEF_RESIDENT_SAFE_HARBOR` | `true` | HIPAA Safe Harbor |
| `CHIEF_RESIDENT_COREFERENCE` | `true` | Resolve pronouns |
| `CHIEF_RESIDENT_ALLOWLIST` | | Comma-separated values |
| `CHIEF_RESIDENT_ENTITY_TYPES` | | Types to detect |
| `CHIEF_RESIDENT_EXCLUDE_TYPES` | | Types to skip |
| `ANTHROPIC_API_KEY` | | For chat() function |
