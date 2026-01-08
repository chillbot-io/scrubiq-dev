# Session 1 Fixes

## Summary

Added model loading timeout with blocking behavior and configurable detector disabling.

## Files Modified

1. **config.py** - New config fields
2. **core.py** - New `_wait_for_models()` method  
3. **detectors/orchestrator.py** - Check `disabled_detectors`

## New Config Fields

```python
# Model Loading Behavior
model_timeout_seconds: int = 45
on_model_timeout: str = "error"  # "error" | "degraded"
disabled_detectors: Set[str] = field(default_factory=set)
```

## Usage

### Default behavior (blocks until models ready, error on timeout)
```python
config = Config()
cr = ChiefResident(config, pin="123456")
result = cr.redact("John Smith")  # Waits up to 45s for models
```

### Degraded mode (pattern-only if models fail to load)
```python
config = Config(on_model_timeout="degraded")
```

### Disable specific detectors
```python
config = Config(disabled_detectors={"phi_bert", "pii_bert"})  # Pattern-only
config = Config(disabled_detectors={"financial", "government"})  # Skip domain-specific
```

## Valid detector names for `disabled_detectors`

- `checksum` - SSN/CC checksum validation
- `patterns` - Core regex patterns
- `additional_patterns` - EMPLOYER, AGE, HEALTH_PLAN_ID
- `secrets` - API keys, tokens, credentials
- `financial` - CUSIP, ISIN, crypto
- `government` - Classification markings, contracts
- `phi_bert` - ML model for PHI
- `pii_bert` - ML model for PII  
- `dictionaries` - Dictionary-based detection

## Behavior Changes

### Before
```python
cr.redact("text")  # Raises RuntimeError("MODELS_LOADING") if called too early
```

### After
```python
cr.redact("text")  # Blocks until models ready (up to 45s)
                   # Raises TimeoutError if timeout and on_model_timeout="error"
                   # Continues with patterns if on_model_timeout="degraded"
```

## To Apply

Copy these files to your repo:
- `config.py` → `chief_resident/config.py`
- `core.py` → `chief_resident/core.py`
- `orchestrator.py` → `chief_resident/detectors/orchestrator.py`
