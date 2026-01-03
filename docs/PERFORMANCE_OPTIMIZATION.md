# Chief Resident Performance Optimization Guide

## Current Bottlenecks Identified

### Issue 1: 15 seconds before vault screen appears

**Root Cause:** The FastAPI lifespan event creates a `ChiefResident` instance synchronously before the app starts serving requests. While the `ChiefResident.__init__` itself is fast (~17ms), the **cold start of Python + importing all modules** on first request adds significant delay.

Key imports happening at module load time in `core.py`:
- `storage` module (Database, TokenStore, etc.)
- `pipeline` modules (normalizer, merger, tokenizer, etc.)
- `gateway`, `llm_client`, `review` modules
- `crypto` modules

### Issue 2: 10-15 seconds for file chip/send button to enable

**Root Cause:** After unlock, three background threads load heavy dependencies:

1. **LLM Thread** (`_load_llm_background`): Imports Anthropic SDK (~2-6s)
2. **Detector Thread** (`_load_detectors_background`): Loads ONNX models (~3-8s)
   - PHI-BERT ONNX model
   - PII-BERT ONNX model
   - FastCoref model (if available)
3. **OCR Thread** (`_load_ocr_background`): Loads RapidOCR (~1-3s)

The threads only START after unlock completes (including 500ms timing jitter).

---

## Optimization Strategies

### Strategy 1: Preload Models During PIN Entry (High Impact)

Start loading models during app startup, not after unlock. By the time the user enters their PIN, models will likely be loaded.

**Changes to `core.py`:**

```python
class ChiefResident:
    # Add class-level preloading flag
    _preload_started = False
    _preloaded_detectors = None
    _preloaded_ocr = None
    
    @classmethod
    def preload_models_async(cls, config: Config = None):
        """Start loading models in background. Call during app startup."""
        if cls._preload_started:
            return
        cls._preload_started = True
        
        config = config or Config()
        
        def _preload():
            # Load detectors
            try:
                from .detectors.orchestrator import DetectorOrchestrator
                cls._preloaded_detectors = DetectorOrchestrator(config)
                logger.info("Detectors preloaded")
            except Exception as e:
                logger.error(f"Detector preload failed: {e}")
            
            # Load OCR
            try:
                from .files import OCREngine
                ocr = OCREngine(config.models_dir)
                if ocr.is_available:
                    ocr.warm_up()
                cls._preloaded_ocr = ocr
                logger.info("OCR preloaded")
            except Exception as e:
                logger.warning(f"OCR preload failed: {e}")
        
        thread = threading.Thread(target=_preload, daemon=True, name="preloader")
        thread.start()
```

**Changes to `api/app.py`:**

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _cr_instance
    
    # Start preloading models immediately (runs while user enters PIN)
    from ..core import ChiefResident
    ChiefResident.preload_models_async(app_config)
    
    # ... rest of lifespan
```

**Changes to `unlock()` in `core.py`:**

```python
def _load_detectors_background(self):
    """Use preloaded detectors if available."""
    if ChiefResident._preloaded_detectors is not None:
        self._detectors = ChiefResident._preloaded_detectors
        self._models_loading = False
        logger.info("Using preloaded detectors")
        return
    
    # ... existing loading code as fallback
```

### Strategy 2: Parallel SDK Import (Medium Impact)

Import Anthropic/OpenAI SDKs in parallel during app startup:

```python
# In api/app.py, add to lifespan:
import threading

def _preload_sdks():
    try:
        import anthropic
        logger.debug("Anthropic SDK preloaded")
    except ImportError:
        pass
    try:
        import openai
        logger.debug("OpenAI SDK preloaded")
    except ImportError:
        pass

# Start during lifespan
threading.Thread(target=_preload_sdks, daemon=True).start()
```

### Strategy 3: Optimize ONNX Model Loading (High Impact)

ONNX Runtime supports saving optimized session graphs. Create a warmup script:

**New file: `scripts/warmup_models.py`:**

```python
#!/usr/bin/env python3
"""Pre-warm ONNX models by running inference once.

This creates optimized execution graphs that are cached by the OS.
Run this after installing/updating models.
"""

import time
from pathlib import Path
from chief_resident.config import Config
from chief_resident.detectors.orchestrator import DetectorOrchestrator

def warmup():
    print("Warming up models...")
    config = Config()
    
    t0 = time.time()
    orchestrator = DetectorOrchestrator(config)
    print(f"  Model load: {time.time() - t0:.2f}s")
    
    # Run inference on sample text to trigger JIT optimization
    sample = "Patient John Smith (DOB: 01/15/1980) was seen today."
    t0 = time.time()
    spans = orchestrator.detect(sample)
    print(f"  First inference: {time.time() - t0:.2f}s")
    
    # Second inference should be faster (cached)
    t0 = time.time()
    spans = orchestrator.detect(sample)
    print(f"  Cached inference: {time.time() - t0:.2f}s")
    
    print("Warmup complete!")

if __name__ == "__main__":
    warmup()
```

### Strategy 4: Use INT8 Quantized Models (High Impact)

Your code already supports `{model_name}_int8.onnx` files. Ensure you're using quantized models:

```bash
# Quantize models (run once during deployment)
python -m onnxruntime.quantization.preprocess \
    --input models/phi_bert.onnx \
    --output models/phi_bert_int8.onnx

# Or use dynamic quantization
python -c "
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic('models/phi_bert.onnx', 'models/phi_bert_int8.onnx', weight_type=QuantType.QInt8)
"
```

INT8 models are ~4x smaller and ~2x faster on CPU.

### Strategy 5: Optimize ONNX Session Options (Implemented)

Updated `ml_onnx.py` with Intel-optimized settings:

```python
sess_options = ort.SessionOptions()

# Graph optimization - all optimizations enabled
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

# Cache optimized graph to disk (BIGGEST WIN)
# First load: ~2-3s (optimizes + saves)
# Subsequent loads: ~0.5-1s (loads cached)
sess_options.optimized_model_filepath = str(onnx_path) + ".ort_optimized"

# Thread config for Intel MKL
cpu_count = os.cpu_count() or 4
sess_options.intra_op_num_threads = min(4, cpu_count)  # Within-op parallelism
sess_options.inter_op_num_threads = min(2, max(1, cpu_count // 4))  # Between-op parallelism

# Memory optimization
sess_options.enable_mem_pattern = True      # Reuse buffers
sess_options.enable_cpu_mem_arena = True    # Pre-allocate pool

# Reduce logging overhead
sess_options.log_severity_level = 3  # Error only
```

**Key insight:** The `optimized_model_filepath` setting caches the optimized computation graph. This means:
- First app launch: Models optimize and cache (~2-3s each)
- All subsequent launches: Load pre-optimized (~0.5-1s each)

The `.ort_optimized` files are created next to your `.onnx` files automatically.

### Strategy 6: Lazy LLM SDK Import (Already Done - Verify)

Your `llm_client.py` already uses lazy imports. Verify the SDK isn't imported elsewhere:

```bash
grep -r "import anthropic" chief_resident/
grep -r "import openai" chief_resident/
```

### Strategy 7: Add Progress Indicator to Frontend (UX Improvement)

While models load, show progress in the UI:

```typescript
// In App.tsx, enhance model loading polling:
useEffect(() => {
  if (isUnlocked && !modelsReady) {
    const startTime = Date.now();
    
    pollIntervalRef.current = window.setInterval(async () => {
      const elapsed = Math.floor((Date.now() - startTime) / 1000);
      setLoadingProgress(`Loading models... ${elapsed}s`);
      
      const s = await getStatus();
      // ... existing code
    }, 1000);
  }
}, [isUnlocked, modelsReady]);
```

---

## Recommended Implementation Order

1. **Strategy 1 (Preload during PIN entry)** - Highest impact, moves loading earlier
2. **Strategy 4 (INT8 quantization)** - ~2x faster model loading
3. **Strategy 5 (ONNX session options)** - Better parallelism
4. **Strategy 2 (Parallel SDK import)** - Quick win
5. **Strategy 7 (Progress indicator)** - Better UX during loading

---

## Quick Implementation: Preload During App Startup

Here's the minimal change to start preloading during app startup:

### `api/app.py` changes:

```python
# Add near top of file
import threading

_preload_thread = None

def _preload_heavy_modules():
    """Preload heavy modules in background during app startup."""
    import logging
    logger = logging.getLogger(__name__)
    
    try:
        # Import ONNX runtime and models
        logger.debug("Preloading ONNX runtime...")
        import onnxruntime
        
        # Import tokenizers
        logger.debug("Preloading tokenizers...")
        import tokenizers
        
        # Import Anthropic SDK
        logger.debug("Preloading Anthropic SDK...")
        try:
            import anthropic
        except ImportError:
            pass
        
        logger.info("Module preloading complete")
    except Exception as e:
        logger.warning(f"Module preload failed: {e}")

# In create_app(), before lifespan:
def create_app(config: "Config | None" = None) -> FastAPI:
    global _preload_thread
    
    # Start preloading immediately
    if _preload_thread is None:
        _preload_thread = threading.Thread(
            target=_preload_heavy_modules,
            daemon=True,
            name="module-preloader"
        )
        _preload_thread.start()
    
    # ... rest of create_app
```

This single change ensures heavy imports happen in the background while the app is starting up.

---

## Expected Improvements

| Optimization | Before | After | Notes |
|--------------|--------|-------|-------|
| Vault screen appearance | ~15s | ~3-5s | Module preloading |
| Model ready after unlock (first run) | ~10-15s | ~5-8s | Preload + background threads |
| Model ready after unlock (subsequent) | ~10-15s | ~1-3s | Cached .ort_optimized files |
| First inference | ~2s | ~0.5s | Warmed models + optimized graph |

---

## Testing

After implementing changes, test with:

```bash
# Time app startup
time curl -s http://localhost:8741/api/status

# Time unlock + model ready
time curl -s -X POST http://localhost:8741/api/unlock -d '{"pin":"834721"}'
# Then poll /status until models_ready=true
```

---

## Additional Notes

### The 500ms Unlock Timing Jitter

The `MIN_RESPONSE_TIME_MS = 500` in `unlock()` is a **security feature** to prevent timing attacks. Do NOT reduce this - it protects against PIN enumeration. The preloading strategy works around this by starting model loading before unlock completes.

### WSL I/O Penalty

If running from Windows filesystem mounts in WSL, model loading can be 3-5x slower due to I/O overhead. Consider:
- Moving models to Linux filesystem (`/home/user/`)
- Using WSL2 with native Linux paths
