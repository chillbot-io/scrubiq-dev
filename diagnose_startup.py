#!/usr/bin/env python3
"""
Chief Resident Startup Diagnostic Tool
=======================================
Traces every step of the import, instantiation, and unlock process
to identify performance bottlenecks.

Usage:
    python diagnose_startup.py [--pin PIN] [--skip-unlock]
    
Example:
    python diagnose_startup.py --pin 642864
"""

import sys
import time
import os
import argparse
from pathlib import Path
from contextlib import contextmanager
from typing import Optional, List, Tuple
import importlib
import importlib.util

# ============================================================================
# TIMING UTILITIES
# ============================================================================

class Timer:
    """Hierarchical timer for tracing nested operations."""
    
    def __init__(self):
        self.events: List[Tuple[float, int, str, Optional[float]]] = []
        self.depth = 0
        self.start_time = time.perf_counter()
    
    @contextmanager
    def trace(self, label: str):
        """Context manager for timing a block."""
        start = time.perf_counter()
        self.events.append((start - self.start_time, self.depth, f"START: {label}", None))
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1
            end = time.perf_counter()
            elapsed = end - start
            self.events.append((end - self.start_time, self.depth, f"END: {label}", elapsed))
    
    def mark(self, label: str):
        """Mark a point in time."""
        now = time.perf_counter()
        self.events.append((now - self.start_time, self.depth, label, None))
    
    def print_report(self):
        """Print formatted timing report."""
        print("\n" + "=" * 80)
        print("TIMING REPORT")
        print("=" * 80)
        
        slow_threshold = 0.5  # Highlight anything over 500ms
        
        for timestamp, depth, label, elapsed in self.events:
            indent = "  " * depth
            
            if elapsed is not None:
                # This is an END event with duration
                if elapsed >= slow_threshold:
                    flag = " ⚠️  SLOW!"
                elif elapsed >= 0.1:
                    flag = " ⏱️"
                else:
                    flag = ""
                print(f"[{timestamp:7.3f}s] {indent}{label} ({elapsed:.3f}s){flag}")
            else:
                print(f"[{timestamp:7.3f}s] {indent}{label}")
        
        print("=" * 80)
        
        # Summary of slow operations
        print("\nSLOW OPERATIONS (>500ms):")
        print("-" * 40)
        slow_ops = [(ts, d, l, e) for ts, d, l, e in self.events 
                    if e is not None and e >= slow_threshold]
        if slow_ops:
            for _, depth, label, elapsed in sorted(slow_ops, key=lambda x: -x[3]):
                print(f"  {elapsed:6.2f}s  {label}")
        else:
            print("  None found!")
        
        total_time = time.perf_counter() - self.start_time
        print(f"\nTOTAL ELAPSED: {total_time:.3f}s")
        print("=" * 80)


timer = Timer()

# ============================================================================
# IMPORT TRACING
# ============================================================================

def trace_import(module_name: str, package: str = None) -> any:
    """Import a module with timing."""
    full_name = f"{package}.{module_name}" if package else module_name
    with timer.trace(f"import {full_name}"):
        if package:
            return importlib.import_module(f".{module_name}", package)
        else:
            return importlib.import_module(module_name)


def trace_imports_detailed():
    """Trace all chief_resident imports in detail."""
    
    print("\n" + "=" * 80)
    print("PHASE 1: TRACING IMPORTS")
    print("=" * 80 + "\n")
    
    # First, trace stdlib/third-party imports that chief_resident uses
    with timer.trace("stdlib imports"):
        trace_import("secrets")
        trace_import("threading")
        trace_import("time")
        trace_import("hashlib")
        trace_import("json")
        trace_import("logging")
        trace_import("dataclasses")
        trace_import("typing")
        trace_import("pathlib")
        trace_import("sqlite3")
    
    # Trace heavy third-party imports
    with timer.trace("third-party imports"):
        with timer.trace("cryptography"):
            try:
                trace_import("cryptography")
                trace_import("cryptography.hazmat.primitives.kdf.scrypt")
                trace_import("cryptography.hazmat.primitives.ciphers.aead")
            except ImportError as e:
                timer.mark(f"cryptography not installed: {e}")
        
        with timer.trace("numpy"):
            try:
                trace_import("numpy")
            except ImportError as e:
                timer.mark(f"numpy not installed: {e}")
        
        with timer.trace("onnxruntime"):
            try:
                trace_import("onnxruntime")
            except ImportError as e:
                timer.mark(f"onnxruntime not installed: {e}")
        
        with timer.trace("tokenizers"):
            try:
                trace_import("tokenizers")
            except ImportError as e:
                timer.mark(f"tokenizers not installed: {e}")
        
        with timer.trace("anthropic SDK"):
            try:
                trace_import("anthropic")
            except ImportError as e:
                timer.mark(f"anthropic not installed: {e}")
        
        with timer.trace("openai SDK"):
            try:
                trace_import("openai")
            except ImportError as e:
                timer.mark(f"openai not installed: {e}")
        
        with timer.trace("rapidocr"):
            try:
                trace_import("rapidocr_onnxruntime")
            except ImportError as e:
                timer.mark(f"rapidocr not installed: {e}")
    
    # Now trace chief_resident submodules individually
    print("\n--- Chief Resident Submodules ---\n")
    
    with timer.trace("chief_resident.config"):
        from chief_resident import config as _
    
    with timer.trace("chief_resident.types"):
        from chief_resident import types as _
    
    with timer.trace("chief_resident.crypto"):
        from chief_resident import crypto as _
    
    with timer.trace("chief_resident.crypto.kdf"):
        from chief_resident.crypto import kdf as _
    
    with timer.trace("chief_resident.crypto.aes"):
        from chief_resident.crypto import aes as _
    
    with timer.trace("chief_resident.crypto.keys"):
        from chief_resident.crypto import keys as _
    
    with timer.trace("chief_resident.storage"):
        from chief_resident import storage as _
    
    with timer.trace("chief_resident.storage.database"):
        from chief_resident.storage import database as _
    
    with timer.trace("chief_resident.storage.tokens"):
        from chief_resident.storage import tokens as _
    
    with timer.trace("chief_resident.storage.audit"):
        from chief_resident.storage import audit as _
    
    with timer.trace("chief_resident.storage.conversations"):
        from chief_resident.storage import conversations as _
    
    with timer.trace("chief_resident.auth.pin"):
        from chief_resident.auth import pin as _
    
    with timer.trace("chief_resident.auth.timeout"):
        from chief_resident.auth import timeout as _
    
    with timer.trace("chief_resident.pipeline.normalizer"):
        from chief_resident.pipeline import normalizer as _
    
    with timer.trace("chief_resident.pipeline.merger"):
        from chief_resident.pipeline import merger as _
    
    with timer.trace("chief_resident.pipeline.repeats"):
        from chief_resident.pipeline import repeats as _
    
    with timer.trace("chief_resident.pipeline.safe_harbor"):
        from chief_resident.pipeline import safe_harbor as _
    
    with timer.trace("chief_resident.pipeline.allowlist"):
        from chief_resident.pipeline import allowlist as _
    
    with timer.trace("chief_resident.pipeline.tokenizer"):
        from chief_resident.pipeline import tokenizer as _
    
    with timer.trace("chief_resident.pipeline.restorer"):
        from chief_resident.pipeline import restorer as _
    
    with timer.trace("chief_resident.gateway"):
        from chief_resident import gateway as _
    
    with timer.trace("chief_resident.llm_client"):
        from chief_resident import llm_client as _
    
    with timer.trace("chief_resident.review"):
        from chief_resident import review as _
    
    # These should be lazy but let's verify
    print("\n--- Lazy-loaded modules (should be deferred) ---\n")
    
    with timer.trace("chief_resident.pipeline.coref (SHOULD BE LAZY)"):
        from chief_resident.pipeline import coref as _
    
    with timer.trace("chief_resident.detectors.orchestrator (SHOULD BE LAZY)"):
        from chief_resident.detectors import orchestrator as _
    
    with timer.trace("chief_resident.files (SHOULD BE LAZY)"):
        from chief_resident import files as _
    
    # Finally, import the main class
    print("\n--- Main ChiefResident class ---\n")
    
    with timer.trace("chief_resident.core (ChiefResident class)"):
        from chief_resident.core import ChiefResident
    
    return ChiefResident


# ============================================================================
# INSTANTIATION TRACING
# ============================================================================

def trace_instantiation(ChiefResident, data_dir: Path):
    """Trace ChiefResident instantiation."""
    
    print("\n" + "=" * 80)
    print("PHASE 2: TRACING INSTANTIATION")
    print("=" * 80 + "\n")
    
    # Set up isolated data directory
    os.environ['CHIEF_RESIDENT_HOME'] = str(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    
    timer.mark(f"Using data directory: {data_dir}")
    
    # Import Config separately to trace it
    with timer.trace("Create Config"):
        from chief_resident.config import Config
        config = Config()
    
    with timer.trace("Config.ensure_directories()"):
        config.ensure_directories()
    
    timer.mark(f"db_path: {config.db_path}")
    timer.mark(f"models_dir: {config.models_dir}")
    timer.mark(f"dictionaries_dir: {config.dictionaries_dir}")
    
    # Check what models exist
    with timer.trace("Check model files"):
        models_dir = config.models_dir
        if models_dir.exists():
            for f in models_dir.iterdir():
                size_mb = f.stat().st_size / (1024 * 1024) if f.is_file() else 0
                timer.mark(f"  Found: {f.name} ({size_mb:.1f} MB)")
        else:
            timer.mark("  Models directory does not exist")
    
    # Now instantiate ChiefResident with detailed internal tracing
    with timer.trace("ChiefResident.__init__()"):
        cr = ChiefResident(config)
    
    return cr, config


# ============================================================================
# UNLOCK TRACING
# ============================================================================

def trace_unlock(cr, pin: str):
    """Trace the unlock process in detail."""
    
    print("\n" + "=" * 80)
    print("PHASE 3: TRACING UNLOCK")
    print("=" * 80 + "\n")
    
    timer.mark(f"has_keys_stored: {cr.has_keys_stored}")
    timer.mark(f"vault_needs_upgrade: {cr.vault_needs_upgrade}")
    timer.mark(f"is_new_vault: {cr.is_new_vault}")
    
    # Get scrypt_n if vault exists
    if cr.has_keys_stored:
        stored_n = cr._db.get_stored_scrypt_n()
        timer.mark(f"stored_scrypt_n: {stored_n} (2^{stored_n.bit_length()-1 if stored_n else 'N/A'})")
    
    with timer.trace("cr.unlock()"):
        try:
            success = cr.unlock(pin)
            timer.mark(f"unlock returned: {success}")
        except Exception as e:
            timer.mark(f"unlock FAILED: {e}")
            raise
    
    timer.mark(f"is_unlocked: {cr.is_unlocked}")
    timer.mark(f"models_loading: {cr._models_loading}")
    
    return cr


# ============================================================================
# BACKGROUND LOADING TRACE
# ============================================================================

def trace_background_loading(cr, timeout: float = 120.0):
    """Wait for and trace background model loading."""
    
    print("\n" + "=" * 80)
    print("PHASE 4: TRACING BACKGROUND MODEL LOADING")
    print("=" * 80 + "\n")
    
    if not cr._models_loading:
        timer.mark("Models already loaded (or loading didn't start)")
        return
    
    with timer.trace("Wait for background model loading"):
        start = time.perf_counter()
        check_interval = 0.5
        last_status = None
        
        while cr._models_loading:
            elapsed = time.perf_counter() - start
            
            # Log status periodically
            status = f"waiting... ({elapsed:.1f}s)"
            if status != last_status:
                timer.mark(status)
                last_status = status
            
            if elapsed > timeout:
                timer.mark(f"TIMEOUT after {timeout}s!")
                break
            
            time.sleep(check_interval)
        
        if not cr._models_loading:
            timer.mark("Background loading complete!")
    
    # Check what got loaded
    timer.mark(f"detectors loaded: {cr._detectors is not None}")
    timer.mark(f"ocr_engine loaded: {cr._ocr_engine is not None}")
    timer.mark(f"file_processor loaded: {cr._file_processor is not None}")


# ============================================================================
# API SIMULATION
# ============================================================================

def trace_api_startup():
    """Trace what happens when the API starts (simulates uvicorn import)."""
    
    print("\n" + "=" * 80)
    print("PHASE 5: TRACING API STARTUP (simulates uvicorn)")
    print("=" * 80 + "\n")
    
    with timer.trace("import chief_resident.api.app"):
        # This is what uvicorn does
        from chief_resident.api import app as api_app
    
    timer.mark("API module imported - checking what got loaded...")
    
    # Check if heavy modules got imported as side effect
    import sys
    heavy_modules = [
        'numpy', 'onnxruntime', 'tokenizers', 'transformers',
        'rapidocr_onnxruntime', 'anthropic', 'openai',
        'chief_resident.detectors.orchestrator',
        'chief_resident.pipeline.coref',
        'chief_resident.files',
    ]
    
    for mod in heavy_modules:
        if mod in sys.modules:
            timer.mark(f"  LOADED: {mod}")
        else:
            timer.mark(f"  not loaded: {mod}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Diagnose Chief Resident startup performance")
    parser.add_argument("--pin", default="642864", help="PIN to use for unlock")
    parser.add_argument("--skip-unlock", action="store_true", help="Skip unlock phase")
    parser.add_argument("--skip-imports", action="store_true", help="Skip detailed import tracing")
    parser.add_argument("--api-mode", action="store_true", help="Simulate API startup instead")
    parser.add_argument("--data-dir", type=Path, default=None, help="Data directory to use")
    args = parser.parse_args()
    
    print("=" * 80)
    print("CHIEF RESIDENT STARTUP DIAGNOSTIC")
    print("=" * 80)
    print(f"Python: {sys.version}")
    print(f"CWD: {os.getcwd()}")
    print(f"PIN: {args.pin}")
    print("=" * 80)
    
    # Determine data directory
    if args.data_dir:
        data_dir = args.data_dir
    else:
        # Use the actual .chief_resident directory if it exists
        local_dir = Path.cwd() / ".chief_resident"
        home_dir = Path.home() / ".chief_resident"
        
        if local_dir.exists():
            data_dir = local_dir
        elif home_dir.exists():
            data_dir = home_dir
        else:
            data_dir = Path("/tmp/cr_diagnose_test")
    
    print(f"Data directory: {data_dir}")
    print("=" * 80)
    
    try:
        if args.api_mode:
            # Simulate API startup
            trace_api_startup()
        else:
            # Full diagnostic
            if not args.skip_imports:
                ChiefResident = trace_imports_detailed()
            else:
                timer.mark("Skipping detailed import trace")
                with timer.trace("import ChiefResident"):
                    from chief_resident.core import ChiefResident
            
            cr, config = trace_instantiation(ChiefResident, data_dir)
            
            if not args.skip_unlock:
                trace_unlock(cr, args.pin)
                trace_background_loading(cr)
            
            # Cleanup
            with timer.trace("cr.close()"):
                cr.close()
    
    except Exception as e:
        timer.mark(f"EXCEPTION: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
    
    # Print final report
    timer.print_report()


if __name__ == "__main__":
    main()
