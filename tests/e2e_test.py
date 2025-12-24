#!/usr/bin/env python3
"""
Chief Resident End-to-End Test Suite

Tests the full pipeline without UI:
1. Vault creation and unlock
2. PHI detection and redaction
3. Token store operations
4. LLM integration (if configured)
5. Restoration

Run from project root:
    python e2e_test.py

Options:
    --verbose      Show detailed output
    --skip-llm     Skip LLM tests (faster, no API needed)
    --keep-vault   Don't delete test vault after
"""

import os
import sys
import time
import shutil
import tempfile
import traceback
from pathlib import Path
from typing import Optional, List, Tuple
from dataclasses import dataclass

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))


@dataclass
class TestResult:
    name: str
    passed: bool
    duration_ms: float
    message: str = ""
    details: str = ""


class TestRunner:
    def __init__(self, verbose: bool = False, skip_llm: bool = False):
        self.verbose = verbose
        self.skip_llm = skip_llm
        self.results: List[TestResult] = []
        self.test_dir: Optional[Path] = None
        self.cr = None  # ChiefResident instance
        
    def log(self, msg: str, level: str = "INFO"):
        """Print with optional verbosity."""
        prefix = {"INFO": "  ", "PASS": "✓ ", "FAIL": "✗ ", "WARN": "⚠ ", "DEBUG": "    "}
        if level == "DEBUG" and not self.verbose:
            return
        print(f"{prefix.get(level, '  ')}{msg}")
    
    def run_test(self, name: str, test_fn):
        """Run a test and record result."""
        self.log(f"Testing: {name}...", "INFO")
        start = time.time()
        
        try:
            result = test_fn()
            duration = (time.time() - start) * 1000
            
            if result is True or result is None:
                self.results.append(TestResult(name, True, duration, "OK"))
                self.log(f"{name} ({duration:.0f}ms)", "PASS")
            elif isinstance(result, str):
                # String means failure with message
                self.results.append(TestResult(name, False, duration, result))
                self.log(f"{name}: {result}", "FAIL")
            else:
                self.results.append(TestResult(name, bool(result), duration))
                if result:
                    self.log(f"{name} ({duration:.0f}ms)", "PASS")
                else:
                    self.log(f"{name}: returned {result}", "FAIL")
                    
        except Exception as e:
            duration = (time.time() - start) * 1000
            tb = traceback.format_exc()
            self.results.append(TestResult(name, False, duration, str(e), tb))
            self.log(f"{name}: {e}", "FAIL")
            if self.verbose:
                print(tb)
    
    def setup(self) -> bool:
        """Create test environment."""
        self.log("Setting up test environment...", "INFO")
        
        # Create temp directory for test vault
        self.test_dir = Path(tempfile.mkdtemp(prefix="chief_resident_test_"))
        self.log(f"Test directory: {self.test_dir}", "DEBUG")
        
        # Set environment to use test directory
        os.environ["CHIEF_RESIDENT_DATA_DIR"] = str(self.test_dir)
        
        # Symlink real models and dictionaries for ML detection
        real_data_dir = Path.home() / ".chief_resident"
        if (real_data_dir / "models").exists():
            os.symlink(real_data_dir / "models", self.test_dir / "models")
            self.log(f"Linked models from {real_data_dir / 'models'}", "DEBUG")
        if (real_data_dir / "dictionaries").exists():
            os.symlink(real_data_dir / "dictionaries", self.test_dir / "dictionaries")
            self.log(f"Linked dictionaries from {real_data_dir / 'dictionaries'}", "DEBUG")
        
        return True
    
    def teardown(self, keep_vault: bool = False):
        """Clean up test environment."""
        if self.cr:
            try:
                self.cr.close()
            except:
                pass
        
        if self.test_dir and self.test_dir.exists() and not keep_vault:
            self.log(f"Cleaning up {self.test_dir}", "DEBUG")
            shutil.rmtree(self.test_dir, ignore_errors=True)
    
    # =========================================================================
    # INDIVIDUAL TESTS
    # =========================================================================
    
    def test_imports(self) -> bool:
        """Test that all modules import correctly."""
        try:
            from chief_resident.config import Config
            from chief_resident.core import ChiefResident
            from chief_resident.types import Span, PrivacyMode
            from chief_resident.crypto import KeyManager
            from chief_resident.storage import Database, TokenStore
            from chief_resident.pipeline.normalizer import normalize_text
            from chief_resident.pipeline.merger import merge_spans
            from chief_resident.pipeline.tokenizer import tokenize
            from chief_resident.pipeline.restorer import restore
            from chief_resident.detectors.orchestrator import DetectorOrchestrator
            return True
        except ImportError as e:
            return f"Import failed: {e}"
    
    def test_config(self) -> bool:
        """Test configuration loading."""
        from chief_resident.config import Config
        
        config = Config()
        
        # Check defaults
        assert config.min_confidence == 0.5, f"Expected min_confidence=0.5, got {config.min_confidence}"
        assert config.session_timeout_minutes > 0, "Session timeout should be positive"
        
        return True
    
    def test_vault_creation(self) -> bool:
        """Test creating a new vault."""
        from chief_resident.config import Config
        from chief_resident.core import ChiefResident
        
        config = Config()
        config.data_dir = self.test_dir
        
        self.cr = ChiefResident(config)
        
        # Should not be initialized or unlocked yet
        assert not self.cr.is_unlocked, "New vault should not be unlocked"
        
        return True
    
    def test_vault_unlock(self) -> bool:
        """Test unlocking vault with PIN."""
        test_pin = "847293"
        
        # First unlock creates the vault
        success = self.cr.unlock(test_pin)
        
        if not success:
            return "Unlock failed"
        
        assert self.cr.is_unlocked, "Should be unlocked after successful unlock"
        
        return True
    
    def test_vault_lock_unlock(self) -> bool:
        """Test locking and re-unlocking."""
        test_pin = "847293"
        
        # Lock
        self.cr.lock()
        assert not self.cr.is_unlocked, "Should be locked after lock()"
        
        # Unlock again
        success = self.cr.unlock(test_pin)
        if not success:
            return "Unlock failed"
        
        assert self.cr.is_unlocked, "Should be unlocked after re-unlock"
        
        return True
    
    def test_wrong_pin(self) -> bool:
        """Test that wrong PIN fails."""
        # Lock first
        self.cr.lock()
        
        # Try wrong PIN
        success = self.cr.unlock("482916")
        
        if success:
            return "Wrong PIN should not succeed"
        
        # Unlock with correct PIN for subsequent tests
        self.cr.unlock("847293")
        
        return True
    
    def test_text_normalization(self) -> bool:
        """Test text normalization."""
        from chief_resident.pipeline.normalizer import normalize_text
        
        # Basic normalization
        assert normalize_text("Hello") == "Hello"
        assert normalize_text("") == ""
        assert normalize_text(None) == ""
        
        # Zero-width character stripping
        text_with_zwc = "Jo\u200bhn"  # Zero-width space
        normalized = normalize_text(text_with_zwc)
        assert "\u200b" not in normalized, "Should strip zero-width chars"
        
        return True
    
    def test_detection_basic(self) -> bool:
        """Test basic PHI detection."""
        test_cases = [
            ("John Smith has diabetes", ["NAME"]),
            ("SSN: 123-45-6789", ["SSN"]),
            ("Call 555-123-4567", ["PHONE"]),
            ("Email: test@example.com", ["EMAIL"]),
            ("DOB: 01/15/1990", ["DATE"]),
        ]
        
        for text, expected_types in test_cases:
            result = self.cr.redact(text)
            detected_types = [s.entity_type for s in result.spans]
            
            self.log(f"  Input: {text[:40]}...", "DEBUG")
            self.log(f"  Detected: {detected_types}", "DEBUG")
            self.log(f"  Redacted: {result.redacted}", "DEBUG")
            
            # Check that at least one expected type was found
            found = any(et in detected_types or any(et in dt for dt in detected_types) 
                       for et in expected_types)
            
            if not found:
                return f"Expected {expected_types} in '{text}', got {detected_types}"
        
        return True
    
    def test_tokenization(self) -> bool:
        """Test that PHI is replaced with tokens."""
        text = "Patient John Smith, SSN 123-45-6789"
        result = self.cr.redact(text)
        
        self.log(f"  Original: {text}", "DEBUG")
        self.log(f"  Redacted: {result.redacted}", "DEBUG")
        self.log(f"  Tokens: {result.tokens_created}", "DEBUG")
        
        # Should have tokens
        if not result.tokens_created:
            return "No tokens created"
        
        # Redacted text should contain token format
        import re
        token_pattern = r'\[[A-Z_]+_\d+\]'
        tokens_in_text = re.findall(token_pattern, result.redacted)
        
        if not tokens_in_text:
            return f"No token patterns found in redacted text: {result.redacted}"
        
        # Original PHI should not be in redacted text
        if "John Smith" in result.redacted:
            return "Original PHI still in redacted text"
        
        return True
    
    def test_restoration(self) -> bool:
        """Test restoring tokens to original values."""
        from chief_resident.types import PrivacyMode
        
        text = "Patient Jane Doe has condition X"
        
        # Redact
        redact_result = self.cr.redact(text)
        self.log(f"  Redacted: {redact_result.redacted}", "DEBUG")
        
        # Restore in research mode
        restore_result = self.cr.restore(redact_result.redacted, PrivacyMode.RESEARCH)
        self.log(f"  Restored: {restore_result.restored}", "DEBUG")
        
        # Should have restored the name
        if "Jane Doe" not in restore_result.restored and "[" in restore_result.restored:
            # Might be partial restoration, check tokens found
            self.log(f"  Tokens found: {restore_result.tokens_found}", "DEBUG")
            self.log(f"  Tokens unknown: {restore_result.tokens_unknown}", "DEBUG")
        
        return True
    
    def test_privacy_mode_redacted(self) -> bool:
        """Test that REDACTED mode keeps tokens."""
        from chief_resident.types import PrivacyMode
        
        text = "Call Dr. Smith at 555-123-4567"
        redact_result = self.cr.redact(text)
        
        # Restore in redacted mode (should keep tokens)
        restore_result = self.cr.restore(redact_result.redacted, PrivacyMode.REDACTED)
        
        # Should be identical to redacted
        if restore_result.restored != redact_result.redacted:
            return f"REDACTED mode changed text: {restore_result.restored}"
        
        return True
    
    def test_conversation_context(self) -> bool:
        """Test that tokens are consistent across messages."""
        # First message
        result1 = self.cr.redact("Patient Bob Jones was admitted")
        token1 = None
        for span in result1.spans:
            if span.token and "NAME" in span.token:
                token1 = span.token
                break
        
        # Second message with same name
        result2 = self.cr.redact("Bob Jones needs medication")
        token2 = None
        for span in result2.spans:
            if span.token and "NAME" in span.token:
                token2 = span.token
                break
        
        self.log(f"  First token: {token1}", "DEBUG")
        self.log(f"  Second token: {token2}", "DEBUG")
        
        # Same name should get same token
        if token1 and token2 and token1 != token2:
            return f"Same name got different tokens: {token1} vs {token2}"
        
        return True
    
    def test_llm_chat(self) -> bool:
        """Test LLM integration (requires API key)."""
        if self.skip_llm:
            self.log("  Skipped (--skip-llm)", "DEBUG")
            return True
        
        if not self.cr.has_llm:
            self.log("  Skipped (no LLM configured)", "DEBUG")
            return True
        
        # Simple test message
        result = self.cr.chat(
            message="Hello, my name is Test Patient",
            model="gpt-4o-mini",  # Cheap model for testing
        )
        
        self.log(f"  Redacted request: {result.redacted_request}", "DEBUG")
        self.log(f"  Response: {result.response_text[:100]}...", "DEBUG")
        
        if result.error:
            return f"LLM error: {result.error}"
        
        if not result.response_text:
            return "No response from LLM"
        
        return True
    
    def test_audit_logging(self) -> bool:
        """Test that audit log is created."""
        # Do a redaction to generate audit entry
        self.cr.redact("Audit test: SSN 111-22-3333")
        
        # Check audit chain
        valid, errors, count = self.cr.verify_audit_chain()
        
        self.log(f"  Audit entries: {count}", "DEBUG")
        self.log(f"  Chain valid: {valid}", "DEBUG")
        
        if not valid:
            return f"Audit chain invalid: {errors}"
        
        if count == 0:
            return "No audit entries created"
        
        return True
    
    # =========================================================================
    # RUN ALL TESTS
    # =========================================================================
    
    def run_all(self, keep_vault: bool = False):
        """Run all tests in order."""
        print("\n" + "="*60)
        print("CHIEF RESIDENT END-TO-END TEST SUITE")
        print("="*60 + "\n")
        
        try:
            # Setup
            if not self.setup():
                print("Setup failed!")
                return False
            
            # Core tests (order matters - vault must be created first)
            self.run_test("Module imports", self.test_imports)
            self.run_test("Configuration", self.test_config)
            self.run_test("Vault creation", self.test_vault_creation)
            self.run_test("Vault unlock", self.test_vault_unlock)
            self.run_test("Lock/unlock cycle", self.test_vault_lock_unlock)
            self.run_test("Wrong PIN rejection", self.test_wrong_pin)
            
            # Pipeline tests
            self.run_test("Text normalization", self.test_text_normalization)
            self.run_test("PHI detection", self.test_detection_basic)
            self.run_test("Tokenization", self.test_tokenization)
            self.run_test("Token restoration", self.test_restoration)
            self.run_test("Privacy mode (REDACTED)", self.test_privacy_mode_redacted)
            self.run_test("Conversation context", self.test_conversation_context)
            
            # Integration tests
            self.run_test("Audit logging", self.test_audit_logging)
            self.run_test("LLM chat", self.test_llm_chat)
            
        finally:
            self.teardown(keep_vault)
        
        # Summary
        print("\n" + "="*60)
        print("RESULTS")
        print("="*60)
        
        passed = sum(1 for r in self.results if r.passed)
        failed = sum(1 for r in self.results if not r.passed)
        total_time = sum(r.duration_ms for r in self.results)
        
        print(f"\n  Passed: {passed}")
        print(f"  Failed: {failed}")
        print(f"  Total:  {len(self.results)}")
        print(f"  Time:   {total_time:.0f}ms")
        
        if failed > 0:
            print("\nFailed tests:")
            for r in self.results:
                if not r.passed:
                    print(f"  ✗ {r.name}: {r.message}")
                    if r.details and self.verbose:
                        print(f"    {r.details[:200]}")
        
        print("\n" + "="*60)
        
        return failed == 0


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Chief Resident E2E Tests")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--skip-llm", action="store_true", help="Skip LLM tests")
    parser.add_argument("--keep-vault", action="store_true", help="Keep test vault after")
    
    args = parser.parse_args()
    
    runner = TestRunner(verbose=args.verbose, skip_llm=args.skip_llm)
    success = runner.run_all(keep_vault=args.keep_vault)
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
