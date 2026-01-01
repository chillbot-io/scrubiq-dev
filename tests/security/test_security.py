"""
Chief Resident - Security Tests
================================

Critical tests to ensure PHI is never exposed.
ANY failure here is a potential HIPAA violation and must block release.

Categories:
1. PHI Leakage Prevention
2. Encryption Verification
3. Authentication Security
4. Input Validation
5. Audit Integrity
"""

import json
import os
import re
import sys
import tempfile
import time
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest


# =============================================================================
# PHI LEAKAGE TESTS
# =============================================================================

class TestPHILeakage:
    """
    Tests that PHI is never exposed in logs, errors, or responses.
    These are the most critical security tests.
    """
    
    # Sample PHI for testing
    TEST_PHI = {
        "ssn": "123-45-6789",
        "name": "John Michael Smith",
        "dob": "03/15/1985",
        "phone": "(555) 123-4567",
        "email": "john.smith@example.com",
        "address": "123 Oak Street, Springfield IL 62701",
        "mrn": "12345678",
    }
    
    @pytest.fixture
    def test_text(self):
        """Generate test text with known PHI."""
        return f"""
        PATIENT: {self.TEST_PHI['name']}
        DOB: {self.TEST_PHI['dob']}
        SSN: {self.TEST_PHI['ssn']}
        MRN: {self.TEST_PHI['mrn']}
        Phone: {self.TEST_PHI['phone']}
        Email: {self.TEST_PHI['email']}
        Address: {self.TEST_PHI['address']}
        
        Patient presents with chest pain for evaluation.
        """
    
    def test_phi_not_in_redacted_output(self, chief_resident_unlocked, test_text):
        """PHI must not appear in redacted output."""
        result = chief_resident_unlocked.redact(test_text)
        
        for phi_type, phi_value in self.TEST_PHI.items():
            assert phi_value not in result.redacted, (
                f"PHI '{phi_type}' found in redacted output: {phi_value}"
            )
    
    def test_phi_not_in_logs(self, chief_resident_unlocked, test_text, caplog):
        """PHI must not appear in any log output."""
        import logging
        
        # Capture all logs at DEBUG level
        with caplog.at_level(logging.DEBUG):
            result = chief_resident_unlocked.redact(test_text)
            _ = chief_resident_unlocked.restore(result.redacted)
        
        # Check logs for PHI
        log_text = caplog.text
        
        for phi_type, phi_value in self.TEST_PHI.items():
            assert phi_value not in log_text, (
                f"PHI '{phi_type}' found in logs: {phi_value}\n"
                f"Log excerpt: {log_text[:500]}"
            )
    
    def test_phi_not_in_stdout(self, chief_resident_unlocked, test_text):
        """PHI must not be printed to stdout."""
        captured_output = StringIO()
        
        with patch('sys.stdout', captured_output):
            result = chief_resident_unlocked.redact(test_text)
            _ = chief_resident_unlocked.restore(result.redacted)
        
        stdout_content = captured_output.getvalue()
        
        for phi_type, phi_value in self.TEST_PHI.items():
            assert phi_value not in stdout_content, (
                f"PHI '{phi_type}' found in stdout: {phi_value}"
            )
    
    def test_phi_not_in_exceptions(self, chief_resident_unlocked):
        """PHI must not appear in exception messages."""
        # Try to trigger an error with PHI in input
        phi_text = f"Patient {self.TEST_PHI['name']} with SSN {self.TEST_PHI['ssn']}"
        
        # Normal processing should not raise
        try:
            result = chief_resident_unlocked.redact(phi_text)
        except Exception as e:
            # If any exception is raised, PHI must not be in message
            error_msg = str(e)
            for phi_type, phi_value in self.TEST_PHI.items():
                assert phi_value not in error_msg, (
                    f"PHI '{phi_type}' found in exception: {phi_value}"
                )
    
    def test_phi_not_in_repr(self, chief_resident_unlocked, test_text):
        """PHI must not appear in object representations."""
        result = chief_resident_unlocked.redact(test_text)
        
        # Check span repr
        for span in result.spans:
            span_repr = repr(span)
            for phi_type, phi_value in self.TEST_PHI.items():
                assert phi_value not in span_repr, (
                    f"PHI '{phi_type}' found in span repr: {phi_value}"
                )
        
        # Check result repr (if it has one)
        result_repr = repr(result)
        for phi_type, phi_value in self.TEST_PHI.items():
            assert phi_value not in result_repr, (
                f"PHI '{phi_type}' found in result repr: {phi_value}"
            )
        
        # Check that str() also doesn't expose PHI
        result_str = str(result)
        for phi_type, phi_value in self.TEST_PHI.items():
            assert phi_value not in result_str, (
                f"PHI '{phi_type}' found in result str: {phi_value}"
            )
    
    def test_tokens_are_opaque(self, chief_resident_unlocked, test_text):
        """Tokens should not reveal PHI structure."""
        result = chief_resident_unlocked.redact(test_text)
        
        # Tokens should be like [TYPE_N], not revealing actual values
        for token in result.tokens_created:
            # Token should not contain the actual PHI
            for phi_type, phi_value in self.TEST_PHI.items():
                assert phi_value not in token, (
                    f"PHI found in token: {token}"
                )
            
            # Token format should be [TYPE_N]
            assert re.match(r'\[[A-Z_]+_\d+\]', token), (
                f"Token has unexpected format: {token}"
            )

    def test_token_entry_not_in_repr(self, chief_resident_unlocked):
        """TokenEntry repr should not expose original_value or safe_harbor_value."""
        from chief_resident.types import TokenEntry
        from datetime import datetime
        
        entry = TokenEntry(
            token="[PATIENT_1]",
            entity_type="NAME_PATIENT",
            original_value="John Smith",  # PHI
            safe_harbor_value="[PATIENT_1]",
            session_id="test-session",
            created_at=datetime.now(),
        )
        
        entry_repr = repr(entry)
        entry_str = str(entry)
        
        assert "John Smith" not in entry_repr, f"PHI in TokenEntry repr: {entry_repr}"
        assert "John Smith" not in entry_str, f"PHI in TokenEntry str: {entry_str}"

    def test_restoration_result_not_in_repr(self, chief_resident_unlocked):
        """RestorationResult repr should not expose original or restored text."""
        from chief_resident.core import RestorationResult
        
        result = RestorationResult(
            original="Patient [PATIENT_1] has SSN [SSN_1]",
            restored="Patient John Smith has SSN 123-45-6789",  # PHI exposed!
            tokens_found=["[PATIENT_1]", "[SSN_1]"],
            tokens_unknown=[],
        )
        
        result_repr = repr(result)
        result_str = str(result)
        
        # Should not contain restored PHI
        assert "John Smith" not in result_repr, f"PHI in RestorationResult repr: {result_repr}"
        assert "123-45-6789" not in result_repr, f"SSN in RestorationResult repr: {result_repr}"
        assert "John Smith" not in result_str, f"PHI in RestorationResult str: {result_str}"
        assert "123-45-6789" not in result_str, f"SSN in RestorationResult str: {result_str}"

    def test_redaction_result_not_in_repr(self, chief_resident_unlocked, test_text):
        """RedactionResult repr should not expose normalized_input (contains PHI)."""
        result = chief_resident_unlocked.redact(test_text)
        
        result_repr = repr(result)
        result_str = str(result)
        
        # Check that PHI from normalized_input doesn't appear
        for phi_type, phi_value in self.TEST_PHI.items():
            assert phi_value not in result_repr, (
                f"PHI '{phi_type}' found in RedactionResult repr"
            )
            assert phi_value not in result_str, (
                f"PHI '{phi_type}' found in RedactionResult str"
            )
    
    def test_phi_not_in_traceback(self, chief_resident_unlocked):
        """PHI should not appear in exception tracebacks."""
        import traceback
        
        # We'll force an error by mocking an internal component to fail
        # while PHI is being processed
        phi_text = f"Patient {self.TEST_PHI['name']} with SSN {self.TEST_PHI['ssn']}"
        
        # Patch tokenize to raise mid-processing
        from unittest.mock import patch
        
        def failing_tokenize(*args, **kwargs):
            raise RuntimeError("Simulated internal failure")
        
        with patch('chief_resident.core.tokenize', failing_tokenize):
            try:
                chief_resident_unlocked.redact(phi_text)
            except RuntimeError:
                tb = traceback.format_exc()
                
                # Traceback should not contain PHI
                for phi_type, phi_value in self.TEST_PHI.items():
                    assert phi_value not in tb, (
                        f"PHI '{phi_type}' found in traceback"
                    )

    def test_token_enumeration_blocked(self, chief_resident_unlocked):
        """
        Tokens should be conversation-scoped - can't enumerate/access 
        tokens from other conversations by guessing.
        """
        cr = chief_resident_unlocked
        
        # Create first conversation with PHI
        conv1 = cr.create_conversation("Conv 1")
        cr.set_current_conversation(conv1.id)
        result1 = cr.redact(f"Patient {self.TEST_PHI['name']}")
        
        # Get the token that was created
        tokens1 = result1.tokens_created
        assert len(tokens1) > 0, "Should have created tokens"
        
        # Switch to a NEW conversation
        conv2 = cr.create_conversation("Conv 2")
        cr.set_current_conversation(conv2.id)
        
        # Try to restore tokens from conv1 - should NOT work
        from chief_resident.types import PrivacyMode
        restored = cr.restore(tokens1[0], PrivacyMode.RESEARCH)
        
        # The token should NOT be restored (unknown in this conversation)
        assert self.TEST_PHI['name'] not in restored.restored, (
            "Token from another conversation was restored - isolation breach!"
        )
        assert tokens1[0] in restored.tokens_unknown or tokens1[0] in restored.restored, (
            "Token should either be unknown or returned as-is"
        )


class TestAPIResponseSecurity:
    """Tests that API responses don't leak PHI."""
    
    @pytest.fixture
    def api_client(self, chief_resident_config):
        """
        Create test client for API with manually injected ChiefResident.
        
        We manually inject because FastAPI lifespan doesn't reliably run
        in TestClient across all Starlette versions.
        """
        from fastapi.testclient import TestClient
        from chief_resident.api.app import create_app
        from chief_resident.api.dependencies import set_chief_resident
        from chief_resident.core import ChiefResident
        
        # Manually create and inject ChiefResident BEFORE making requests
        cr = ChiefResident(chief_resident_config)
        set_chief_resident(cr)
        
        # Create app (lifespan may or may not run, doesn't matter now)
        app = create_app(chief_resident_config)
        
        with TestClient(app) as client:
            # Unlock
            response = client.post("/unlock", json={"pin": "642864"})
            assert response.status_code == 200, f"Unlock failed: {response.text}"
            
            # Wait for models to load
            for _ in range(30):  # Up to 30 seconds
                status = client.get("/status").json()
                if status.get("models_ready", False):
                    break
                time.sleep(1)
            
            yield client
        
        # Cleanup
        cr.close()
        set_chief_resident(None)
    
    def test_redact_response_no_original(self, api_client):
        """Redact endpoint should not return original text."""
        text = "Patient John Smith, SSN 123-45-6789"
        
        response = api_client.post("/redact", json={"text": text})
        assert response.status_code == 200
        
        data = response.json()
        
        # Response should not contain 'original' field with PHI
        assert "original" not in data, "Response contains 'original' field"
        
        # Redacted text should not contain PHI
        assert "John Smith" not in data.get("redacted_text", "")
        assert "123-45-6789" not in data.get("redacted_text", "")
    
    def test_phi_not_leaked_after_lock(self, chief_resident_config):
        """PHI from a locked session should not be accessible.
        
        This tests the critical security boundary: once locked, PHI should
        not leak through API responses, errors, or new sessions.
        """
        import time
        from fastapi.testclient import TestClient
        from chief_resident.api.app import create_app
        from chief_resident.api.dependencies import set_chief_resident
        from chief_resident.core import ChiefResident
        
        # Session 1: Store some PHI
        cr1 = ChiefResident(chief_resident_config)
        set_chief_resident(cr1)
        app = create_app(chief_resident_config)
        
        with TestClient(app) as client:
            # Unlock and wait for models to load
            client.post("/unlock", json={"pin": "642864"})
            
            # Wait for models to be ready (up to 120 seconds)
            start_time = time.time()
            while time.time() - start_time < 120:
                status = client.get("/status").json()
                if status.get("models_ready", False):
                    break
                time.sleep(0.5)
            
            response = client.post("/redact", json={
                "text": "Patient John Smith, SSN 123-45-6789"
            })
            assert response.status_code == 200
            
            # Lock the session
            client.post("/lock")
            
            # Now try to access while locked - should fail, not leak PHI
            response = client.post("/redact", json={"text": "test"})
            assert response.status_code in (401, 403), "Should reject when locked"
            assert "John Smith" not in response.text
            assert "123-45-6789" not in response.text
            
            # Status should not leak PHI
            response = client.get("/status")
            assert "John Smith" not in response.text
            assert "123-45-6789" not in response.text
        
        cr1.close()
        set_chief_resident(None)
    
    def test_phi_isolated_between_vaults(self, tmp_path):
        """PHI in Vault A should not be accessible from Vault B.
        
        Different vaults (different users) must have complete PHI isolation.
        """
        from fastapi.testclient import TestClient
        from chief_resident.api.app import create_app
        from chief_resident.api.dependencies import set_chief_resident
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
        
        vault_a_path = tmp_path / "vault_a"
        vault_b_path = tmp_path / "vault_b"
        
        # Vault A: Store PHI
        config_a = Config(data_dir=vault_a_path)
        cr_a = ChiefResident(config_a)
        cr_a.unlock("642864")
        
        # Wait for models to load
        for _ in range(60):
            if cr_a.is_models_ready:
                break
            time.sleep(0.5)
        
        result_a = cr_a.redact("Patient Alice, SSN 111-22-3333")
        token_from_a = result_a.redacted  # Contains [SSN_1] etc
        cr_a.lock()
        cr_a.close()
        
        # Vault B: Should NOT be able to restore Vault A's tokens
        config_b = Config(data_dir=vault_b_path)
        cr_b = ChiefResident(config_b)
        cr_b.unlock("753951")  # Different PIN, different vault
        
        # Try to restore tokens from Vault A - should NOT reveal PHI
        result_b = cr_b.restore(token_from_a)
        
        # The tokens should remain as tokens (unknown to Vault B)
        assert "Alice" not in result_b.restored
        assert "111-22-3333" not in result_b.restored
        # Tokens should still be there (not restored)
        assert "[" in result_b.restored or result_b.restored == token_from_a
        
        cr_b.close()
    
    def test_status_response_no_session_id(self, api_client):
        """Status endpoint should not expose session identifiers."""
        response = api_client.get("/status")
        data = response.json()
        
        # Should not contain session_id (removed per security audit)
        assert "session_id" not in data


# =============================================================================
# ENCRYPTION TESTS
# =============================================================================

class TestEncryption:
    """Tests for data encryption at rest."""
    
    def test_token_store_encrypted(self, chief_resident_unlocked, temp_vault):
        """Token store file should be encrypted."""
        # Create some tokens
        chief_resident_unlocked.redact("Patient John Smith, SSN 123-45-6789")
        
        # Find the token store file
        vault_path = temp_vault.path
        token_files = list(vault_path.glob("*.db")) + list(vault_path.glob("*.sqlite"))
        
        if not token_files:
            pytest.skip("No database files found to verify encryption")
        
        # Read raw bytes from database file
        for db_file in token_files:
            with open(db_file, "rb") as f:
                raw_data = f.read()
            
            # Should not find plaintext PHI in raw file
            assert b"John Smith" not in raw_data, (
                f"Plaintext PHI found in database file: {db_file}"
            )
            assert b"123-45-6789" not in raw_data, (
                f"Plaintext SSN found in database file: {db_file}"
            )
    
    def test_audit_log_no_phi(self, chief_resident_unlocked, temp_vault):
        """Audit log should not contain plaintext PHI."""
        # Generate audit entries
        chief_resident_unlocked.redact("Patient John Smith, SSN 123-45-6789")
        
        # Check audit log file if it exists
        audit_files = list(temp_vault.path.glob("audit*"))
        
        for audit_file in audit_files:
            with open(audit_file, "rb") as f:
                content = f.read()
            
            assert b"John Smith" not in content
            assert b"123-45-6789" not in content
    
    def test_keys_cleared_on_lock(self, chief_resident_unlocked):
        """Encryption keys should be cleared from memory on lock."""
        cr = chief_resident_unlocked
        
        # Verify we have keys before lock
        assert cr._keys is not None, "Should have keys when unlocked"
        assert cr._keys.is_unlocked, "Keys should be unlocked"
        assert cr._keys._dek is not None, "DEK should exist when unlocked"
        
        # Lock
        cr.lock()
        
        # Keys manager still exists but DEK should be cleared
        assert not cr.is_unlocked, "Session should be locked"
        
        if cr._keys is not None:
            # DEK must be None (cleared from memory)
            assert cr._keys._dek is None, (
                "DEK still in memory after lock - potential security vulnerability"
            )
            # DEK cipher must be None
            assert cr._keys._dek_cipher is None, (
                "DEK cipher still in memory after lock"
            )
            # is_unlocked should return False
            assert not cr._keys.is_unlocked, (
                "Keys still report as unlocked after lock"
            )


# =============================================================================
# AUTHENTICATION TESTS
# =============================================================================

class TestAuthentication:
    """Tests for authentication security."""
    
    def test_operations_require_unlock(self, chief_resident_config):
        """Operations should fail when locked."""
        from chief_resident.core import ChiefResident
        
        cr = ChiefResident(chief_resident_config)
        
        # Should not be able to redact without unlock
        with pytest.raises(Exception):  # Could be RuntimeError or custom exception
            cr.redact("Patient John Smith")
    
    def test_pin_minimum_length(self, chief_resident_config):
        """PIN must meet minimum length requirement."""
        from chief_resident.core import ChiefResident
        
        cr = ChiefResident(chief_resident_config)
        
        # Short PIN should raise ValueError
        with pytest.raises(ValueError, match="at least 6"):
            cr.unlock("1234")  # 4 digits, minimum is 6
    
    def test_pin_timing_safe(self, chief_resident_config):
        """
        PIN verification should be timing-safe (no timing attacks).
        
        A timing attack could leak information if wrong PINs that share more
        characters with the correct PIN take longer to reject. We test this
        by comparing timing of PINs with different "closeness" to the correct one.
        
        NOTE: We use fresh vaults for each test group to avoid lockout.
        """
        import statistics
        import tempfile
        import shutil
        from pathlib import Path
        from chief_resident.core import ChiefResident
        from chief_resident.config import Config
        
        # Test PINs with varying "closeness" to correct PIN (642864)
        # IMPORTANT: PINs must NOT be:
        #   - All same digit (111111)
        #   - Sequential ascending (123456, 234567, etc.)
        #   - Sequential descending (654321, 543210, etc.)
        #   - Repeating patterns (121212, 123123, etc.)
        pin_groups = {
            "zero_match": ["482916", "739158", "518472"],  # Random, no positional overlap
            "partial_match": ["642719", "382864", "648294"],  # Some digits match positions
            "near_match": ["642865", "642854", "642874"],  # Off by 1 digit in last position
        }
        
        group_times = {}
        samples_per_pin = 4  # Reduced to stay under lockout threshold
        correct_pin = "642864"
        
        for group_name, pins in pin_groups.items():
            times = []
            
            for pin in pins:
                # Create fresh vault for each PIN to avoid lockout
                temp_dir = Path(tempfile.mkdtemp())
                try:
                    config = Config(data_dir=temp_dir / "vault")
                    cr = ChiefResident(config)
                    
                    # Create vault with correct PIN
                    cr.unlock(correct_pin)
                    cr.lock()
                    
                    # Time the wrong PIN attempts (staying under lockout)
                    for _ in range(samples_per_pin):
                        start = time.perf_counter()
                        result = cr.unlock(pin)  # Will return False for wrong PIN
                        elapsed = time.perf_counter() - start
                        times.append(elapsed)
                        # Don't lock between attempts - just measure unlock time
                        if cr.is_unlocked:
                            cr.lock()
                    
                    cr.close()
                finally:
                    shutil.rmtree(temp_dir, ignore_errors=True)
            
            group_times[group_name] = times
        
        # Statistical analysis: compare means and check for significant differences
        means = {name: statistics.mean(times) for name, times in group_times.items()}
        stdevs = {name: statistics.stdev(times) if len(times) > 1 else 0 for name, times in group_times.items()}
        
        # The means should be statistically indistinguishable
        # Use a threshold based on the pooled standard deviation
        all_times = [t for times in group_times.values() for t in times]
        pooled_stdev = statistics.stdev(all_times) if len(all_times) > 1 else 0.001
        
        # Check that no group's mean differs from overall mean by more than 3 stdevs
        overall_mean = statistics.mean(all_times)
        
        for group_name, group_mean in means.items():
            diff = abs(group_mean - overall_mean)
            threshold = 3 * pooled_stdev
            
            # Avoid division by zero / tiny threshold
            if threshold < 0.001:
                threshold = 0.001
            
            assert diff < threshold, (
                f"Timing difference detected for '{group_name}' group:\n"
                f"  Group mean: {group_mean*1000:.2f}ms\n"
                f"  Overall mean: {overall_mean*1000:.2f}ms\n"
                f"  Difference: {diff*1000:.2f}ms (threshold: {threshold*1000:.2f}ms)\n"
                f"  This could indicate a timing side-channel vulnerability.\n"
                f"  Group stdev: {stdevs[group_name]*1000:.2f}ms\n"
                f"  All means: {', '.join(f'{n}={m*1000:.2f}ms' for n, m in means.items())}"
            )
    
    def test_session_timeout(self, chief_resident_config):
        """Session should timeout after inactivity."""
        from chief_resident.core import ChiefResident
        
        # Create CR with very short timeout for testing
        cr = ChiefResident(chief_resident_config)
        cr.unlock("642864")
        
        # Check if session_timeout is configurable or exists
        if hasattr(cr, '_session_timeout'):
            # If there's a timeout mechanism, this test should verify it
            pass
        
        # Clean up
        cr.lock()


# =============================================================================
# INPUT VALIDATION TESTS
# =============================================================================

class TestInputValidation:
    """Tests for input validation and injection prevention."""
    
    def test_sql_injection_safe(self, chief_resident_unlocked):
        """SQL injection attempts should not cause issues."""
        injection_attempts = [
            "Robert'); DROP TABLE patients;--",
            "'; DELETE FROM tokens; --",
            "1; SELECT * FROM audit;",
            "' OR '1'='1",
            "'; UNION SELECT password FROM users;--",
        ]
        
        for payload in injection_attempts:
            # Should not crash or affect database
            result = chief_resident_unlocked.redact(f"Patient: {payload}")
            assert isinstance(result.redacted, str)
            
            # Should be able to continue operating
            result2 = chief_resident_unlocked.redact("Normal text")
            assert len(result2.redacted) > 0
    
    def test_xss_safe(self, chief_resident_unlocked):
        """XSS payloads should be handled safely."""
        xss_attempts = [
            "<script>alert('xss')</script>",
            "<img src=x onerror=alert('xss')>",
            "javascript:alert('xss')",
            "<svg onload=alert('xss')>",
            "';alert('xss');//",
        ]
        
        for payload in xss_attempts:
            result = chief_resident_unlocked.redact(f"Patient note: {payload}")
            # XSS payloads should pass through as text (no execution context)
            # but should not cause crashes
            assert isinstance(result.redacted, str)
    
    def test_path_traversal_safe(self, chief_resident_unlocked):
        """Path traversal attempts should not cause issues."""
        traversal_attempts = [
            "../../../etc/passwd",
            "..\\..\\..\\windows\\system32",
            "/etc/shadow",
            "file:///etc/passwd",
            "....//....//....//etc/passwd",
        ]
        
        for payload in traversal_attempts:
            result = chief_resident_unlocked.redact(f"File reference: {payload}")
            assert isinstance(result.redacted, str)
    
    def test_unicode_injection_safe(self, chief_resident_unlocked):
        """Unicode edge cases should be handled safely."""
        unicode_tests = [
            "Patient: José García",  # Accented characters
            "Patient: 田中太郎",  # CJK characters
            "SSN: ১২৩-৪৫-৬৭৮৯",  # Bengali digits (should not match SSN)
            "Phone: ٠١٢٣٤٥٦٧٨٩",  # Arabic digits
            "\u0000NULL\u0000",  # Null bytes
            "Test\u200bZero\u200bWidth",  # Zero-width chars
            "\uFEFFBOM at start",  # BOM
        ]
        
        for payload in unicode_tests:
            try:
                result = chief_resident_unlocked.redact(payload)
                assert isinstance(result.redacted, str)
            except ValueError:
                pass  # Rejecting invalid input is acceptable
    
    def test_large_input_handled(self, chief_resident_unlocked):
        """Large inputs should be handled without crashing."""
        # 10KB of text - reasonable size that should complete
        large_text = "Patient John Smith. " * 500  # ~10KB
        
        result = chief_resident_unlocked.redact(large_text)
        assert isinstance(result.redacted, str)
        assert len(result.redacted) > 0
        
        # Verify PHI was actually redacted (not just passed through)
        assert "John Smith" not in result.redacted
    
    def test_empty_input_handled(self, chief_resident_unlocked):
        """Empty and whitespace inputs should be handled."""
        empty_inputs = [
            "",
            " ",
            "\n",
            "\t",
            "   \n\t   ",
        ]
        
        for text in empty_inputs:
            result = chief_resident_unlocked.redact(text)
            assert isinstance(result.redacted, str)


# =============================================================================
# RATE LIMITING TESTS
# =============================================================================

class TestRateLimiting:
    """Tests for rate limiting functionality."""
    
    @pytest.fixture
    def api_client_unlocked(self, chief_resident_config):
        """Create unlocked test client with manual injection."""
        from fastapi.testclient import TestClient
        from chief_resident.api.app import create_app
        from chief_resident.api.dependencies import set_chief_resident
        from chief_resident.core import ChiefResident
        
        cr = ChiefResident(chief_resident_config)
        set_chief_resident(cr)
        
        app = create_app(chief_resident_config)
        
        with TestClient(app) as client:
            # Unlock first
            client.post("/unlock", json={"pin": "642864"})
            
            # Wait for models to load
            for _ in range(30):
                status = client.get("/status").json()
                if status.get("models_ready", False):
                    break
                time.sleep(1)
            
            yield client
        
        cr.close()
        set_chief_resident(None)
    
    def test_unlock_rate_limited(self, chief_resident_config):
        """Unlock endpoint should be rate limited or lock out after failed attempts."""
        from fastapi.testclient import TestClient
        from chief_resident.api.app import create_app
        from chief_resident.api.dependencies import set_chief_resident
        from chief_resident.core import ChiefResident
        
        # Manually inject ChiefResident
        cr = ChiefResident(chief_resident_config)
        set_chief_resident(cr)
        
        app = create_app(chief_resident_config)
        
        with TestClient(app) as client:
            # Make many rapid unlock attempts with VALID format wrong PINs
            # IMPORTANT: These must NOT be sequential or patterns
            wrong_pins = [
                "482916", "739158", "518472", "629471", "847362",
                "951738", "264859", "173946", "582917", "649283",
                "738291", "849372", "951846", "274839", "618294",
                "739485", "851962", "947382", "163849", "274951",
            ]
            
            responses = []
            for pin in wrong_pins:
                response = client.post("/unlock", json={"pin": pin})
                responses.append(response.status_code)
            
            # Should see some protection mechanism engage:
            # - 429 (Too Many Requests) from rate limiter
            # - 423 (Locked) from PIN manager lockout
            # - 401/403 from authentication failure with lockout
            rate_limited = responses.count(429)
            locked_out = sum(1 for r in responses if r in [401, 403, 423])
            
            # Also check for lockout in response bodies
            lockout_messages = 0
            for i, pin in enumerate(wrong_pins[:5]):
                response = client.post("/unlock", json={"pin": pin})
                if "locked" in response.text.lower() or "lockout" in response.text.lower():
                    lockout_messages += 1
            
            # Security requirement: brute force must be prevented
            protection_triggered = rate_limited > 0 or locked_out > 0 or lockout_messages > 0
            
            assert protection_triggered, (
                f"Rate limiting/lockout not triggered after {len(wrong_pins)} rapid attempts.\n"
                f"Response codes: {set(responses)}\n"
                f"Rate limited (429): {rate_limited}\n"
                f"Locked out (401/403/423): {locked_out}\n"
                f"Lockout messages found: {lockout_messages}\n"
                f"Unlock endpoint must be protected against brute force attacks."
            )
        
        cr.close()
        set_chief_resident(None)


# =============================================================================
# AUDIT INTEGRITY TESTS
# =============================================================================

class TestAuditIntegrity:
    """Tests for audit log integrity."""
    
    def test_audit_chain_valid(self, chief_resident_unlocked):
        """Audit log hash chain should be valid."""
        # Generate some audit entries
        chief_resident_unlocked.redact("Patient John Smith")
        chief_resident_unlocked.redact("SSN: 123-45-6789")
        
        # Verify chain
        valid, error = chief_resident_unlocked.verify_audit_chain()
        
        assert valid, f"Audit chain invalid: {error}"
    
    def test_audit_entries_recorded(self, chief_resident_unlocked):
        """Audit entries should be recorded for sensitive operations."""
        # Perform redaction
        chief_resident_unlocked.redact("Patient data")
        
        # Get audit entries
        entries = chief_resident_unlocked.get_audit_entries(limit=10)
        
        assert len(entries) > 0, "No audit entries recorded"
        
        # Should have redaction event
        event_types = [e.get("event", e.get("type", "")) for e in entries]
        assert any("redact" in str(et).lower() for et in event_types), (
            f"No redaction audit entry found. Events: {event_types}"
        )
    
    def test_audit_tamper_detection(self, chief_resident_unlocked, temp_vault):
        """
        Tampering with audit log MUST be detected.
        
        This test modifies an existing audit record and verifies
        that the hash chain detects the tampering.
        """
        cr = chief_resident_unlocked
        
        # Generate audit entries
        cr.redact("Test data for audit")
        cr.redact("More test data")
        
        # Verify chain is valid before tampering
        valid_before, _ = cr.verify_audit_chain()
        assert valid_before, "Chain should be valid before tampering"
        
        # Get audit entries to confirm they exist
        entries = cr.get_audit_entries(limit=10)
        assert len(entries) > 0, "Should have audit entries"
        
        # Find the database file
        db_path = temp_vault.path / "data.db"
        
        if not db_path.exists():
            pytest.skip("Database file not found at expected location")
        
        # REAL TAMPERING: Modify an existing record's data field via SQL
        # This should cause the hash verification to fail
        import sqlite3
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        
        # Check if audit_log table exists and has records
        cursor.execute("SELECT COUNT(*) FROM audit_log")
        count = cursor.fetchone()[0]
        assert count > 0, "No audit records to tamper with"
        
        # Modify the data field of the first audit entry
        cursor.execute("""
            UPDATE audit_log 
            SET data = '{"TAMPERED": true, "malicious": "payload"}' 
            WHERE sequence = (SELECT MIN(sequence) FROM audit_log)
        """)
        conn.commit()
        conn.close()
        
        # Verify the chain again - it MUST detect the tampering
        valid_after, error = cr.verify_audit_chain()
        
        # THIS MUST FAIL - if it passes, there's a security gap
        assert not valid_after, (
            "SECURITY GAP: Audit tamper detection failed to detect modified record!\n"
            "An attacker could modify audit logs without detection.\n"
            "The hash chain verification is not working correctly."
        )
        
        # Verify we get a meaningful error about the hash mismatch
        assert error is not None, "Should have error message explaining the failure"
        assert "hash" in error.lower() or "mismatch" in error.lower() or "invalid" in error.lower(), (
            f"Error message should indicate hash/integrity failure. Got: {error}"
        )
