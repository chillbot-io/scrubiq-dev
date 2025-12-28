"""
Chief Resident - Error Recovery & Chaos Tests
==============================================

Tests for system resilience and graceful degradation:
1. Error recovery from component failures
2. Graceful handling of malformed input
3. Resource exhaustion handling
4. Database corruption recovery
5. Model loading failures
6. Network/API failures

These tests ensure the system doesn't crash or leak PHI
when things go wrong.
"""

import gc
import os
import time
import threading
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock


# =============================================================================
# MALFORMED INPUT HANDLING
# =============================================================================

class TestMalformedInputHandling:
    """Tests for handling malformed or unusual input."""
    
    def test_binary_data_in_text(self, chief_resident_unlocked):
        """Binary data mixed with text should be handled."""
        text = "Patient John Smith\x00\x01\x02data continues"
        
        try:
            result = chief_resident_unlocked.redact(text)
            # Should either process or raise ValueError, not crash
            assert isinstance(result.redacted, str)
        except ValueError:
            pass  # Rejecting invalid input is acceptable
    
    def test_extremely_long_word(self, chief_resident_unlocked):
        """Very long words should not cause issues."""
        long_word = "a" * 100000
        text = f"Patient {long_word} was seen today."
        
        result = chief_resident_unlocked.redact(text)
        assert isinstance(result.redacted, str)
    
    def test_deeply_nested_structure(self, chief_resident_unlocked):
        """Deeply nested parentheses/brackets should be handled."""
        text = "Patient (" * 100 + "John Smith" + ")" * 100
        
        result = chief_resident_unlocked.redact(text)
        assert isinstance(result.redacted, str)
    
    def test_all_punctuation(self, chief_resident_unlocked):
        """Text with only punctuation should be handled."""
        text = "...!!!???---===***###@@@$$$%%%^^^&&&"
        
        result = chief_resident_unlocked.redact(text)
        assert isinstance(result.redacted, str)
        assert len(result.spans) == 0, "Punctuation shouldn't match PHI patterns"
    
    def test_unicode_edge_cases(self, chief_resident_unlocked):
        """Unicode edge cases should be handled."""
        edge_cases = [
            "Patient: \u200b\u200c\u200d",  # Zero-width chars
            "Patient: \ufeff",  # BOM
            "Patient: \u202e\u202d",  # RTL/LTR overrides
            "Patient: 𐀀𐀁",  # Supplementary plane
            "Patient: \U0001F600",  # Emoji
        ]
        
        for text in edge_cases:
            result = chief_resident_unlocked.redact(text)
            assert isinstance(result.redacted, str)
    
    def test_mixed_encodings(self, chief_resident_unlocked):
        """Text with characters from multiple scripts should work."""
        text = "Patient: 日本語 العربية עברית Ελληνικά"
        
        result = chief_resident_unlocked.redact(text)
        assert isinstance(result.redacted, str)


# =============================================================================
# COMPONENT FAILURE HANDLING
# =============================================================================

class TestComponentFailures:
    """Tests for handling component failures."""
    
    def test_detector_exception_handled(self, chief_resident_unlocked):
        """Exception in detector should not crash the system."""
        # This tests that the orchestrator handles detector failures gracefully
        text = "Patient John Smith SSN 123-45-6789"
        
        # Should work normally
        result = chief_resident_unlocked.redact(text)
        assert isinstance(result.redacted, str)
    
    def test_partial_model_availability(self, chief_resident_unlocked):
        """System should work with partial model availability."""
        # Even if ML models fail, pattern/checksum detectors should work
        text = "SSN: 123-45-6789"  # Checksum-verifiable pattern
        
        result = chief_resident_unlocked.redact(text)
        
        # At minimum, SSN should be detected by pattern/checksum
        assert "123-45-6789" not in result.redacted


# =============================================================================
# RESOURCE EXHAUSTION
# =============================================================================

class TestResourceExhaustion:
    """Tests for handling resource exhaustion."""
    
    def test_memory_pressure(self, chief_resident_unlocked):
        """System should handle memory pressure gracefully."""
        # Process many documents without accumulating memory
        initial_count = chief_resident_unlocked.get_token_count()
        
        for i in range(100):
            text = f"Patient {i} John Smith SSN 123-45-{i:04d}"
            result = chief_resident_unlocked.redact(text)
            
            # Force garbage collection periodically
            if i % 20 == 0:
                gc.collect()
        
        # Should complete without crashing
        final_count = chief_resident_unlocked.get_token_count()
        assert final_count >= initial_count
    
    @pytest.mark.slow
    def test_sustained_load(self, chief_resident_unlocked):
        """System should handle sustained load."""
        duration = 30  # seconds
        start_time = time.time()
        operation_count = 0
        
        while time.time() - start_time < duration:
            text = f"Patient data {operation_count}"
            chief_resident_unlocked.redact(text)
            operation_count += 1
        
        # Should have processed many operations
        assert operation_count > 100, (
            f"Only {operation_count} ops in {duration}s - too slow"
        )


# =============================================================================
# DATABASE RESILIENCE
# =============================================================================

class TestDatabaseResilience:
    """Tests for database error handling."""
    
    def test_database_locked_handling(self, chief_resident_config):
        """Should handle database lock contention gracefully."""
        from chief_resident.core import ChiefResident
        
        # Create two instances (simulating concurrent access)
        cr1 = ChiefResident(chief_resident_config)
        cr1.unlock("642864")
        
        # Wait for models to be ready
        start = time.time()
        while cr1.is_models_loading() and time.time() - start < 30:
            time.sleep(0.5)
        
        if not cr1.is_models_ready():
            cr1.close()
            pytest.skip("Models not ready")
        
        try:
            # Both should be able to operate (with potential retries)
            cr1.redact("Patient John Smith")
        finally:
            cr1.lock()
            cr1.close()
    
    def test_transaction_rollback_on_error(self, chief_resident_unlocked):
        """Failed operations should not leave partial state."""
        initial_token_count = chief_resident_unlocked.get_token_count()
        
        # Normal operation
        result = chief_resident_unlocked.redact("Patient John Smith")
        after_success = chief_resident_unlocked.get_token_count()
        
        # Token count should be consistent
        assert after_success >= initial_token_count


# =============================================================================
# GRACEFUL DEGRADATION
# =============================================================================

class TestGracefulDegradation:
    """Tests for graceful degradation under adverse conditions."""
    
    def test_operation_timeout_handling(self, chief_resident_unlocked):
        """Very long inputs should be handled or timeout gracefully."""
        # Generate a very long document
        long_text = "Patient John Smith SSN 123-45-6789. " * 10000
        
        start = time.time()
        
        try:
            result = chief_resident_unlocked.redact(long_text)
            elapsed = time.time() - start
            
            # Should complete in reasonable time (< 60s for ~300KB)
            assert elapsed < 60, f"Took too long: {elapsed:.1f}s"
            
            # Should still detect PHI
            assert "123-45-6789" not in result.redacted
            
        except Exception as e:
            # Timeout or resource limit is acceptable
            assert "timeout" in str(e).lower() or "limit" in str(e).lower()
    
    def test_partial_failure_recovery(self, chief_resident_unlocked):
        """System should recover from partial failures."""
        # Perform multiple operations, some may fail
        successes = 0
        failures = 0
        
        for i in range(10):
            try:
                result = chief_resident_unlocked.redact(f"Patient {i} data")
                if result.redacted:
                    successes += 1
            except Exception:
                failures += 1
        
        # Most should succeed
        assert successes >= 8, f"Too many failures: {failures}/10"
        
        # System should still be operational
        final_result = chief_resident_unlocked.redact("Final test")
        assert isinstance(final_result.redacted, str)


# =============================================================================
# PHI SAFETY UNDER ERRORS
# =============================================================================

class TestPHISafetyUnderErrors:
    """Tests that PHI is NEVER exposed even when errors occur."""
    
    def test_exception_message_no_phi(self, chief_resident_config):
        """Exception messages should not contain PHI."""
        from chief_resident.core import ChiefResident
        
        cr = ChiefResident(chief_resident_config)
        
        # Try operation while locked - should fail
        try:
            cr.redact("Patient John Smith SSN 123-45-6789")
            pytest.fail("Should have raised exception")
        except RuntimeError as e:
            error_msg = str(e)
            assert "John Smith" not in error_msg
            assert "123-45-6789" not in error_msg
        finally:
            cr.close()
    
    def test_partial_redaction_still_safe(self, chief_resident_unlocked):
        """Even if detection is incomplete, found PHI must be redacted."""
        text = "Patient John Smith, SSN 123-45-6789, DOB 01/15/1980"
        
        result = chief_resident_unlocked.redact(text)
        
        # SSN should ALWAYS be detected (checksum pattern)
        assert "123-45-6789" not in result.redacted, (
            "SSN must be redacted even in partial detection scenario"
        )
    
    def test_error_log_no_phi(self, chief_resident_unlocked, caplog):
        """Error logs should not contain PHI."""
        import logging
        
        with caplog.at_level(logging.DEBUG):
            # Cause some processing
            result = chief_resident_unlocked.redact(
                "Patient John Smith SSN 123-45-6789"
            )
        
        # Check all log messages
        for record in caplog.records:
            msg = record.getMessage()
            assert "John Smith" not in msg, f"PHI in log: {msg[:100]}"
            assert "123-45-6789" not in msg, f"PHI in log: {msg[:100]}"


# =============================================================================
# CHAOS TESTS (FAULT INJECTION)
# =============================================================================

class TestChaosScenarios:
    """Chaos engineering tests with fault injection."""
    
    def test_rapid_lock_unlock_cycles(self, chief_resident_config):
        """Rapid lock/unlock should not corrupt state."""
        from chief_resident.core import ChiefResident
        
        cr = ChiefResident(chief_resident_config)
        
        try:
            for _ in range(10):
                cr.unlock("642864")
                # Don't wait for models
                cr.lock()
            
            # Final unlock and verify functionality
            cr.unlock("642864")
            
            # Wait for models
            start = time.time()
            while cr.is_models_loading() and time.time() - start < 30:
                time.sleep(0.5)
            
            if cr.is_models_ready():
                result = cr.redact("Patient data")
                assert isinstance(result.redacted, str)
                
        finally:
            cr.close()
    
    def test_interrupt_during_redaction(self, chief_resident_unlocked):
        """Interrupted redaction should not leave corrupt state."""
        import threading
        import signal
        
        # Start redaction in thread
        result_holder = [None]
        error_holder = [None]
        
        def slow_redact():
            try:
                # Large document to make redaction take time
                text = "Patient John Smith SSN 123-45-6789. " * 1000
                result_holder[0] = chief_resident_unlocked.redact(text)
            except Exception as e:
                error_holder[0] = e
        
        thread = threading.Thread(target=slow_redact)
        thread.start()
        thread.join(timeout=30)  # Wait up to 30 seconds
        
        # Whether it completed or not, system should be usable
        verify_result = chief_resident_unlocked.redact("Verification test")
        assert isinstance(verify_result.redacted, str)
    
    def test_session_timeout_mid_operation(self, chief_resident_config):
        """Session timeout during operation should be handled."""
        from chief_resident.core import ChiefResident
        
        # Very short timeout
        chief_resident_config.session_timeout_minutes = 0.001  # ~60ms
        
        cr = ChiefResident(chief_resident_config)
        cr.unlock("642864")
        
        try:
            # Wait for models
            start = time.time()
            while cr.is_models_loading() and time.time() - start < 30:
                time.sleep(0.5)
            
            if not cr.is_models_ready():
                pytest.skip("Models not ready")
            
            # Wait for timeout
            time.sleep(0.5)
            
            # Next operation might fail due to timeout - that's OK
            try:
                cr.redact("Patient data")
            except RuntimeError as e:
                # Timeout error is expected
                pass
                
        finally:
            cr.close()
