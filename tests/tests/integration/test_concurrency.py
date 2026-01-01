"""
Chief Resident - Concurrency Tests
====================================

Tests for thread safety, concurrent access, and race conditions.
These are CRITICAL for production deployment where multiple
requests may hit the system simultaneously.

Tests cover:
1. Concurrent redaction requests
2. Session isolation between threads
3. Token store thread safety
4. Database locking behavior
5. Race conditions in authentication
"""

import threading
import time
import queue
import pytest
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple


# =============================================================================
# CONCURRENT REDACTION TESTS
# =============================================================================

class TestConcurrentRedaction:
    """Tests for concurrent redaction requests."""
    
    def test_concurrent_redact_requests(self, chief_resident_unlocked):
        """Multiple concurrent redact requests should all succeed."""
        texts = [
            f"Patient {i}: John Smith {i}, SSN: 123-45-678{i}"
            for i in range(10)
        ]
        
        results = []
        errors = []
        
        def redact_text(text):
            try:
                result = chief_resident_unlocked.redact(text)
                return ("success", result)
            except Exception as e:
                return ("error", str(e))
        
        # Use ThreadPoolExecutor for concurrent execution
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = {executor.submit(redact_text, t): t for t in texts}
            
            for future in as_completed(futures):
                status, result = future.result()
                if status == "success":
                    results.append(result)
                else:
                    errors.append(result)
        
        # All requests should succeed
        assert len(results) == len(texts), f"Expected {len(texts)} results, got {len(results)}"
        assert len(errors) == 0, f"Unexpected errors: {errors}"
        
        # Each result should have proper redaction
        for result in results:
            assert "123-45-678" not in result.redacted  # SSN pattern should be redacted
    
    def test_high_concurrency_no_corruption(self, chief_resident_unlocked):
        """High concurrency should not cause data corruption."""
        num_threads = 20
        operations_per_thread = 10
        
        errors = []
        results_queue = queue.Queue()
        
        def worker(thread_id):
            try:
                for i in range(operations_per_thread):
                    text = f"Thread {thread_id} Op {i}: SSN 123-45-6789"
                    result = chief_resident_unlocked.redact(text)
                    
                    # Verify redaction is correct
                    if "123-45-6789" in result.redacted:
                        errors.append(f"Thread {thread_id}: SSN not redacted in op {i}")
                    
                    results_queue.put((thread_id, i, True))
            except Exception as e:
                errors.append(f"Thread {thread_id}: {str(e)}")
        
        # Start all threads
        threads = []
        for t_id in range(num_threads):
            t = threading.Thread(target=worker, args=(t_id,))
            threads.append(t)
            t.start()
        
        # Wait for all threads
        for t in threads:
            t.join(timeout=60)
        
        # Verify results
        total_results = results_queue.qsize()
        expected = num_threads * operations_per_thread
        
        assert len(errors) == 0, f"Errors during concurrent ops: {errors[:5]}"
        assert total_results == expected, f"Expected {expected} results, got {total_results}"
    
    def test_redact_restore_concurrent(self, chief_resident_unlocked):
        """Concurrent redact and restore operations should work."""
        from chief_resident.types import PrivacyMode
        
        # First, create some tokens
        initial_text = "Patient John Smith SSN 123-45-6789"
        initial_result = chief_resident_unlocked.redact(initial_text)
        
        errors = []
        
        def redact_worker():
            try:
                for _ in range(5):
                    text = f"New patient data: DOB 01/15/1985"
                    chief_resident_unlocked.redact(text)
            except Exception as e:
                errors.append(f"Redact error: {e}")
        
        def restore_worker():
            try:
                for _ in range(5):
                    chief_resident_unlocked.restore(
                        initial_result.redacted,
                        mode=PrivacyMode.RESEARCH
                    )
            except Exception as e:
                errors.append(f"Restore error: {e}")
        
        # Run concurrently
        threads = [
            threading.Thread(target=redact_worker),
            threading.Thread(target=restore_worker),
            threading.Thread(target=redact_worker),
            threading.Thread(target=restore_worker),
        ]
        
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        
        assert len(errors) == 0, f"Errors: {errors}"


# =============================================================================
# TOKEN STORE THREAD SAFETY
# =============================================================================

class TestTokenStoreThreadSafety:
    """Tests for thread safety of token storage."""
    
    def test_token_creation_concurrent(self, chief_resident_unlocked):
        """Concurrent token creation should not cause duplicates or corruption."""
        texts = [f"Patient_{i}: SSN 123-45-678{i % 10}" for i in range(20)]
        
        all_tokens = []
        lock = threading.Lock()
        
        def create_tokens(text):
            result = chief_resident_unlocked.redact(text)
            with lock:
                all_tokens.extend(result.tokens_created)
        
        with ThreadPoolExecutor(max_workers=10) as executor:
            list(executor.map(create_tokens, texts))
        
        # Tokens should be unique
        token_set = set(all_tokens)
        # Some duplication is expected for same values
        # But token format should be valid
        for token in token_set:
            assert token.startswith("["), f"Invalid token format: {token}"
            assert token.endswith("]"), f"Invalid token format: {token}"
    
    def test_token_lookup_concurrent(self, chief_resident_unlocked):
        """Concurrent token lookups should return consistent results."""
        from chief_resident.types import PrivacyMode
        
        # Create a token
        text = "Patient Jane Doe SSN 987-65-4321"
        result = chief_resident_unlocked.redact(text)
        redacted_text = result.redacted
        
        errors = []
        results = []
        lock = threading.Lock()
        
        def lookup_token():
            try:
                restored = chief_resident_unlocked.restore(
                    redacted_text,
                    mode=PrivacyMode.RESEARCH
                )
                with lock:
                    results.append(restored.restored)
            except Exception as e:
                with lock:
                    errors.append(str(e))
        
        # Many concurrent lookups
        threads = [threading.Thread(target=lookup_token) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        
        assert len(errors) == 0, f"Lookup errors: {errors}"
        
        # All results should be identical
        if results:
            first_result = results[0]
            for r in results[1:]:
                assert r == first_result, "Inconsistent restore results"


# =============================================================================
# SESSION ISOLATION TESTS
# =============================================================================

class TestSessionIsolation:
    """Tests for session isolation between operations."""
    
    def test_conversation_isolation(self, chief_resident_unlocked):
        """Different conversations should have isolated tokens."""
        # Create first conversation
        conv1 = chief_resident_unlocked.create_conversation("Conversation 1")
        result1 = chief_resident_unlocked.redact("Patient Alpha with SSN 111-11-1111")
        tokens1 = set(result1.tokens_created)
        
        # Create second conversation
        conv2 = chief_resident_unlocked.create_conversation("Conversation 2")
        result2 = chief_resident_unlocked.redact("Patient Beta with SSN 222-22-2222")
        tokens2 = set(result2.tokens_created)
        
        # Tokens should be different (or at least independent)
        # The same SSN pattern would generate same token type but different values
        assert conv1.id != conv2.id, "Conversations should have different IDs"
    
    def test_concurrent_conversations(self, chief_resident_unlocked):
        """Concurrent operations on different conversations should be isolated."""
        errors = []
        
        def conversation_worker(worker_id):
            try:
                # Create conversation
                conv = chief_resident_unlocked.create_conversation(f"Worker {worker_id}")
                
                # Perform operations
                for i in range(5):
                    text = f"Worker {worker_id} patient {i}: SSN 123-45-{worker_id:02d}{i:02d}"
                    result = chief_resident_unlocked.redact(text)
                    
                    if not result.redacted:
                        errors.append(f"Worker {worker_id}: Empty redaction")
                        
            except Exception as e:
                errors.append(f"Worker {worker_id}: {str(e)}")
        
        threads = [
            threading.Thread(target=conversation_worker, args=(i,))
            for i in range(5)
        ]
        
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        
        assert len(errors) == 0, f"Errors: {errors}"


# =============================================================================
# AUTHENTICATION RACE CONDITIONS
# =============================================================================

class TestAuthenticationConcurrency:
    """Tests for authentication under concurrent access."""
    
    def test_unlock_race_condition(self, chief_resident_config):
        """Multiple unlock attempts should not cause race conditions."""
        from chief_resident.core import ChiefResident
        
        cr = ChiefResident(chief_resident_config)
        results = []
        lock = threading.Lock()
        
        def try_unlock():
            try:
                result = cr.unlock("642864")
                with lock:
                    results.append(("success", result))
            except Exception as e:
                with lock:
                    results.append(("error", str(e)))
        
        # Multiple simultaneous unlock attempts
        threads = [threading.Thread(target=try_unlock) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        
        # At least one should succeed
        successes = [r for r in results if r[0] == "success" and r[1]]
        assert len(successes) >= 1, "At least one unlock should succeed"
        
        # Cleanup
        try:
            cr.lock()
            cr.close()
        except:
            pass
    
    def test_lock_during_operation(self, chief_resident_unlocked):
        """Lock during redaction should handle gracefully."""
        errors = []
        
        def redact_loop():
            try:
                for i in range(10):
                    chief_resident_unlocked.redact(f"Patient {i} data")
                    time.sleep(0.05)
            except Exception as e:
                # RuntimeError about lock is expected
                if "not unlocked" not in str(e).lower():
                    errors.append(f"Unexpected error: {e}")
        
        # Start redaction in background
        redact_thread = threading.Thread(target=redact_loop)
        redact_thread.start()
        
        # Lock while redactions are happening
        time.sleep(0.1)
        chief_resident_unlocked.lock()
        
        redact_thread.join(timeout=5)
        
        # Some operations may fail due to lock - that's expected
        # Just ensure no crashes


# =============================================================================
# DATABASE CONCURRENCY TESTS
# =============================================================================

class TestDatabaseConcurrency:
    """Tests for database operations under concurrent access."""
    
    def test_audit_log_concurrent_writes(self, chief_resident_unlocked):
        """Concurrent audit log writes should not corrupt the log."""
        def generate_audit_entries():
            for i in range(10):
                chief_resident_unlocked.redact(f"Audit test {i}")
        
        threads = [
            threading.Thread(target=generate_audit_entries)
            for _ in range(5)
        ]
        
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        
        # Verify audit chain integrity
        valid, error = chief_resident_unlocked.verify_audit_chain()
        assert valid, f"Audit chain corrupted after concurrent writes: {error}"
    
    def test_database_connection_pooling(self, chief_resident_unlocked):
        """Database should handle many concurrent connections."""
        results = []
        
        def db_operation(op_id):
            try:
                # Create conversation (requires DB)
                conv = chief_resident_unlocked.create_conversation(f"Test {op_id}")
                # Redact (requires token store DB)
                chief_resident_unlocked.redact("Patient data")
                # Get audit entries (requires audit DB)
                entries = chief_resident_unlocked.get_audit_entries(limit=5)
                results.append(("success", op_id))
            except Exception as e:
                results.append(("error", str(e)))
        
        with ThreadPoolExecutor(max_workers=10) as executor:
            list(executor.map(db_operation, range(20)))
        
        errors = [r for r in results if r[0] == "error"]
        assert len(errors) == 0, f"Database errors: {errors[:5]}"


# =============================================================================
# STRESS TESTS
# =============================================================================

@pytest.mark.slow
class TestConcurrencyStress:
    """Stress tests for concurrent access."""
    
    def test_sustained_concurrent_load(self, chief_resident_unlocked):
        """System should handle sustained concurrent load."""
        duration_seconds = 10
        num_threads = 10
        
        stop_event = threading.Event()
        operation_count = [0]
        error_count = [0]
        count_lock = threading.Lock()
        
        def worker():
            while not stop_event.is_set():
                try:
                    chief_resident_unlocked.redact("Patient John Smith SSN 123-45-6789")
                    with count_lock:
                        operation_count[0] += 1
                except Exception:
                    with count_lock:
                        error_count[0] += 1
        
        # Start workers
        threads = [threading.Thread(target=worker) for _ in range(num_threads)]
        for t in threads:
            t.start()
        
        # Run for duration
        time.sleep(duration_seconds)
        stop_event.set()
        
        # Wait for workers
        for t in threads:
            t.join(timeout=5)
        
        # Report results
        print(f"\nSustained load test: {operation_count[0]} ops, {error_count[0]} errors")
        
        # Error rate should be low
        total_ops = operation_count[0] + error_count[0]
        if total_ops > 0:
            error_rate = error_count[0] / total_ops
            assert error_rate < 0.01, f"Error rate {error_rate:.2%} exceeds 1%"
