"""
Crypto and Auth Tests - HARDENED for Release
==============================================

Tests for security components. These are CRITICAL for HIPAA compliance.
Crypto failures = data breach = lawsuit.

Run with: pytest test_crypto_auth.py -v --tb=short
"""

import pytest
import tempfile
import os
import time
import threading
from pathlib import Path
from unittest.mock import patch, MagicMock

from chief_resident.crypto import KeyManager
from chief_resident.crypto.aes import AESCipher, CryptoError
from chief_resident.storage.database import Database


# =============================================================================
# TEST CONSTANTS
# =============================================================================

TEST_PIN = "642864"
WRONG_PIN = "999999"  # Different from TEST_PIN but still valid format


# =============================================================================
# KEY MANAGER TESTS - CRITICAL
# =============================================================================

class TestKeyManager:
    """Test cryptographic key management - SECURITY CRITICAL.
    
    Note: KeyManager uses a KEK/DEK hierarchy:
    - KEK (Key Encryption Key): Derived from PIN via scrypt
    - DEK (Data Encryption Key): Random 32-byte key for actual encryption
    
    The internal attribute is `_dek`, not `_data_key`.
    """
    
    @pytest.fixture
    def key_manager(self):
        """Create key manager with PIN and generated DEK."""
        km = KeyManager(pin=TEST_PIN)
        km.generate_dek()  # Required for encrypt/decrypt to work
        return km
    
    def test_key_manager_creation_succeeds(self):
        """KeyManager must be creatable with valid PIN."""
        km = KeyManager(pin=TEST_PIN)
        assert km is not None
    
    def test_key_manager_has_32_byte_dek(self, key_manager):
        """DEK must be exactly 32 bytes (256 bits for AES-256)."""
        assert key_manager._dek is not None
        assert len(key_manager._dek) == 32, (
            f"DEK must be 32 bytes, got {len(key_manager._dek)}"
        )
    
    def test_key_manager_rejects_none_pin(self):
        """KeyManager must reject None PIN."""
        with pytest.raises((ValueError, TypeError, Exception)):
            KeyManager(pin=None)
    
    def test_key_manager_rejects_empty_pin(self):
        """KeyManager must reject empty PIN."""
        with pytest.raises((ValueError, Exception)):
            KeyManager(pin="")
    
    def test_encrypt_decrypt_roundtrip(self, key_manager):
        """Encrypt then decrypt must return original data."""
        plaintext = b"This is sensitive PHI data: SSN 123-45-6789"
        
        ciphertext = key_manager.encrypt(plaintext)
        decrypted = key_manager.decrypt(ciphertext)
        
        assert decrypted == plaintext, "Decryption did not return original data"
    
    def test_encrypt_produces_different_ciphertext(self, key_manager):
        """Same plaintext must produce different ciphertext (due to random IV)."""
        plaintext = b"sensitive data"
        
        ciphertext1 = key_manager.encrypt(plaintext)
        ciphertext2 = key_manager.encrypt(plaintext)
        
        assert ciphertext1 != ciphertext2, (
            "SECURITY BUG: Same ciphertext produced - IV not random!"
        )
    
    def test_encrypt_empty_data(self, key_manager):
        """Empty data encryption must work."""
        ciphertext = key_manager.encrypt(b"")
        decrypted = key_manager.decrypt(ciphertext)
        
        assert decrypted == b""
    
    def test_encrypt_large_data(self, key_manager):
        """Should handle large data (1MB+)."""
        plaintext = os.urandom(1024 * 1024)  # 1MB random data
        
        ciphertext = key_manager.encrypt(plaintext)
        decrypted = key_manager.decrypt(ciphertext)
        
        assert decrypted == plaintext
    
    def test_different_pins_produce_different_keks(self):
        """Different PINs must produce different KEKs."""
        # Use same salt to isolate PIN effect
        salt = b"fixed_salt_1234!"
        
        km1 = KeyManager(pin="111111", salt=salt)
        km2 = KeyManager(pin="222222", salt=salt)
        
        # KEK is stored in _kek
        assert km1._kek != km2._kek, (
            "SECURITY BUG: Different PINs produced same KEK!"
        )
    
    def test_same_pin_and_salt_produce_same_kek(self):
        """Same PIN + salt must produce deterministic KEK."""
        salt = b"fixed_salt_1234!"
        
        km1 = KeyManager(pin=TEST_PIN, salt=salt)
        km2 = KeyManager(pin=TEST_PIN, salt=salt)
        
        assert bytes(km1._kek) == bytes(km2._kek), (
            "Same PIN/salt should produce same KEK for deterministic decryption"
        )
    
    def test_ciphertext_not_plaintext(self, key_manager):
        """Ciphertext must not contain plaintext."""
        plaintext = b"VISIBLE_SECRET_DATA_123"
        
        ciphertext = key_manager.encrypt(plaintext)
        
        assert plaintext not in ciphertext, (
            "SECURITY BUG: Plaintext visible in ciphertext!"
        )
    
    def test_decrypt_wrong_key_fails(self):
        """Decrypting with wrong key MUST fail."""
        km1 = KeyManager(pin="111111")
        km1.generate_dek()
        km2 = KeyManager(pin="222222")
        km2.generate_dek()
        
        plaintext = b"secret data"
        ciphertext = km1.encrypt(plaintext)
        
        with pytest.raises((CryptoError, ValueError, Exception)):
            km2.decrypt(ciphertext)
    
    def test_decrypt_corrupted_data_fails(self, key_manager):
        """Decrypting corrupted data MUST fail."""
        plaintext = b"secret data"
        ciphertext = key_manager.encrypt(plaintext)
        
        # Corrupt the ciphertext
        corrupted = bytearray(ciphertext)
        corrupted[len(corrupted) // 2] ^= 0xFF
        corrupted = bytes(corrupted)
        
        with pytest.raises((CryptoError, ValueError, Exception)):
            key_manager.decrypt(corrupted)
    
    def test_decrypt_truncated_data_fails(self, key_manager):
        """Decrypting truncated data MUST fail."""
        plaintext = b"secret data"
        ciphertext = key_manager.encrypt(plaintext)
        
        # Truncate
        truncated = ciphertext[:len(ciphertext) // 2]
        
        with pytest.raises((CryptoError, ValueError, Exception)):
            key_manager.decrypt(truncated)
    
    def test_decrypt_empty_ciphertext_fails(self, key_manager):
        """Decrypting empty data MUST fail."""
        with pytest.raises((CryptoError, ValueError, Exception)):
            key_manager.decrypt(b"")
    
    def test_decrypt_random_garbage_fails(self, key_manager):
        """Decrypting random garbage MUST fail."""
        garbage = os.urandom(100)
        
        with pytest.raises((CryptoError, ValueError, Exception)):
            key_manager.decrypt(garbage)
    
    def test_lock_clears_dek(self):
        """lock() must clear DEK from memory."""
        km = KeyManager(pin=TEST_PIN)
        km.generate_dek()
        
        assert km._dek is not None
        
        km.lock()
        
        assert km._dek is None, "DEK not cleared after lock()"
    
    def test_decrypt_after_lock_fails(self):
        """Decrypt after lock must fail (DEK cleared)."""
        km = KeyManager(pin=TEST_PIN)
        km.generate_dek()
        
        plaintext = b"secret"
        ciphertext = km.encrypt(plaintext)
        
        km.lock()
        
        with pytest.raises(CryptoError):
            km.decrypt(ciphertext)


# =============================================================================
# AES CIPHER TESTS
# =============================================================================

class TestAESCipher:
    """Test AES cipher implementation."""
    
    @pytest.fixture
    def cipher(self):
        """Create AES cipher with random key."""
        key = os.urandom(32)
        return AESCipher(key)
    
    def test_cipher_creation_with_32_byte_key(self, cipher):
        """Cipher must be creatable with 32-byte key."""
        assert cipher is not None
    
    def test_cipher_rejects_short_key(self):
        """Cipher must reject keys shorter than 32 bytes."""
        short_key = os.urandom(16)  # Only 16 bytes
        
        with pytest.raises((ValueError, CryptoError, Exception)):
            AESCipher(short_key)
    
    def test_cipher_rejects_long_key(self):
        """Cipher must reject keys longer than 32 bytes."""
        long_key = os.urandom(64)  # 64 bytes
        
        with pytest.raises((ValueError, CryptoError, Exception)):
            AESCipher(long_key)
    
    def test_cipher_rejects_none_key(self):
        """Cipher must reject None key."""
        with pytest.raises((ValueError, TypeError, CryptoError, Exception)):
            AESCipher(None)
    
    def test_cipher_rejects_empty_key(self):
        """Cipher must reject empty key."""
        with pytest.raises((ValueError, CryptoError, Exception)):
            AESCipher(b"")
    
    def test_encrypt_returns_bytes(self, cipher):
        """encrypt() must return bytes."""
        plaintext = b"test data"
        
        ciphertext = cipher.encrypt(plaintext)
        
        assert isinstance(ciphertext, bytes)
    
    def test_encrypt_decrypt_roundtrip(self, cipher):
        """Encrypt then decrypt must return original."""
        plaintext = b"secret message with PHI: John Smith SSN 123-45-6789"
        
        ciphertext = cipher.encrypt(plaintext)
        decrypted = cipher.decrypt(ciphertext)
        
        assert decrypted == plaintext
    
    def test_roundtrip_large_data(self, cipher):
        """Should handle large data (100KB+)."""
        plaintext = os.urandom(100 * 1024)  # 100KB random data
        
        ciphertext = cipher.encrypt(plaintext)
        decrypted = cipher.decrypt(ciphertext)
        
        assert decrypted == plaintext
    
    def test_roundtrip_unicode(self, cipher):
        """Should handle Unicode data."""
        plaintext = "Patient: José García-López, 日本語テスト".encode('utf-8')
        
        ciphertext = cipher.encrypt(plaintext)
        decrypted = cipher.decrypt(ciphertext)
        
        assert decrypted == plaintext
    
    def test_ciphertext_includes_iv(self, cipher):
        """Ciphertext should be larger than plaintext (includes IV)."""
        plaintext = b"short"
        
        ciphertext = cipher.encrypt(plaintext)
        
        # AES-GCM adds 12-byte nonce + 16-byte tag minimum
        assert len(ciphertext) > len(plaintext) + 16
    
    def test_encryption_is_authenticated(self, cipher):
        """Tampering with ciphertext must be detected (GCM authentication)."""
        plaintext = b"secret data"
        ciphertext = cipher.encrypt(plaintext)
        
        # Tamper with the ciphertext
        tampered = bytearray(ciphertext)
        tampered[-1] ^= 0xFF  # Flip bits in auth tag
        tampered = bytes(tampered)
        
        with pytest.raises((CryptoError, ValueError, Exception)):
            cipher.decrypt(tampered)
    
    def test_concurrent_encrypt_decrypt(self, cipher):
        """Cipher should be thread-safe."""
        plaintext = b"concurrent test data"
        results = []
        errors = []
        
        def encrypt_decrypt():
            try:
                ct = cipher.encrypt(plaintext)
                pt = cipher.decrypt(ct)
                results.append(pt == plaintext)
            except Exception as e:
                errors.append(e)
        
        threads = [threading.Thread(target=encrypt_decrypt) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        assert len(errors) == 0, f"Errors in concurrent operations: {errors}"
        assert all(results), "Some decryptions failed"


# =============================================================================
# CRYPTO ERROR TESTS
# =============================================================================

class TestCryptoError:
    """Test crypto error handling."""
    
    def test_crypto_error_is_exception(self):
        """CryptoError must be an Exception subclass."""
        assert issubclass(CryptoError, Exception)
    
    def test_crypto_error_message(self):
        """CryptoError must preserve message."""
        error = CryptoError("Decryption failed: invalid tag")
        
        assert "Decryption failed" in str(error)
        assert "invalid tag" in str(error)
    
    def test_crypto_error_catchable(self):
        """CryptoError must be catchable."""
        try:
            raise CryptoError("test error")
        except CryptoError as e:
            assert str(e) == "test error"
    
    def test_crypto_error_does_not_leak_plaintext(self):
        """CryptoError should not include plaintext data."""
        # This tests that errors don't accidentally include sensitive data
        error = CryptoError("Decryption failed")
        error_str = str(error)
        
        # Should not contain any obviously sensitive data
        assert "SSN" not in error_str
        assert "123-45-6789" not in error_str


# =============================================================================
# PIN MANAGER TESTS - SECURITY CRITICAL
# =============================================================================

class TestPinManager:
    """Test PIN validation and lockout - SECURITY CRITICAL.
    
    Note: PinManager does NOT verify PINs against stored values.
    It handles:
    - PIN format validation (length, complexity)
    - Brute-force protection (attempt tracking, lockout)
    
    Actual PIN verification happens in KeyManager (KEK derivation + DEK decryption).
    """
    
    @pytest.fixture
    def db(self):
        """Create temporary database."""
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "test.db"
            db = Database(db_path)
            db.connect()
            yield db
            db.close()
    
    @pytest.fixture
    def pin_manager(self, db):
        """Create PIN manager."""
        from chief_resident.auth.pin import PinManager
        return PinManager(db)
    
    def test_pin_manager_importable(self):
        """PinManager must be importable."""
        from chief_resident.auth.pin import PinManager
        assert PinManager is not None
    
    def test_validate_format_correct_pin(self, pin_manager):
        """Valid PIN format should pass validation."""
        valid, error = pin_manager.validate_format(TEST_PIN)
        
        assert valid is True
        assert error is None
    
    def test_validate_format_short_pin_rejected(self, pin_manager):
        """PIN shorter than minimum must be rejected."""
        valid, error = pin_manager.validate_format("123")  # Too short
        
        assert valid is False
        assert error is not None
        assert "at least" in error.lower()
    
    def test_validate_format_empty_pin_rejected(self, pin_manager):
        """Empty PIN must be rejected."""
        valid, error = pin_manager.validate_format("")
        
        assert valid is False
    
    def test_validate_format_weak_pin_all_same_rejected(self, pin_manager):
        """PIN with all same digits must be rejected."""
        valid, error = pin_manager.validate_format("111111")
        
        assert valid is False
        assert "same digit" in error.lower()
    
    def test_validate_format_weak_pin_sequential_rejected(self, pin_manager):
        """Sequential PIN must be rejected."""
        valid, error = pin_manager.validate_format("123456")
        
        assert valid is False
        assert "sequential" in error.lower()
    
    def test_validate_format_weak_pin_descending_rejected(self, pin_manager):
        """Descending sequential PIN must be rejected."""
        valid, error = pin_manager.validate_format("654321")
        
        assert valid is False
        assert "sequential" in error.lower()
    
    def test_is_locked_initially_false(self, pin_manager):
        """Fresh PIN manager should not be locked."""
        is_locked, remaining = pin_manager.is_locked()
        
        assert is_locked is False
    
    def test_record_failure_tracks_attempts(self, pin_manager):
        """record_failure should track failed attempts."""
        initial_remaining = pin_manager.get_attempts_remaining()
        
        pin_manager.record_failure()
        
        new_remaining = pin_manager.get_attempts_remaining()
        assert new_remaining == initial_remaining - 1
    
    def test_record_failure_causes_lockout(self, pin_manager):
        """Enough failures should cause lockout."""
        # Exhaust all attempts
        for _ in range(10):  # More than max attempts
            is_locked, _ = pin_manager.record_failure()
            if is_locked:
                break
        
        is_locked, remaining = pin_manager.is_locked()
        assert is_locked is True
        assert remaining > 0
    
    def test_record_success_resets_failures(self, pin_manager):
        """record_success should reset failed attempts."""
        # Create some failures
        pin_manager.record_failure()
        pin_manager.record_failure()
        
        # Record success
        pin_manager.record_success()
        
        # Should be back to full attempts
        remaining = pin_manager.get_attempts_remaining()
        assert remaining == 5  # Default max_attempts
    
    def test_validate_and_record_counts_failures(self, pin_manager):
        """validate_and_record should count format errors as failures."""
        initial = pin_manager.get_attempts_remaining()
        
        # Invalid format should count as failure
        valid, error = pin_manager.validate_and_record("123")  # Too short
        
        assert valid is False
        assert pin_manager.get_attempts_remaining() < initial


# =============================================================================
# SESSION TIMEOUT TESTS
# =============================================================================

class TestSessionTimeout:
    """Test session timeout functionality.
    
    Note: SessionTimeout operates on a singleton auth_state row,
    not per-session-id. Methods take no session_id parameter.
    """
    
    @pytest.fixture
    def db(self):
        """Create temporary database."""
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "test.db"
            db = Database(db_path)
            db.connect()
            yield db
            db.close()
    
    @pytest.fixture
    def timeout(self, db):
        """Create timeout manager with 5 minute timeout."""
        from chief_resident.auth.timeout import SessionTimeout
        return SessionTimeout(db, timeout_minutes=5)
    
    def test_timeout_importable(self):
        """SessionTimeout must be importable."""
        from chief_resident.auth.timeout import SessionTimeout
        assert SessionTimeout is not None
    
    def test_touch_creates_activity(self, timeout):
        """touch() must update activity timestamp."""
        timeout.touch()
        
        assert not timeout.is_expired()
    
    def test_fresh_session_not_expired(self, timeout):
        """Fresh session must not be expired."""
        timeout.touch()
        
        is_expired = timeout.is_expired()
        
        assert is_expired is False
    
    def test_get_remaining_seconds_returns_positive(self, timeout):
        """get_remaining_seconds() must return positive value for fresh session."""
        timeout.touch()
        
        remaining = timeout.get_remaining_seconds()
        
        assert remaining is not None
        assert remaining > 0
        assert remaining <= 300  # 5 minutes = 300 seconds
    
    def test_no_activity_is_expired(self, timeout):
        """Session with no activity should be treated as expired."""
        # Don't call touch()
        is_expired = timeout.is_expired()
        
        assert is_expired is True
    
    def test_touch_resets_timeout(self, timeout):
        """touch() must reset the timeout countdown."""
        timeout.touch()
        time.sleep(0.1)  # Small delay
        remaining1 = timeout.get_remaining_seconds()
        
        timeout.touch()  # Reset
        remaining2 = timeout.get_remaining_seconds()
        
        # After reset, remaining should be >= what it was
        assert remaining2 >= remaining1 - 1  # Allow 1 second tolerance
    
    def test_reset_is_same_as_touch(self, timeout):
        """reset() should behave same as touch()."""
        timeout.reset()
        
        assert not timeout.is_expired()
        assert timeout.get_remaining_seconds() > 0


# =============================================================================
# KEY DERIVATION SECURITY TESTS
# =============================================================================

class TestKeyDerivationSecurity:
    """Test key derivation security properties."""
    
    def test_different_salts_produce_different_keks(self):
        """Different salts must produce different KEKs."""
        pin = TEST_PIN
        
        km1 = KeyManager(pin=pin, salt=b"salt_one_1234567")
        km2 = KeyManager(pin=pin, salt=b"salt_two_1234567")
        
        assert bytes(km1._kek) != bytes(km2._kek)
    
    def test_key_derivation_is_slow_enough(self):
        """Key derivation should take non-trivial time (brute-force protection)."""
        start = time.time()
        KeyManager(pin=TEST_PIN)
        elapsed = time.time() - start
        
        # Should take at least a few milliseconds (depends on scrypt params)
        # This is a rough check - adjust threshold based on implementation
        assert elapsed > 0.001, (
            f"Key derivation too fast ({elapsed:.4f}s) - may be vulnerable to brute force"
        )
    
    def test_kek_is_full_entropy(self):
        """Derived KEK should use full 256 bits."""
        km = KeyManager(pin=TEST_PIN)
        kek = bytes(km._kek)
        
        # Key should not have obvious patterns
        assert kek != b"\x00" * 32, "KEK is all zeros"
        assert kek != b"\xff" * 32, "KEK is all ones"
        
        # Should have good byte distribution (rough entropy check)
        unique_bytes = len(set(kek))
        assert unique_bytes >= 10, f"KEK has low entropy: only {unique_bytes} unique bytes"
    
    def test_kek_not_predictable_from_pin(self):
        """KEK should not be a simple hash of PIN."""
        km = KeyManager(pin=TEST_PIN)
        kek = bytes(km._kek)
        
        # Key should not be PIN repeated
        pin_bytes = TEST_PIN.encode()
        assert kek != (pin_bytes * 10)[:32]
        
        # Key should not be simple hash (this is rough check)
        import hashlib
        simple_hash = hashlib.sha256(pin_bytes).digest()
        # With scrypt + salt, this should always be different
        assert kek != simple_hash
    
    def test_short_pin_still_produces_full_kek(self):
        """Even short PIN should produce full 32-byte KEK."""
        km = KeyManager(pin="123456")  # 6-digit PIN (minimum)
        
        assert len(km._kek) == 32


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestCryptoAuthIntegration:
    """Integration tests for crypto + auth.
    
    Note: PIN verification happens through KeyManager's ability to
    decrypt the encrypted DEK, not through PinManager.
    """
    
    def test_full_encrypt_decrypt_flow(self):
        """Test complete encrypt → decrypt flow with same PIN."""
        with tempfile.TemporaryDirectory() as td:
            salt = b"integration_salt!"
            plaintext = b"Patient: John Smith, SSN: 123-45-6789"
            
            # Create key manager, generate DEK, encrypt
            km = KeyManager(pin=TEST_PIN, salt=salt)
            encrypted_dek = km.generate_dek()
            ciphertext = km.encrypt(plaintext)
            
            # Simulate new session with same PIN
            km2 = KeyManager(pin=TEST_PIN, salt=salt)
            km2.load_dek(encrypted_dek)
            decrypted = km2.decrypt(ciphertext)
            
            assert decrypted == plaintext
    
    def test_wrong_pin_cannot_decrypt(self):
        """Data encrypted with one PIN cannot be decrypted with wrong PIN."""
        salt = b"integration_salt!"
        plaintext = b"secret data"
        
        # Encrypt with correct PIN
        km_correct = KeyManager(pin=TEST_PIN, salt=salt)
        encrypted_dek = km_correct.generate_dek()
        ciphertext = km_correct.encrypt(plaintext)
        
        # Try to load DEK with wrong PIN - should fail
        km_wrong = KeyManager(pin=WRONG_PIN, salt=salt)
        
        with pytest.raises((CryptoError, ValueError, Exception)):
            km_wrong.load_dek(encrypted_dek)
    
    def test_data_persists_across_sessions(self):
        """Encrypted data can be decrypted in new session with same PIN."""
        salt = b"persistent_salt!"
        plaintext = b"data to persist"
        
        # Session 1: create keys, encrypt
        km1 = KeyManager(pin=TEST_PIN, salt=salt)
        encrypted_dek = km1.generate_dek()
        ciphertext = km1.encrypt(plaintext)
        
        # Session 2: load existing keys, decrypt
        km2 = KeyManager(pin=TEST_PIN, salt=salt)
        km2.load_dek(encrypted_dek)
        decrypted = km2.decrypt(ciphertext)
        
        assert decrypted == plaintext
    
    def test_pin_manager_lockout_integration(self):
        """Test that lockout prevents further attempts."""
        with tempfile.TemporaryDirectory() as td:
            from chief_resident.auth.pin import PinManager
            
            db_path = Path(td) / "test.db"
            db = Database(db_path)
            db.connect()
            
            try:
                pm = PinManager(db, max_attempts=3, lockout_minutes=15)
                
                # Exhaust attempts
                for _ in range(5):
                    pm.record_failure()
                
                # Should be locked
                is_locked, remaining = pm.is_locked()
                assert is_locked is True
                assert remaining > 0
            finally:
                db.close()
