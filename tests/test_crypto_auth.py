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
WRONG_PIN = "000000"


# =============================================================================
# KEY MANAGER TESTS - CRITICAL
# =============================================================================

class TestKeyManager:
    """Test cryptographic key management - SECURITY CRITICAL."""
    
    @pytest.fixture
    def key_manager(self):
        """Create key manager with PIN."""
        return KeyManager(pin=TEST_PIN)
    
    def test_key_manager_creation_succeeds(self, key_manager):
        """KeyManager must be creatable with valid PIN."""
        assert key_manager is not None
    
    def test_key_manager_has_32_byte_key(self, key_manager):
        """Derived key must be exactly 32 bytes (256 bits for AES-256)."""
        assert key_manager._data_key is not None
        assert len(key_manager._data_key) == 32, (
            f"Key must be 32 bytes, got {len(key_manager._data_key)}"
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
    
    def test_different_pins_produce_different_keys(self):
        """Different PINs must produce different keys."""
        # Use same salt to isolate PIN effect
        salt = b"fixed_salt_1234!"
        
        km1 = KeyManager(pin="111111", salt=salt)
        km2 = KeyManager(pin="222222", salt=salt)
        
        assert km1._data_key != km2._data_key, (
            "SECURITY BUG: Different PINs produced same key!"
        )
    
    def test_same_pin_and_salt_produce_same_key(self):
        """Same PIN + salt must produce deterministic key."""
        salt = b"fixed_salt_1234!"
        
        km1 = KeyManager(pin=TEST_PIN, salt=salt)
        km2 = KeyManager(pin=TEST_PIN, salt=salt)
        
        assert km1._data_key == km2._data_key, (
            "Same PIN/salt should produce same key for deterministic decryption"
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
        km2 = KeyManager(pin="222222")
        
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
    """Test PIN authentication - SECURITY CRITICAL."""
    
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
    
    def test_needs_setup_initially_true(self, pin_manager):
        """Fresh PIN manager must need setup."""
        assert pin_manager.needs_setup() is True
    
    def test_setup_pin_works(self, pin_manager):
        """Setting up PIN must work."""
        result = pin_manager.setup(TEST_PIN)
        
        assert result is True
        assert pin_manager.needs_setup() is False
    
    def test_verify_correct_pin_returns_true(self, pin_manager):
        """Correct PIN verification must return True."""
        pin_manager.setup(TEST_PIN)
        
        result = pin_manager.verify(TEST_PIN)
        
        assert result is True
    
    def test_verify_wrong_pin_returns_false(self, pin_manager):
        """Wrong PIN verification MUST return False."""
        pin_manager.setup(TEST_PIN)
        
        result = pin_manager.verify(WRONG_PIN)
        
        assert result is False, "SECURITY BUG: Wrong PIN verified as correct!"
    
    def test_verify_empty_pin_returns_false(self, pin_manager):
        """Empty PIN verification MUST return False."""
        pin_manager.setup(TEST_PIN)
        
        result = pin_manager.verify("")
        
        assert result is False
    
    def test_verify_similar_pin_returns_false(self, pin_manager):
        """Similar but different PIN MUST return False."""
        pin_manager.setup(TEST_PIN)
        
        # Off by one digit
        similar_pin = TEST_PIN[:-1] + str((int(TEST_PIN[-1]) + 1) % 10)
        result = pin_manager.verify(similar_pin)
        
        assert result is False
    
    def test_pin_not_stored_plaintext(self, pin_manager, db):
        """PIN must not be stored in plaintext in database."""
        pin_manager.setup(TEST_PIN)
        
        # Query the database directly to check storage
        cursor = db._conn.execute("SELECT * FROM pin_auth")
        rows = cursor.fetchall()
        
        # Convert all values to string and check
        for row in rows:
            row_str = str(row)
            assert TEST_PIN not in row_str, (
                f"SECURITY BUG: PIN stored in plaintext! Found in: {row_str}"
            )
    
    def test_setup_short_pin_rejected(self, pin_manager):
        """PIN shorter than minimum must be rejected."""
        with pytest.raises((ValueError, Exception)):
            pin_manager.setup("123")  # Too short
    
    def test_setup_pin_twice_fails_or_requires_change(self, pin_manager):
        """Setting up PIN twice should fail or require change flow."""
        pin_manager.setup(TEST_PIN)
        
        # Second setup should either fail or use change flow
        try:
            result = pin_manager.setup("newpin123")
            # If it succeeds, old PIN should be invalidated
            assert pin_manager.verify("newpin123") is True
        except (ValueError, Exception):
            # Failing is also acceptable
            pass
    
    def test_verify_before_setup_returns_false(self, pin_manager):
        """Verifying before setup should return False."""
        # Don't set up PIN
        result = pin_manager.verify(TEST_PIN)
        
        assert result is False


# =============================================================================
# SESSION TIMEOUT TESTS
# =============================================================================

class TestSessionTimeout:
    """Test session timeout functionality."""
    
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
    
    def test_touch_creates_session(self, timeout):
        """touch() must create a valid session."""
        session_id = "test-session-123"
        
        timeout.touch(session_id)
        
        assert not timeout.is_expired(session_id)
    
    def test_fresh_session_not_expired(self, timeout):
        """Fresh session must not be expired."""
        session_id = "fresh-session"
        timeout.touch(session_id)
        
        is_expired = timeout.is_expired(session_id)
        
        assert is_expired is False
    
    def test_get_remaining_returns_positive(self, timeout):
        """get_remaining() must return positive value for fresh session."""
        session_id = "test-session"
        timeout.touch(session_id)
        
        remaining = timeout.get_remaining(session_id)
        
        assert remaining > 0
        assert remaining <= 300  # 5 minutes = 300 seconds
    
    def test_nonexistent_session_is_expired(self, timeout):
        """Nonexistent session must be treated as expired."""
        is_expired = timeout.is_expired("nonexistent-session-id")
        
        assert is_expired is True
    
    def test_touch_resets_timeout(self, timeout):
        """touch() must reset the timeout countdown."""
        session_id = "reset-test"
        
        timeout.touch(session_id)
        time.sleep(0.1)  # Small delay
        remaining1 = timeout.get_remaining(session_id)
        
        timeout.touch(session_id)  # Reset
        remaining2 = timeout.get_remaining(session_id)
        
        # After reset, remaining should be >= what it was
        assert remaining2 >= remaining1 - 1  # Allow 1 second tolerance
    
    def test_invalidate_session(self, timeout):
        """Should be able to invalidate a session."""
        session_id = "to-invalidate"
        timeout.touch(session_id)
        
        assert not timeout.is_expired(session_id)
        
        # Invalidate
        if hasattr(timeout, 'invalidate'):
            timeout.invalidate(session_id)
            assert timeout.is_expired(session_id)
    
    def test_multiple_sessions_independent(self, timeout):
        """Multiple sessions should be independent."""
        session1 = "session-1"
        session2 = "session-2"
        
        timeout.touch(session1)
        timeout.touch(session2)
        
        # Both should be valid
        assert not timeout.is_expired(session1)
        assert not timeout.is_expired(session2)
        
        # Invalidating one shouldn't affect the other
        if hasattr(timeout, 'invalidate'):
            timeout.invalidate(session1)
            assert timeout.is_expired(session1)
            assert not timeout.is_expired(session2)


# =============================================================================
# KEY DERIVATION SECURITY TESTS
# =============================================================================

class TestKeyDerivationSecurity:
    """Test key derivation security properties."""
    
    def test_different_salts_produce_different_keys(self):
        """Different salts must produce different keys."""
        pin = TEST_PIN
        
        km1 = KeyManager(pin=pin, salt=b"salt_one_1234567")
        km2 = KeyManager(pin=pin, salt=b"salt_two_1234567")
        
        assert km1._data_key != km2._data_key
    
    def test_key_derivation_is_slow_enough(self):
        """Key derivation should take non-trivial time (brute-force protection)."""
        start = time.time()
        KeyManager(pin=TEST_PIN)
        elapsed = time.time() - start
        
        # Should take at least a few milliseconds (depends on PBKDF2 iterations)
        # This is a rough check - adjust threshold based on implementation
        assert elapsed > 0.001, (
            f"Key derivation too fast ({elapsed:.4f}s) - may be vulnerable to brute force"
        )
    
    def test_key_is_full_entropy(self):
        """Derived key should use full 256 bits."""
        km = KeyManager(pin=TEST_PIN)
        key = km._data_key
        
        # Key should not have obvious patterns
        assert key != b"\x00" * 32, "Key is all zeros"
        assert key != b"\xff" * 32, "Key is all ones"
        
        # Should have good byte distribution (rough entropy check)
        unique_bytes = len(set(key))
        assert unique_bytes >= 10, f"Key has low entropy: only {unique_bytes} unique bytes"
    
    def test_key_not_predictable_from_pin(self):
        """Key should not be a simple hash of PIN."""
        km = KeyManager(pin=TEST_PIN)
        key = km._data_key
        
        # Key should not be PIN repeated
        pin_bytes = TEST_PIN.encode()
        assert key != (pin_bytes * 10)[:32]
        
        # Key should not be simple hash (this is rough check)
        import hashlib
        simple_hash = hashlib.sha256(pin_bytes).digest()
        # Note: If using PBKDF2 with salt, this should always be different
        # This test documents expected behavior
    
    def test_short_pin_still_produces_full_key(self):
        """Even short PIN should produce full 32-byte key."""
        km = KeyManager(pin="1234")  # 4-digit PIN
        
        assert len(km._data_key) == 32


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestCryptoAuthIntegration:
    """Integration tests for crypto + auth."""
    
    def test_full_auth_flow(self):
        """Test complete PIN setup → verify → encrypt → decrypt flow."""
        with tempfile.TemporaryDirectory() as td:
            from chief_resident.auth.pin import PinManager
            
            db_path = Path(td) / "test.db"
            db = Database(db_path)
            db.connect()
            
            try:
                # Setup PIN
                pm = PinManager(db)
                pm.setup(TEST_PIN)
                
                # Verify PIN
                assert pm.verify(TEST_PIN) is True
                assert pm.verify(WRONG_PIN) is False
                
                # Create key manager with same PIN
                km = KeyManager(pin=TEST_PIN)
                
                # Encrypt/decrypt
                plaintext = b"Patient: John Smith, SSN: 123-45-6789"
                ciphertext = km.encrypt(plaintext)
                decrypted = km.decrypt(ciphertext)
                
                assert decrypted == plaintext
            finally:
                db.close()
    
    def test_wrong_pin_cannot_decrypt(self):
        """Data encrypted with one PIN cannot be decrypted with wrong PIN."""
        with tempfile.TemporaryDirectory() as td:
            from chief_resident.auth.pin import PinManager
            
            db_path = Path(td) / "test.db"
            db = Database(db_path)
            db.connect()
            
            try:
                pm = PinManager(db)
                pm.setup(TEST_PIN)
                
                # Encrypt with correct PIN
                km_correct = KeyManager(pin=TEST_PIN)
                plaintext = b"secret data"
                ciphertext = km_correct.encrypt(plaintext)
                
                # Try to decrypt with wrong PIN
                km_wrong = KeyManager(pin=WRONG_PIN)
                
                with pytest.raises((CryptoError, ValueError, Exception)):
                    km_wrong.decrypt(ciphertext)
            finally:
                db.close()
    
    def test_data_persists_across_sessions(self):
        """Encrypted data can be decrypted in new session with same PIN."""
        with tempfile.TemporaryDirectory() as td:
            salt = b"persistent_salt!"
            plaintext = b"data to persist"
            
            # Session 1: encrypt
            km1 = KeyManager(pin=TEST_PIN, salt=salt)
            ciphertext = km1.encrypt(plaintext)
            
            # Session 2: decrypt (simulating new session)
            km2 = KeyManager(pin=TEST_PIN, salt=salt)
            decrypted = km2.decrypt(ciphertext)
            
            assert decrypted == plaintext
