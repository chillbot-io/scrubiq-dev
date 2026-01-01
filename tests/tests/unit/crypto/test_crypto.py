"""
Chief Resident - Cryptography Tests
====================================

SECURITY CRITICAL: These tests verify the encryption implementation
that protects PHI at rest.

Tests cover:
1. AES-256-GCM encryption/decryption
2. Key derivation (Scrypt/PBKDF2)
3. Authentication tag verification
4. Key zeroing behavior
5. Error handling for tampered ciphertext

HIPAA requires encryption at rest. Failure here = compliance violation.
"""

import os
import secrets
import pytest


# Import crypto modules
try:
    from chief_resident.crypto.aes import AESCipher, CryptoError, NONCE_SIZE, TAG_SIZE
    from chief_resident.crypto.kdf import (
        derive_key,
        SALT_SIZE,
        KEY_SIZE,
        PBKDF2_ITERATIONS,
        SCRYPT_N_MIN,
        SCRYPT_N_MAX,
    )
    CRYPTO_AVAILABLE = True
except ImportError:
    CRYPTO_AVAILABLE = False


# =============================================================================
# AES-256-GCM ENCRYPTION TESTS
# =============================================================================

@pytest.mark.skipif(not CRYPTO_AVAILABLE, reason="Crypto modules not available")
class TestAESEncryption:
    """Tests for AES-256-GCM authenticated encryption."""
    
    @pytest.fixture
    def cipher(self):
        """Create cipher with random key."""
        key = secrets.token_bytes(32)
        return AESCipher(key)
    
    # -------------------------------------------------------------------------
    # Basic Encrypt/Decrypt
    # -------------------------------------------------------------------------
    
    def test_encrypt_decrypt_roundtrip(self, cipher):
        """Basic encrypt/decrypt should work."""
        plaintext = b"Patient John Smith, SSN 123-45-6789"
        
        ciphertext = cipher.encrypt(plaintext)
        decrypted = cipher.decrypt(ciphertext)
        
        assert decrypted == plaintext
    
    def test_encrypt_produces_different_ciphertext(self, cipher):
        """Same plaintext should produce different ciphertext (random nonce)."""
        plaintext = b"Same plaintext"
        
        ct1 = cipher.encrypt(plaintext)
        ct2 = cipher.encrypt(plaintext)
        
        assert ct1 != ct2, "Encryption should use random nonce"
    
    def test_ciphertext_length(self, cipher):
        """Ciphertext should be plaintext + nonce + tag."""
        plaintext = b"Test data"
        ciphertext = cipher.encrypt(plaintext)
        
        expected_length = len(plaintext) + NONCE_SIZE + TAG_SIZE
        assert len(ciphertext) == expected_length
    
    def test_empty_plaintext(self, cipher):
        """Empty plaintext should work."""
        plaintext = b""
        
        ciphertext = cipher.encrypt(plaintext)
        decrypted = cipher.decrypt(ciphertext)
        
        assert decrypted == plaintext
    
    def test_large_plaintext(self, cipher):
        """Large plaintext should work."""
        plaintext = secrets.token_bytes(1024 * 1024)  # 1MB
        
        ciphertext = cipher.encrypt(plaintext)
        decrypted = cipher.decrypt(ciphertext)
        
        assert decrypted == plaintext
    
    # -------------------------------------------------------------------------
    # Additional Authenticated Data (AAD)
    # -------------------------------------------------------------------------
    
    def test_aad_verification(self, cipher):
        """AAD must match for decryption."""
        plaintext = b"Sensitive data"
        aad = b"context-identifier"
        
        ciphertext = cipher.encrypt(plaintext, aad=aad)
        decrypted = cipher.decrypt(ciphertext, aad=aad)
        
        assert decrypted == plaintext
    
    def test_wrong_aad_fails(self, cipher):
        """Wrong AAD should fail decryption."""
        plaintext = b"Sensitive data"
        
        ciphertext = cipher.encrypt(plaintext, aad=b"correct")
        
        with pytest.raises(CryptoError):
            cipher.decrypt(ciphertext, aad=b"wrong")
    
    def test_missing_aad_fails(self, cipher):
        """Missing AAD when expected should fail."""
        plaintext = b"Sensitive data"
        
        ciphertext = cipher.encrypt(plaintext, aad=b"required")
        
        with pytest.raises(CryptoError):
            cipher.decrypt(ciphertext, aad=None)
    
    # -------------------------------------------------------------------------
    # Tamper Detection (Authentication)
    # -------------------------------------------------------------------------
    
    def test_tampered_ciphertext_detected(self, cipher):
        """Tampered ciphertext should fail authentication."""
        plaintext = b"Original data"
        ciphertext = bytearray(cipher.encrypt(plaintext))
        
        # Tamper with ciphertext body (after nonce)
        ciphertext[NONCE_SIZE + 5] ^= 0xFF
        
        with pytest.raises(CryptoError):
            cipher.decrypt(bytes(ciphertext))
    
    def test_tampered_nonce_detected(self, cipher):
        """Tampered nonce should fail decryption."""
        plaintext = b"Original data"
        ciphertext = bytearray(cipher.encrypt(plaintext))
        
        # Tamper with nonce
        ciphertext[0] ^= 0xFF
        
        with pytest.raises(CryptoError):
            cipher.decrypt(bytes(ciphertext))
    
    def test_tampered_tag_detected(self, cipher):
        """Tampered authentication tag should fail."""
        plaintext = b"Original data"
        ciphertext = bytearray(cipher.encrypt(plaintext))
        
        # Tamper with tag (last 16 bytes)
        ciphertext[-1] ^= 0xFF
        
        with pytest.raises(CryptoError):
            cipher.decrypt(bytes(ciphertext))
    
    def test_truncated_ciphertext_fails(self, cipher):
        """Truncated ciphertext should fail."""
        plaintext = b"Original data"
        ciphertext = cipher.encrypt(plaintext)
        
        # Truncate
        with pytest.raises(CryptoError):
            cipher.decrypt(ciphertext[:-1])
    
    def test_too_short_ciphertext_fails(self, cipher):
        """Ciphertext shorter than nonce+tag should fail."""
        short_data = secrets.token_bytes(NONCE_SIZE + TAG_SIZE - 1)
        
        with pytest.raises(CryptoError, match="too short"):
            cipher.decrypt(short_data)
    
    # -------------------------------------------------------------------------
    # Key Handling
    # -------------------------------------------------------------------------
    
    def test_wrong_key_size_rejected(self):
        """Keys must be exactly 32 bytes."""
        with pytest.raises(CryptoError, match="32 bytes"):
            AESCipher(secrets.token_bytes(16))  # Too short
        
        with pytest.raises(CryptoError, match="32 bytes"):
            AESCipher(secrets.token_bytes(64))  # Too long
    
    def test_wrong_key_fails_decryption(self):
        """Different key should fail decryption."""
        key1 = secrets.token_bytes(32)
        key2 = secrets.token_bytes(32)
        
        cipher1 = AESCipher(key1)
        cipher2 = AESCipher(key2)
        
        plaintext = b"Secret data"
        ciphertext = cipher1.encrypt(plaintext)
        
        with pytest.raises(CryptoError):
            cipher2.decrypt(ciphertext)
    
    def test_key_zeroing(self, cipher):
        """Key should be zeroed when requested."""
        cipher.zero_key()
        
        # Further operations should fail or be undefined
        # (implementation may vary)
        assert cipher._aesgcm is None
    
    # -------------------------------------------------------------------------
    # Security Properties
    # -------------------------------------------------------------------------
    
    def test_is_secure_flag(self, cipher):
        """Cipher should report as secure."""
        assert cipher.is_secure is True
    
    def test_nonce_uniqueness(self, cipher):
        """Each encryption should use unique nonce."""
        nonces = set()
        
        for _ in range(1000):
            ct = cipher.encrypt(b"test")
            nonce = ct[:NONCE_SIZE]
            assert nonce not in nonces, "Nonce reuse detected!"
            nonces.add(nonce)


# =============================================================================
# KEY DERIVATION TESTS
# =============================================================================

@pytest.mark.skipif(not CRYPTO_AVAILABLE, reason="Crypto modules not available")
class TestKeyDerivation:
    """Tests for Scrypt/PBKDF2 key derivation."""
    
    def test_derive_key_basic(self):
        """Basic key derivation should work."""
        key, salt, n = derive_key("test-pin-123")
        
        assert len(key) == KEY_SIZE
        assert len(salt) == SALT_SIZE
        assert n >= SCRYPT_N_MIN or n == 0  # 0 = PBKDF2 fallback
    
    def test_same_pin_same_salt_same_key(self):
        """Same PIN + salt should produce same key."""
        salt = secrets.token_bytes(SALT_SIZE)
        
        key1, _, _ = derive_key("my-pin", salt=salt)
        key2, _, _ = derive_key("my-pin", salt=salt)
        
        assert key1 == key2
    
    def test_different_pin_different_key(self):
        """Different PINs should produce different keys."""
        salt = secrets.token_bytes(SALT_SIZE)
        
        key1, _, _ = derive_key("pin-one", salt=salt)
        key2, _, _ = derive_key("pin-two", salt=salt)
        
        assert key1 != key2
    
    def test_different_salt_different_key(self):
        """Different salts should produce different keys."""
        key1, salt1, _ = derive_key("same-pin")
        key2, salt2, _ = derive_key("same-pin")
        
        assert salt1 != salt2  # Random salts
        assert key1 != key2    # Different derived keys
    
    def test_scrypt_n_clamped(self):
        """Scrypt n parameter should be clamped to safe range."""
        # Very high memory request
        _, _, n = derive_key("test", memory_mb=1024)
        assert n <= SCRYPT_N_MAX, f"n={n} exceeds max {SCRYPT_N_MAX}"
        
        # Very low memory request
        _, _, n = derive_key("test", memory_mb=1)
        assert n >= SCRYPT_N_MIN or n == 0, f"n={n} below min {SCRYPT_N_MIN}"
    
    def test_explicit_scrypt_n(self):
        """Explicit scrypt_n should be used directly."""
        explicit_n = 2 ** 14
        _, _, n = derive_key("test", scrypt_n=explicit_n)
        
        assert n == explicit_n
    
    def test_key_length_correct(self):
        """Derived key should be exactly 32 bytes."""
        key, _, _ = derive_key("any-pin")
        assert len(key) == 32
    
    def test_salt_length_correct(self):
        """Salt should be exactly 16 bytes."""
        _, salt, _ = derive_key("any-pin")
        assert len(salt) == 16
    
    @pytest.mark.slow
    def test_derivation_time_reasonable(self):
        """Key derivation should complete in reasonable time."""
        import time
        
        start = time.perf_counter()
        derive_key("test-pin", memory_mb=16)
        elapsed = time.perf_counter() - start
        
        # Should complete in under 5 seconds even on slow hardware
        assert elapsed < 5.0, f"KDF took {elapsed:.1f}s - too slow"


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

@pytest.mark.skipif(not CRYPTO_AVAILABLE, reason="Crypto modules not available")
class TestCryptoIntegration:
    """Integration tests for the full crypto stack."""
    
    def test_pin_to_encryption_roundtrip(self):
        """Full flow: PIN -> key derivation -> encrypt -> decrypt."""
        pin = "user-pin-12345"
        plaintext = b"Sensitive PHI: Patient John Smith SSN 123-45-6789"
        
        # Derive key from PIN
        key, salt, n = derive_key(pin)
        
        # Encrypt with derived key
        cipher = AESCipher(key)
        ciphertext = cipher.encrypt(plaintext)
        
        # Re-derive key (simulating unlock)
        key2, _, _ = derive_key(pin, salt=salt, scrypt_n=n)
        
        # Decrypt with re-derived key
        cipher2 = AESCipher(key2)
        decrypted = cipher2.decrypt(ciphertext)
        
        assert decrypted == plaintext
    
    def test_wrong_pin_fails(self):
        """Wrong PIN should fail to decrypt."""
        plaintext = b"Secret data"
        
        # Encrypt with correct PIN
        key1, salt, n = derive_key("correct-pin")
        cipher1 = AESCipher(key1)
        ciphertext = cipher1.encrypt(plaintext)
        
        # Try to decrypt with wrong PIN
        key2, _, _ = derive_key("wrong-pin", salt=salt, scrypt_n=n)
        cipher2 = AESCipher(key2)
        
        with pytest.raises(CryptoError):
            cipher2.decrypt(ciphertext)
    
    def test_unicode_pin(self):
        """Unicode PINs should work."""
        pin = "密码🔐パスワード"
        plaintext = b"Test data"
        
        key, salt, n = derive_key(pin)
        cipher = AESCipher(key)
        
        ciphertext = cipher.encrypt(plaintext)
        
        # Re-derive and decrypt
        key2, _, _ = derive_key(pin, salt=salt, scrypt_n=n)
        cipher2 = AESCipher(key2)
        decrypted = cipher2.decrypt(ciphertext)
        
        assert decrypted == plaintext
    
    def test_empty_pin_handled(self):
        """Empty PIN should work (though not recommended)."""
        key, salt, n = derive_key("")
        
        assert len(key) == 32
        
        # Should be able to encrypt/decrypt
        cipher = AESCipher(key)
        ct = cipher.encrypt(b"test")
        pt = cipher.decrypt(ct)
        assert pt == b"test"
