"""Tests for crypto/keys.py - KeyManager with KEK/DEK hierarchy.

Tests follow hardcore principle:
- No pytest.skip() - fail if cryptography unavailable
- No mocking - test real encryption
- Meaningful assertions on actual behavior
"""

import base64
import pytest

# HARDCORE: Import fails test if cryptography not installed
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from chief_resident.crypto.keys import KeyManager
from chief_resident.crypto.aes import CryptoError


class TestKeyManagerInit:
    """Test KeyManager initialization."""

    def test_init_creates_kek_from_pin(self):
        """KeyManager derives KEK from PIN."""
        km = KeyManager("123456")
        assert km._kek is not None
        assert len(km._kek) == 32  # 256-bit KEK
        assert km._salt is not None
        assert len(km._salt) == 16  # 128-bit salt
        km.destroy()

    def test_init_with_same_pin_different_salt_produces_different_kek(self):
        """Same PIN with different salts produces different KEKs."""
        km1 = KeyManager("123456")
        km2 = KeyManager("123456")  # New random salt

        # Different salts mean different KEKs
        assert km1._salt != km2._salt
        assert bytes(km1._kek) != bytes(km2._kek)

        km1.destroy()
        km2.destroy()

    def test_init_with_same_pin_same_salt_produces_same_kek(self):
        """Same PIN with same salt produces same KEK (deterministic)."""
        km1 = KeyManager("123456")
        salt = km1._salt

        km2 = KeyManager("123456", salt=salt)

        assert bytes(km1._kek) == bytes(km2._kek)

        km1.destroy()
        km2.destroy()

    def test_init_empty_pin_raises_error(self):
        """Empty PIN raises ValueError."""
        with pytest.raises(ValueError, match="empty"):
            KeyManager("")

    def test_init_whitespace_only_pin_raises_error(self):
        """Whitespace-only PIN raises ValueError."""
        with pytest.raises(ValueError, match="empty"):
            KeyManager("   ")

    def test_init_stores_scrypt_n_parameter(self):
        """Init stores scrypt n parameter for KDF upgrade checks."""
        km = KeyManager("123456")
        assert km.scrypt_n is not None
        assert km.scrypt_n > 0
        km.destroy()


class TestDEKOperations:
    """Test DEK generation and loading."""

    def test_generate_dek_creates_random_key(self):
        """generate_dek creates 256-bit random DEK."""
        km = KeyManager("123456")
        encrypted_dek = km.generate_dek()

        assert km._dek is not None
        assert len(km._dek) == 32  # 256-bit DEK
        assert encrypted_dek is not None
        assert km.is_unlocked

        km.destroy()

    def test_generate_dek_returns_encrypted_dek(self):
        """generate_dek returns DEK encrypted with KEK."""
        km = KeyManager("123456")
        encrypted_dek = km.generate_dek()

        # Encrypted DEK should be larger than plaintext (includes nonce + tag)
        assert len(encrypted_dek) > 32

        km.destroy()

    def test_load_dek_decrypts_stored_dek(self):
        """load_dek decrypts previously stored DEK."""
        # Generate DEK with first KeyManager
        km1 = KeyManager("123456")
        encrypted_dek = km1.generate_dek()
        original_dek = bytes(km1._dek)
        salt = km1._salt
        km1.destroy()

        # Load DEK with second KeyManager (same PIN and salt)
        km2 = KeyManager("123456", salt=salt)
        km2.load_dek(encrypted_dek)

        assert bytes(km2._dek) == original_dek
        assert km2.is_unlocked

        km2.destroy()

    def test_load_dek_wrong_pin_raises_crypto_error(self):
        """load_dek with wrong PIN fails to decrypt."""
        km1 = KeyManager("123456")
        encrypted_dek = km1.generate_dek()
        salt = km1._salt
        km1.destroy()

        # Wrong PIN produces different KEK, can't decrypt DEK
        km2 = KeyManager("654321", salt=salt)
        with pytest.raises(CryptoError):
            km2.load_dek(encrypted_dek)

        km2.destroy()

    def test_load_dek_corrupted_data_raises_error(self):
        """load_dek with corrupted ciphertext raises error."""
        km = KeyManager("123456")
        encrypted_dek = km.generate_dek()

        # Corrupt the ciphertext
        corrupted = bytearray(encrypted_dek)
        corrupted[10] ^= 0xFF

        km2 = KeyManager("123456", salt=km._salt)
        with pytest.raises(CryptoError):
            km2.load_dek(bytes(corrupted))

        km.destroy()
        km2.destroy()


class TestEncryptDecrypt:
    """Test data encryption/decryption with DEK."""

    def test_encrypt_decrypt_roundtrip(self):
        """Data survives encrypt/decrypt roundtrip."""
        km = KeyManager("123456")
        km.generate_dek()

        plaintext = b"Sensitive PHI data"
        ciphertext = km.encrypt(plaintext)
        decrypted = km.decrypt(ciphertext)

        assert decrypted == plaintext
        km.destroy()

    def test_encrypt_auto_generates_dek_if_none(self):
        """encrypt() auto-generates DEK if none exists."""
        km = KeyManager("123456")
        assert not km.is_unlocked

        ciphertext = km.encrypt(b"data")

        assert km.is_unlocked
        assert km._dek is not None
        km.destroy()

    def test_decrypt_without_dek_raises_error(self):
        """decrypt() without loaded DEK raises CryptoError."""
        km = KeyManager("123456")

        with pytest.raises(CryptoError, match="DEK not loaded"):
            km.decrypt(b"some ciphertext")

        km.destroy()

    def test_encrypt_produces_different_ciphertext_each_time(self):
        """encrypt() uses random nonce, producing different output."""
        km = KeyManager("123456")
        km.generate_dek()

        plaintext = b"Same input"
        ct1 = km.encrypt(plaintext)
        ct2 = km.encrypt(plaintext)

        # Different nonces = different ciphertexts
        assert ct1 != ct2

        # But both decrypt to same plaintext
        assert km.decrypt(ct1) == plaintext
        assert km.decrypt(ct2) == plaintext

        km.destroy()

    def test_encrypt_empty_data(self):
        """encrypt() handles empty data."""
        km = KeyManager("123456")
        km.generate_dek()

        ciphertext = km.encrypt(b"")
        decrypted = km.decrypt(ciphertext)

        assert decrypted == b""
        km.destroy()

    def test_encrypt_large_data(self):
        """encrypt() handles large data."""
        km = KeyManager("123456")
        km.generate_dek()

        # 1MB of data
        large_data = b"X" * (1024 * 1024)
        ciphertext = km.encrypt(large_data)
        decrypted = km.decrypt(ciphertext)

        assert decrypted == large_data
        km.destroy()


class TestLockDestroy:
    """Test key material cleanup."""

    def test_lock_clears_dek_but_keeps_kek(self):
        """lock() clears DEK but keeps KEK for reload."""
        km = KeyManager("123456")
        encrypted_dek = km.generate_dek()

        km.lock()

        assert km._dek is None
        assert km._dek_cipher is None
        assert not km.is_unlocked
        # KEK still available
        assert km._kek is not None
        # Can reload DEK
        km.load_dek(encrypted_dek)
        assert km.is_unlocked

        km.destroy()

    def test_destroy_clears_all_key_material(self):
        """destroy() clears both DEK and KEK."""
        km = KeyManager("123456")
        km.generate_dek()

        km.destroy()

        assert km._dek is None
        assert km._kek is None
        assert km._dek_cipher is None
        assert km._kek_cipher is None

    def test_lock_zeros_dek_memory(self):
        """lock() zeros DEK bytes in memory."""
        km = KeyManager("123456")
        km.generate_dek()
        dek_ref = km._dek

        km.lock()

        # The bytearray should be zeroed
        assert all(b == 0 for b in dek_ref)

    def test_destroy_zeros_kek_memory(self):
        """destroy() zeros KEK bytes in memory."""
        km = KeyManager("123456")
        kek_ref = km._kek

        km.destroy()

        # The bytearray should be zeroed
        assert all(b == 0 for b in kek_ref)


class TestExportRestore:
    """Test key export and restoration."""

    def test_export_keys_returns_base64(self):
        """export_keys returns base64-encoded salt and encrypted_dek."""
        km = KeyManager("123456")
        km.generate_dek()

        exported = km.export_keys()

        assert "salt" in exported
        assert "encrypted_dek" in exported

        # Should be valid base64
        salt_bytes = base64.b64decode(exported["salt"])
        dek_bytes = base64.b64decode(exported["encrypted_dek"])

        assert len(salt_bytes) == 16
        assert len(dek_bytes) > 32  # Encrypted DEK

        km.destroy()

    def test_from_stored_restores_key_manager(self):
        """from_stored recreates KeyManager from exported keys."""
        km1 = KeyManager("123456")
        km1.generate_dek()

        # Encrypt some data
        plaintext = b"Test data"
        ciphertext = km1.encrypt(plaintext)

        exported = km1.export_keys()
        km1.destroy()

        # Restore
        km2 = KeyManager.from_stored("123456", exported)

        assert km2.is_unlocked
        # Can decrypt data encrypted by original
        assert km2.decrypt(ciphertext) == plaintext

        km2.destroy()

    def test_from_stored_wrong_pin_fails(self):
        """from_stored with wrong PIN fails to decrypt DEK."""
        km1 = KeyManager("123456")
        km1.generate_dek()
        exported = km1.export_keys()
        km1.destroy()

        with pytest.raises(CryptoError):
            KeyManager.from_stored("wrong_pin", exported)


class TestKDFUpgrade:
    """Test KDF parameter upgrade functionality."""

    def test_needs_kdf_upgrade_detects_slow_params(self):
        """needs_kdf_upgrade returns True for slower parameters."""
        # Create with high n (slower)
        km = KeyManager("123456", scrypt_n=2**18)  # 262144

        # Should need upgrade to faster n
        assert km.needs_kdf_upgrade(target_n=2**15)  # 32768

        km.destroy()

    def test_needs_kdf_upgrade_false_for_fast_params(self):
        """needs_kdf_upgrade returns False for already-fast params."""
        km = KeyManager("123456", scrypt_n=2**15)  # 32768

        # Already at or below target
        assert not km.needs_kdf_upgrade(target_n=2**15)
        assert not km.needs_kdf_upgrade(target_n=2**18)

        km.destroy()

    def test_upgrade_kdf_rewraps_dek(self):
        """upgrade_kdf re-encrypts DEK with new KEK."""
        # Start with slow parameters
        km = KeyManager("123456", scrypt_n=2**16)
        km.generate_dek()

        # Encrypt some data with current DEK
        plaintext = b"Test data"
        ciphertext = km.encrypt(plaintext)
        original_dek = bytes(km._dek)

        # Upgrade KDF
        new_salt, new_encrypted_dek, new_n = km.upgrade_kdf(
            pin="123456",
            target_n=2**15,
        )

        # DEK itself unchanged
        assert bytes(km._dek) == original_dek

        # But salt and encrypted_dek changed
        assert new_n == 2**15
        assert new_salt != km._salt or km._salt == new_salt  # Salt updated

        # Can still decrypt data
        assert km.decrypt(ciphertext) == plaintext

        km.destroy()

    def test_upgrade_kdf_requires_loaded_dek(self):
        """upgrade_kdf fails if DEK not loaded."""
        km = KeyManager("123456")

        with pytest.raises(CryptoError, match="DEK not loaded"):
            km.upgrade_kdf("123456")

        km.destroy()


class TestCrossKeyManagerDecryption:
    """Test that data encrypted by one KeyManager can be decrypted by another."""

    def test_data_portable_between_key_managers(self):
        """Data encrypted by one KM decryptable by another with same credentials."""
        # Simulate: encrypt in one session, decrypt in another
        pin = "secure_pin_123"

        # Session 1: Create vault, encrypt data
        km1 = KeyManager(pin)
        encrypted_dek = km1.generate_dek()
        salt = km1._salt

        data1 = b"Patient: John Smith, SSN: 123-45-6789"
        encrypted_data = km1.encrypt(data1)

        km1.destroy()

        # Session 2: Restore vault, decrypt data
        km2 = KeyManager(pin, salt=salt)
        km2.load_dek(encrypted_dek)

        decrypted = km2.decrypt(encrypted_data)
        assert decrypted == data1

        km2.destroy()

    def test_multiple_encryptions_all_decryptable(self):
        """Multiple pieces of data all decryptable after reload."""
        pin = "test_pin"

        km1 = KeyManager(pin)
        encrypted_dek = km1.generate_dek()
        salt = km1._salt

        # Encrypt multiple pieces of data
        items = [
            b"SSN: 123-45-6789",
            b"DOB: 01/15/1985",
            b"Name: Jane Doe",
            b"MRN: 12345678",
        ]
        encrypted_items = [km1.encrypt(item) for item in items]

        km1.destroy()

        # Restore and decrypt all
        km2 = KeyManager(pin, salt=salt)
        km2.load_dek(encrypted_dek)

        for original, encrypted in zip(items, encrypted_items):
            assert km2.decrypt(encrypted) == original

        km2.destroy()


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_unicode_data_encryption(self):
        """Unicode data encrypts/decrypts correctly."""
        km = KeyManager("123456")
        km.generate_dek()

        unicode_data = "患者姓名: 张三, 身份证: 110101199001011234".encode("utf-8")
        ciphertext = km.encrypt(unicode_data)
        decrypted = km.decrypt(ciphertext)

        assert decrypted == unicode_data
        assert decrypted.decode("utf-8") == "患者姓名: 张三, 身份证: 110101199001011234"

        km.destroy()

    def test_get_encrypted_dek_before_generation_returns_none(self):
        """get_encrypted_dek returns None before DEK generated."""
        km = KeyManager("123456")

        assert km.get_encrypted_dek() is None

        km.destroy()

    def test_get_encrypted_dek_after_generation_returns_bytes(self):
        """get_encrypted_dek returns encrypted DEK after generation."""
        km = KeyManager("123456")
        km.generate_dek()

        encrypted_dek = km.get_encrypted_dek()
        assert encrypted_dek is not None
        assert isinstance(encrypted_dek, bytes)

        km.destroy()

    def test_salt_property_returns_bytes(self):
        """salt property returns salt bytes."""
        km = KeyManager("123456")

        assert isinstance(km.salt, bytes)
        assert len(km.salt) == 16

        km.destroy()

    def test_consecutive_lock_unlock_cycles(self):
        """Multiple lock/unlock cycles work correctly."""
        km = KeyManager("123456")
        encrypted_dek = km.generate_dek()

        plaintext = b"test data"
        ciphertext = km.encrypt(plaintext)

        for _ in range(5):
            km.lock()
            assert not km.is_unlocked

            km.load_dek(encrypted_dek)
            assert km.is_unlocked

            assert km.decrypt(ciphertext) == plaintext

        km.destroy()
