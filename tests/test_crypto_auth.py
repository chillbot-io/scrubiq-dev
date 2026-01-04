"""
Crypto and Auth Tests - Tests for security components.

Covers:
- crypto/keys.py (KeyManager)
- crypto/aes.py (AES encryption)
- auth/pin.py (PIN authentication)
- auth/timeout.py (Session timeout)
"""

import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import patch, MagicMock

from chief_resident.crypto import KeyManager
from chief_resident.crypto.aes import AESCipher, CryptoError
from chief_resident.storage.database import Database


# =============================================================================
# KEY MANAGER TESTS
# =============================================================================

class TestKeyManager:
    """Test cryptographic key management."""
    
    @pytest.fixture
    def key_manager(self):
        """Create key manager with PIN."""
        return KeyManager(pin="642864")
    
    def test_key_manager_creation(self, key_manager):
        """Should create key manager."""
        assert key_manager is not None
    
    def test_key_manager_has_data_key(self, key_manager):
        """Should have derived data key."""
        assert key_manager._data_key is not None
        assert len(key_manager._data_key) == 32
    
    def test_encrypt_decrypt_roundtrip(self, key_manager):
        """Should encrypt and decrypt successfully."""
        plaintext = b"sensitive data"
        
        ciphertext = key_manager.encrypt(plaintext)
        decrypted = key_manager.decrypt(ciphertext)
        
        assert decrypted == plaintext
    
    def test_encrypt_different_each_time(self, key_manager):
        """Same plaintext should produce different ciphertext (due to IV)."""
        plaintext = b"sensitive data"
        
        ciphertext1 = key_manager.encrypt(plaintext)
        ciphertext2 = key_manager.encrypt(plaintext)
        
        assert ciphertext1 != ciphertext2
    
    def test_encrypt_empty_data(self, key_manager):
        """Should handle empty data."""
        ciphertext = key_manager.encrypt(b"")
        decrypted = key_manager.decrypt(ciphertext)
        
        assert decrypted == b""
    
    def test_different_pins_different_keys(self):
        """Different PINs should produce different keys."""
        km1 = KeyManager(pin="111111", salt=b"fixed_salt_1234!")
        km2 = KeyManager(pin="222222", salt=b"fixed_salt_1234!")
        
        assert km1._data_key != km2._data_key
    
    def test_same_pin_same_salt_same_key(self):
        """Same PIN and salt should produce same key."""
        salt = b"fixed_salt_1234!"
        km1 = KeyManager(pin="642864", salt=salt)
        km2 = KeyManager(pin="642864", salt=salt)
        
        assert km1._data_key == km2._data_key


# =============================================================================
# AES CIPHER TESTS
# =============================================================================

class TestAESCipher:
    """Test AES cipher class."""
    
    @pytest.fixture
    def cipher(self):
        """Create AES cipher."""
        key = os.urandom(32)
        return AESCipher(key)
    
    def test_cipher_creation(self, cipher):
        """Should create cipher."""
        assert cipher is not None
    
    def test_encrypt_method(self, cipher):
        """Should encrypt data."""
        plaintext = b"secret message"
        
        ciphertext = cipher.encrypt(plaintext)
        
        assert ciphertext is not None
        assert ciphertext != plaintext
    
    def test_decrypt_method(self, cipher):
        """Should decrypt data."""
        plaintext = b"secret message"
        
        ciphertext = cipher.encrypt(plaintext)
        decrypted = cipher.decrypt(ciphertext)
        
        assert decrypted == plaintext
    
    def test_roundtrip_large_data(self, cipher):
        """Should handle large data."""
        plaintext = os.urandom(1024 * 100)  # 100KB
        
        ciphertext = cipher.encrypt(plaintext)
        decrypted = cipher.decrypt(ciphertext)
        
        assert decrypted == plaintext


# =============================================================================
# CRYPTO ERROR TESTS
# =============================================================================

class TestCryptoError:
    """Test crypto error handling."""
    
    def test_crypto_error_creation(self):
        """Should create CryptoError."""
        error = CryptoError("Decryption failed")
        
        assert "Decryption failed" in str(error)


# =============================================================================
# PIN MANAGER TESTS
# =============================================================================

class TestPinManager:
    """Test PIN authentication."""
    
    def test_pin_manager_importable(self):
        """PIN manager should be importable."""
        from chief_resident.auth.pin import PinManager
        assert PinManager is not None
    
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
    
    def test_pin_manager_creation(self, pin_manager):
        """Should create PIN manager."""
        assert pin_manager is not None
    
    def test_needs_setup_initially(self, pin_manager):
        """Should need setup initially."""
        assert pin_manager.needs_setup()
    
    def test_setup_pin(self, pin_manager):
        """Should set up PIN."""
        result = pin_manager.setup("642864")
        
        assert result is True
        assert not pin_manager.needs_setup()
    
    def test_verify_correct_pin(self, pin_manager):
        """Should verify correct PIN."""
        pin_manager.setup("642864")
        
        result = pin_manager.verify("642864")
        
        assert result is True
    
    def test_verify_wrong_pin(self, pin_manager):
        """Should reject wrong PIN."""
        pin_manager.setup("642864")
        
        result = pin_manager.verify("000000")
        
        assert result is False


# =============================================================================
# SESSION TIMEOUT TESTS
# =============================================================================

class TestSessionTimeout:
    """Test session timeout."""
    
    def test_timeout_importable(self):
        """Timeout should be importable."""
        from chief_resident.auth.timeout import SessionTimeout
        assert SessionTimeout is not None
    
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
        """Create timeout manager."""
        from chief_resident.auth.timeout import SessionTimeout
        return SessionTimeout(db, timeout_minutes=5)
    
    def test_timeout_creation(self, timeout):
        """Should create timeout."""
        assert timeout is not None
    
    def test_touch_resets_timeout(self, timeout):
        """Touch should reset timeout."""
        session_id = "test-session-123"
        timeout.touch(session_id)
        
        assert not timeout.is_expired(session_id)
    
    def test_get_remaining_time(self, timeout):
        """Should return remaining time."""
        session_id = "test-session-456"
        timeout.touch(session_id)
        
        remaining = timeout.get_remaining(session_id)
        
        assert remaining > 0
        assert remaining <= 300  # 5 minutes in seconds
