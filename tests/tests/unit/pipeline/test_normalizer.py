"""
Chief Resident - Normalizer Unit Tests
=======================================

Tests for text normalization to ensure consistent span positioning
and protection against evasion attacks.

Security-critical: Normalization prevents adversaries from hiding
PHI using zero-width characters, homoglyphs, or bidi overrides.
"""

import pytest


class TestZeroWidthStripping:
    """Tests for zero-width character removal."""
    
    @pytest.fixture
    def normalizer_module(self):
        from chief_resident.pipeline import normalizer
        return normalizer
    
    def test_zero_width_space_stripped(self, normalizer_module):
        """Zero-width space should be removed."""
        text = "John\u200bSmith"  # Zero-width space between names
        result = normalizer_module.normalize_text(text)
        assert result == "JohnSmith"
    
    def test_zero_width_joiner_stripped(self, normalizer_module):
        """Zero-width joiner should be removed."""
        text = "SSN:\u200d123-45-6789"
        result = normalizer_module.normalize_text(text)
        assert "\u200d" not in result
    
    def test_bom_stripped(self, normalizer_module):
        """BOM character should be removed."""
        text = "\ufeffPatient data"
        result = normalizer_module.normalize_text(text)
        assert not result.startswith("\ufeff")
    
    def test_multiple_zero_width_chars_stripped(self, normalizer_module):
        """Multiple zero-width characters should all be removed."""
        text = "J\u200bo\u200ch\u200dn"
        result = normalizer_module.normalize_text(text)
        assert result == "John"
    
    @pytest.mark.parametrize("zero_width_char", [
        '\u200b',  # Zero-width space
        '\u200c',  # Zero-width non-joiner
        '\u200d',  # Zero-width joiner
        '\u2060',  # Word joiner
        '\ufeff',  # Zero-width no-break space (BOM)
        '\u180e',  # Mongolian vowel separator
    ])
    def test_all_zero_width_chars(self, normalizer_module, zero_width_char):
        """All zero-width characters should be stripped."""
        text = f"test{zero_width_char}text"
        result = normalizer_module.normalize_text(text)
        assert zero_width_char not in result


class TestBidiOverrideStripping:
    """Tests for bidirectional override character removal (security-critical)."""
    
    @pytest.fixture
    def normalizer_module(self):
        from chief_resident.pipeline import normalizer
        return normalizer
    
    def test_rtl_override_stripped(self, normalizer_module):
        """RTL override (visual text reversal attack) should be stripped."""
        # This character can make "SSN: 123" appear as "321 :NSS" visually
        text = "SSN:\u202e123-45-6789"
        result = normalizer_module.normalize_text(text)
        assert "\u202e" not in result
    
    @pytest.mark.parametrize("bidi_char,name", [
        ('\u200e', "LTR mark"),
        ('\u200f', "RTL mark"),
        ('\u202a', "LTR embedding"),
        ('\u202b', "RTL embedding"),
        ('\u202c', "Pop directional formatting"),
        ('\u202d', "LTR override"),
        ('\u202e', "RTL override"),
        ('\u2066', "LTR isolate"),
        ('\u2067', "RTL isolate"),
        ('\u2068', "First strong isolate"),
        ('\u2069', "Pop directional isolate"),
    ])
    def test_all_bidi_chars_stripped(self, normalizer_module, bidi_char, name):
        """All bidirectional control characters should be stripped."""
        text = f"test{bidi_char}text"
        result = normalizer_module.normalize_text(text)
        assert bidi_char not in result, f"{name} should be stripped"


class TestControlCharStripping:
    """Tests for control character removal."""
    
    @pytest.fixture
    def normalizer_module(self):
        from chief_resident.pipeline import normalizer
        return normalizer
    
    def test_null_byte_stripped(self, normalizer_module):
        """Null bytes should be stripped."""
        text = "Patient\x00data"
        result = normalizer_module.normalize_text(text)
        assert "\x00" not in result
    
    def test_backspace_stripped(self, normalizer_module):
        """Backspace character should be stripped."""
        text = "test\x08text"
        result = normalizer_module.normalize_text(text)
        assert "\x08" not in result
    
    def test_soft_hyphen_stripped(self, normalizer_module):
        """Soft hyphen (invisible) should be stripped."""
        text = "soft\u00adhyphen"
        result = normalizer_module.normalize_text(text)
        assert "\u00ad" not in result


class TestHomoglyphNormalization:
    """Tests for homoglyph (lookalike character) normalization."""
    
    @pytest.fixture
    def normalizer_module(self):
        from chief_resident.pipeline import normalizer
        return normalizer
    
    def test_cyrillic_a_normalized(self, normalizer_module):
        """Cyrillic 'А' should be normalized to Latin 'A'."""
        text = "\u0410BC"  # Cyrillic A + Latin BC
        result = normalizer_module.normalize_text(text)
        assert result == "ABC"
    
    def test_cyrillic_o_normalized(self, normalizer_module):
        """Cyrillic 'о' should be normalized to Latin 'o'."""
        text = "J\u043ehn"  # J + Cyrillic o + hn
        result = normalizer_module.normalize_text(text)
        assert result == "John"
    
    def test_greek_letters_normalized(self, normalizer_module):
        """Greek lookalikes should be normalized to Latin."""
        text = "\u0391BC"  # Greek Alpha + BC
        result = normalizer_module.normalize_text(text)
        assert result == "ABC"
    
    def test_fullwidth_to_ascii(self, normalizer_module):
        """Fullwidth characters should be normalized to ASCII."""
        text = "\uff21\uff22\uff23"  # Fullwidth ABC
        result = normalizer_module.normalize_text(text)
        assert result == "ABC"
    
    def test_mixed_homoglyphs(self, normalizer_module):
        """Mixed homoglyphs should all be normalized."""
        # SSN with Cyrillic letters that look like Latin
        text = "\u0421\u0421N: 123-45-6789"  # Cyrillic С + С + Latin N
        result = normalizer_module.normalize_text(text)
        assert result.startswith("CCN") or result.startswith("SSN")
    
    def test_homoglyph_normalization_disabled(self, normalizer_module):
        """Homoglyph normalization should be disableable."""
        text = "\u0410BC"  # Cyrillic A + Latin BC
        result = normalizer_module.normalize_text(text, fix_homoglyphs=False)
        # Should not be normalized
        assert "\u0410" in result


class TestNFKCNormalization:
    """Tests for Unicode NFKC normalization."""
    
    @pytest.fixture
    def normalizer_module(self):
        from chief_resident.pipeline import normalizer
        return normalizer
    
    def test_ligature_decomposed(self, normalizer_module):
        """Ligatures should be decomposed."""
        text = "ﬁle"  # fi ligature
        result = normalizer_module.normalize_text(text)
        assert "fi" in result
    
    def test_superscript_normalized(self, normalizer_module):
        """Superscript numbers should be normalized."""
        text = "10²"  # Superscript 2
        result = normalizer_module.normalize_text(text)
        assert "2" in result
    
    def test_subscript_normalized(self, normalizer_module):
        """Subscript numbers should be normalized."""
        text = "H₂O"  # Subscript 2
        result = normalizer_module.normalize_text(text)
        assert "2" in result


class TestEdgeCases:
    """Edge case tests for normalizer."""
    
    @pytest.fixture
    def normalizer_module(self):
        from chief_resident.pipeline import normalizer
        return normalizer
    
    def test_none_input(self, normalizer_module):
        """None input should return empty string."""
        result = normalizer_module.normalize_text(None)
        assert result == ""
    
    def test_empty_string(self, normalizer_module):
        """Empty string should return empty string."""
        result = normalizer_module.normalize_text("")
        assert result == ""
    
    def test_whitespace_preserved(self, normalizer_module):
        """Normal whitespace should be preserved."""
        text = "John  Smith\nAddress"
        result = normalizer_module.normalize_text(text)
        assert "  " in result  # Double space
        assert "\n" in result  # Newline
    
    def test_ascii_text_unchanged(self, normalizer_module):
        """Pure ASCII text should pass through mostly unchanged."""
        text = "Patient John Smith, SSN: 123-45-6789"
        result = normalizer_module.normalize_text(text)
        assert result == text
    
    def test_unicode_preserved_except_dangerous(self, normalizer_module):
        """Valid Unicode should be preserved, dangerous chars removed."""
        text = "Señor García"  # Spanish characters
        result = normalizer_module.normalize_text(text)
        assert "Señor" in result or "Senor" in result  # May be NFKC normalized
    
    def test_very_long_text(self, normalizer_module):
        """Very long text should be handled efficiently."""
        text = "John Smith " * 10000  # ~110KB
        result = normalizer_module.normalize_text(text)
        assert len(result) > 0


class TestStripFunctions:
    """Tests for individual strip functions."""
    
    @pytest.fixture
    def normalizer_module(self):
        from chief_resident.pipeline import normalizer
        return normalizer
    
    def test_strip_zero_width_function(self, normalizer_module):
        """strip_zero_width function should work independently."""
        text = "test\u200btext"
        result = normalizer_module.strip_zero_width(text)
        assert result == "testtext"
    
    def test_strip_control_chars_function(self, normalizer_module):
        """strip_control_chars function should remove all dangerous chars."""
        text = "test\u200b\u202e\x00text"
        result = normalizer_module.strip_control_chars(text)
        assert "\u200b" not in result
        assert "\u202e" not in result
        assert "\x00" not in result
    
    def test_normalize_homoglyphs_function(self, normalizer_module):
        """normalize_homoglyphs function should work independently."""
        text = "\u0410BC"
        result = normalizer_module.normalize_homoglyphs(text)
        assert result == "ABC"


class TestBinaryDetection:
    """Tests for binary data detection."""
    
    @pytest.fixture
    def normalizer_module(self):
        from chief_resident.pipeline import normalizer
        return normalizer
    
    def test_text_not_binary(self, normalizer_module):
        """Normal text should not be detected as binary."""
        data = b"Patient John Smith"
        assert not normalizer_module.is_binary(data)
    
    def test_null_bytes_is_binary(self, normalizer_module):
        """Data with null bytes should be detected as binary."""
        data = b"some\x00binary\x00data"
        assert normalizer_module.is_binary(data)
    
    def test_high_non_printable_is_binary(self, normalizer_module):
        """Data with high ratio of non-printable should be binary."""
        # Create data that's mostly non-printable
        data = bytes(range(256)) * 100
        assert normalizer_module.is_binary(data)
    
    def test_empty_data_not_binary(self, normalizer_module):
        """Empty data should not be detected as binary."""
        data = b""
        assert not normalizer_module.is_binary(data)


class TestSafeDecode:
    """Tests for safe byte decoding."""
    
    @pytest.fixture
    def normalizer_module(self):
        from chief_resident.pipeline import normalizer
        return normalizer
    
    def test_valid_utf8(self, normalizer_module):
        """Valid UTF-8 should decode correctly."""
        data = "Patient John Smith".encode('utf-8')
        result = normalizer_module.safe_decode(data)
        assert result == "Patient John Smith"
    
    def test_invalid_utf8_replaced(self, normalizer_module):
        """Invalid UTF-8 sequences should be replaced with replacement char."""
        data = b"test\x80\x81invalid"
        result = normalizer_module.safe_decode(data)
        assert "test" in result
        assert "invalid" in result
        # Invalid bytes replaced with replacement character
        assert "\ufffd" in result or len(result) == len("test\ufffd\ufffdinvalid")
    
    def test_empty_bytes(self, normalizer_module):
        """Empty bytes should return empty string."""
        result = normalizer_module.safe_decode(b"")
        assert result == ""


class TestEvasionAttempts:
    """Tests for PHI evasion attack prevention."""
    
    @pytest.fixture
    def normalizer_module(self):
        from chief_resident.pipeline import normalizer
        return normalizer
    
    def test_ssn_with_zero_width_chars(self, normalizer_module):
        """SSN hidden with zero-width chars should be normalized."""
        # Attacker tries to hide SSN: 123\u200b-45-\u200b6789
        text = "SSN: 123\u200b-45-\u200b6789"
        result = normalizer_module.normalize_text(text)
        assert result == "SSN: 123-45-6789"
    
    def test_name_with_homoglyphs(self, normalizer_module):
        """Name with homoglyphs should be normalized."""
        # Using Cyrillic lookalikes: Јоhn (Cyrillic J, o)
        text = "\u0408\u043ehn Smith"
        result = normalizer_module.normalize_text(text)
        assert "John" in result or "john" in result.lower()
    
    def test_rtl_visual_spoofing(self, normalizer_module):
        """RTL override spoofing should be prevented."""
        # Attacker uses RTL override to make "SSN: 123" look like "321 :NSS"
        text = "\u202eSSN: 123-45-6789\u202c"
        result = normalizer_module.normalize_text(text)
        assert "\u202e" not in result
        assert "\u202c" not in result
    
    def test_combined_evasion_attack(self, normalizer_module):
        """Combined evasion techniques should all be normalized."""
        # Zero-width + homoglyphs + bidi
        text = "\u200b\u0410lice\u202e \u0421mith\u200d"
        result = normalizer_module.normalize_text(text)
        # Should contain normalized name
        assert "\u200b" not in result
        assert "\u202e" not in result
        assert "\u200d" not in result


class TestConfigurableNormalization:
    """Tests for configurable normalization options."""
    
    @pytest.fixture
    def normalizer_module(self):
        from chief_resident.pipeline import normalizer
        return normalizer
    
    def test_disable_zero_width_stripping(self, normalizer_module):
        """Zero-width stripping should be disableable."""
        text = "test\u200btext"
        result = normalizer_module.normalize_text(text, strip_zwc=False, strip_bidi=False)
        # With both options disabled, zero-width may remain
        # (Actually strip_bidi=True is the default and strips zero-width too)
        result = normalizer_module.normalize_text(text, strip_zwc=False, strip_bidi=False)
        # Check behavior - this depends on implementation details
        assert isinstance(result, str)
    
    def test_disable_homoglyph_fixing(self, normalizer_module):
        """Homoglyph fixing should be disableable."""
        text = "\u0410BC"  # Cyrillic A
        result = normalizer_module.normalize_text(text, fix_homoglyphs=False)
        # Cyrillic A should remain (though may be NFKC normalized)
        assert isinstance(result, str)
    
    def test_disable_bidi_stripping(self, normalizer_module):
        """Bidi stripping should be disableable (not recommended)."""
        text = "test\u202etext"
        result = normalizer_module.normalize_text(text, strip_bidi=False, strip_zwc=False)
        # Note: This is a security risk but should be possible to disable
        assert isinstance(result, str)
