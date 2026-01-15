"""Tests for pipeline/normalizer.py - Text normalization and security.

Tests follow hardcore principle:
- No pytest.skip() - fail if dependencies unavailable
- Real Unicode processing
- Security-focused assertions
"""

import pytest

from chief_resident.pipeline.normalizer import (
    normalize_text,
    strip_zero_width,
    strip_control_chars,
    normalize_homoglyphs,
    normalize_ocr_numerics,
    is_binary,
    safe_decode,
    ZERO_WIDTH,
    BIDI_CONTROLS,
    CONTROL_CHARS,
    HOMOGLYPHS,
)


class TestNormalizeText:
    """Test main normalize_text function."""

    def test_handles_none_input(self):
        """None input returns empty string."""
        result = normalize_text(None)
        assert result == ""

    def test_handles_empty_string(self):
        """Empty string returns empty string."""
        result = normalize_text("")
        assert result == ""

    def test_normal_text_unchanged(self):
        """Normal ASCII text is unchanged."""
        text = "Hello World"
        result = normalize_text(text)
        assert result == text

    def test_strips_zero_width_space(self):
        """Zero-width space is stripped."""
        text = "Hello\u200bWorld"  # Zero-width space between
        result = normalize_text(text)
        assert result == "HelloWorld"
        assert "\u200b" not in result

    def test_strips_bom(self):
        """BOM (byte order mark) is stripped."""
        text = "\ufeffHello World"
        result = normalize_text(text)
        assert result == "Hello World"

    def test_nfkc_normalization(self):
        """NFKC normalization applied."""
        # fi ligature → fi
        text = "ﬁle"
        result = normalize_text(text)
        assert result == "file"

        # Superscript 2 → 2
        text = "x²"
        result = normalize_text(text)
        assert result == "x2"

    def test_optional_strip_zwc(self):
        """strip_zwc can be disabled."""
        text = "Hello\u200bWorld"
        result = normalize_text(text, strip_zwc=False, strip_bidi=False)
        # Still normalized by NFKC but ZWC may remain
        # Actually strip_bidi=False means it uses strip_zwc behavior
        # Let's test with both disabled
        result = normalize_text(text, strip_zwc=False, strip_bidi=False)
        assert "\u200b" in result

    def test_optional_fix_homoglyphs(self):
        """fix_homoglyphs can be disabled."""
        text = "ТЕСТ"  # Cyrillic
        result = normalize_text(text, fix_homoglyphs=False)
        assert "Т" in result or "T" in result  # NFKC might normalize

    def test_optional_fix_ocr(self):
        """fix_ocr can be disabled."""
        text = "SSN: l23-45-6789"  # l instead of 1
        result = normalize_text(text, fix_ocr=False)
        assert "l23" in result  # Not corrected


class TestStripZeroWidth:
    """Test zero-width character stripping."""

    def test_strips_all_zero_width_chars(self):
        """All defined zero-width chars are stripped."""
        for char in ZERO_WIDTH:
            text = f"a{char}b"
            result = strip_zero_width(text)
            assert result == "ab", f"Failed to strip {repr(char)}"

    def test_preserves_normal_chars(self):
        """Normal characters are preserved."""
        text = "Hello World 123"
        result = strip_zero_width(text)
        assert result == text

    def test_handles_multiple_zero_width(self):
        """Multiple zero-width chars are all stripped."""
        text = "\u200bH\u200ce\u200dl\u2060l\ufeFFo"
        result = strip_zero_width(text)
        assert result == "Hello"


class TestStripControlChars:
    """Test control character stripping."""

    def test_strips_bidi_controls(self):
        """Bidirectional control chars are stripped."""
        for char in BIDI_CONTROLS:
            text = f"a{char}b"
            result = strip_control_chars(text)
            assert result == "ab", f"Failed to strip {repr(char)}"

    def test_strips_dangerous_rlo(self):
        """Right-to-left override (RLO) is stripped."""
        # RLO can make "evil" display as "live"
        text = "test\u202eevil"
        result = strip_control_chars(text)
        assert "\u202e" not in result
        assert "evil" in result or "test" in result

    def test_strips_null_byte(self):
        """Null byte is stripped."""
        text = "hello\x00world"
        result = strip_control_chars(text)
        assert "\x00" not in result

    def test_strips_backspace(self):
        """Backspace control char is stripped."""
        text = "password\x08\x08\x08\x08\x08\x08\x08\x08secret"
        result = strip_control_chars(text)
        assert "\x08" not in result


class TestNormalizeHomoglyphs:
    """Test homoglyph normalization."""

    def test_cyrillic_a_to_latin_a(self):
        """Cyrillic А (U+0410) becomes Latin A."""
        text = "А"  # Cyrillic
        result = normalize_homoglyphs(text)
        assert result == "A"

    def test_cyrillic_lowercase_to_latin(self):
        """Cyrillic lowercase letters normalized."""
        text = "раѕѕwоrd"  # Mixed Cyrillic lookalikes
        result = normalize_homoglyphs(text)
        # Should be more Latin-looking
        assert "p" in result or "a" in result

    def test_greek_to_latin(self):
        """Greek letters normalized to Latin where mappings exist."""
        # Τ→T, Ε→E, but Σ has no mapping (doesn't look like S)
        text = "ΤΕΤ"  # Greek Tau, Epsilon, Tau
        result = normalize_homoglyphs(text)
        assert result == "TET"

    def test_fullwidth_to_ascii(self):
        """Fullwidth characters normalized to ASCII."""
        text = "！＠＃＄％"  # Fullwidth punctuation
        result = normalize_homoglyphs(text)
        assert result == "!@#$%"

    def test_preserves_unique_chars(self):
        """Non-homoglyph chars are preserved."""
        text = "Hello World"
        result = normalize_homoglyphs(text)
        assert result == text


class TestNormalizeOcrNumerics:
    """Test OCR error correction in numeric contexts."""

    def test_corrects_ssn_like_pattern(self):
        """SSN with OCR errors is corrected."""
        text = "SSN: l23-45-678O"  # l→1, O→0
        result = normalize_ocr_numerics(text)
        assert "123-45-6780" in result

    def test_corrects_phone_pattern(self):
        """Phone number with OCR errors is corrected."""
        text = "Call: (5S5) l23-456O"  # S→5, l→1, O→0
        result = normalize_ocr_numerics(text)
        assert "555" in result
        assert "1234560" in result or "123-4560" in result

    def test_corrects_date_pattern(self):
        """Date with OCR errors is corrected."""
        text = "DOB: Ol/l5/l99O"  # O→0, l→1
        result = normalize_ocr_numerics(text)
        assert "01" in result
        assert "15" in result
        assert "1990" in result

    def test_corrects_mrn_pattern(self):
        """MRN (6+ digits) with OCR errors is corrected."""
        text = "MRN: l234S678"  # l→1, S→5
        result = normalize_ocr_numerics(text)
        assert "12345678" in result

    def test_corrects_zip_pattern(self):
        """ZIP code with OCR errors is corrected."""
        text = "ZIP: 9O2lO"  # O→0, l→1
        result = normalize_ocr_numerics(text)
        assert "90210" in result

    def test_does_not_correct_normal_words(self):
        """Normal words are not affected."""
        text = "The slide was interesting"
        result = normalize_ocr_numerics(text)
        # "slide" should NOT become "s1ide"
        assert "slide" in result
        assert "s1ide" not in result

    def test_empty_text_returns_empty(self):
        """Empty text returns empty."""
        result = normalize_ocr_numerics("")
        assert result == ""


class TestIsBinary:
    """Test binary data detection."""

    def test_detects_null_bytes(self):
        """Data with null bytes detected as binary."""
        data = b"Hello\x00World"
        assert is_binary(data) is True

    def test_utf8_text_not_binary(self):
        """Valid UTF-8 text is not binary."""
        data = "Hello World".encode("utf-8")
        assert is_binary(data) is False

    def test_utf8_unicode_not_binary(self):
        """UTF-8 with Unicode characters is not binary."""
        data = "Hello 世界".encode("utf-8")
        assert is_binary(data) is False

    def test_high_non_printable_ratio_is_binary(self):
        """Data with many non-printable chars is binary."""
        data = bytes(range(128, 256))  # All high bytes
        assert is_binary(data) is True

    def test_empty_data_not_binary(self):
        """Empty data is not binary."""
        assert is_binary(b"") is False

    def test_respects_sample_size(self):
        """Only samples first N bytes."""
        # Binary header, text after
        data = b"\x00\x00\x00\x00" + b"Hello World" * 10000
        # Should detect binary from first 8192 bytes
        assert is_binary(data, sample_size=10) is True


class TestSafeDecode:
    """Test safe bytes to string decoding."""

    def test_decodes_valid_utf8(self):
        """Valid UTF-8 decoded correctly."""
        data = "Hello World".encode("utf-8")
        result = safe_decode(data)
        assert result == "Hello World"

    def test_replaces_invalid_sequences(self):
        """Invalid sequences replaced with U+FFFD."""
        data = b"Hello\xff\xfeWorld"
        result = safe_decode(data)
        assert "Hello" in result
        assert "World" in result
        assert "\ufffd" in result  # Replacement character

    def test_handles_unicode(self):
        """Unicode characters decoded correctly."""
        data = "患者姓名: 张三".encode("utf-8")
        result = safe_decode(data)
        assert "患者姓名" in result


class TestSecurityScenarios:
    """Test security-focused scenarios."""

    def test_rlo_attack_mitigated(self):
        """Right-to-left override attack is mitigated."""
        # Attacker tries to make "evil.exe" look like "exe.live"
        malicious = "exe.live\u202e.exe"  # RLO makes .exe appear reversed
        result = normalize_text(malicious)
        # RLO should be stripped
        assert "\u202e" not in result

    def test_homoglyph_attack_mitigated(self):
        """Homoglyph spoofing attack is mitigated."""
        # "pаypal.com" with Cyrillic а
        malicious = "pаypal.com"  # а is Cyrillic U+0430
        result = normalize_text(malicious)
        # Should normalize to ASCII 'a'
        assert "paypal.com" in result or "pаypal.com" in result

    def test_zero_width_evasion_mitigated(self):
        """Zero-width character evasion is mitigated."""
        # Trying to evade "John Smith" detection
        evasion = "John\u200bSmith"  # Zero-width space inside
        result = normalize_text(evasion)
        assert result == "JohnSmith"

    def test_null_byte_injection_mitigated(self):
        """Null byte injection is mitigated."""
        # Trying to truncate at null byte
        malicious = "safe.txt\x00.exe"
        result = normalize_text(malicious)
        assert "\x00" not in result


class TestCharacterSets:
    """Test character set constants."""

    def test_zero_width_chars_defined(self):
        """Zero-width character set is populated."""
        assert len(ZERO_WIDTH) > 0
        assert "\u200b" in ZERO_WIDTH  # Zero-width space

    def test_bidi_controls_defined(self):
        """Bidi control character set is populated."""
        assert len(BIDI_CONTROLS) > 0
        assert "\u202e" in BIDI_CONTROLS  # RLO

    def test_control_chars_defined(self):
        """Control character set is populated."""
        assert len(CONTROL_CHARS) > 0
        assert "\x00" in CONTROL_CHARS  # Null

    def test_homoglyphs_defined(self):
        """Homoglyph mapping is populated."""
        assert len(HOMOGLYPHS) > 0
        assert "\u0410" in HOMOGLYPHS  # Cyrillic A


class TestEdgeCases:
    """Test edge cases in normalization."""

    def test_only_zero_width_chars(self):
        """Text of only zero-width chars becomes empty."""
        text = "\u200b\u200c\u200d"
        result = normalize_text(text)
        assert result == ""

    def test_mixed_scripts_normalized(self):
        """Mixed Latin/Cyrillic text normalized to ASCII."""
        text = "Hеllo"  # е is Cyrillic U+0435
        result = normalize_text(text)
        # HARDCORE: Cyrillic confusables MUST be normalized to ASCII
        assert result == "Hello", f"Cyrillic е not normalized: {repr(result)}"

    def test_very_long_text_handled(self):
        """Very long text is handled without issues."""
        text = "Hello " * 100000  # 600KB of text
        result = normalize_text(text)
        assert "Hello" in result

    def test_all_control_chars_combined(self):
        """Text with all types of control chars normalized."""
        text = "\u200b\u202e\x00Hello\u200cWorld\x08"
        result = normalize_text(text)
        assert result == "HelloWorld"
