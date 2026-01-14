"""
Prompts Module Tests - Comprehensive Coverage
==============================================

Tests for chief_resident/prompts.py - system prompts for LLM interactions.

Key functionality tested:
- SYSTEM_PROMPT content and structure
- Guidelines presence and correctness
- Module exports

Run with: pytest tests/test_prompts.py -v
"""

import pytest

from chief_resident.prompts import SYSTEM_PROMPT, __all__


# =============================================================================
# MODULE EXPORTS TESTS
# =============================================================================

class TestModuleExports:
    """Test module exports."""

    def test_all_contains_system_prompt(self):
        """__all__ should contain SYSTEM_PROMPT."""
        assert "SYSTEM_PROMPT" in __all__

    def test_system_prompt_is_string(self):
        """SYSTEM_PROMPT should be a string."""
        assert isinstance(SYSTEM_PROMPT, str)

    def test_system_prompt_not_empty(self):
        """SYSTEM_PROMPT should not be empty."""
        assert len(SYSTEM_PROMPT) > 0
        assert len(SYSTEM_PROMPT.strip()) > 0


# =============================================================================
# SYSTEM PROMPT CONTENT TESTS
# =============================================================================

class TestSystemPromptContent:
    """Test SYSTEM_PROMPT content."""

    def test_identifies_as_clinical_assistant(self):
        """Should identify as clinical assistant."""
        assert "clinical" in SYSTEM_PROMPT.lower()
        assert "assistant" in SYSTEM_PROMPT.lower()

    def test_mentions_deidentification(self):
        """Should mention de-identification."""
        prompt_lower = SYSTEM_PROMPT.lower()
        assert "de-identified" in prompt_lower or "deidentified" in prompt_lower or "redacted" in prompt_lower

    def test_mentions_hipaa(self):
        """Should mention HIPAA compliance."""
        assert "HIPAA" in SYSTEM_PROMPT

    def test_explains_token_format(self):
        """Should explain token format."""
        # Should mention tokens like [PATIENT_1], [SSN_1], etc.
        assert "[" in SYSTEM_PROMPT
        assert "]" in SYSTEM_PROMPT
        # Should have example tokens
        token_examples = ["PATIENT", "SSN", "DATE"]
        assert any(token in SYSTEM_PROMPT for token in token_examples)

    def test_instructs_natural_token_usage(self):
        """Should instruct to use tokens naturally."""
        prompt_lower = SYSTEM_PROMPT.lower()
        assert "natural" in prompt_lower or "treat" in prompt_lower

    def test_instructs_not_to_invent_tokens(self):
        """Should instruct not to invent new tokens."""
        prompt_lower = SYSTEM_PROMPT.lower()
        assert "never" in prompt_lower
        assert "invent" in prompt_lower or "only use" in prompt_lower

    def test_mentions_continuity(self):
        """Should mention maintaining continuity."""
        prompt_lower = SYSTEM_PROMPT.lower()
        assert "continuity" in prompt_lower or "same person" in prompt_lower

    def test_mentions_conciseness(self):
        """Should mention being concise."""
        prompt_lower = SYSTEM_PROMPT.lower()
        assert "concise" in prompt_lower

    def test_mentions_professionalism(self):
        """Should mention being professional."""
        prompt_lower = SYSTEM_PROMPT.lower()
        assert "professional" in prompt_lower


# =============================================================================
# SYSTEM PROMPT STRUCTURE TESTS
# =============================================================================

class TestSystemPromptStructure:
    """Test SYSTEM_PROMPT structure."""

    def test_reasonable_length(self):
        """Should be of reasonable length."""
        # Not too short (needs to be informative)
        assert len(SYSTEM_PROMPT) >= 200
        # Not too long (LLM context efficiency)
        assert len(SYSTEM_PROMPT) <= 5000

    def test_has_multiple_lines(self):
        """Should have multiple lines for readability."""
        lines = SYSTEM_PROMPT.strip().split('\n')
        assert len(lines) > 1

    def test_no_leading_trailing_whitespace_issues(self):
        """Should not have excessive leading/trailing whitespace."""
        # Some whitespace is fine, but not excessive
        stripped = SYSTEM_PROMPT.strip()
        assert len(stripped) > 0
        # Original should not have more than 2 leading newlines
        assert not SYSTEM_PROMPT.startswith('\n\n\n')

    def test_contains_guidelines_section(self):
        """Should contain guidelines or instructions."""
        prompt_lower = SYSTEM_PROMPT.lower()
        assert "guideline" in prompt_lower or "important" in prompt_lower or "rule" in prompt_lower

    def test_uses_bullet_points_or_dashes(self):
        """Should use bullet points or dashes for clarity."""
        assert "-" in SYSTEM_PROMPT or "*" in SYSTEM_PROMPT or ":" in SYSTEM_PROMPT


# =============================================================================
# SYSTEM PROMPT SECURITY TESTS
# =============================================================================

class TestSystemPromptSecurity:
    """Test SYSTEM_PROMPT for security considerations."""

    def test_no_api_keys(self):
        """Should not contain API keys or secrets."""
        secret_patterns = ["sk-", "api_key", "secret_key", "password"]
        prompt_lower = SYSTEM_PROMPT.lower()
        for pattern in secret_patterns:
            if pattern in prompt_lower:
                # password is OK in context like "don't share passwords"
                if pattern == "password" and "share" in prompt_lower:
                    continue
                assert pattern == "password", f"Found potential secret pattern: {pattern}"

    def test_no_urls(self):
        """Should not contain URLs (except documentation references)."""
        # URLs would be suspicious in a system prompt
        dangerous_prefixes = ["http://", "ftp://"]
        for prefix in dangerous_prefixes:
            assert prefix not in SYSTEM_PROMPT

    def test_no_injection_vulnerabilities(self):
        """Should not be vulnerable to obvious injections."""
        # The prompt should not include raw user input placeholders
        dangerous_patterns = ["${", "{{", "%s", "{user_input}"]
        for pattern in dangerous_patterns:
            assert pattern not in SYSTEM_PROMPT


# =============================================================================
# SYSTEM PROMPT CLINICAL CONTEXT TESTS
# =============================================================================

class TestSystemPromptClinicalContext:
    """Test SYSTEM_PROMPT for clinical appropriateness."""

    def test_healthcare_context(self):
        """Should establish healthcare context."""
        healthcare_terms = ["clinical", "patient", "health", "medical"]
        prompt_lower = SYSTEM_PROMPT.lower()
        assert any(term in prompt_lower for term in healthcare_terms)

    def test_phi_awareness(self):
        """Should demonstrate PHI awareness."""
        phi_terms = ["phi", "protected health information", "redacted", "de-identified"]
        prompt_lower = SYSTEM_PROMPT.lower()
        assert any(term in prompt_lower for term in phi_terms)

    def test_privacy_emphasis(self):
        """Should emphasize privacy."""
        privacy_terms = ["privacy", "protect", "confidential", "hipaa"]
        prompt_lower = SYSTEM_PROMPT.lower()
        assert any(term in prompt_lower for term in privacy_terms)


# =============================================================================
# SYSTEM PROMPT EXAMPLES TESTS
# =============================================================================

class TestSystemPromptExamples:
    """Test SYSTEM_PROMPT examples and illustrations."""

    def test_contains_examples(self):
        """Should contain examples if any."""
        # Prompt should have examples of token usage
        example_markers = ["example", "for instance", "[PATIENT_1]", "[DATE_1]"]
        assert any(marker in SYSTEM_PROMPT for marker in example_markers)

    def test_shows_correct_token_format(self):
        """Should show correct token format."""
        # Tokens are [TYPE_NUMBER] format
        import re
        token_pattern = r'\[[A-Z]+_\d+\]'
        matches = re.findall(token_pattern, SYSTEM_PROMPT)
        assert len(matches) > 0, "Should have example tokens in [TYPE_N] format"


# =============================================================================
# SYSTEM PROMPT COMPATIBILITY TESTS
# =============================================================================

class TestSystemPromptCompatibility:
    """Test SYSTEM_PROMPT compatibility with LLM usage."""

    def test_can_be_used_in_message(self):
        """Should be usable in a message dict."""
        message = {
            "role": "system",
            "content": SYSTEM_PROMPT,
        }
        assert message["content"] == SYSTEM_PROMPT

    def test_encodable_as_utf8(self):
        """Should be encodable as UTF-8."""
        encoded = SYSTEM_PROMPT.encode('utf-8')
        assert len(encoded) > 0
        # Should round-trip
        decoded = encoded.decode('utf-8')
        assert decoded == SYSTEM_PROMPT

    def test_no_control_characters(self):
        """Should not contain problematic control characters."""
        # Allow normal whitespace, but not other control chars
        import string
        allowed_whitespace = ' \t\n\r'
        for char in SYSTEM_PROMPT:
            if ord(char) < 32 and char not in allowed_whitespace:
                pytest.fail(f"Found control character: ord={ord(char)}")

    def test_reasonable_token_count_estimate(self):
        """Should have reasonable estimated token count."""
        # Rough estimate: ~4 chars per token for English
        estimated_tokens = len(SYSTEM_PROMPT) / 4
        # Should be reasonable for a system prompt
        assert estimated_tokens < 2000, "System prompt may be too long"
        assert estimated_tokens > 50, "System prompt may be too short"
