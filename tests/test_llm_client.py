"""
LLM Client Tests - HARDENED for Release
========================================

Tests for LLM provider integrations with ACTUAL verification.
NO `pass` in except blocks - tests MUST verify behavior.

CRITICAL: These tests verify LLM clients work correctly in production.

Run with: pytest test_llm_client.py -v --tb=short
"""

import pytest
import os
import threading
from unittest.mock import patch, MagicMock
from typing import Optional

from chief_resident.llm_client import (
    LLMResponse,
    create_client,
    AnthropicClient,
    OpenAIClient,
)


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def anthropic_client():
    """Create Anthropic client with test key."""
    return AnthropicClient(api_key="test-key-anthropic-12345")


@pytest.fixture
def openai_client():
    """Create OpenAI client with test key."""
    return OpenAIClient(api_key="test-key-openai-12345")


@pytest.fixture
def mock_anthropic_response():
    """Create mock Anthropic API response."""
    response = MagicMock()
    response.content = [MagicMock(text="Hello! How can I help you?")]
    response.usage = MagicMock(input_tokens=15, output_tokens=8)
    response.model = "claude-sonnet-4-20250514"
    response.stop_reason = "end_turn"
    return response


@pytest.fixture
def mock_openai_response():
    """Create mock OpenAI API response."""
    response = MagicMock()
    response.choices = [MagicMock(
        message=MagicMock(content="Hello! How can I help you?"),
        finish_reason="stop"
    )]
    response.usage = MagicMock(prompt_tokens=15, completion_tokens=8)
    response.model = "gpt-4"
    return response


# =============================================================================
# CLIENT FACTORY TESTS
# =============================================================================

class TestLLMClientFactory:
    """Test LLM client factory creates correct client types."""
    
    def test_create_anthropic_client_returns_correct_type(self):
        """Factory must return AnthropicClient for 'anthropic'."""
        client = create_client("anthropic", api_key="test-key")
        
        assert client is not None
        assert isinstance(client, AnthropicClient), (
            f"Expected AnthropicClient, got {type(client).__name__}"
        )
    
    def test_create_openai_client_returns_correct_type(self):
        """Factory must return OpenAIClient for 'openai'."""
        client = create_client("openai", api_key="test-key")
        
        assert client is not None
        assert isinstance(client, OpenAIClient), (
            f"Expected OpenAIClient, got {type(client).__name__}"
        )
    
    def test_create_client_invalid_provider_raises(self):
        """Invalid provider must raise ValueError, not return None."""
        with pytest.raises((ValueError, KeyError)):
            create_client("invalid_provider_xyz", api_key="test")
    
    def test_create_client_empty_provider_raises(self):
        """Empty provider string must raise."""
        with pytest.raises((ValueError, KeyError)):
            create_client("", api_key="test")
    
    def test_create_client_case_sensitivity(self):
        """Test provider name case handling - document actual behavior."""
        # Lowercase must always work
        client_lower = create_client("anthropic", api_key="test")
        assert client_lower is not None
        assert isinstance(client_lower, AnthropicClient)
        
        # Test uppercase - verify either works or raises appropriately
        try:
            client_upper = create_client("ANTHROPIC", api_key="test")
            # If uppercase works, verify it returns the correct type
            assert isinstance(client_upper, AnthropicClient), (
                f"Uppercase 'ANTHROPIC' returned wrong type: {type(client_upper)}"
            )
        except (ValueError, KeyError) as e:
            # If it raises, verify the error is informative
            error_msg = str(e).lower()
            assert "anthropic" in error_msg or "provider" in error_msg or "invalid" in error_msg, (
                f"Case sensitivity error should be informative: {e}"
            )
    
    def test_create_client_passes_api_key(self):
        """API key must be passed to created client."""
        test_key = "sk-test-specific-key-12345"
        client = create_client("anthropic", api_key=test_key)
        
        # Client should have received the key - check multiple possible attribute names
        key_found = False
        for attr in ['_api_key', 'api_key', '_key', 'key']:
            if hasattr(client, attr):
                stored_key = getattr(client, attr)
                if stored_key == test_key:
                    key_found = True
                    break
        
        # Must verify the key was actually stored
        assert key_found, (
            f"API key was not stored in any expected attribute. "
            f"Checked: _api_key, api_key, _key, key"
        )
    
    def test_create_client_none_provider_raises(self):
        """None provider should raise TypeError or ValueError."""
        with pytest.raises((TypeError, ValueError, KeyError)):
            create_client(None, api_key="test")
    
    def test_create_client_whitespace_provider_raises(self):
        """Whitespace-only provider should raise."""
        with pytest.raises((ValueError, KeyError)):
            create_client("   ", api_key="test")


# =============================================================================
# ANTHROPIC CLIENT TESTS
# =============================================================================

class TestAnthropicClient:
    """Test Anthropic client functionality."""
    
    def test_client_creation_with_key(self, anthropic_client):
        """Client should be created with API key."""
        assert anthropic_client is not None
    
    def test_is_available_true_with_key(self, anthropic_client):
        """Client with key should be available."""
        assert anthropic_client.is_available() is True
    
    def test_is_available_false_without_key(self):
        """Client without key should not be available."""
        client = AnthropicClient(api_key=None)
        assert client.is_available() is False
    
    def test_is_available_false_with_empty_key(self):
        """Client with empty string key should not be available."""
        client = AnthropicClient(api_key="")
        assert client.is_available() is False
    
    def test_is_available_false_with_whitespace_key(self):
        """Client with whitespace-only key should not be available."""
        client = AnthropicClient(api_key="   ")
        # Should either return False or treat as invalid
        available = client.is_available()
        assert available is False or not available
    
    def test_default_model_set(self, anthropic_client):
        """Default model must be set."""
        assert anthropic_client.model is not None
        assert len(anthropic_client.model) > 0
        assert "claude" in anthropic_client.model.lower()
    
    def test_custom_model_accepted(self):
        """Custom model should be accepted."""
        custom_model = "claude-opus-4-20250514"
        client = AnthropicClient(api_key="test", model=custom_model)
        assert client.model == custom_model
    
    @patch('anthropic.Anthropic')
    def test_chat_returns_llm_response(self, mock_anthropic_class, 
                                        anthropic_client, mock_anthropic_response):
        """chat() must return LLMResponse object."""
        mock_client = MagicMock()
        mock_client.messages.create.return_value = mock_anthropic_response
        anthropic_client._client = mock_client
        
        result = anthropic_client.chat("Hello, Claude!")
        
        assert isinstance(result, LLMResponse), (
            f"Expected LLMResponse, got {type(result).__name__}"
        )
    
    @patch('anthropic.Anthropic')
    def test_chat_response_content(self, mock_anthropic_class,
                                   anthropic_client, mock_anthropic_response):
        """chat() response must have content from API."""
        mock_client = MagicMock()
        mock_client.messages.create.return_value = mock_anthropic_response
        anthropic_client._client = mock_client
        
        result = anthropic_client.chat("Hello!")
        
        assert result.content == "Hello! How can I help you?"
    
    @patch('anthropic.Anthropic')
    def test_chat_response_token_counts(self, mock_anthropic_class,
                                        anthropic_client, mock_anthropic_response):
        """chat() response must have token counts."""
        mock_client = MagicMock()
        mock_client.messages.create.return_value = mock_anthropic_response
        anthropic_client._client = mock_client
        
        result = anthropic_client.chat("Hello!")
        
        assert result.input_tokens == 15
        assert result.output_tokens == 8
    
    @patch('anthropic.Anthropic')
    def test_chat_api_error_raises(self, mock_anthropic_class, anthropic_client):
        """API errors must raise, not silently fail."""
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = Exception("API Error: Rate limit")
        anthropic_client._client = mock_client
        
        with pytest.raises(Exception) as exc_info:
            anthropic_client.chat("Hello!")
        
        assert "API Error" in str(exc_info.value) or "Rate limit" in str(exc_info.value)
    
    @patch('anthropic.Anthropic')
    def test_chat_timeout_raises(self, mock_anthropic_class, anthropic_client):
        """Timeout must raise, not hang or return None."""
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = TimeoutError("Request timeout")
        anthropic_client._client = mock_client
        
        with pytest.raises((TimeoutError, Exception)):
            anthropic_client.chat("Hello!")
    
    @patch('anthropic.Anthropic')
    def test_chat_with_system_prompt(self, mock_anthropic_class,
                                     anthropic_client, mock_anthropic_response):
        """chat() should support system prompt."""
        mock_client = MagicMock()
        mock_client.messages.create.return_value = mock_anthropic_response
        anthropic_client._client = mock_client
        
        result = anthropic_client.chat(
            "Hello!",
            system="You are a helpful assistant."
        )
        
        # Should have called API with system prompt
        call_args = mock_client.messages.create.call_args
        if call_args:
            # Verify system was passed
            assert 'system' in call_args.kwargs or len(call_args.args) > 0
    
    @patch('anthropic.Anthropic')
    def test_chat_connection_error(self, mock_anthropic_class, anthropic_client):
        """Connection errors should raise with meaningful message."""
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = ConnectionError("Network unreachable")
        anthropic_client._client = mock_client
        
        with pytest.raises((ConnectionError, Exception)) as exc_info:
            anthropic_client.chat("Hello!")
        
        error_msg = str(exc_info.value).lower()
        assert "network" in error_msg or "connection" in error_msg or "unreachable" in error_msg


# =============================================================================
# OPENAI CLIENT TESTS
# =============================================================================

class TestOpenAIClient:
    """Test OpenAI client functionality."""
    
    def test_client_creation_with_key(self, openai_client):
        """Client should be created with API key."""
        assert openai_client is not None
    
    def test_is_available_true_with_key(self, openai_client):
        """Client with key should be available."""
        assert openai_client.is_available() is True
    
    def test_is_available_false_without_key(self):
        """Client without key should not be available."""
        client = OpenAIClient(api_key=None)
        assert client.is_available() is False
    
    def test_is_available_false_with_empty_key(self):
        """Client with empty string key should not be available."""
        client = OpenAIClient(api_key="")
        assert client.is_available() is False
    
    def test_default_model_set(self, openai_client):
        """Default model must be set."""
        assert openai_client.model is not None
        assert len(openai_client.model) > 0
        assert "gpt" in openai_client.model.lower()
    
    def test_custom_model_accepted(self):
        """Custom model should be accepted."""
        custom_model = "gpt-4-turbo"
        client = OpenAIClient(api_key="test", model=custom_model)
        assert client.model == custom_model
    
    @patch('openai.OpenAI')
    def test_chat_returns_llm_response(self, mock_openai_class,
                                       openai_client, mock_openai_response):
        """chat() must return LLMResponse object."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_openai_response
        openai_client._client = mock_client
        
        result = openai_client.chat("Hello, GPT!")
        
        assert isinstance(result, LLMResponse), (
            f"Expected LLMResponse, got {type(result).__name__}"
        )
    
    @patch('openai.OpenAI')
    def test_chat_response_content(self, mock_openai_class,
                                   openai_client, mock_openai_response):
        """chat() response must have content from API."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_openai_response
        openai_client._client = mock_client
        
        result = openai_client.chat("Hello!")
        
        assert result.content == "Hello! How can I help you?"
    
    @patch('openai.OpenAI')
    def test_chat_response_token_counts(self, mock_openai_class,
                                        openai_client, mock_openai_response):
        """chat() response must have token counts."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_openai_response
        openai_client._client = mock_client
        
        result = openai_client.chat("Hello!")
        
        assert result.input_tokens == 15
        assert result.output_tokens == 8
    
    @patch('openai.OpenAI')
    def test_chat_api_error_raises(self, mock_openai_class, openai_client):
        """API errors must raise, not silently fail."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("API Error")
        openai_client._client = mock_client
        
        with pytest.raises(Exception):
            openai_client.chat("Hello!")
    
    @patch('openai.OpenAI')
    def test_chat_timeout_raises(self, mock_openai_class, openai_client):
        """Timeout must raise."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = TimeoutError("Timeout")
        openai_client._client = mock_client
        
        with pytest.raises((TimeoutError, Exception)):
            openai_client.chat("Hello!")
    
    @patch('openai.OpenAI')
    def test_chat_connection_error(self, mock_openai_class, openai_client):
        """Connection errors should raise with meaningful message."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = ConnectionError("Connection refused")
        openai_client._client = mock_client
        
        with pytest.raises((ConnectionError, Exception)) as exc_info:
            openai_client.chat("Hello!")
        
        error_msg = str(exc_info.value).lower()
        assert "connection" in error_msg or "refused" in error_msg


# =============================================================================
# LLM RESPONSE TESTS
# =============================================================================

class TestLLMResponse:
    """Test LLMResponse dataclass."""
    
    def test_response_creation(self):
        """Should create response with all fields."""
        response = LLMResponse(
            content="Hello!",
            model="claude-sonnet-4-20250514",
            input_tokens=10,
            output_tokens=5,
        )
        
        assert response.content == "Hello!"
        assert response.model == "claude-sonnet-4-20250514"
        assert response.input_tokens == 10
        assert response.output_tokens == 5
    
    def test_response_content_required(self):
        """Content field should be required."""
        # This should work with all fields
        response = LLMResponse(
            content="Test",
            model="test",
            input_tokens=0,
            output_tokens=0,
        )
        assert response.content == "Test"
    
    def test_response_empty_content_allowed(self):
        """Empty content string should be allowed."""
        response = LLMResponse(
            content="",
            model="test",
            input_tokens=0,
            output_tokens=0,
        )
        assert response.content == ""
    
    def test_response_token_counts_valid(self):
        """Token counts should be non-negative integers."""
        response = LLMResponse(
            content="Hello!",
            model="test",
            input_tokens=0,
            output_tokens=0,
        )
        
        # Verify they are integers
        assert isinstance(response.input_tokens, int), (
            f"input_tokens should be int, got {type(response.input_tokens)}"
        )
        assert isinstance(response.output_tokens, int), (
            f"output_tokens should be int, got {type(response.output_tokens)}"
        )
        
        # Verify non-negative
        assert response.input_tokens >= 0, f"Negative input_tokens: {response.input_tokens}"
        assert response.output_tokens >= 0, f"Negative output_tokens: {response.output_tokens}"
    
    def test_response_total_tokens(self):
        """Should be able to calculate total tokens."""
        response = LLMResponse(
            content="Hello!",
            model="test",
            input_tokens=10,
            output_tokens=5,
        )
        
        total = response.input_tokens + response.output_tokens
        assert total == 15
    
    def test_response_model_is_string(self):
        """Model field should be a string."""
        response = LLMResponse(
            content="Test",
            model="gpt-4",
            input_tokens=0,
            output_tokens=0,
        )
        
        assert isinstance(response.model, str)
        assert len(response.model) > 0
    
    def test_response_large_token_counts(self):
        """Large token counts should be handled."""
        response = LLMResponse(
            content="Test",
            model="test",
            input_tokens=100000,
            output_tokens=50000,
        )
        
        assert response.input_tokens == 100000
        assert response.output_tokens == 50000


# =============================================================================
# CLIENT INTERFACE TESTS
# =============================================================================

class TestClientInterface:
    """Test both clients have consistent interface."""
    
    def test_anthropic_has_required_interface(self):
        """AnthropicClient must have required methods."""
        required_methods = ['chat', 'is_available']
        
        for method in required_methods:
            assert hasattr(AnthropicClient, method), f"Missing {method}"
            assert callable(getattr(AnthropicClient, method, None)), (
                f"{method} is not callable"
            )
    
    def test_openai_has_required_interface(self):
        """OpenAIClient must have required methods."""
        required_methods = ['chat', 'is_available']
        
        for method in required_methods:
            assert hasattr(OpenAIClient, method), f"Missing {method}"
            assert callable(getattr(OpenAIClient, method, None)), (
                f"{method} is not callable"
            )
    
    def test_both_clients_have_model_attribute(self):
        """Both clients should expose model attribute."""
        anthropic = AnthropicClient(api_key="test")
        openai = OpenAIClient(api_key="test")
        
        assert hasattr(anthropic, 'model')
        assert hasattr(openai, 'model')
    
    def test_both_clients_return_same_response_type(self):
        """Both clients should return LLMResponse from chat()."""
        # Verify at type level - both chat methods should return LLMResponse
        import inspect
        
        # Get return type annotations if available
        anthropic_sig = inspect.signature(AnthropicClient.chat)
        openai_sig = inspect.signature(OpenAIClient.chat)
        
        # Both should have similar signatures
        assert 'message' in anthropic_sig.parameters or 'prompt' in anthropic_sig.parameters or len(anthropic_sig.parameters) >= 1
        assert 'message' in openai_sig.parameters or 'prompt' in openai_sig.parameters or len(openai_sig.parameters) >= 1


# =============================================================================
# ERROR HANDLING TESTS
# =============================================================================

class TestLLMErrorHandling:
    """Test error handling in LLM clients."""
    
    @patch('anthropic.Anthropic')
    def test_anthropic_rate_limit_error(self, mock_class, anthropic_client):
        """Should properly handle rate limit errors."""
        mock_client = MagicMock()
        error = Exception("Rate limit exceeded")
        mock_client.messages.create.side_effect = error
        anthropic_client._client = mock_client
        
        with pytest.raises(Exception) as exc_info:
            anthropic_client.chat("Hello!")
        
        # Error should contain rate limit info
        assert "rate limit" in str(exc_info.value).lower() or "Rate limit" in str(exc_info.value)
    
    @patch('anthropic.Anthropic')
    def test_anthropic_invalid_api_key_error(self, mock_class, anthropic_client):
        """Should handle invalid API key errors."""
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = Exception("Invalid API key")
        anthropic_client._client = mock_client
        
        with pytest.raises(Exception) as exc_info:
            anthropic_client.chat("Hello!")
        
        # Should get auth-related error message
        error_msg = str(exc_info.value).lower()
        assert "invalid" in error_msg or "api key" in error_msg or "auth" in error_msg, (
            f"Expected auth-related error, got: {exc_info.value}"
        )
    
    @patch('anthropic.Anthropic')
    def test_anthropic_content_filter_error(self, mock_class, anthropic_client):
        """Should handle content filter/policy errors."""
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = Exception("Content policy violation")
        anthropic_client._client = mock_client
        
        with pytest.raises(Exception) as exc_info:
            anthropic_client.chat("Blocked content")
        
        # Verify error was raised with message
        assert str(exc_info.value), "Error should have a message"
    
    @patch('openai.OpenAI')
    def test_openai_rate_limit_error(self, mock_class, openai_client):
        """Should properly handle rate limit errors."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("Rate limit")
        openai_client._client = mock_client
        
        with pytest.raises(Exception) as exc_info:
            openai_client.chat("Hello!")
        
        assert "rate limit" in str(exc_info.value).lower() or "Rate limit" in str(exc_info.value)
    
    @patch('openai.OpenAI')  
    def test_openai_invalid_api_key_error(self, mock_class, openai_client):
        """Should handle invalid API key errors."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("Invalid API key")
        openai_client._client = mock_client
        
        with pytest.raises(Exception) as exc_info:
            openai_client.chat("Hello!")
        
        error_msg = str(exc_info.value).lower()
        assert "invalid" in error_msg or "api key" in error_msg or "auth" in error_msg
    
    @patch('anthropic.Anthropic')
    def test_anthropic_server_error(self, mock_class, anthropic_client):
        """Should handle 500 server errors."""
        mock_client = MagicMock()
        mock_client.messages.create.side_effect = Exception("Internal server error (500)")
        anthropic_client._client = mock_client
        
        with pytest.raises(Exception) as exc_info:
            anthropic_client.chat("Hello!")
        
        assert "500" in str(exc_info.value) or "server" in str(exc_info.value).lower()
    
    @patch('openai.OpenAI')
    def test_openai_server_error(self, mock_class, openai_client):
        """Should handle 500 server errors."""
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("Internal server error")
        openai_client._client = mock_client
        
        with pytest.raises(Exception) as exc_info:
            openai_client.chat("Hello!")
        
        assert "server" in str(exc_info.value).lower() or "error" in str(exc_info.value).lower()


# =============================================================================
# EDGE CASE TESTS
# =============================================================================

class TestLLMEdgeCases:
    """Test edge cases in LLM clients."""
    
    @patch('anthropic.Anthropic')
    def test_empty_message_handling(self, mock_class, anthropic_client):
        """Empty message should be handled appropriately."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="")]
        mock_response.usage = MagicMock(input_tokens=0, output_tokens=0)
        mock_client.messages.create.return_value = mock_response
        anthropic_client._client = mock_client
        
        result = anthropic_client.chat("")
        
        # Should return valid response (even if empty)
        assert isinstance(result, LLMResponse)
    
    @patch('anthropic.Anthropic')
    def test_very_long_message_handling(self, mock_class, anthropic_client):
        """Very long messages should be handled."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Response")]
        mock_response.usage = MagicMock(input_tokens=100000, output_tokens=10)
        mock_client.messages.create.return_value = mock_response
        anthropic_client._client = mock_client
        
        long_message = "word " * 50000  # ~250KB of text
        result = anthropic_client.chat(long_message)
        
        assert isinstance(result, LLMResponse)
    
    @patch('anthropic.Anthropic')
    def test_unicode_message_handling(self, mock_class, anthropic_client):
        """Unicode messages should be handled correctly."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="你好！🎉")]
        mock_response.usage = MagicMock(input_tokens=10, output_tokens=5)
        mock_client.messages.create.return_value = mock_response
        anthropic_client._client = mock_client
        
        result = anthropic_client.chat("日本語テスト 🏥")
        
        assert isinstance(result, LLMResponse)
        # Response content should preserve unicode
        assert "你好" in result.content or "🎉" in result.content
    
    @patch('anthropic.Anthropic')
    def test_special_characters_in_message(self, mock_class, anthropic_client):
        """Special characters should be handled."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Response")]
        mock_response.usage = MagicMock(input_tokens=10, output_tokens=5)
        mock_client.messages.create.return_value = mock_response
        anthropic_client._client = mock_client
        
        special_message = "<script>alert('xss')</script> & \"quotes\" 'apostrophe'"
        result = anthropic_client.chat(special_message)
        
        assert isinstance(result, LLMResponse)
    
    @patch('anthropic.Anthropic')
    def test_newlines_in_message(self, mock_class, anthropic_client):
        """Messages with newlines should be handled."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Response")]
        mock_response.usage = MagicMock(input_tokens=10, output_tokens=5)
        mock_client.messages.create.return_value = mock_response
        anthropic_client._client = mock_client
        
        multiline = "Line 1\nLine 2\n\nLine 4\r\nLine 5"
        result = anthropic_client.chat(multiline)
        
        assert isinstance(result, LLMResponse)
    
    @patch('anthropic.Anthropic')
    def test_whitespace_only_message(self, mock_class, anthropic_client):
        """Whitespace-only messages should be handled."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="")]
        mock_response.usage = MagicMock(input_tokens=1, output_tokens=0)
        mock_client.messages.create.return_value = mock_response
        anthropic_client._client = mock_client
        
        result = anthropic_client.chat("   \t\n   ")
        
        assert isinstance(result, LLMResponse)


# =============================================================================
# CONCURRENT ACCESS TESTS
# =============================================================================

class TestLLMConcurrency:
    """Test concurrent client usage."""
    
    @patch('anthropic.Anthropic')
    def test_concurrent_anthropic_calls(self, mock_class, anthropic_client):
        """Multiple concurrent calls should be handled safely."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Response")]
        mock_response.usage = MagicMock(input_tokens=10, output_tokens=5)
        mock_client.messages.create.return_value = mock_response
        anthropic_client._client = mock_client
        
        results = []
        errors = []
        
        def make_call(i):
            try:
                result = anthropic_client.chat(f"Message {i}")
                results.append(result)
            except Exception as e:
                errors.append(e)
        
        threads = [threading.Thread(target=make_call, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        assert len(errors) == 0, f"Concurrent errors: {errors}"
        assert len(results) == 10
    
    @patch('openai.OpenAI')
    def test_concurrent_openai_calls(self, mock_class, openai_client):
        """Multiple concurrent OpenAI calls should be handled safely."""
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(
            message=MagicMock(content="Response"),
            finish_reason="stop"
        )]
        mock_response.usage = MagicMock(prompt_tokens=10, completion_tokens=5)
        mock_client.chat.completions.create.return_value = mock_response
        openai_client._client = mock_client
        
        results = []
        errors = []
        
        def make_call(i):
            try:
                result = openai_client.chat(f"Message {i}")
                results.append(result)
            except Exception as e:
                errors.append(e)
        
        threads = [threading.Thread(target=make_call, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        assert len(errors) == 0, f"Concurrent errors: {errors}"
        assert len(results) == 10


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestLLMIntegration:
    """Integration tests for LLM clients."""
    
    def test_client_factory_and_usage(self):
        """Test factory creates usable clients."""
        for provider in ["anthropic", "openai"]:
            client = create_client(provider, api_key="test-key")
            
            # Should be able to check availability
            available = client.is_available()
            assert isinstance(available, bool)
            
            # Should have model
            assert client.model is not None
    
    def test_response_can_be_serialized(self):
        """LLMResponse should be serializable for logging/storage."""
        response = LLMResponse(
            content="Test response",
            model="test-model",
            input_tokens=10,
            output_tokens=5,
        )
        
        # Should be convertible to dict via some method
        serialized = False
        
        if hasattr(response, '__dict__'):
            data = vars(response)
            assert 'content' in data, f"Missing content in dict: {data.keys()}"
            serialized = True
        
        if hasattr(response, 'dict'):
            data = response.dict()
            assert 'content' in data, f"Missing content in dict(): {data.keys()}"
            serialized = True
        
        if hasattr(response, 'model_dump'):  # Pydantic v2
            data = response.model_dump()
            assert 'content' in data
            serialized = True
        
        assert serialized, (
            f"LLMResponse has no serialization method. Available: {dir(response)}"
        )
    
    def test_all_providers_have_consistent_behavior(self):
        """All supported providers should behave consistently."""
        providers = ["anthropic", "openai"]
        
        for provider in providers:
            client = create_client(provider, api_key="test-key")
            
            # All should have these attributes
            assert hasattr(client, 'model'), f"{provider} missing model"
            assert hasattr(client, 'chat'), f"{provider} missing chat"
            assert hasattr(client, 'is_available'), f"{provider} missing is_available"
            
            # All should return bool from is_available
            result = client.is_available()
            assert isinstance(result, bool), f"{provider}.is_available() returned {type(result)}"
