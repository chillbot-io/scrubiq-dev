import { useState, useRef, useEffect } from 'react';
import { chat, getConversation, Message, SpanInfo } from '../api';

// Provider config - one model per provider
const PROVIDERS: Record<string, { name: string; model: string }> = {
  openai: { name: 'OpenAI', model: 'gpt-4o' },
  anthropic: { name: 'Claude', model: 'claude-3.5-sonnet' },
  gemini: { name: 'Gemini', model: 'gemini-1.5-flash' },
  azure: { name: 'Azure', model: 'azure:gpt-4o' },
  ollama: { name: 'Ollama', model: 'llama3.2' },
};

interface ChatAreaProps {
  messages: Message[];
  privacyMode: boolean;
  onPrivacyToggle: () => void;
  onNewMessage: (message: Message, spans: SpanInfo[], conversationId?: string) => void;
  onUpdateMessage: (messageId: string, updates: Partial<Message>, spans: SpanInfo[], conversationId?: string) => void;
  onTitleUpdate: (title: string) => void;
  conversationId: string | null;
  conversationTitle: string;
  provider: string;
  onProviderChange: (provider: string) => void;
  modelsReady: boolean;
}

export default function ChatArea({
  messages,
  privacyMode,
  onPrivacyToggle,
  onNewMessage,
  onUpdateMessage,
  onTitleUpdate,
  conversationId,
  conversationTitle,
  provider,
  onProviderChange,
  modelsReady,
}: ChatAreaProps) {
  const [input, setInput] = useState('');
  const [isProcessing, setIsProcessing] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Auto-scroll to bottom when messages change
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  // Auto-grow textarea
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = textareaRef.current.scrollHeight + 'px';
    }
  }, [input]);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!input.trim() || isProcessing) return;

    const userText = input.trim();
    setInput('');
    setIsProcessing(true);

    // Create user message with stable ID
    const userMessageId = crypto.randomUUID();
    
    // Show user message immediately (before API call)
    const userMessage: Message = {
      id: userMessageId,
      role: 'user',
      content: userText,
      timestamp: new Date(),
    };
    onNewMessage(userMessage, []);

    try {
      // Get model for current provider
      const model = PROVIDERS[provider]?.model || 'gpt-4o';
      
      // Call chat API with conversation_id
      const result = await chat(userText, model, provider, conversationId || undefined);

      // Update the existing user message with redaction info (don't add a duplicate!)
      if (result.spans && result.spans.length > 0) {
        onUpdateMessage(
          userMessageId,
          {
            redacted_content: result.user_redacted,
            spans: result.spans,
          },
          result.spans,
          result.conversation_id || undefined
        );
      } else if (result.conversation_id && !conversationId) {
        // Even without spans, track the conversation_id
        onUpdateMessage(userMessageId, {}, [], result.conversation_id);
      }

      // Create assistant message with both restored and redacted versions
      const assistantMessage: Message = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: result.assistant_restored || result.assistant_redacted || result.error || 'No response',
        redacted_content: result.assistant_redacted || result.error || 'No response',
        timestamp: new Date(),
      };
      onNewMessage(assistantMessage, []);

      // Fetch updated conversation to get auto-generated title
      if (result.conversation_id && messages.length === 0) {
        try {
          const conv = await getConversation(result.conversation_id);
          if (conv.title && conv.title !== 'New conversation') {
            onTitleUpdate(conv.title);
          }
        } catch (err) {
          console.error('Failed to fetch updated title:', err);
        }
      }

    } catch (err) {
      console.error('Chat failed:', err);
      // Show error as assistant message
      const errorMessage: Message = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: `Error: ${err instanceof Error ? err.message : 'Failed to get response'}`,
        timestamp: new Date(),
      };
      onNewMessage(errorMessage, []);
    } finally {
      setIsProcessing(false);
    }
  }

  function handleKeyDown(e: React.KeyboardEvent) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  }

  // Render message content with redaction highlighting
  function renderContent(message: Message) {
    if (message.role === 'assistant') {
      // Privacy mode: show redacted (tokens), Research mode: show restored (real PHI)
      return privacyMode ? (message.redacted_content || message.content) : message.content;
    }

    // User message - show with redactions
    if (!message.spans || message.spans.length === 0) {
      // No spans - use redacted_content in privacy mode if available
      if (privacyMode && message.redacted_content) {
        return message.redacted_content;
      }
      return message.content;
    }

    // Build content with redacted spans
    const content = message.content;
    const spans = [...message.spans].sort((a, b) => a.start - b.start);
    const parts: React.ReactNode[] = [];
    let lastEnd = 0;

    spans.forEach((span, idx) => {
      // Text before this span
      if (span.start > lastEnd) {
        parts.push(content.slice(lastEnd, span.start));
      }

      // The redacted span
      const originalText = content.slice(span.start, span.end);
      // Privacy mode: show token (e.g., [PATIENT_1]) - preserves context
      // Research mode: show original PHI with highlighting
      const tokenDisplay = span.token || `[${span.entity_type}]`;

      parts.push(
        <span
          key={idx}
          className="redacted"
          data-original={originalText}
          data-token={tokenDisplay}
          title={privacyMode ? `${span.entity_type} (${tokenDisplay})` : span.entity_type}
        >
          {privacyMode ? tokenDisplay : originalText}
        </span>
      );

      lastEnd = span.end;
    });

    // Remaining text
    if (lastEnd < content.length) {
      parts.push(content.slice(lastEnd));
    }

    return parts;
  }

  return (
    <main className={`chat-area ${!privacyMode ? 'research-mode' : ''}`}>
      {/* Header */}
      <header className="chat-header">
        <div className="chat-title-section">
          <h2 className="chat-title">{conversationTitle}</h2>
        </div>

        <select 
          className="provider-select"
          value={provider} 
          onChange={(e) => onProviderChange(e.target.value)}
        >
          {Object.entries(PROVIDERS).map(([id, p]) => (
            <option key={id} value={id}>{p.name}</option>
          ))}
        </select>

        <div className="privacy-toggle">
          <span className="toggle-label">Privacy</span>
          <div
            className={`toggle-switch ${privacyMode ? 'active' : ''}`}
            onClick={onPrivacyToggle}
          >
            <div className="toggle-knob"></div>
          </div>
        </div>

        <div className="status-badge">
          <span className="status-dot"></span>
          Protected
        </div>
      </header>

      {/* Messages */}
      <div className="chat-messages">
        {messages.length === 0 && (
          <div className="empty-state">
            <p>Start a conversation. PHI will be automatically detected and redacted.</p>
          </div>
        )}

        {messages.map((message) => (
          <div key={message.id} className={`message ${message.role}`}>
            <div className="message-content">
              {renderContent(message)}
            </div>
            <div className="message-meta">
              {message.timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
              {message.role === 'user' && message.spans && message.spans.length > 0 && (
                <> · {message.spans.length} entit{message.spans.length === 1 ? 'y' : 'ies'} redacted</>
              )}
              {message.role === 'assistant' && (
                <> · {PROVIDERS[provider]?.name || provider}</>
              )}
            </div>
          </div>
        ))}

        {isProcessing && (
          <div className="message assistant">
            <div className="message-content">
              <span className="typing-indicator">
                {modelsReady ? 'Thinking...' : 'Chat initializing... please wait'}
              </span>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Input */}
      <div className="chat-input-area">
        <form onSubmit={handleSubmit}>
          <div className="input-wrapper">
            <textarea
              ref={textareaRef}
              className="chat-input"
              placeholder="Type a message..."
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={isProcessing}
            />
            <button
              type="submit"
              className="send-btn"
              disabled={!input.trim() || isProcessing}
            >
              <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor">
                <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/>
              </svg>
            </button>
          </div>
        </form>
        <div className="input-footer">
          <span className="provider">{PROVIDERS[provider]?.name || provider}</span>
          <span className="sep">·</span>
          <span>PHI redacted locally</span>
          <span className="sep">·</span>
          <span>HIPAA compliant</span>
        </div>
      </div>
    </main>
  );
}
