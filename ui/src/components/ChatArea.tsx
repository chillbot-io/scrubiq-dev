import { useState, useRef, useEffect } from 'react';
import { chat, getConversation, Message, SpanInfo } from '../api';

// Provider config - one model per provider
const PROVIDERS: Record<string, { name: string; model: string; displayName: string }> = {
  openai: { name: 'OpenAI', model: 'gpt-4o', displayName: 'ChatGPT' },
  anthropic: { name: 'Claude', model: 'claude-3.5-sonnet', displayName: 'Claude' },
  gemini: { name: 'Gemini', model: 'gemini-1.5-flash', displayName: 'Gemini' },
  azure: { name: 'Azure', model: 'azure:gpt-4o', displayName: 'Azure' },
  ollama: { name: 'Ollama', model: 'llama3.2', displayName: 'Ollama' },
};

// Shield icon component
function ShieldIcon({ className = '' }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
    </svg>
  );
}

// Copy icon component
function CopyIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <rect x="9" y="9" width="13" height="13" rx="2" ry="2"/>
      <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>
    </svg>
  );
}

// Check icon for copy confirmation
function CheckIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <polyline points="20,6 9,17 4,12"/>
    </svg>
  );
}

// Arrow down icon for scroll button
function ArrowDownIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <line x1="12" y1="5" x2="12" y2="19"/>
      <polyline points="19,12 12,19 5,12"/>
    </svg>
  );
}

// Sun icon for light mode
function SunIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <circle cx="12" cy="12" r="5"/>
      <line x1="12" y1="1" x2="12" y2="3"/>
      <line x1="12" y1="21" x2="12" y2="23"/>
      <line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/>
      <line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/>
      <line x1="1" y1="12" x2="3" y2="12"/>
      <line x1="21" y1="12" x2="23" y2="12"/>
      <line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/>
      <line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/>
    </svg>
  );
}

// Moon icon for dark mode
function MoonIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>
    </svg>
  );
}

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
  darkMode: boolean;
  onThemeToggle: () => void;
  greeting: string;
}

type LoadingStage = 'idle' | 'processing';

export default function ChatArea({
  messages,
  privacyMode,
  onPrivacyToggle,
  onNewMessage,
  onTitleUpdate,
  conversationId,
  conversationTitle,
  provider,
  onProviderChange,
  modelsReady,
  darkMode,
  onThemeToggle,
  greeting,
}: ChatAreaProps) {
  const [input, setInput] = useState('');
  const [loadingStage, setLoadingStage] = useState<LoadingStage>('idle');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [showScrollButton, setShowScrollButton] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const messagesContainerRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const isProcessing = loadingStage !== 'idle';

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

  // Track scroll position for scroll-to-bottom button
  useEffect(() => {
    const container = messagesContainerRef.current;
    if (!container) return;

    const handleScroll = () => {
      const { scrollTop, scrollHeight, clientHeight } = container;
      const isNearBottom = scrollHeight - scrollTop - clientHeight < 100;
      setShowScrollButton(!isNearBottom && messages.length > 0);
    };

    container.addEventListener('scroll', handleScroll);
    return () => container.removeEventListener('scroll', handleScroll);
  }, [messages.length]);

  function scrollToBottom() {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!input.trim() || isProcessing) return;

    const userText = input.trim();
    setInput('');
    
    // Show loading immediately
    setLoadingStage('processing');

    try {
      // Get model for current provider
      const model = PROVIDERS[provider]?.model || 'gpt-4o';
      
      // Retry loop for when models are still loading
      let result;
      let retries = 0;
      const maxRetries = 30; // 30 seconds max wait
      
      while (retries < maxRetries) {
        try {
          result = await chat(userText, model, provider, conversationId || undefined);
          break; // Success, exit retry loop
        } catch (err) {
          const errMsg = err instanceof Error ? err.message : String(err);
          if (errMsg.includes('MODELS_LOADING') && retries < maxRetries - 1) {
            // Models still loading, wait and retry
            await new Promise(r => setTimeout(r, 1000));
            retries++;
          } else {
            throw err; // Other error or max retries reached
          }
        }
      }
      
      if (!result) {
        throw new Error('Failed to process message after retries');
      }

      // Create user message with redaction info
      const userMessage: Message = {
        id: crypto.randomUUID(),
        role: 'user',
        content: userText,
        redacted_content: result.user_redacted,
        // FIX: Store normalized content for proper span alignment
        // Spans are detected on normalized text, must use this for slicing
        normalized_content: result.user_normalized,
        spans: result.spans || [],
        timestamp: new Date(),
      };
      onNewMessage(userMessage, result.spans || [], result.conversation_id || undefined);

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
      setLoadingStage('idle');
    }
  }

  function handleKeyDown(e: React.KeyboardEvent) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  }

  async function copyToClipboard(message: Message) {
    // In privacy mode, copy redacted content; otherwise copy original
    const textToCopy = privacyMode 
      ? (message.redacted_content || message.content)
      : message.content;
    
    try {
      await navigator.clipboard.writeText(textToCopy);
      setCopiedId(message.id);
      setTimeout(() => setCopiedId(null), 2000);
    } catch (err) {
      console.error('Failed to copy:', err);
    }
  }

  // Get loading message
  function getLoadingMessage(): string {
    const providerName = PROVIDERS[provider]?.displayName || provider;
    return `${providerName} is thinking...`;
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

    // FIX: Use normalized_content for span slicing
    // Spans are detected on normalized text, so positions are relative to normalized text
    // Fall back to content if normalized_content isn't available (backward compat)
    const content = message.normalized_content || message.content;
    const spans = [...message.spans].sort((a, b) => a.start - b.start);
    const parts: React.ReactNode[] = [];
    let lastEnd = 0;

    spans.forEach((span, idx) => {
      // Text before this span
      if (span.start > lastEnd) {
        parts.push(content.slice(lastEnd, span.start));
      }

      // The redacted span - use span.text from backend (already correctly sliced)
      // This is more reliable than slicing content ourselves
      const originalText = span.text || content.slice(span.start, span.end);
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

  // Small shield for waiting indicator
  function WaitingIndicator() {
    return (
      <div className="waiting-indicator">
        <div className="shield-pulse small">
          <ShieldIcon />
        </div>
      </div>
    );
  }

  // Loading indicator with text (always on assistant/left side)
  function LoadingIndicator({ text }: { text: string }) {
    return (
      <div className="loading-state">
        <div className="shield-pulse">
          <ShieldIcon />
        </div>
        <span className="loading-text">{text}</span>
      </div>
    );
  }

  return (
    <main className={`chat-area ${!privacyMode ? 'research-mode' : ''}`}>
      {/* Header */}
      <header className="chat-header">
        <div className="chat-title-section">
          <h2 className="chat-title">{conversationTitle}</h2>
        </div>

        <div className="header-actions">
          <select 
            className="provider-select"
            value={provider} 
            onChange={(e) => onProviderChange(e.target.value)}
          >
            {Object.entries(PROVIDERS).map(([id, p]) => (
              <option key={id} value={id}>{p.name}</option>
            ))}
          </select>

          <button 
            className="theme-toggle" 
            onClick={onThemeToggle}
            title={darkMode ? 'Switch to light mode' : 'Switch to dark mode'}
          >
            {darkMode ? <SunIcon /> : <MoonIcon />}
          </button>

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
        </div>
      </header>

      {/* Messages */}
      <div className="chat-messages" ref={messagesContainerRef}>
        {messages.length === 0 && !isProcessing && (
          <div className="empty-state">
            <div className="greeting-icon">
              <ShieldIcon />
            </div>
            <div className="greeting-text">{greeting}</div>
            <div className="greeting-subtext">
              Your PHI is automatically detected and protected before leaving your device.
            </div>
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
              <button 
                className={`copy-btn ${copiedId === message.id ? 'copied' : ''}`}
                onClick={() => copyToClipboard(message)}
                title="Copy to clipboard"
              >
                {copiedId === message.id ? <CheckIcon /> : <CopyIcon />}
              </button>
            </div>
          </div>
        ))}

        {/* All loading stages: show on assistant side (left) with shield */}
        {isProcessing && (
          <div className="message assistant">
            <div className="message-content">
              <LoadingIndicator text={getLoadingMessage()} />
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Scroll to bottom button */}
      <button 
        className={`scroll-to-bottom ${showScrollButton ? 'visible' : ''}`}
        onClick={scrollToBottom}
        title="Scroll to bottom"
      >
        <ArrowDownIcon />
      </button>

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
