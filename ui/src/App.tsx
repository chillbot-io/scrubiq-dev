import { useState, useEffect, useRef } from 'react';
import { getStatus, getConversation, StatusResponse } from './api';
import VaultScreen from './components/VaultScreen';
import Sidebar from './components/Sidebar';
import ChatArea from './components/ChatArea';
import RedactionPanel from './components/RedactionPanel';
import { Message, SpanInfo } from './api';

export default function App() {
  // Auth state
  const [isUnlocked, setIsUnlocked] = useState(false);
  const [isLoading, setIsLoading] = useState(true);
  const [status, setStatus] = useState<StatusResponse | null>(null);

  // UI state
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [panelCollapsed, setPanelCollapsed] = useState(false);
  const [privacyMode, setPrivacyMode] = useState(true);

  // Provider state
  const [provider, setProvider] = useState('openai');

  // Model loading state
  const [modelsReady, setModelsReady] = useState(false);
  const pollIntervalRef = useRef<number | null>(null);

  // Chat state
  const [messages, setMessages] = useState<Message[]>([]);
  const [currentSpans, setCurrentSpans] = useState<SpanInfo[]>([]);
  const [conversationTitle, setConversationTitle] = useState('New conversation');
  const [conversationId, setConversationId] = useState<string | null>(null);

  // Check status on mount
  useEffect(() => {
    checkStatus();
  }, []);

  // Poll for model ready status after unlock
  useEffect(() => {
    if (isUnlocked && !modelsReady) {
      // Start polling
      pollIntervalRef.current = window.setInterval(async () => {
        try {
          const s = await getStatus();
          setStatus(s);
          if (s.models_ready) {
            setModelsReady(true);
            if (pollIntervalRef.current) {
              clearInterval(pollIntervalRef.current);
              pollIntervalRef.current = null;
            }
          }
        } catch (err) {
          console.error('Status poll failed:', err);
        }
      }, 1000);

      return () => {
        if (pollIntervalRef.current) {
          clearInterval(pollIntervalRef.current);
          pollIntervalRef.current = null;
        }
      };
    }
  }, [isUnlocked, modelsReady]);

  async function checkStatus() {
    try {
      const s = await getStatus();
      setStatus(s);
      setIsUnlocked(s.unlocked);
      setModelsReady(s.models_ready);
    } catch (err) {
      console.error('Backend not available:', err);
    } finally {
      setIsLoading(false);
    }
  }

  function handleUnlock() {
    setIsUnlocked(true);
    setModelsReady(false);  // Reset, will poll for ready
    checkStatus();
  }

  function handleLock() {
    setIsUnlocked(false);
    setMessages([]);
    setCurrentSpans([]);
    setConversationId(null);
    setConversationTitle('New conversation');
  }

  function handleNewMessage(message: Message, spans: SpanInfo[], newConversationId?: string) {
    setMessages(prev => [...prev, message]);
    if (spans.length > 0) {
      setCurrentSpans(prev => [...prev, ...spans]);
    }
    // Track conversation ID from backend response
    if (newConversationId && !conversationId) {
      setConversationId(newConversationId);
    }
  }

  function handleUpdateMessage(messageId: string, updates: Partial<Message>, spans: SpanInfo[], newConversationId?: string) {
    // Update existing message by ID (for adding redaction info after API returns)
    setMessages(prev => prev.map(msg => 
      msg.id === messageId ? { ...msg, ...updates } : msg
    ));
    if (spans.length > 0) {
      setCurrentSpans(prev => [...prev, ...spans]);
    }
    // Track conversation ID from backend response
    if (newConversationId && !conversationId) {
      setConversationId(newConversationId);
    }
  }

  function handleTitleUpdate(title: string) {
    setConversationTitle(title);
  }

  function handleNewChat() {
    setMessages([]);
    setCurrentSpans([]);
    setConversationId(null);
    setConversationTitle('New conversation');
  }

  async function handleSelectConversation(id: string) {
    try {
      const conv = await getConversation(id);
      setConversationId(conv.id);
      setConversationTitle(conv.title);
      
      // Convert API messages to UI messages
      const loadedMessages: Message[] = conv.messages.map((m) => ({
        id: m.id,
        role: m.role as 'user' | 'assistant',
        content: m.content,
        redacted_content: m.redacted_content || undefined,
        timestamp: new Date(m.created_at),
      }));
      setMessages(loadedMessages);
      
      // Clear spans for loaded conversation (we don't store spans per message yet)
      setCurrentSpans([]);
    } catch (err) {
      console.error('Failed to load conversation:', err);
    }
  }

  // Loading state
  if (isLoading) {
    return (
      <div className="vault-screen">
        <div className="vault-container">
          <div className="vault-lock">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
              <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
            </svg>
          </div>
          <div className="vault-title">Chief Resident</div>
          <div className="vault-subtitle">Connecting...</div>
        </div>
      </div>
    );
  }

  // Vault screen (locked)
  if (!isUnlocked) {
    return (
      <VaultScreen
        onUnlock={handleUnlock}
        isInitialized={status?.initialized ?? false}
        isNewVault={status?.is_new_vault ?? true}
        vaultNeedsUpgrade={status?.vault_needs_upgrade ?? false}
        provider={provider}
        onProviderChange={setProvider}
      />
    );
  }

  // Main app (unlocked)
  return (
    <div className="app">
      <Sidebar
        collapsed={sidebarCollapsed}
        onToggle={() => setSidebarCollapsed(!sidebarCollapsed)}
        onLock={handleLock}
        onNewChat={handleNewChat}
        onSelectConversation={handleSelectConversation}
        currentConversationId={conversationId}
        redactionCount={currentSpans.length}
      />

      <ChatArea
        messages={messages}
        privacyMode={privacyMode}
        onPrivacyToggle={() => setPrivacyMode(!privacyMode)}
        onNewMessage={handleNewMessage}
        onUpdateMessage={handleUpdateMessage}
        onTitleUpdate={handleTitleUpdate}
        conversationId={conversationId}
        conversationTitle={conversationTitle}
        provider={provider}
        onProviderChange={setProvider}
        modelsReady={modelsReady}
      />

      <RedactionPanel
        collapsed={panelCollapsed}
        onToggle={() => setPanelCollapsed(!panelCollapsed)}
        spans={currentSpans}
        privacyMode={privacyMode}
      />
    </div>
  );
}
