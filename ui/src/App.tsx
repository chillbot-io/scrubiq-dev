import { useState, useEffect, useRef } from 'react';
import { getStatus, getConversation, getGreeting, StatusResponse, getProvidersDetail, ProviderInfo } from './api';
import VaultScreen from './components/VaultScreen';
import Sidebar from './components/Sidebar';
import ChatArea from './components/ChatArea';
import RedactionPanel from './components/RedactionPanel';
import Header from './components/Header';
import SettingsPage from './components/SettingsPage';
import { Message, SpanInfo } from './api';
import { cn } from './lib/utils';

const DEFAULT_GREETING = "Welcome! How can I help you today?";

function getTodayString(): string {
  return new Date().toISOString().split('T')[0];
}

export default function App() {
  // Auth state
  const [isUnlocked, setIsUnlocked] = useState(false);
  const [isLoading, setIsLoading] = useState(true);
  const [status, setStatus] = useState<StatusResponse | null>(null);

  // UI state
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [panelCollapsed, setPanelCollapsed] = useState(false);
  const [privacyMode, setPrivacyMode] = useState(true);
  const [currentPage, setCurrentPage] = useState<'chat' | 'settings'>('chat');

  // Provider state
  const [providers, setProviders] = useState<Record<string, ProviderInfo>>({});
  const [selectedProvider, setSelectedProvider] = useState('anthropic');
  const [selectedModel, setSelectedModel] = useState('claude-sonnet-4');

  // Model loading state
  const [modelsReady, setModelsReady] = useState(false);
  const pollIntervalRef = useRef<number | null>(null);

  // Chat state
  const [messages, setMessages] = useState<Message[]>([]);
  const [currentSpans, setCurrentSpans] = useState<SpanInfo[]>([]);
  const [conversationTitle, setConversationTitle] = useState('New conversation');
  const [conversationId, setConversationId] = useState<string | null>(null);

  // Greeting state
  const [greeting, setGreeting] = useState(DEFAULT_GREETING);

  // Check status on mount
  useEffect(() => {
    checkStatus();
  }, []);

  // Fetch providers and greeting on unlock
  useEffect(() => {
    if (isUnlocked) {
      fetchGreeting();
      fetchProviders();
    }
  }, [isUnlocked]);

  // Poll for model ready status after unlock
  useEffect(() => {
    if (isUnlocked && !modelsReady) {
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

  async function fetchProviders() {
    try {
      const response = await getProvidersDetail();
      setProviders(response.providers);
    } catch (err) {
      console.error('Failed to fetch providers:', err);
    }
  }

  async function fetchGreeting() {
    const cacheKey = 'chief-resident-greeting';
    const cacheDateKey = 'chief-resident-greeting-date';
    const cachedDate = localStorage.getItem(cacheDateKey);
    const today = getTodayString();

    if (cachedDate === today) {
      const cachedGreeting = localStorage.getItem(cacheKey);
      if (cachedGreeting) {
        setGreeting(cachedGreeting);
        return;
      }
    }

    try {
      const response = await getGreeting();
      if (response.greeting) {
        setGreeting(response.greeting);
        localStorage.setItem(cacheKey, response.greeting);
        localStorage.setItem(cacheDateKey, today);
      }
    } catch (err) {
      console.error('Failed to fetch greeting:', err);
      setGreeting(DEFAULT_GREETING);
    }
  }

  function handleUnlock() {
    setIsUnlocked(true);
    setModelsReady(false);
    checkStatus();
  }

  function handleLock() {
    setIsUnlocked(false);
    setMessages([]);
    setCurrentSpans([]);
    setConversationId(null);
    setConversationTitle('New conversation');
    setCurrentPage('chat');
  }

  function handleProviderChange(provider: string, model: string) {
    setSelectedProvider(provider);
    setSelectedModel(model);
    // Start new chat when provider changes
    handleNewChat();
  }

  function handleNewMessage(message: Message, spans: SpanInfo[], newConversationId?: string) {
    setMessages(prev => [...prev, message]);
    if (spans.length > 0) {
      setCurrentSpans(prev => [...prev, ...spans]);
    }
    if (newConversationId && !conversationId) {
      setConversationId(newConversationId);
    }
  }

  function handleUpdateMessage(messageId: string, updates: Partial<Message>, spans: SpanInfo[], newConversationId?: string) {
    setMessages(prev => prev.map(msg =>
      msg.id === messageId ? { ...msg, ...updates } : msg
    ));
    if (spans.length > 0) {
      setCurrentSpans(prev => [...prev, ...spans]);
    }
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
    setCurrentPage('chat');
  }

  async function handleSelectConversation(id: string) {
    try {
      const conv = await getConversation(id);

      if (!conv) {
        console.error('Failed to load conversation');
        return;
      }

      setConversationId(conv.id);
      setConversationTitle(conv.title);
      setCurrentPage('chat');

      const allSpans: SpanInfo[] = [];
      const messages = conv.messages || [];

      const loadedMessages: Message[] = messages.map((m) => {
        if (m.spans && m.spans.length > 0) {
          allSpans.push(...m.spans);
        }

        return {
          id: m.id,
          role: m.role as 'user' | 'assistant',
          content: m.content,
          redacted_content: m.redacted_content || undefined,
          normalized_content: m.normalized_content || undefined,
          spans: m.spans || undefined,
          timestamp: new Date(m.created_at),
        };
      });

      setMessages(loadedMessages);
      setCurrentSpans(allSpans);
    } catch (err) {
      console.error('Failed to load conversation:', err);
    }
  }

  function handleDeleteConversation(deletedId: string) {
    if (conversationId === deletedId) {
      handleNewChat();
    }
  }

  // Loading state
  if (isLoading) {
    return (
      <div className="h-screen w-screen bg-zinc-950 flex items-center justify-center">
        <div className="text-center">
          <div className="w-12 h-12 border-2 border-zinc-700 border-t-zinc-400 rounded-full animate-spin mx-auto mb-4" />
          <p className="text-zinc-400 text-sm font-mono">CONNECTING...</p>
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
      />
    );
  }

  // Main app (unlocked)
  return (
    <div className="h-screen w-screen bg-zinc-950 text-zinc-100 flex flex-col overflow-hidden">
      {/* Header */}
      <Header
        providers={providers}
        selectedProvider={selectedProvider}
        selectedModel={selectedModel}
        onProviderChange={handleProviderChange}
        onLock={handleLock}
        modelsReady={modelsReady}
      />

      {/* Main content */}
      <div className="flex-1 flex overflow-hidden">
        {/* Sidebar */}
        <Sidebar
          collapsed={sidebarCollapsed}
          onToggle={() => setSidebarCollapsed(!sidebarCollapsed)}
          onNewChat={handleNewChat}
          onSelectConversation={handleSelectConversation}
          onDeleteConversation={handleDeleteConversation}
          currentConversationId={conversationId}
          redactionCount={currentSpans.length}
          currentPage={currentPage}
          onNavigate={setCurrentPage}
        />

        {/* Main area */}
        {currentPage === 'chat' ? (
          <>
            <ChatArea
              messages={messages}
              privacyMode={privacyMode}
              onPrivacyToggle={() => setPrivacyMode(!privacyMode)}
              onNewMessage={handleNewMessage}
              onUpdateMessage={handleUpdateMessage}
              onTitleUpdate={handleTitleUpdate}
              conversationId={conversationId}
              conversationTitle={conversationTitle}
              modelsReady={modelsReady}
              greeting={greeting}
              selectedProvider={selectedProvider}
              selectedModel={selectedModel}
            />

            <RedactionPanel
              collapsed={panelCollapsed}
              onToggle={() => setPanelCollapsed(!panelCollapsed)}
              spans={currentSpans}
              privacyMode={privacyMode}
            />
          </>
        ) : (
          <SettingsPage />
        )}
      </div>
    </div>
  );
}
