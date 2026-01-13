import { useState, useEffect, useRef, useCallback } from 'react';
import { getStatus, getConversation, getGreeting, StatusResponse, getProvidersDetail, ProviderInfo, SESSION_EXPIRED_EVENT } from './api';
import { ErrorBoundary } from './components/ErrorBoundary';
import VaultScreen from './components/VaultScreen';
import Sidebar from './components/Sidebar';
import ChatArea from './components/ChatArea';
import RedactionPanel from './components/RedactionPanel';
import Header from './components/Header';
import SettingsPage from './components/SettingsPage';
import { Message, SpanInfo } from './api';
import { AlertCircle, X } from 'lucide-react';

const DEFAULT_GREETING = "Welcome! How can I help you today?";

// Toast notification component for errors
function Toast({ message, onClose }: { message: string; onClose: () => void }) {
  useEffect(() => {
    const timer = setTimeout(onClose, 5000);
    return () => clearTimeout(timer);
  }, [onClose]);

  return (
    <div
      role="alert"
      aria-live="assertive"
      className="fixed bottom-4 right-4 z-50 flex items-center gap-3 bg-red-900/90 text-red-100 px-4 py-3 rounded-lg shadow-lg border border-red-700 max-w-md animate-in slide-in-from-bottom-2"
    >
      <AlertCircle className="w-5 h-5 shrink-0" aria-hidden="true" />
      <span className="text-sm">{message}</span>
      <button
        onClick={onClose}
        className="shrink-0 p-1 hover:bg-red-800 rounded transition-colors"
        aria-label="Dismiss notification"
      >
        <X className="w-4 h-4" />
      </button>
    </div>
  );
}

function getTodayString(): string {
  return new Date().toISOString().split('T')[0];
}

function AppContent() {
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
  
  // Loading state for conversation fetch
  const [isLoadingConversation, setIsLoadingConversation] = useState(false);

  // Greeting state
  const [greeting, setGreeting] = useState(DEFAULT_GREETING);

  // Error notification state
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const showError = useCallback((message: string) => {
    setErrorMessage(message);
  }, []);

  const clearError = useCallback(() => {
    setErrorMessage(null);
  }, []);

  // Check status on mount
  useEffect(() => {
    checkStatus();
  }, []);

  // Listen for session expiry
  useEffect(() => {
    function handleSessionExpired() {
      console.log('Session expired - locking');
      handleLock();
    }
    
    window.addEventListener(SESSION_EXPIRED_EVENT, handleSessionExpired);
    return () => window.removeEventListener(SESSION_EXPIRED_EVENT, handleSessionExpired);
  }, []);

  // Keyboard shortcuts
  useEffect(() => {
    function handleKeyDown(e: KeyboardEvent) {
      // Only handle when app is unlocked
      if (!isUnlocked) return;
      
      const isMac = navigator.platform.toUpperCase().indexOf('MAC') >= 0;
      const modifier = isMac ? e.metaKey : e.ctrlKey;
      
      // Cmd/Ctrl + N: New chat
      if (modifier && e.key === 'n') {
        e.preventDefault();
        handleNewChat();
      }
      
      // Cmd/Ctrl + ,: Settings
      if (modifier && e.key === ',') {
        e.preventDefault();
        setCurrentPage('settings');
      }
      
      // Cmd/Ctrl + K: Toggle search (handled in Sidebar)
      if (modifier && e.key === 'k') {
        e.preventDefault();
        // Focus search - dispatch custom event
        window.dispatchEvent(new CustomEvent('toggle-search'));
      }
      
      // Escape: Go back to chat from settings
      if (e.key === 'Escape' && currentPage === 'settings') {
        setCurrentPage('chat');
      }
    }
    
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isUnlocked, currentPage]);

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
      showError('Failed to load LLM providers. Some features may be unavailable.');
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

  const handleNewChat = useCallback(() => {
    setMessages([]);
    setCurrentSpans([]);
    setConversationId(null);
    setConversationTitle('New conversation');
    setCurrentPage('chat');
  }, []);

  async function handleSelectConversation(id: string) {
    setIsLoadingConversation(true);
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
      showError('Failed to load conversation. Please try again.');
    } finally {
      setIsLoadingConversation(false);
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
      {/* Skip link for accessibility - allows keyboard users to skip navigation */}
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:absolute focus:top-2 focus:left-2 focus:z-50 focus:bg-zinc-800 focus:text-zinc-100 focus:px-4 focus:py-2 focus:rounded-md focus:outline-none focus:ring-2 focus:ring-emerald-500"
      >
        Skip to main content
      </a>

      {/* Error toast notification */}
      {errorMessage && <Toast message={errorMessage} onClose={clearError} />}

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
      <div id="main-content" className="flex-1 flex overflow-hidden" tabIndex={-1}>
        {/* Sidebar */}
        <Sidebar
          collapsed={sidebarCollapsed}
          onToggle={() => setSidebarCollapsed(!sidebarCollapsed)}
          onNewChat={handleNewChat}
          onSelectConversation={handleSelectConversation}
          onDeleteConversation={handleDeleteConversation}
          currentConversationId={conversationId}
          currentPage={currentPage}
          onNavigate={setCurrentPage}
        />

        {/* Main area */}
        {currentPage === 'chat' ? (
          <>
            {/* Loading overlay for conversation fetch */}
            {isLoadingConversation ? (
              <div className="flex-1 flex items-center justify-center">
                <div className="text-center">
                  <div className="w-8 h-8 border-2 border-zinc-700 border-t-zinc-400 rounded-full animate-spin mx-auto mb-3" />
                  <p className="text-zinc-500 text-sm">Loading conversation...</p>
                </div>
              </div>
            ) : (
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
            )}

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

// Wrap with ErrorBoundary
export default function App() {
  return (
    <ErrorBoundary>
      <AppContent />
    </ErrorBoundary>
  );
}
