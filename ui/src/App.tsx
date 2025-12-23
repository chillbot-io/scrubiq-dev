import { useState, useEffect, useRef } from 'react';
import { getStatus, getConversation, getGreeting, StatusResponse } from './api';
import VaultScreen from './components/VaultScreen';
import Sidebar from './components/Sidebar';
import ChatArea from './components/ChatArea';
import RedactionPanel from './components/RedactionPanel';
import { Message, SpanInfo } from './api';

// Default greeting if API call fails
const DEFAULT_GREETING = "Welcome! How can I help you today?";

// Get today's date string for caching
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
  
  // Dark mode state
  const [darkMode, setDarkMode] = useState(() => {
    // Check localStorage first, default to dark
    const stored = localStorage.getItem('chief-resident-theme');
    return stored ? stored === 'dark' : true;
  });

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

  // Greeting state
  const [greeting, setGreeting] = useState(DEFAULT_GREETING);

  // Apply theme on mount and change
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', darkMode ? 'dark' : 'light');
    localStorage.setItem('chief-resident-theme', darkMode ? 'dark' : 'light');
  }, [darkMode]);

  // Check status on mount
  useEffect(() => {
    checkStatus();
  }, []);

  // Fetch greeting on unlock
  useEffect(() => {
    if (isUnlocked) {
      fetchGreeting();
    }
  }, [isUnlocked]);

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

  async function fetchGreeting() {
    // Check localStorage for cached greeting
    const cacheKey = 'chief-resident-greeting';
    const cacheDateKey = 'chief-resident-greeting-date';
    const cachedDate = localStorage.getItem(cacheDateKey);
    const today = getTodayString();

    // Use cached greeting if it's from today
    if (cachedDate === today) {
      const cachedGreeting = localStorage.getItem(cacheKey);
      if (cachedGreeting) {
        setGreeting(cachedGreeting);
        return;
      }
    }

    // Fetch new greeting from API
    try {
      const response = await getGreeting();
      if (response.greeting) {
        setGreeting(response.greeting);
        localStorage.setItem(cacheKey, response.greeting);
        localStorage.setItem(cacheDateKey, today);
      }
    } catch (err) {
      console.error('Failed to fetch greeting:', err);
      // Use default greeting on failure
      setGreeting(DEFAULT_GREETING);
    }
  }

  function handleThemeToggle() {
    setDarkMode(prev => !prev);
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
    console.log('[DEBUG] handleSelectConversation called with id:', id);
    try {
      const conv = await getConversation(id);
      console.log('[DEBUG] getConversation returned:', conv);
      
      if (!conv) {
        console.error('[DEBUG] getConversation returned null/undefined');
        return;
      }
      
      setConversationId(conv.id);
      setConversationTitle(conv.title);
      
      // Collect all spans from messages
      const allSpans: SpanInfo[] = [];
      
      // Handle case where messages might be null/undefined
      const messages = conv.messages || [];
      console.log('[DEBUG] Messages count:', messages.length);
      
      // Convert API messages to UI messages
      const loadedMessages: Message[] = messages.map((m) => {
        // Add spans from this message to the collection
        if (m.spans && m.spans.length > 0) {
          allSpans.push(...m.spans);
        }
        
        return {
          id: m.id,
          role: m.role as 'user' | 'assistant',
          content: m.content,
          redacted_content: m.redacted_content || undefined,
          spans: m.spans || undefined,
          timestamp: new Date(m.created_at),
        };
      });
      
      console.log('[DEBUG] Setting messages:', loadedMessages.length);
      setMessages(loadedMessages);
      
      // Set spans for redaction panel
      setCurrentSpans(allSpans);
    } catch (err) {
      console.error('[DEBUG] Failed to load conversation:', err);
    }
  }

  function handleDeleteConversation(deletedId: string) {
    // If we deleted the current conversation, start a new chat
    if (conversationId === deletedId) {
      handleNewChat();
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
        onDeleteConversation={handleDeleteConversation}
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
        darkMode={darkMode}
        onThemeToggle={handleThemeToggle}
        greeting={greeting}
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
