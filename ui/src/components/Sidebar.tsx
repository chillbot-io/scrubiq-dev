import { useState, useEffect } from 'react';
import { lock, getConversations, Conversation } from '../api';

interface SidebarProps {
  collapsed: boolean;
  onToggle: () => void;
  onLock: () => void;
  onNewChat: () => void;
  onSelectConversation: (id: string) => void;
  currentConversationId: string | null;
  redactionCount?: number;
}

export default function Sidebar({
  collapsed,
  onToggle,
  onLock,
  onNewChat,
  onSelectConversation,
  currentConversationId,
}: SidebarProps) {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [loading, setLoading] = useState(true);

  // Fetch conversations on mount and when current changes
  useEffect(() => {
    fetchConversations();
  }, [currentConversationId]);

  async function fetchConversations() {
    try {
      const convs = await getConversations(50);
      setConversations(convs);
    } catch (err) {
      console.error('Failed to fetch conversations:', err);
    } finally {
      setLoading(false);
    }
  }

  async function handleLock() {
    try {
      await lock();
      onLock();
    } catch (err) {
      console.error('Failed to lock:', err);
    }
  }

  function formatTime(dateStr: string): string {
    const date = new Date(dateStr);
    const now = new Date();
    const diffMs = now.getTime() - date.getTime();
    const diffDays = Math.floor(diffMs / (1000 * 60 * 60 * 24));
    
    if (diffDays === 0) {
      return 'Today';
    } else if (diffDays === 1) {
      return 'Yesterday';
    } else if (diffDays < 7) {
      return date.toLocaleDateString('en-US', { weekday: 'long' });
    } else {
      return date.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
    }
  }

  return (
    <aside className={`sidebar ${collapsed ? 'collapsed' : ''}`}>
      <button className="panel-toggle" onClick={onToggle} title="Toggle sidebar">
        <svg width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
          <path d="M8 1L3 6L8 11"/>
        </svg>
      </button>

      <div className="sidebar-content">
        <div className="sidebar-header">
          {/* Brand */}
          <div className="brand">
            <div className="brand-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
              </svg>
            </div>
            <span className="brand-name">Chief Resident</span>
          </div>

          {/* New Chat Button */}
          <button className="new-chat-btn" onClick={onNewChat}>
            <span className="icon">+</span>
            New Chat
          </button>
        </div>

        {/* Conversation List */}
        <div className="conversation-list">
          {loading ? (
            <div className="conversation-item">
              <div className="conversation-title">Loading...</div>
            </div>
          ) : conversations.length === 0 ? (
            <div className="conversation-item">
              <div className="conversation-title">No conversations yet</div>
              <div className="conversation-meta">Start a new chat</div>
            </div>
          ) : (
            conversations.map((conv) => (
              <div
                key={conv.id}
                className={`conversation-item ${currentConversationId === conv.id ? 'active' : ''}`}
                onClick={() => onSelectConversation(conv.id)}
              >
                <div className="conversation-title">{conv.title}</div>
                <div className="conversation-meta">
                  {conv.message_count} message{conv.message_count !== 1 ? 's' : ''} · {formatTime(conv.updated_at)}
                </div>
              </div>
            ))
          )}
        </div>

        {/* Footer */}
        <div className="sidebar-footer">
          <div className="user-info">
            <div className="user-avatar">CR</div>
            <span className="user-name">Clinician</span>
          </div>
          <button className="lock-btn" onClick={handleLock} title="Lock session">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
              <rect x="3" y="11" width="18" height="11" rx="2"/>
              <path d="M7 11V7a5 5 0 0110 0v4"/>
            </svg>
          </button>
        </div>
      </div>
    </aside>
  );
}
