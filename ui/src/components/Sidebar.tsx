import { useState, useEffect } from 'react';
import { lock, getConversations, deleteConversation, Conversation } from '../api';

interface SidebarProps {
  collapsed: boolean;
  onToggle: () => void;
  onLock: () => void;
  onNewChat: () => void;
  onSelectConversation: (id: string) => void;
  onDeleteConversation: (id: string) => void;
  currentConversationId: string | null;
  redactionCount?: number;
}

// Group conversations by time period
interface ConversationGroup {
  label: string;
  conversations: Conversation[];
}

function groupConversations(conversations: Conversation[]): ConversationGroup[] {
  const now = new Date();
  const today = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const yesterday = new Date(today.getTime() - 24 * 60 * 60 * 1000);
  const lastWeek = new Date(today.getTime() - 7 * 24 * 60 * 60 * 1000);

  const groups: ConversationGroup[] = [
    { label: 'Today', conversations: [] },
    { label: 'Yesterday', conversations: [] },
    { label: 'Last 7 days', conversations: [] },
    { label: 'Older', conversations: [] },
  ];

  for (const conv of conversations) {
    const convDate = new Date(conv.updated_at);
    
    if (convDate >= today) {
      groups[0].conversations.push(conv);
    } else if (convDate >= yesterday) {
      groups[1].conversations.push(conv);
    } else if (convDate >= lastWeek) {
      groups[2].conversations.push(conv);
    } else {
      groups[3].conversations.push(conv);
    }
  }

  // Filter out empty groups
  const result = groups.filter(g => g.conversations.length > 0);
  console.log('[DEBUG] Grouped conversations:', result);
  return result;
}

// Trash icon component
function TrashIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <polyline points="3 6 5 6 21 6"/>
      <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>
    </svg>
  );
}

export default function Sidebar({
  collapsed,
  onToggle,
  onLock,
  onNewChat,
  onSelectConversation,
  onDeleteConversation,
  currentConversationId,
}: SidebarProps) {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [loading, setLoading] = useState(true);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  // Fetch conversations on mount and when current changes
  useEffect(() => {
    fetchConversations();
  }, [currentConversationId]);

  async function fetchConversations() {
    try {
      const convs = await getConversations(50);
      console.log('[DEBUG] Loaded conversations:', convs.length, convs);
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

  async function handleDelete(e: React.MouseEvent, convId: string) {
    e.stopPropagation(); // Don't trigger conversation selection
    
    if (!confirm('Delete this conversation?')) return;
    
    setDeletingId(convId);
    try {
      await deleteConversation(convId);
      setConversations(prev => prev.filter(c => c.id !== convId));
      onDeleteConversation(convId);
    } catch (err) {
      console.error('Failed to delete conversation:', err);
    } finally {
      setDeletingId(null);
    }
  }

  const groupedConversations = groupConversations(conversations);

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
            groupedConversations.map((group) => (
              <div key={group.label} className="conversation-group">
                <div className="conversation-group-label">{group.label}</div>
                {group.conversations.map((conv) => (
                  <div
                    key={conv.id}
                    className={`conversation-item ${currentConversationId === conv.id ? 'active' : ''}`}
                    onClick={() => {
                      console.log('[DEBUG] Conversation clicked:', conv.id, conv.title);
                      onSelectConversation(conv.id);
                    }}
                  >
                    <div className="conversation-title">{conv.title}</div>
                    <div className="conversation-meta">
                      {conv.message_count} message{conv.message_count !== 1 ? 's' : ''}
                      <button
                        className={`delete-btn ${deletingId === conv.id ? 'deleting' : ''}`}
                        onClick={(e) => handleDelete(e, conv.id)}
                        title="Delete conversation"
                        disabled={deletingId === conv.id}
                      >
                        <TrashIcon />
                      </button>
                    </div>
                  </div>
                ))}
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
