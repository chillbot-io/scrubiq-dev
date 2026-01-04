import { useState, useEffect, useCallback, useMemo } from 'react';
import { Plus, MessageSquare, Settings, ChevronLeft, ChevronRight, Trash2, HelpCircle, Search, X } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { ScrollArea } from '@/components/ui/scroll-area';
import { Separator } from '@/components/ui/separator';
import { getConversations, deleteConversation, Conversation } from '@/api';
import { ConfirmDialog } from './ConfirmDialog';
import { cn } from '@/lib/utils';

interface SidebarProps {
  collapsed: boolean;
  onToggle: () => void;
  onNewChat: () => void;
  onSelectConversation: (id: string) => void;
  onDeleteConversation: (id: string) => void;
  currentConversationId: string | null;
  currentPage: 'chat' | 'settings';
  onNavigate: (page: 'chat' | 'settings') => void;
}

export default function Sidebar({
  collapsed,
  onToggle,
  onNewChat,
  onSelectConversation,
  onDeleteConversation,
  currentConversationId,
  currentPage,
  onNavigate,
}: SidebarProps) {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [showSearch, setShowSearch] = useState(false);
  
  // Delete confirmation state
  const [deleteTarget, setDeleteTarget] = useState<Conversation | null>(null);
  const [isDeleting, setIsDeleting] = useState(false);

  const loadConversations = useCallback(async () => {
    try {
      const convos = await getConversations();
      setConversations(convos);
    } catch (err) {
      console.error('Failed to load conversations:', err);
    }
  }, []);

  // Load on mount
  useEffect(() => {
    loadConversations();
  }, [loadConversations]);

  // Reload when current conversation changes (new chat created)
  useEffect(() => {
    if (currentConversationId) {
      loadConversations();
    }
  }, [currentConversationId, loadConversations]);

  // Filter conversations by search
  const filteredConversations = useMemo(() => {
    if (!searchQuery.trim()) return conversations;
    const query = searchQuery.toLowerCase();
    return conversations.filter(conv => 
      conv.title.toLowerCase().includes(query)
    );
  }, [conversations, searchQuery]);

  function handleDeleteClick(e: React.MouseEvent, conv: Conversation) {
    e.stopPropagation();
    e.preventDefault();
    setDeleteTarget(conv);
  }

  async function handleConfirmDelete() {
    if (!deleteTarget) return;
    
    setIsDeleting(true);
    try {
      await deleteConversation(deleteTarget.id);
      setConversations(prev => prev.filter(c => c.id !== deleteTarget.id));
      onDeleteConversation(deleteTarget.id);
    } catch (err) {
      console.error('Failed to delete conversation:', err);
    } finally {
      setIsDeleting(false);
      setDeleteTarget(null);
    }
  }

  function groupByDate(convos: Conversation[]) {
    const today = new Date();
    const yesterday = new Date(today);
    yesterday.setDate(yesterday.getDate() - 1);
    const lastWeek = new Date(today);
    lastWeek.setDate(lastWeek.getDate() - 7);

    const groups: { label: string; conversations: Conversation[] }[] = [
      { label: 'Today', conversations: [] },
      { label: 'Yesterday', conversations: [] },
      { label: 'Last 7 days', conversations: [] },
      { label: 'Older', conversations: [] },
    ];

    convos.forEach(conv => {
      const date = new Date(conv.updated_at);
      if (date.toDateString() === today.toDateString()) {
        groups[0].conversations.push(conv);
      } else if (date.toDateString() === yesterday.toDateString()) {
        groups[1].conversations.push(conv);
      } else if (date > lastWeek) {
        groups[2].conversations.push(conv);
      } else {
        groups[3].conversations.push(conv);
      }
    });

    return groups.filter(g => g.conversations.length > 0);
  }

  const groups = groupByDate(filteredConversations);

  if (collapsed) {
    return (
      <div className="w-12 border-r border-zinc-800 bg-zinc-900/30 flex flex-col items-center py-4">
        <Button
          variant="ghost"
          size="icon"
          onClick={onToggle}
          className="text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800 mb-4"
        >
          <ChevronRight className="w-4 h-4" />
        </Button>
        <Button
          variant="ghost"
          size="icon"
          onClick={onNewChat}
          className="text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800"
        >
          <Plus className="w-4 h-4" />
        </Button>
      </div>
    );
  }

  return (
    <>
      <div className="w-64 border-r border-zinc-800 bg-zinc-900/30 flex flex-col" style={{ overflow: 'hidden', maxWidth: '256px' }}>
        <div className="p-3 flex items-center justify-between" style={{ flexShrink: 0 }}>
          <Button
            variant="ghost"
            size="sm"
            onClick={onNewChat}
            className="text-zinc-200 hover:text-white hover:bg-zinc-800 gap-2 font-mono text-xs"
          >
            <Plus className="w-4 h-4" />
            NEW CHAT
          </Button>
          <div className="flex items-center gap-1">
            <Button
              variant="ghost"
              size="icon"
              onClick={() => setShowSearch(!showSearch)}
              className={cn(
                "text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800 w-8 h-8",
                showSearch && "text-zinc-200 bg-zinc-800"
              )}
            >
              <Search className="w-4 h-4" />
            </Button>
            <Button
              variant="ghost"
              size="icon"
              onClick={onToggle}
              className="text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800 w-8 h-8"
            >
              <ChevronLeft className="w-4 h-4" />
            </Button>
          </div>
        </div>

        {/* Search input */}
        {showSearch && (
          <div className="px-3 pb-3">
            <div className="relative">
              <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-zinc-500" />
              <Input
                placeholder="Search conversations..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="pl-9 pr-8 bg-zinc-800 border-zinc-700 text-zinc-200 placeholder:text-zinc-500 h-9"
                autoFocus
              />
              {searchQuery && (
                <button
                  onClick={() => setSearchQuery('')}
                  className="absolute right-2 top-1/2 -translate-y-1/2 text-zinc-500 hover:text-zinc-300"
                >
                  <X className="w-4 h-4" />
                </button>
              )}
            </div>
          </div>
        )}

        <Separator className="bg-zinc-800" />

        <ScrollArea className="flex-1 px-2" style={{ overflow: 'hidden' }}>
          <div className="py-2" style={{ maxWidth: '100%', overflow: 'hidden' }}>
            {filteredConversations.length === 0 && searchQuery && (
              <div className="text-center py-8">
                <p className="text-sm text-zinc-500">No conversations found</p>
              </div>
            )}
            {groups.map((group) => (
              <div key={group.label} className="mb-4" style={{ maxWidth: '100%', overflow: 'hidden' }}>
                <p className="text-xs font-mono text-zinc-500 uppercase tracking-wider px-2 mb-2">
                  {group.label}
                </p>
                {group.conversations.map((conv) => (
                  <div
                    key={conv.id}
                    onMouseEnter={() => setHoveredId(conv.id)}
                    onMouseLeave={() => setHoveredId(null)}
                    onClick={() => onSelectConversation(conv.id)}
                    className={cn(
                      'group px-2 py-2 rounded-md cursor-pointer transition-colors',
                      currentConversationId === conv.id
                        ? 'bg-zinc-800 text-white'
                        : 'text-zinc-300 hover:bg-zinc-800/50 hover:text-white'
                    )}
                    style={{ maxWidth: '100%' }}
                  >
                    <div className="flex items-center gap-2" style={{ maxWidth: '100%' }}>
                      <MessageSquare className="w-4 h-4 text-zinc-500" style={{ flexShrink: 0 }} />
                      <div style={{ flex: 1, minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} className="text-sm">
                        {conv.title}
                      </div>
                      <button
                        onClick={(e) => handleDeleteClick(e, conv)}
                        className="w-6 h-6 flex items-center justify-center rounded bg-red-600 hover:bg-red-500 text-white"
                        style={{ flexShrink: 0 }}
                        title="Delete conversation"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            ))}
          </div>
        </ScrollArea>

        <Separator className="bg-zinc-800" />
        <div className="p-2">
          <Button
            variant="ghost"
            size="sm"
            className={cn(
              'w-full justify-start gap-2 font-mono text-xs',
              currentPage === 'settings'
                ? 'text-zinc-100 bg-zinc-800'
                : 'text-zinc-500 hover:text-zinc-300 hover:bg-zinc-800'
            )}
            onClick={() => onNavigate('settings')}
          >
            <Settings className="w-4 h-4" />
            SETTINGS
          </Button>
          <Button
            variant="ghost"
            size="sm"
            className="w-full justify-start gap-2 text-zinc-500 hover:text-zinc-300 hover:bg-zinc-800 font-mono text-xs"
          >
            <HelpCircle className="w-4 h-4" />
            SUPPORT
          </Button>
        </div>
      </div>

      {/* Delete Confirmation Dialog */}
      <ConfirmDialog
        isOpen={!!deleteTarget}
        title="Delete conversation?"
        message={`"${deleteTarget?.title}" will be permanently deleted. This action cannot be undone.`}
        confirmLabel={isDeleting ? "Deleting..." : "Delete"}
        cancelLabel="Cancel"
        variant="danger"
        onConfirm={handleConfirmDelete}
        onCancel={() => setDeleteTarget(null)}
      />
    </>
  );
}
