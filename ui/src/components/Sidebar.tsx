import { useState, useEffect } from 'react';
import { Plus, MessageSquare, Settings, ChevronLeft, ChevronRight, Trash2, HelpCircle } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { ScrollArea } from '@/components/ui/scroll-area';
import { Separator } from '@/components/ui/separator';
import { getConversations, deleteConversation, Conversation } from '@/api';
import { cn } from '@/lib/utils';

interface SidebarProps {
  collapsed: boolean;
  onToggle: () => void;
  onNewChat: () => void;
  onSelectConversation: (id: string) => void;
  onDeleteConversation: (id: string) => void;
  currentConversationId: string | null;
  redactionCount: number;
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
  redactionCount,
  currentPage,
  onNavigate,
}: SidebarProps) {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  useEffect(() => {
    loadConversations();
  }, []);

  async function loadConversations() {
    try {
      const convos = await getConversations();
      setConversations(convos);
    } catch (err) {
      console.error('Failed to load conversations:', err);
    }
  }

  async function handleDelete(e: React.MouseEvent, id: string) {
    e.stopPropagation();
    try {
      await deleteConversation(id);
      setConversations(prev => prev.filter(c => c.id !== id));
      onDeleteConversation(id);
    } catch (err) {
      console.error('Failed to delete conversation:', err);
    }
  }

  // Group conversations by date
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

  const groups = groupByDate(conversations);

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
    <div className="w-64 border-r border-zinc-800 bg-zinc-900/30 flex flex-col">
      {/* Header */}
      <div className="p-3 flex items-center justify-between">
        <Button
          variant="ghost"
          size="sm"
          onClick={onNewChat}
          className="text-zinc-300 hover:text-zinc-100 hover:bg-zinc-800 gap-2 font-mono text-xs"
        >
          <Plus className="w-4 h-4" />
          NEW CHAT
        </Button>
        <Button
          variant="ghost"
          size="icon"
          onClick={onToggle}
          className="text-zinc-500 hover:text-zinc-300 hover:bg-zinc-800"
        >
          <ChevronLeft className="w-4 h-4" />
        </Button>
      </div>

      <Separator className="bg-zinc-800" />

      {/* Chat list */}
      <ScrollArea className="flex-1 px-2">
        <div className="py-2">
          {groups.map((group) => (
            <div key={group.label} className="mb-4">
              <p className="text-xs font-mono text-zinc-600 uppercase tracking-wider px-2 mb-2">
                {group.label}
              </p>
              {group.conversations.map((conv) => (
                <div
                  key={conv.id}
                  onMouseEnter={() => setHoveredId(conv.id)}
                  onMouseLeave={() => setHoveredId(null)}
                  onClick={() => onSelectConversation(conv.id)}
                  className={cn(
                    'group flex items-center gap-2 px-2 py-2 rounded-md cursor-pointer transition-colors',
                    currentConversationId === conv.id
                      ? 'bg-zinc-800 text-zinc-100'
                      : 'text-zinc-400 hover:bg-zinc-800/50 hover:text-zinc-200'
                  )}
                >
                  <MessageSquare className="w-4 h-4 flex-shrink-0" />
                  <span className="flex-1 truncate text-sm">{conv.title}</span>
                  {hoveredId === conv.id && (
                    <Button
                      variant="ghost"
                      size="icon"
                      onClick={(e) => handleDelete(e, conv.id)}
                      className="w-6 h-6 text-zinc-500 hover:text-red-400 hover:bg-transparent"
                    >
                      <Trash2 className="w-3 h-3" />
                    </Button>
                  )}
                </div>
              ))}
            </div>
          ))}
        </div>
      </ScrollArea>

      {/* Footer nav */}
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
  );
}
