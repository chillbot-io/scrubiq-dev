import { useState, useEffect, useCallback, useMemo } from 'react';
import { Plus, MessageSquare, Settings, ChevronLeft, ChevronRight, Trash2, HelpCircle, Search, X, Brain, Loader2 } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { ScrollArea } from '@/components/ui/scroll-area';
import { Separator } from '@/components/ui/separator';
import { getConversations, deleteConversation, searchConversations, Conversation, SearchResult } from '@/api';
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
  const [searchResults, setSearchResults] = useState<SearchResult[]>([]);
  const [isSearching, setIsSearching] = useState(false);
  const [searchMode, setSearchMode] = useState<'title' | 'content'>('content');
  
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

  // Debounced full-text search
  useEffect(() => {
    if (!searchQuery.trim() || searchMode === 'title') {
      setSearchResults([]);
      setIsSearching(false);
      return;
    }

    const timer = setTimeout(async () => {
      setIsSearching(true);
      try {
        const results = await searchConversations(searchQuery, 20, false);
        setSearchResults(results);
      } catch (err) {
        console.error('Search failed:', err);
        setSearchResults([]);
      } finally {
        setIsSearching(false);
      }
    }, 300); // 300ms debounce

    return () => clearTimeout(timer);
  }, [searchQuery, searchMode]);

  // Filter conversations by title (local, instant)
  const filteredConversations = useMemo(() => {
    if (!searchQuery.trim() || searchMode === 'content') return conversations;
    const query = searchQuery.toLowerCase();
    return conversations.filter(conv => 
      conv.title.toLowerCase().includes(query)
    );
  }, [conversations, searchQuery, searchMode]);

  // Group search results by conversation
  const groupedSearchResults = useMemo(() => {
    const groups = new Map<string, { title: string; results: SearchResult[] }>();
    
    for (const result of searchResults) {
      if (!groups.has(result.conversation_id)) {
        groups.set(result.conversation_id, {
          title: result.conversation_title,
          results: [],
        });
      }
      groups.get(result.conversation_id)!.results.push(result);
    }
    
    return Array.from(groups.entries()).map(([id, data]) => ({
      conversation_id: id,
      ...data,
    }));
  }, [searchResults]);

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
  const showingSearchResults = searchQuery.trim() && searchMode === 'content' && (isSearching || searchResults.length > 0);

  if (collapsed) {
    return (
      <div className="w-12 min-w-[48px] border-r border-zinc-800 bg-zinc-900/30 flex flex-col items-center py-4">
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
      <div className="w-64 min-w-[256px] max-w-[256px] border-r border-zinc-800 bg-zinc-900/30 flex flex-col overflow-hidden">
        <div className="p-3 flex items-center justify-between shrink-0">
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
          <div className="px-3 pb-3 space-y-2">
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
            {/* Search mode toggle */}
            <div className="flex gap-1">
              <button
                onClick={() => setSearchMode('content')}
                className={cn(
                  "flex-1 px-2 py-1 rounded text-xs font-mono transition-colors",
                  searchMode === 'content'
                    ? "bg-emerald-600/20 text-emerald-400 border border-emerald-600/30"
                    : "bg-zinc-800 text-zinc-500 hover:text-zinc-300 border border-transparent"
                )}
              >
                <Brain className="w-3 h-3 inline mr-1" />
                Content
              </button>
              <button
                onClick={() => setSearchMode('title')}
                className={cn(
                  "flex-1 px-2 py-1 rounded text-xs font-mono transition-colors",
                  searchMode === 'title'
                    ? "bg-blue-600/20 text-blue-400 border border-blue-600/30"
                    : "bg-zinc-800 text-zinc-500 hover:text-zinc-300 border border-transparent"
                )}
              >
                Title
              </button>
            </div>
          </div>
        )}

        <Separator className="bg-zinc-800" />

        <ScrollArea className="flex-1 min-h-0">
          <div className="py-2 px-2">
            
            {/* Full-text search results */}
            {showingSearchResults && (
              <div className="mb-4">
                <div className="flex items-center gap-2 px-2 mb-2">
                  <p className="text-xs font-mono text-emerald-500 uppercase tracking-wider">
                    Search Results
                  </p>
                  {isSearching && <Loader2 className="w-3 h-3 animate-spin text-emerald-500" />}
                </div>
                
                {!isSearching && searchResults.length === 0 && (
                  <div className="text-center py-4">
                    <p className="text-sm text-zinc-500">No matches found</p>
                    <p className="text-xs text-zinc-600 mt-1">Try different keywords</p>
                  </div>
                )}
                
                {groupedSearchResults.map((group) => (
                  <div key={group.conversation_id} className="mb-3">
                    <div
                      onClick={() => onSelectConversation(group.conversation_id)}
                      className={cn(
                        'px-2 py-2 rounded-md cursor-pointer transition-colors',
                        currentConversationId === group.conversation_id
                          ? 'bg-zinc-800 text-white'
                          : 'text-zinc-300 hover:bg-zinc-800/50 hover:text-white'
                      )}
                    >
                      <div className="flex items-center gap-2 mb-1">
                        <MessageSquare className="w-4 h-4 text-emerald-500 flex-shrink-0" />
                        <span className="text-sm font-medium truncate">{group.title}</span>
                      </div>
                      {/* Preview of matching content */}
                      {group.results.slice(0, 2).map((result, idx) => (
                        <div key={idx} className="ml-6 mt-1">
                          <p className="text-xs text-zinc-500 truncate">
                            <span className={result.role === 'user' ? 'text-blue-400' : 'text-emerald-400'}>
                              {result.role === 'user' ? 'You: ' : 'AI: '}
                            </span>
                            {result.content.slice(0, 80)}
                            {result.content.length > 80 && '...'}
                          </p>
                        </div>
                      ))}
                      {group.results.length > 2 && (
                        <p className="ml-6 mt-1 text-xs text-zinc-600">
                          +{group.results.length - 2} more matches
                        </p>
                      )}
                    </div>
                  </div>
                ))}
                
                <Separator className="bg-zinc-800 my-3" />
              </div>
            )}
            
            {/* Regular conversation list */}
            {filteredConversations.length === 0 && searchQuery && searchMode === 'title' && (
              <div className="text-center py-8">
                <p className="text-sm text-zinc-500">No conversations found</p>
              </div>
            )}
            
            {(!showingSearchResults || searchMode === 'title') && groups.map((group) => (
              <div key={group.label} className="mb-4">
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
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      <MessageSquare className="w-4 h-4 text-zinc-500 shrink-0" />
                      <span className="text-sm truncate flex-1 min-w-0">
                        {conv.title}
                      </span>
                      {/* Show delete on hover or when selected */}
                      {(hoveredId === conv.id || currentConversationId === conv.id) && (
                        <button
                          onClick={(e) => handleDeleteClick(e, conv)}
                          className="w-6 h-6 flex items-center justify-center rounded bg-red-600 hover:bg-red-500 text-white shrink-0 opacity-80 hover:opacity-100"
                          title="Delete conversation"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      )}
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
