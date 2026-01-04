import { useState, useRef, useEffect, useCallback } from 'react';
import { Shield, ArrowDown, Download } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Switch } from '@/components/ui/switch';
import { chatStream, Message, SpanInfo, FileInfo } from '@/api';
import InputArea from './InputArea';
import MessageBubble from './MessageBubble';
import { cn } from '@/lib/utils';

interface ChatAreaProps {
  messages: Message[];
  privacyMode: boolean;
  onPrivacyToggle: () => void;
  onNewMessage: (message: Message, spans: SpanInfo[], conversationId?: string) => void;
  onUpdateMessage: (messageId: string, updates: Partial<Message>, spans: SpanInfo[], conversationId?: string) => void;
  onTitleUpdate: (title: string) => void;
  conversationId: string | null;
  conversationTitle: string;
  modelsReady: boolean;
  greeting: string;
  selectedProvider: string;
  selectedModel: string;
}

export default function ChatArea({
  messages,
  privacyMode,
  onPrivacyToggle,
  onNewMessage,
  onUpdateMessage,
  onTitleUpdate: _onTitleUpdate,
  conversationId,
  conversationTitle,
  modelsReady,
  greeting,
  selectedProvider,
  selectedModel,
}: ChatAreaProps) {
  const [isProcessing, setIsProcessing] = useState(false);
  const [showScrollButton, setShowScrollButton] = useState(false);
  
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const messagesContainerRef = useRef<HTMLDivElement>(null);

  // Auto-scroll to bottom when new messages arrive
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  // Track scroll position to show/hide scroll button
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

  // Handle message submission with streaming
  const handleSubmit = useCallback(async (
    userText: string, 
    fileIds: string[], 
    fileInfos: FileInfo[]
  ) => {
    const hasFiles = fileInfos.length > 0;
    const hasText = userText.length > 0;
    
    if ((!hasText && !hasFiles) || isProcessing) return;

    // Create user message
    const userMessageId = crypto.randomUUID();
    const userMessage: Message = {
      id: userMessageId,
      role: 'user',
      content: hasText ? userText : `Uploaded ${fileInfos.length} file${fileInfos.length > 1 ? 's' : ''}`,
      timestamp: new Date(),
      files: hasFiles ? fileInfos : undefined,
      isPending: true,
    };
    onNewMessage(userMessage, []);
    
    setIsProcessing(true);

    const messageText = hasText ? userText : `Please analyze the attached file${fileInfos.length > 1 ? 's' : ''}.`;
    
    const assistantMessageId = crypto.randomUUID();
    let assistantContent = '';
    let conversationIdFromStream: string | undefined;

    try {
      let retries = 0;
      const maxRetries = 30;
      
      while (retries < maxRetries) {
        try {
          for await (const event of chatStream(
            messageText,
            selectedModel,
            selectedProvider,
            conversationId || undefined,
            fileIds.length > 0 ? fileIds : undefined
          )) {
            if (event.type === 'redaction') {
              conversationIdFromStream = event.conversation_id;
              onUpdateMessage(userMessageId, {
                content: event.user_original,
                redacted_content: event.user_redacted,
                normalized_content: event.user_normalized,
                spans: event.spans,
                isPending: false,
              }, event.spans, event.conversation_id);
            } else if (event.type === 'token') {
              if (assistantContent === '') {
                const assistantMessage: Message = {
                  id: assistantMessageId,
                  role: 'assistant',
                  content: '',
                  timestamp: new Date(),
                };
                onNewMessage(assistantMessage, [], conversationIdFromStream);
              }
              assistantContent += event.text;
              onUpdateMessage(assistantMessageId, { content: assistantContent }, []);
            } else if (event.type === 'done') {
              onUpdateMessage(assistantMessageId, {
                content: event.assistant_restored,
                redacted_content: event.assistant_redacted,
                spans: event.assistant_spans,
              }, event.assistant_spans || []);
            }
          }
          break;
        } catch (err) {
          const errMsg = err instanceof Error ? err.message : String(err);
          if (errMsg.includes('MODELS_LOADING') && retries < maxRetries - 1) {
            retries++;
            await new Promise(r => setTimeout(r, 1000));
            continue;
          }
          throw err;
        }
      }
    } catch (err) {
      console.error('Chat error:', err);
      onUpdateMessage(userMessageId, { isPending: false }, []);
      
      const errorMessage: Message = {
        id: assistantMessageId,
        role: 'assistant',
        content: `Error: ${err instanceof Error ? err.message : 'Failed to get response'}`,
        timestamp: new Date(),
      };
      onNewMessage(errorMessage, []);
    } finally {
      setIsProcessing(false);
    }
  }, [conversationId, isProcessing, onNewMessage, onUpdateMessage, selectedModel, selectedProvider]);

  // Export conversation as markdown
  function handleExport() {
    if (messages.length === 0) return;
    
    const lines: string[] = [
      `# ${conversationTitle}`,
      `*Exported from Chief Resident*`,
      '',
      '---',
      '',
    ];
    
    messages.forEach(msg => {
      const role = msg.role === 'user' ? '**You**' : '**Assistant**';
      const content = privacyMode 
        ? (msg.redacted_content || msg.content)
        : msg.content;
      const time = msg.timestamp.toLocaleString();
      
      lines.push(`### ${role}`);
      lines.push(`*${time}*`);
      lines.push('');
      lines.push(content);
      lines.push('');
      lines.push('---');
      lines.push('');
    });
    
    const blob = new Blob([lines.join('\n')], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${conversationTitle.replace(/[^a-z0-9]/gi, '_')}.md`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  return (
    <div className="flex-1 flex flex-col min-w-0 relative">
      {/* Header */}
      <div className="px-6 py-3 border-b border-zinc-800 flex items-center justify-between">
        <h2 className="text-sm font-medium text-zinc-200 truncate">
          {conversationTitle}
        </h2>
        <div className="flex items-center gap-4">
          {/* Export button */}
          {messages.length > 0 && (
            <Button
              variant="ghost"
              size="sm"
              onClick={handleExport}
              className="text-zinc-500 hover:text-zinc-300 gap-1.5 h-8"
              title="Export conversation as Markdown"
            >
              <Download className="w-3.5 h-3.5" />
              <span className="text-xs">Export</span>
            </Button>
          )}
          
          {/* Show Original toggle (inverted from old Privacy Mode) */}
          <div className="flex items-center gap-2">
            <span className="text-xs text-zinc-400">Show Original</span>
            <Switch
              checked={!privacyMode}
              onCheckedChange={() => onPrivacyToggle()}
              className="data-[state=checked]:bg-amber-600"
            />
          </div>
        </div>
      </div>

      {/* Messages area */}
      <div
        ref={messagesContainerRef}
        className="flex-1 overflow-y-auto px-6 py-4"
      >
        {/* Empty state */}
        {messages.length === 0 && (
          <div className="h-full flex flex-col items-center justify-center text-center">
            <div className="w-20 h-20 rounded-full bg-zinc-800 flex items-center justify-center mb-4 border border-zinc-700">
              <Shield className="w-12 h-12 text-amber-500" strokeWidth={1.5} />
            </div>
            <p className="text-xl text-white mb-2 font-medium">{greeting}</p>
            <p className="text-sm text-zinc-400 max-w-md">
              Your PHI is automatically detected and protected before leaving your device.
            </p>
          </div>
        )}

        {/* Messages */}
        <div className="max-w-4xl mx-auto space-y-6">
          {messages.map((message) => (
            <MessageBubble
              key={message.id}
              message={message}
              privacyMode={privacyMode}
              selectedProvider={selectedProvider}
            />
          ))}
        </div>

        <div ref={messagesEndRef} />
      </div>

      {/* Scroll to bottom button */}
      {showScrollButton && (
        <Button
          variant="secondary"
          size="icon"
          onClick={scrollToBottom}
          className="absolute bottom-32 right-8 rounded-full bg-zinc-800 hover:bg-zinc-700 shadow-lg"
        >
          <ArrowDown className="w-4 h-4" />
        </Button>
      )}

      {/* Input area */}
      <InputArea
        onSubmit={handleSubmit}
        modelsReady={modelsReady}
        isProcessing={isProcessing}
        conversationId={conversationId}
        selectedProvider={selectedProvider}
      />
    </div>
  );
}
