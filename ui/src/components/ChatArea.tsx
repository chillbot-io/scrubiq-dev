import { useState, useRef, useEffect, useCallback } from 'react';
import { Shield, Copy, Check, ArrowDown, Paperclip, Send, Loader2, Eye } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { Switch } from '@/components/ui/switch';
import { chatStream, Message, SpanInfo, FileInfo, uploadFile, UploadResultResponse } from '@/api';
import FileChip, { FileAttachment } from './FileChip';
import { ImagePreviewModal } from './ImagePreviewModal';
import { cn } from '@/lib/utils';

function getProviderName(provider: string): string {
  switch (provider) {
    case 'anthropic': return 'Claude';
    case 'openai': return 'OpenAI';
    default: return provider;
  }
}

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

type LoadingStage = 'idle' | 'processing';

export default function ChatArea({
  messages,
  privacyMode,
  onPrivacyToggle,
  onNewMessage,
  onUpdateMessage,
  onTitleUpdate: _onTitleUpdate, // TODO: Call this when conversation title changes
  conversationId,
  conversationTitle,
  modelsReady,
  greeting,
  selectedProvider,
  selectedModel,
}: ChatAreaProps) {
  const [input, setInput] = useState('');
  const [loadingStage, setLoadingStage] = useState<LoadingStage>('idle');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [showScrollButton, setShowScrollButton] = useState(false);
  const [attachments, setAttachments] = useState<FileAttachment[]>([]);
  const [isDragging, setIsDragging] = useState(false);
  const [previewFile, setPreviewFile] = useState<{ jobId: string; filename: string; phiCount: number } | null>(null);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const messagesContainerRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const dropZoneRef = useRef<HTMLDivElement>(null);

  const isProcessing = loadingStage !== 'idle';
  const canUpload = modelsReady && !isProcessing;

  // Auto-scroll to bottom
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  // Auto-grow textarea
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = textareaRef.current.scrollHeight + 'px';
    }
  }, [input]);

  // Track scroll position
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

  const ALLOWED_EXTENSIONS = [
    '.pdf', '.docx', '.doc', '.xlsx', '.xls', '.csv', '.txt', '.rtf',
    '.jpg', '.jpeg', '.png', '.tiff', '.tif', '.heic', '.gif', '.bmp', '.webp'
  ];

  const isAllowedFile = (file: File): boolean => {
    const ext = '.' + file.name.split('.').pop()?.toLowerCase();
    return ALLOWED_EXTENSIONS.includes(ext);
  };

  const handleFiles = useCallback(async (files: FileList | File[]) => {
    if (!modelsReady) return;
    
    const fileArray = Array.from(files);
    const validFiles = fileArray.filter(isAllowedFile);

    for (const file of validFiles) {
      const id = crypto.randomUUID();
      
      const attachment: FileAttachment = {
        id,
        file,
        status: 'pending',
        progress: 0,
      };
      setAttachments(prev => [...prev, attachment]);

      try {
        setAttachments(prev => 
          prev.map(a => a.id === id ? { ...a, status: 'uploading' } : a)
        );

        const response = await uploadFile(file, conversationId || undefined);
        
        setAttachments(prev => 
          prev.map(a => a.id === id ? { 
            ...a, 
            jobId: response.job_id, 
            status: response.status as FileAttachment['status'],
          } : a)
        );
      } catch (err) {
        setAttachments(prev => 
          prev.map(a => a.id === id ? { 
            ...a, 
            status: 'failed',
            error: err instanceof Error ? err.message : 'Upload failed',
          } : a)
        );
      }
    }
  }, [conversationId, modelsReady]);

  const handleStatusUpdate = useCallback((
    id: string, 
    status: FileAttachment['status'], 
    progress: number,
    error?: string
  ) => {
    setAttachments(prev => 
      prev.map(a => a.id === id ? { ...a, status, progress, error } : a)
    );
  }, []);

  const handleFileComplete = useCallback((id: string, result: UploadResultResponse) => {
    setAttachments(prev => 
      prev.map(a => a.id === id ? { ...a, status: 'complete', progress: 1, result } : a)
    );
  }, []);

  const handleRemoveAttachment = useCallback((id: string) => {
    setAttachments(prev => prev.filter(a => a.id !== id));
  }, []);

  const handleDragEnter = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.currentTarget === dropZoneRef.current && !e.currentTarget.contains(e.relatedTarget as Node)) {
      setIsDragging(false);
    }
  }, []);

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
  }, []);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFiles(e.dataTransfer.files);
    }
  }, [handleFiles]);

  const handleFileInputChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFiles(e.target.files);
      e.target.value = '';
    }
  }, [handleFiles]);

  function scrollToBottom() {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }

  function copyToClipboard(message: Message) {
    const text = privacyMode ? message.redacted_content || message.content : message.content;
    navigator.clipboard.writeText(text);
    setCopiedId(message.id);
    setTimeout(() => setCopiedId(null), 2000);
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      const form = e.currentTarget.form;
      if (form) form.requestSubmit();
    }
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    
    const completedFiles = attachments.filter(a => a.status === 'complete' && a.result && a.jobId);
    const hasFiles = completedFiles.length > 0;
    const hasText = input.trim().length > 0;
    
    if ((!hasText && !hasFiles) || isProcessing) return;

    const userText = input.trim();
    setInput('');
    
    const fileInfos: FileInfo[] = completedFiles.map(attachment => ({
      name: attachment.file.name,
      size: attachment.file.size,
      pages: attachment.result?.pages,
      phiCount: attachment.result?.spans?.length || 0,
      jobId: attachment.jobId,
      hasRedactedImage: attachment.result?.has_redacted_image,
    }));
    
    const fileIds = completedFiles.map(a => a.jobId!);
    setAttachments([]);
    
    const userMessageId = crypto.randomUUID();
    const userMessage: Message = {
      id: userMessageId,
      role: 'user',
      content: hasText ? userText : `Uploaded ${fileInfos.length} file${fileInfos.length > 1 ? 's' : ''}`,
      timestamp: new Date(),
      files: fileInfos.length > 0 ? fileInfos : undefined,
      isPending: true,
    };
    onNewMessage(userMessage, []);
    
    setLoadingStage('processing');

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
                content: event.user_original,  // Store original for privacy mode OFF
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
      setLoadingStage('idle');
    }
  }

  function renderContent(message: Message) {
    // Privacy Mode ON: Show redacted content with tokens highlighted
    // Privacy Mode OFF: Show original content with detected PHI highlighted
    
    if (privacyMode) {
      // Privacy ON - show redacted/tokenized content with token highlighting
      const content = message.redacted_content || message.content;
      
      if (!message.spans || message.spans.length === 0) {
        return <span className="whitespace-pre-wrap">{content}</span>;
      }
      
      // Use normalized_content for slicing since span positions match it
      const sourceContent = message.normalized_content || message.redacted_content || message.content;
      const sortedSpans = [...message.spans].sort((a, b) => a.start - b.start);
      
      const parts: (string | JSX.Element)[] = [];
      let lastEnd = 0;

      sortedSpans.forEach((span, idx) => {
        if (span.start > lastEnd) {
          parts.push(sourceContent.slice(lastEnd, span.start));
        }

        const tokenDisplay = span.token || `[${span.entity_type}]`;

        parts.push(
          <span
            key={idx}
            className="bg-emerald-500/20 text-emerald-400 px-1 rounded font-mono text-sm"
            title={`${span.entity_type} (${(span.confidence * 100).toFixed(0)}%)`}
          >
            {tokenDisplay}
          </span>
        );

        lastEnd = span.end;
      });

      if (lastEnd < sourceContent.length) {
        parts.push(sourceContent.slice(lastEnd));
      }

      return <span className="whitespace-pre-wrap">{parts}</span>;
    } else {
      // Privacy OFF (Research Mode) - show original content with PHI values highlighted
      const content = message.content;
      
      if (!message.spans || message.spans.length === 0) {
        return <span className="whitespace-pre-wrap">{content}</span>;
      }
      
      // Build a map of PHI text -> span info for highlighting
      // We'll search for each span.text in the original content
      const phiTexts = new Map<string, SpanInfo>();
      message.spans.forEach(span => {
        if (span.text && !phiTexts.has(span.text)) {
          phiTexts.set(span.text, span);
        }
      });
      
      // If no text to highlight, just return plain content
      if (phiTexts.size === 0) {
        return <span className="whitespace-pre-wrap">{content}</span>;
      }
      
      // Build regex to find all PHI occurrences
      // Escape special regex chars and join with |
      const escapedTexts = Array.from(phiTexts.keys())
        .map(text => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
        .sort((a, b) => b.length - a.length); // Longer matches first
      
      const pattern = new RegExp(`(${escapedTexts.join('|')})`, 'g');
      
      // Split content by PHI matches
      const parts: (string | JSX.Element)[] = [];
      let lastIndex = 0;
      let match;
      let keyIndex = 0;
      
      while ((match = pattern.exec(content)) !== null) {
        // Add text before match
        if (match.index > lastIndex) {
          parts.push(content.slice(lastIndex, match.index));
        }
        
        // Add highlighted match
        const matchedText = match[1];
        const spanInfo = phiTexts.get(matchedText);
        
        parts.push(
          <span
            key={keyIndex++}
            className="bg-amber-500/20 text-amber-400 px-1 rounded"
            title={spanInfo ? `${spanInfo.entity_type} (${(spanInfo.confidence * 100).toFixed(0)}%)` : 'PHI'}
          >
            {matchedText}
          </span>
        );
        
        lastIndex = match.index + matchedText.length;
      }
      
      // Add remaining text
      if (lastIndex < content.length) {
        parts.push(content.slice(lastIndex));
      }
      
      return <span className="whitespace-pre-wrap">{parts}</span>;
    }
  }

  return (
    <div 
      className="flex-1 flex flex-col bg-zinc-950 relative"
      ref={dropZoneRef}
      onDragEnter={handleDragEnter}
      onDragLeave={handleDragLeave}
      onDragOver={handleDragOver}
      onDrop={handleDrop}
    >
      {/* Drop overlay */}
      {isDragging && (
        <div className="absolute inset-0 bg-zinc-900/90 z-50 flex items-center justify-center border-2 border-dashed border-emerald-500/50 rounded-lg m-4">
          <div className="text-center">
            <Paperclip className="w-12 h-12 text-emerald-500 mx-auto mb-4" />
            <p className="text-zinc-200 text-lg">Drop files to attach</p>
            <p className="text-zinc-500 text-sm mt-1">PDF, DOCX, images, spreadsheets</p>
          </div>
        </div>
      )}

      {/* Header */}
      <div className="px-6 py-4 border-b border-zinc-800 flex items-center justify-between">
        <h2 className="text-lg font-medium text-zinc-200 truncate">{conversationTitle}</h2>
        
        <div className="flex items-center gap-4">
          {/* Privacy toggle */}
          <div className="flex items-center gap-2">
            <span className="text-xs text-zinc-500 font-mono uppercase">Privacy</span>
            <Switch
              checked={privacyMode}
              onCheckedChange={onPrivacyToggle}
              className="data-[state=checked]:bg-emerald-600"
            />
          </div>
          
          {/* Status */}
          <Badge variant="outline" className="border-emerald-600/50 text-emerald-500 gap-1.5">
            <div className="w-1.5 h-1.5 rounded-full bg-emerald-500" />
            Protected
          </Badge>
        </div>
      </div>

      {/* Messages */}
      <div 
        className="flex-1 overflow-y-auto px-6 py-6"
        ref={messagesContainerRef}
      >
        {messages.length === 0 && !isProcessing && (
          <div className="h-full flex flex-col items-center justify-center text-center">
            <div className="w-24 h-24 rounded-2xl bg-zinc-800/50 flex items-center justify-center mb-6">
              <Shield className="w-12 h-12 text-zinc-600" strokeWidth={1.5} />
            </div>
            <p className="text-xl text-zinc-300 mb-2">{greeting}</p>
            <p className="text-sm text-zinc-600 max-w-md">
              Your PHI is automatically detected and protected before leaving your device.
            </p>
          </div>
        )}

        <div className="max-w-4xl mx-auto space-y-6">
          {messages.map((message) => (
            <div
              key={message.id}
              className={cn(
                'group',
                message.role === 'user' ? 'flex justify-end' : ''
              )}
            >
              <div
                className={cn(
                  'max-w-[85%] rounded-2xl px-4 py-3',
                  message.role === 'user'
                    ? 'bg-zinc-800 text-zinc-200'
                    : 'bg-zinc-900/50 border border-zinc-800 text-zinc-300',
                  message.isPending && 'opacity-70'
                )}
              >
                {/* File badges */}
                {message.files && message.files.length > 0 && (
                  <div className="flex flex-wrap gap-2 mb-3">
                    {message.files.map((file, idx) => (
                      <div
                        key={idx}
                        className={cn(
                          'flex items-center gap-2 px-2 py-1 rounded bg-zinc-700/50 text-xs',
                          file.hasRedactedImage && 'cursor-pointer hover:bg-zinc-700'
                        )}
                        onClick={() => {
                          if (file.hasRedactedImage && file.jobId) {
                            setPreviewFile({ 
                              jobId: file.jobId, 
                              filename: file.name, 
                              phiCount: file.phiCount 
                            });
                          }
                        }}
                      >
                        <span>📄</span>
                        <span className="text-zinc-300 truncate max-w-[150px]">{file.name}</span>
                        {file.phiCount > 0 && (
                          <Badge variant="secondary" className="bg-emerald-500/20 text-emerald-400 text-[10px] h-4">
                            🛡️ {file.phiCount}
                          </Badge>
                        )}
                        {file.hasRedactedImage && (
                          <Eye className="w-3 h-3 text-zinc-500" />
                        )}
                      </div>
                    ))}
                  </div>
                )}

                {/* Content */}
                <div className="text-sm leading-relaxed">
                  {renderContent(message)}
                </div>

                {/* Pending indicator */}
                {message.isPending && (
                  <div className="flex items-center gap-2 mt-2 text-xs text-zinc-500">
                    <Loader2 className="w-3 h-3 animate-spin" />
                    <span>Processing...</span>
                  </div>
                )}

                {/* Meta */}
                {!message.isPending && (
                  <div className="flex items-center gap-2 mt-2 text-xs text-zinc-600">
                    <span>{message.timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</span>
                    {message.role === 'user' && message.spans && message.spans.length > 0 && (
                      <>
                        <span>·</span>
                        <span className="text-emerald-500">
                          {message.spans.length} redacted
                        </span>
                      </>
                    )}
                    {message.role === 'assistant' && (
                      <>
                        <span>·</span>
                        <span>{getProviderName(selectedProvider)}</span>
                      </>
                    )}
                    <button
                      onClick={() => copyToClipboard(message)}
                      className="ml-auto opacity-0 group-hover:opacity-100 transition-opacity p-1 hover:bg-zinc-700 rounded"
                    >
                      {copiedId === message.id ? (
                        <Check className="w-3 h-3 text-emerald-500" />
                      ) : (
                        <Copy className="w-3 h-3 text-zinc-500" />
                      )}
                    </button>
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>

        <div ref={messagesEndRef} />
      </div>

      {/* Scroll button */}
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
      <div className="px-6 py-4 border-t border-zinc-800">
        {/* Attachments */}
        {attachments.length > 0 && (
          <div className="flex flex-wrap gap-2 mb-3">
            {attachments.map(attachment => (
              <FileChip
                key={attachment.id}
                attachment={attachment}
                onRemove={handleRemoveAttachment}
                onStatusUpdate={handleStatusUpdate}
                onComplete={handleFileComplete}
                privacyMode={privacyMode}
              />
            ))}
          </div>
        )}

        <form onSubmit={handleSubmit}>
          <div className="flex items-end gap-2 bg-zinc-900 rounded-xl border border-zinc-800 p-2">
            {/* Hidden file input */}
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".pdf,.docx,.doc,.xlsx,.xls,.csv,.txt,.rtf,.jpg,.jpeg,.png,.tiff,.tif,.heic,.gif,.bmp,.webp"
              onChange={handleFileInputChange}
              className="hidden"
            />
            
            {/* Attach button */}
            <Button
              type="button"
              variant="ghost"
              size="icon"
              onClick={() => fileInputRef.current?.click()}
              disabled={!canUpload}
              className="text-zinc-500 hover:text-zinc-300 hover:bg-zinc-800 shrink-0"
            >
              <Paperclip className="w-5 h-5" />
            </Button>

            {/* Textarea */}
            <textarea
              ref={textareaRef}
              className="flex-1 bg-transparent text-zinc-200 placeholder:text-zinc-600 text-sm resize-none outline-none min-h-[24px] max-h-[200px] py-1"
              placeholder="Enter clinical notes or ask a question..."
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={isProcessing}
            />

            {/* Send button */}
            <Button
              type="submit"
              size="icon"
              disabled={
                attachments.some(a => !['complete', 'failed'].includes(a.status)) ||
                (!input.trim() && attachments.filter(a => a.status === 'complete').length === 0) ||
                isProcessing
              }
              className="bg-zinc-100 text-zinc-900 hover:bg-zinc-200 disabled:opacity-50 shrink-0"
            >
              {isProcessing ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <Send className="w-4 h-4" />
              )}
            </Button>
          </div>
        </form>

        {/* Footer */}
        <div className="flex items-center gap-2 mt-2 text-xs text-zinc-600">
          <span>{getProviderName(selectedProvider)}</span>
          <span>·</span>
          <span>PHI redacted locally</span>
          <span>·</span>
          <span>HIPAA compliant</span>
          {attachments.length > 0 && (
            <>
              <span>·</span>
              <span>{attachments.length} file{attachments.length > 1 ? 's' : ''}</span>
            </>
          )}
        </div>
      </div>
      
      {/* Image Preview Modal */}
      {previewFile && (
        <ImagePreviewModal
          jobId={previewFile.jobId}
          filename={previewFile.filename}
          phiCount={previewFile.phiCount}
          onClose={() => setPreviewFile(null)}
        />
      )}
    </div>
  );
}
