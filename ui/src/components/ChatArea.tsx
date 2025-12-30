import { useState, useRef, useEffect, useCallback } from 'react';
import { chatStream, getConversation, Message, SpanInfo, FileInfo, uploadFile, UploadResultResponse } from '../api';
import FileChip, { FileAttachment } from './FileChip';
import { ImagePreviewModal } from './ImagePreviewModal';

// Claude only - hardcoded for demo
const MODEL = 'claude-3-5-haiku-20241022';
const PROVIDER = 'anthropic';
const PROVIDER_NAME = 'Claude';

// Shield icon component
function ShieldIcon({ className = '' }: { className?: string }) {
  return (
    <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
    </svg>
  );
}

// Copy icon component
function CopyIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <rect x="9" y="9" width="13" height="13" rx="2" ry="2"/>
      <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>
    </svg>
  );
}

// Check icon for copy confirmation
function CheckIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <polyline points="20,6 9,17 4,12"/>
    </svg>
  );
}

// Arrow down icon for scroll button
function ArrowDownIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <line x1="12" y1="5" x2="12" y2="19"/>
      <polyline points="19,12 12,19 5,12"/>
    </svg>
  );
}

// Paperclip icon for file attachment
function PaperclipIcon() {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"/>
    </svg>
  );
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
}

type LoadingStage = 'idle' | 'processing';

export default function ChatArea({
  messages,
  privacyMode,
  onPrivacyToggle,
  onNewMessage,
  onUpdateMessage,
  onTitleUpdate,
  conversationId,
  conversationTitle,
  modelsReady,
  greeting,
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

  // Auto-scroll to bottom when messages change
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

  // Track scroll position for scroll-to-bottom button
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

  // Allowed file types
  const ALLOWED_EXTENSIONS = [
    '.pdf', '.docx', '.doc', '.xlsx', '.xls', '.csv', '.txt', '.rtf',
    '.jpg', '.jpeg', '.png', '.tiff', '.tif', '.heic', '.gif', '.bmp', '.webp'
  ];

  const isAllowedFile = (file: File): boolean => {
    const ext = '.' + file.name.split('.').pop()?.toLowerCase();
    return ALLOWED_EXTENSIONS.includes(ext);
  };

  // Handle file selection (from input or drop)
  const handleFiles = useCallback(async (files: FileList | File[]) => {
    // Check if models are ready before attempting upload
    if (!modelsReady) {
      console.warn('File upload attempted before models ready');
      return;
    }
    
    const fileArray = Array.from(files);
    const validFiles = fileArray.filter(isAllowedFile);
    
    if (validFiles.length < fileArray.length) {
      console.warn('Some files were rejected (unsupported type)');
    }

    for (const file of validFiles) {
      const id = crypto.randomUUID();
      
      // Add pending attachment
      const attachment: FileAttachment = {
        id,
        file,
        status: 'pending',
        progress: 0,
      };
      setAttachments(prev => [...prev, attachment]);

      // Start upload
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
        console.error('Upload failed:', err);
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

  // Handle file status update (called by FileChip during polling)
  const handleStatusUpdate = useCallback((
    id: string, 
    status: FileAttachment['status'], 
    progress: number,
    error?: string
  ) => {
    setAttachments(prev => 
      prev.map(a => a.id === id ? { 
        ...a, 
        status,
        progress,
        error,
      } : a)
    );
  }, []);

  // Handle file completion (called by FileChip when polling completes)
  const handleFileComplete = useCallback((id: string, result: UploadResultResponse) => {
    setAttachments(prev => 
      prev.map(a => a.id === id ? { 
        ...a, 
        status: 'complete',
        progress: 1,
        result,
      } : a)
    );
  }, []);

  // Remove attachment
  const handleRemoveAttachment = useCallback((id: string) => {
    setAttachments(prev => prev.filter(a => a.id !== id));
  }, []);

  // Drag and drop handlers
  const handleDragEnter = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    // Only set to false if leaving the drop zone entirely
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

  // File input change handler
  const handleFileInputChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFiles(e.target.files);
      e.target.value = ''; // Reset input
    }
  }, [handleFiles]);

  function scrollToBottom() {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    
    // Get completed file attachments
    const completedFiles = attachments.filter(a => a.status === 'complete' && a.result && a.jobId);
    const hasFiles = completedFiles.length > 0;
    const hasText = input.trim().length > 0;
    
    // Need either text or files
    if ((!hasText && !hasFiles) || isProcessing) {
      return;
    }

    const userText = input.trim();
    setInput('');
    
    // Build file info for display (not sending content - backend will fetch via job IDs)
    const fileInfos: FileInfo[] = completedFiles.map(attachment => ({
      name: attachment.file.name,
      size: attachment.file.size,
      pages: attachment.result?.pages,
      phiCount: attachment.result?.spans?.length || 0,
      jobId: attachment.jobId,
      hasRedactedImage: attachment.result?.has_redacted_image,
    }));
    
    // Get job IDs for backend to fetch file content
    const fileIds = completedFiles.map(a => a.jobId!);
    
    // Clear attachments
    setAttachments([]);
    
    // Create user message IMMEDIATELY with pending state
    const userMessageId = crypto.randomUUID();
    const userMessage: Message = {
      id: userMessageId,
      role: 'user',
      content: hasText ? userText : `Uploaded ${fileInfos.length} file${fileInfos.length > 1 ? 's' : ''}`,
      timestamp: new Date(),
      files: fileInfos.length > 0 ? fileInfos : undefined,
      isPending: true,  // Show pending indicator
    };
    onNewMessage(userMessage, []);
    
    // Show processing state (but user message is already visible)
    setLoadingStage('processing');

    const messageText = hasText ? userText : `Please analyze the attached file${fileInfos.length > 1 ? 's' : ''}.`;
    
    // Create assistant message placeholder for streaming
    const assistantMessageId = crypto.randomUUID();
    let assistantContent = '';
    let conversationIdFromStream: string | undefined;

    try {
      // Try streaming first
      let retries = 0;
      const maxRetries = 30;
      
      while (retries < maxRetries) {
        try {
          // Use streaming API
          for await (const event of chatStream(
            messageText,
            MODEL,
            PROVIDER,
            conversationId || undefined,
            fileIds.length > 0 ? fileIds : undefined
          )) {
            if (event.type === 'redaction') {
              // Update user message with redaction info
              conversationIdFromStream = event.conversation_id;
              console.log('[DEBUG] Received redaction event with', event.spans?.length, 'spans');
              console.log('[DEBUG] First 3 spans:', event.spans?.slice(0, 3));
              onUpdateMessage(userMessageId, {
                redacted_content: event.user_redacted,
                normalized_content: event.user_normalized,
                spans: event.spans || [],
                isPending: false,
              }, event.spans || [], event.conversation_id);
              
              // Create empty assistant message for streaming
              const assistantMessage: Message = {
                id: assistantMessageId,
                role: 'assistant',
                content: '',
                timestamp: new Date(),
              };
              onNewMessage(assistantMessage, []);
              
            } else if (event.type === 'token') {
              // Append token to assistant message
              assistantContent += event.text;
              onUpdateMessage(assistantMessageId, {
                content: assistantContent,
              }, []);
              
            } else if (event.type === 'done') {
              // Finalize assistant message
              onUpdateMessage(assistantMessageId, {
                content: event.assistant_restored || assistantContent,
                redacted_content: event.assistant_redacted,
              }, []);
            }
          }
          break; // Success, exit retry loop
          
        } catch (err) {
          const errMsg = err instanceof Error ? err.message : String(err);
          if (errMsg.includes('MODELS_LOADING') && retries < maxRetries - 1) {
            // Models still loading, wait and retry
            await new Promise(r => setTimeout(r, 1000));
            retries++;
          } else {
            throw err; // Other error or max retries reached
          }
        }
      }

      // Fetch updated conversation to get auto-generated title
      const convId = conversationIdFromStream || conversationId;
      if (convId && messages.length === 0) {
        try {
          const conv = await getConversation(convId);
          if (conv.title && conv.title !== 'New conversation') {
            onTitleUpdate(conv.title);
          }
        } catch (err) {
          console.error('Failed to fetch updated title:', err);
        }
      }

    } catch (err) {
      console.error('Chat failed:', err);
      
      // Update user message to clear pending state
      onUpdateMessage(userMessageId, { isPending: false }, []);
      
      // Show error as assistant message
      const errorMessage: Message = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: `Error: ${err instanceof Error ? err.message : 'Failed to get response'}`,
        timestamp: new Date(),
      };
      onNewMessage(errorMessage, []);
    } finally {
      setLoadingStage('idle');
    }
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  }

  async function copyToClipboard(message: Message) {
    const textToCopy = privacyMode 
      ? (message.redacted_content || message.content)
      : message.content;
    
    try {
      await navigator.clipboard.writeText(textToCopy);
      setCopiedId(message.id);
      setTimeout(() => setCopiedId(null), 2000);
    } catch (err) {
      console.error('Failed to copy:', err);
    }
  }

  // Render message content with redaction highlighting
  function renderContent(message: Message) {
    if (message.role === 'assistant') {
      // For assistant messages, find tokens in the text and render them with redaction styling
      const content = message.redacted_content || message.content;
      
      // Build a token -> original text map from all spans in the conversation
      const tokenMap = new Map<string, { text: string; entityType: string }>();
      messages.forEach(m => {
        if (m.spans) {
          m.spans.forEach(span => {
            if (span.token && span.text) {
              tokenMap.set(span.token, { text: span.text, entityType: span.entity_type });
            }
          });
        }
      });
      
      // If no tokens in map or content, just return as-is
      if (tokenMap.size === 0 || !content.includes('[')) {
        return content;
      }
      
      // Find all [TOKEN] patterns and render them appropriately
      const tokenPattern = /\[([A-Z_]+_\d+)\]/g;
      const parts: React.ReactNode[] = [];
      let lastIndex = 0;
      let match;
      let keyIndex = 0;
      
      while ((match = tokenPattern.exec(content)) !== null) {
        // Add text before this token
        if (match.index > lastIndex) {
          parts.push(content.slice(lastIndex, match.index));
        }
        
        const fullToken = match[0]; // e.g., "[DOB_1]"
        const tokenInfo = tokenMap.get(fullToken);
        
        if (tokenInfo) {
          // Render as redacted span (same styling as user messages)
          parts.push(
            <span
              key={`assistant-token-${keyIndex++}`}
              className="redacted"
              data-original={tokenInfo.text}
              data-token={fullToken}
              title={privacyMode ? `${tokenInfo.entityType} (${fullToken})` : tokenInfo.entityType}
            >
              {privacyMode ? fullToken : tokenInfo.text}
            </span>
          );
        } else {
          // Token not found in map, show as-is
          parts.push(fullToken);
        }
        
        lastIndex = match.index + match[0].length;
      }
      
      // Add remaining text
      if (lastIndex < content.length) {
        parts.push(content.slice(lastIndex));
      }
      
      return parts.length > 0 ? parts : content;
    }

    // User message - show with redactions
    console.log('[DEBUG] renderContent for user message:', {
      id: message.id,
      hasSpans: !!message.spans,
      spanCount: message.spans?.length,
      hasNormalized: !!message.normalized_content,
      normalizedLen: message.normalized_content?.length,
      contentLen: message.content?.length,
    });
    
    if (!message.spans || message.spans.length === 0) {
      // No spans - use redacted_content in privacy mode if available
      if (privacyMode && message.redacted_content) {
        return message.redacted_content;
      }
      return message.content;
    }

    // Use normalized_content for span slicing
    const content = message.normalized_content || message.content;
    const spans = [...message.spans].sort((a, b) => a.start - b.start);
    const parts: React.ReactNode[] = [];
    let lastEnd = 0;

    console.log('[DEBUG] Processing spans, content length:', content.length);
    console.log('[DEBUG] First span:', spans[0]);
    console.log('[DEBUG] Content at first span position:', content.slice(spans[0]?.start, spans[0]?.end));

    let highlightedCount = 0;
    spans.forEach((span, idx) => {
      // Text before this span
      if (span.start > lastEnd) {
        parts.push(content.slice(lastEnd, span.start));
      }

      // The redacted span
      const originalText = span.text || content.slice(span.start, span.end);
      const tokenDisplay = span.token || `[${span.entity_type}]`;

      parts.push(
        <span
          key={idx}
          className="redacted"
          data-original={originalText}
          data-token={tokenDisplay}
          title={privacyMode ? `${span.entity_type} (${tokenDisplay})` : span.entity_type}
        >
          {privacyMode ? tokenDisplay : originalText}
        </span>
      );
      highlightedCount++;

      lastEnd = span.end;
    });

    // Remaining text
    if (lastEnd < content.length) {
      parts.push(content.slice(lastEnd));
    }

    console.log('[DEBUG] Built parts array with', parts.length, 'elements,', highlightedCount, 'highlighted spans');

    return parts;
  }

  return (
    <main 
      className={`chat-area ${!privacyMode ? 'research-mode' : ''} ${isDragging ? 'dragging' : ''}`}
      ref={dropZoneRef}
      onDragEnter={handleDragEnter}
      onDragLeave={handleDragLeave}
      onDragOver={handleDragOver}
      onDrop={handleDrop}
    >
      {/* Drop zone overlay */}
      {isDragging && (
        <div className="drop-overlay">
          <div className="drop-content">
            <PaperclipIcon />
            {modelsReady ? (
              <>
                <span>Drop files to attach</span>
                <span className="drop-hint">PDF, DOCX, images, spreadsheets</span>
              </>
            ) : (
              <>
                <span>File processing initializing...</span>
                <span className="drop-hint">Please wait a moment</span>
              </>
            )}
          </div>
        </div>
      )}

      {/* Header */}
      <header className="chat-header">
        <div className="chat-title-section">
          <h2 className="chat-title">{conversationTitle}</h2>
        </div>

        <div className="header-actions">
          <div className="provider-badge">
            <span>Claude</span>
          </div>

          <div className="privacy-toggle">
            <span className="toggle-label">Privacy</span>
            <div
              className={`toggle-switch ${privacyMode ? 'active' : ''}`}
              onClick={onPrivacyToggle}
            >
              <div className="toggle-knob"></div>
            </div>
          </div>

          <div className="status-badge">
            <span className="status-dot"></span>
            Protected
          </div>
        </div>
      </header>

      {/* Messages */}
      <div className="chat-messages" ref={messagesContainerRef}>
        {messages.length === 0 && !isProcessing && (
          <div className="empty-state">
            <div className="greeting-icon">
              <ShieldIcon />
            </div>
            <div className="greeting-text">{greeting}</div>
            <div className="greeting-subtext">
              Your PHI is automatically detected and protected before leaving your device.
            </div>
          </div>
        )}

        {messages.map((message, messageIndex) => (
          <div key={message.id} className={`message ${message.role} ${message.isPending ? 'pending' : ''}`}>
            {/* File attachments badges */}
            {message.files && message.files.length > 0 && (
              <div className="message-files">
                {message.files.map((file, idx) => (
                  <div 
                    key={idx} 
                    className={`message-file-badge ${file.hasRedactedImage ? 'has-image' : ''}`}
                    onClick={() => {
                      if (file.hasRedactedImage && file.jobId) {
                        setPreviewFile({ 
                          jobId: file.jobId, 
                          filename: file.name, 
                          phiCount: file.phiCount 
                        });
                      }
                    }}
                    title={file.hasRedactedImage ? 'Click to preview redacted image' : undefined}
                  >
                    <span className="file-icon">📄</span>
                    <span className="file-name">{file.name}</span>
                    {file.pages && file.pages > 1 && (
                      <span className="file-pages">{file.pages} pages</span>
                    )}
                    {file.phiCount > 0 && (
                      <span className="file-phi">🛡️ {file.phiCount}</span>
                    )}
                    {file.hasRedactedImage && (
                      <span className="preview-hint">👁️</span>
                    )}
                  </div>
                ))}
              </div>
            )}
            <div className="message-content">
              {renderContent(message)}
            </div>
            {/* Pending indicator for user messages while processing */}
            {message.isPending && (
              <div className="message-pending">
                <ShieldIcon className="pending-icon" />
                {messageIndex === 0 && <span>Initializing secure conversation...</span>}
              </div>
            )}
            {!message.isPending && (
              <div className="message-meta">
                {message.timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                {message.role === 'user' && message.spans && message.spans.length > 0 && (
                  <> · {message.spans.length} entit{message.spans.length === 1 ? 'y' : 'ies'} redacted</>
                )}
                {message.role === 'assistant' && (
                  <> · {PROVIDER_NAME}</>
                )}
                <button 
                  className={`copy-btn ${copiedId === message.id ? 'copied' : ''}`}
                  onClick={() => copyToClipboard(message)}
                  title="Copy to clipboard"
                >
                  {copiedId === message.id ? <CheckIcon /> : <CopyIcon />}
                </button>
              </div>
            )}
          </div>
        ))}

        <div ref={messagesEndRef} />
      </div>

      {/* Scroll to bottom button */}
      <button 
        className={`scroll-to-bottom ${showScrollButton ? 'visible' : ''}`}
        onClick={scrollToBottom}
        title="Scroll to bottom"
      >
        <ArrowDownIcon />
      </button>

      {/* Input */}
      <div className="chat-input-area">
        {/* File attachments */}
        {attachments.length > 0 && (
          <div className="attachments-area">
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
          <div className="input-wrapper">
            {/* Hidden file input */}
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".pdf,.docx,.doc,.xlsx,.xls,.csv,.txt,.rtf,.jpg,.jpeg,.png,.tiff,.tif,.heic,.gif,.bmp,.webp"
              onChange={handleFileInputChange}
              style={{ display: 'none' }}
            />
            
            {/* Attachment button */}
            <button
              type="button"
              className="attach-btn"
              onClick={() => fileInputRef.current?.click()}
              title={canUpload ? "Attach file (PDF, DOCX, images)" : "File processing initializing..."}
              disabled={!canUpload}
            >
              <PaperclipIcon />
            </button>

            <textarea
              ref={textareaRef}
              className="chat-input"
              placeholder="Enter clinical notes or ask a question..."
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={isProcessing}
            />
            <button
              type="submit"
              className="send-btn"
              disabled={
                // Disable if any attachments are still processing
                attachments.some(a => !['complete', 'failed'].includes(a.status)) ||
                // Disable if no content to send
                (!input.trim() && attachments.filter(a => a.status === 'complete').length === 0) ||
                // Disable if already processing a message
                isProcessing
              }
            >
              <svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor">
                <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/>
              </svg>
            </button>
          </div>
        </form>
        <div className="input-footer">
          <span className="provider">{PROVIDER_NAME}</span>
          <span className="sep">·</span>
          <span>PHI redacted locally</span>
          <span className="sep">·</span>
          <span>HIPAA compliant</span>
          {attachments.length > 0 && (
            <>
              <span className="sep">·</span>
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
    </main>
  );
}
