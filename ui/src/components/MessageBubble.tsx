import { useState } from 'react';
import { Copy, Check, Loader2, Eye } from 'lucide-react';
import { Badge } from '@/components/ui/badge';
import { Message } from '@/api';
import { ImagePreviewModal } from './ImagePreviewModal';
import { cn } from '@/lib/utils';

interface MessageBubbleProps {
  message: Message;
  privacyMode: boolean;
  selectedProvider: string;
}

function getProviderName(provider: string): string {
  switch (provider) {
    case 'anthropic': return 'Claude';
    case 'openai': return 'OpenAI';
    default: return provider;
  }
}

export default function MessageBubble({ message, privacyMode, selectedProvider }: MessageBubbleProps) {
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [previewFile, setPreviewFile] = useState<{ jobId: string; filename: string; phiCount: number } | null>(null);

  function copyToClipboard() {
    const text = privacyMode ? message.redacted_content || message.content : message.content;
    navigator.clipboard.writeText(text);
    setCopiedId(message.id);
    setTimeout(() => setCopiedId(null), 2000);
  }

  function renderContent() {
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
      
      const parts: React.ReactNode[] = [];
      let lastEnd = 0;
      
      sortedSpans.forEach((span, idx) => {
        // Add text before this span
        if (span.start > lastEnd) {
          parts.push(
            <span key={`text-${idx}`} className="whitespace-pre-wrap">
              {sourceContent.slice(lastEnd, span.start)}
            </span>
          );
        }
        
        // Add the token (highlighted)
        parts.push(
          <span
            key={`token-${idx}`}
            className="inline-flex items-center px-1.5 py-0.5 mx-0.5 bg-zinc-950 text-zinc-400 rounded text-xs font-mono"
            title={`${span.entity_type} (${(span.confidence * 100).toFixed(0)}%)`}
          >
            {span.token || sourceContent.slice(span.start, span.end)}
          </span>
        );
        
        lastEnd = span.end;
      });
      
      // Add remaining text
      if (lastEnd < sourceContent.length) {
        parts.push(
          <span key="text-end" className="whitespace-pre-wrap">
            {sourceContent.slice(lastEnd)}
          </span>
        );
      }
      
      return <>{parts}</>;
    } else {
      // Privacy OFF - show original content with PHI highlighted
      const content = message.content;
      
      if (!message.spans || message.spans.length === 0) {
        return <span className="whitespace-pre-wrap">{content}</span>;
      }
      
      // For highlighting original PHI, we need original positions
      // This is trickier - for now just show the content
      // TODO: Map tokens back to original positions for highlighting
      return <span className="whitespace-pre-wrap">{content}</span>;
    }
  }

  return (
    <>
      <div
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
            {renderContent()}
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
                onClick={copyToClipboard}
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

      {/* Image Preview Modal */}
      {previewFile && (
        <ImagePreviewModal
          jobId={previewFile.jobId}
          filename={previewFile.filename}
          phiCount={previewFile.phiCount}
          onClose={() => setPreviewFile(null)}
        />
      )}
    </>
  );
}
