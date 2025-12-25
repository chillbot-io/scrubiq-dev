import { useState, useEffect } from 'react';
import { UploadStatusResponse, UploadResultResponse, getUploadStatus, getUploadResult, SpanInfo } from '../api';

// File type icons
function FileIcon({ type }: { type: string }) {
  const iconMap: Record<string, string> = {
    'application/pdf': '📄',
    'image/': '🖼️',
    'application/vnd.openxmlformats-officedocument.wordprocessingml.document': '📝',
    'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': '📊',
    'text/': '📃',
  };

  for (const [prefix, icon] of Object.entries(iconMap)) {
    if (type.startsWith(prefix)) return <span className="file-icon">{icon}</span>;
  }
  return <span className="file-icon">📎</span>;
}

// Close/remove icon
function CloseIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <line x1="18" y1="6" x2="6" y2="18"/>
      <line x1="6" y1="6" x2="18" y2="18"/>
    </svg>
  );
}

// Status indicator
function StatusIndicator({ status }: { status: string }) {
  const statusConfig: Record<string, { color: string; label: string }> = {
    uploading: { color: 'var(--caramel-400)', label: 'Uploading' },
    queued: { color: 'var(--caramel-400)', label: 'Queued' },
    extracting: { color: 'var(--caramel-500)', label: 'Extracting' },
    ocr: { color: 'var(--caramel-500)', label: 'OCR' },
    detecting: { color: 'var(--caramel-600)', label: 'Detecting PHI' },
    complete: { color: 'var(--success)', label: 'Ready' },
    failed: { color: 'var(--error)', label: 'Failed' },
  };

  const config = statusConfig[status] || { color: 'var(--caramel-400)', label: status };

  return (
    <span className="file-status" style={{ color: config.color }}>
      {status === 'complete' ? '✓' : status === 'failed' ? '✗' : '●'} {config.label}
    </span>
  );
}

export interface FileAttachment {
  id: string;
  file: File;
  jobId?: string;
  status: 'pending' | 'uploading' | 'queued' | 'extracting' | 'ocr' | 'detecting' | 'complete' | 'failed';
  progress: number;
  error?: string;
  result?: UploadResultResponse;
}

interface FileChipProps {
  attachment: FileAttachment;
  onRemove: (id: string) => void;
  onStatusUpdate: (id: string, status: FileAttachment['status'], progress: number, error?: string) => void;
  onComplete: (id: string, result: UploadResultResponse) => void;
  privacyMode: boolean;
}

export default function FileChip({ attachment, onRemove, onStatusUpdate, onComplete, privacyMode: _privacyMode }: FileChipProps) {
  const [polling, setPolling] = useState(false);

  // Poll for status updates
  useEffect(() => {
    if (!attachment.jobId) return;
    if (attachment.status === 'complete' || attachment.status === 'failed') return;
    if (polling) return;

    setPolling(true);

    const pollInterval = setInterval(async () => {
      try {
        const status = await getUploadStatus(attachment.jobId!);
        
        // Update status and progress
        const progress = status.progress || 0;
        onStatusUpdate(attachment.id, status.status, progress, status.error || undefined);
        
        if (status.status === 'complete') {
          clearInterval(pollInterval);
          setPolling(false);
          
          // Fetch full result
          const result = await getUploadResult(attachment.jobId!);
          onComplete(attachment.id, result);
        } else if (status.status === 'failed') {
          clearInterval(pollInterval);
          setPolling(false);
        }
      } catch (err) {
        console.error('Poll failed:', err);
      }
    }, 500); // Poll every 500ms

    return () => {
      clearInterval(pollInterval);
      setPolling(false);
    };
  }, [attachment.jobId, attachment.status, attachment.id, onComplete, onStatusUpdate, polling]);

  const phiCount = attachment.result?.spans?.length || 0;
  const isProcessing = !['complete', 'failed', 'pending'].includes(attachment.status);

  // Format file size
  const formatSize = (bytes: number) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  return (
    <div className={`file-chip ${attachment.status} ${isProcessing ? 'processing' : ''}`}>
      <FileIcon type={attachment.file.type} />
      
      <div className="file-info">
        <span className="file-name" title={attachment.file.name}>
          {attachment.file.name.length > 25 
            ? attachment.file.name.slice(0, 22) + '...' 
            : attachment.file.name}
        </span>
        <span className="file-meta">
          {formatSize(attachment.file.size)}
          {attachment.result?.pages && attachment.result.pages > 1 && (
            <> · {attachment.result.pages} pages</>
          )}
        </span>
      </div>

      <div className="file-status-area">
        {isProcessing && (
          <div className="progress-bar">
            <div 
              className="progress-fill" 
              style={{ width: `${attachment.progress * 100}%` }}
            />
          </div>
        )}
        
        <StatusIndicator status={attachment.status} />
        
        {attachment.status === 'complete' && phiCount > 0 && (
          <span className="phi-badge" title={`${phiCount} PHI entities detected`}>
            🛡️ {phiCount}
          </span>
        )}

        {attachment.error && (
          <span className="error-text" title={attachment.error}>
            {attachment.error.slice(0, 30)}
          </span>
        )}
      </div>

      <button 
        className="remove-btn" 
        onClick={() => onRemove(attachment.id)}
        title="Remove file"
        disabled={isProcessing}
      >
        <CloseIcon />
      </button>
    </div>
  );
}
