import { useState } from 'react';
import { getUploadStatus, getUploadResult, getRedactedImageUrl, UploadResultResponse } from '../api';
import { usePollingEffect } from '../hooks/usePollingEffect';
import { ImagePreviewModal } from './ImagePreviewModal';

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

// Eye icon for preview
function EyeIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/>
      <circle cx="12" cy="12" r="3"/>
    </svg>
  );
}

// Status indicator
function StatusIndicator({ status }: { status: string }) {
  const statusConfig: Record<string, { color: string; label: string }> = {
    uploading: { color: 'var(--caramel-400)', label: 'Uploading' },
    queued: { color: 'var(--caramel-400)', label: 'Queued' },
    loading_models: { color: 'var(--caramel-400)', label: 'Loading models' },
    processing: { color: 'var(--caramel-500)', label: 'Processing' },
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
  status: 'pending' | 'uploading' | 'queued' | 'loading_models' | 'processing' | 'extracting' | 'ocr' | 'detecting' | 'complete' | 'failed';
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
  const { id, jobId, status, file, progress, error, result } = attachment;
  const [showPreview, setShowPreview] = useState(false);
  
  // Should we be polling?
  const shouldPoll = !!jobId && !['complete', 'failed'].includes(status);

  // Poll for status updates using our async-safe hook
  usePollingEffect(
    async () => {
      const statusResponse = await getUploadStatus(jobId!);
      
      // Update parent with new status
      onStatusUpdate(id, statusResponse.status, statusResponse.progress || 0, statusResponse.error || undefined);
      
      if (statusResponse.status === 'complete') {
        const resultResponse = await getUploadResult(jobId!);
        onComplete(id, resultResponse);
        return false; // Stop polling
      }
      
      if (statusResponse.status === 'failed') {
        return false; // Stop polling
      }
      
      return true; // Continue polling
    },
    { interval: 500, enabled: shouldPoll }
  );

  const phiCount = result?.spans?.length || 0;
  const isProcessing = !['complete', 'failed', 'pending'].includes(status);
  const hasRedactedImage = status === 'complete' && result?.has_redacted_image && jobId;

  // Format file size
  const formatSize = (bytes: number) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  return (
    <>
      <div className={`file-chip ${status} ${isProcessing ? 'processing' : ''}`}>
        {/* Show thumbnail preview if redacted image available */}
        {hasRedactedImage ? (
          <img 
            src={getRedactedImageUrl(jobId!)} 
            alt="Redacted preview"
            className="file-chip-thumbnail"
            style={{ width: '48px', height: '48px', maxWidth: '48px', maxHeight: '48px', objectFit: 'cover', flexShrink: 0 }}
            onClick={() => setShowPreview(true)}
            title="Click to preview redacted image"
          />
        ) : (
          <FileIcon type={file.type} />
        )}
        
        <div className="file-info">
          <span className="file-name" title={file.name}>
            {file.name.length > 25 
              ? file.name.slice(0, 22) + '...' 
              : file.name}
          </span>
          <span className="file-meta">
            {formatSize(file.size)}
            {result?.pages && result.pages > 1 && (
              <> · {result.pages} pages</>
            )}
          </span>
        </div>

        <div className="file-status-area">
          {isProcessing && (
            <div className="progress-bar">
              <div 
                className="progress-fill" 
                style={{ width: `${progress * 100}%` }}
              />
            </div>
          )}
          
          <StatusIndicator status={status} />
          
          {status === 'complete' && phiCount > 0 && (
            <span className="phi-badge" title={`${phiCount} PHI entities detected`}>
              🛡️ {phiCount}
            </span>
          )}

          {hasRedactedImage && (
            <button
              className="file-preview-btn"
              onClick={() => setShowPreview(true)}
              title="Preview redacted image"
            >
              <EyeIcon />
              <span>Preview</span>
            </button>
          )}

          {error && (
            <span className="error-text" title={error}>
              {error.slice(0, 30)}
            </span>
          )}
        </div>

        <button 
          className="remove-btn" 
          onClick={() => onRemove(id)}
          title="Remove file"
          disabled={isProcessing}
        >
          <CloseIcon />
        </button>
      </div>
      
      {/* Image Preview Modal */}
      {showPreview && hasRedactedImage && (
        <ImagePreviewModal
          jobId={jobId!}
          filename={file.name}
          phiCount={phiCount}
          onClose={() => setShowPreview(false)}
        />
      )}
    </>
  );
}
