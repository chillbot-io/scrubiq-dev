import { useEffect, useCallback } from 'react';
import { createPortal } from 'react-dom';
import { getRedactedImageUrl } from '../api';

// Close icon
function CloseIcon() {
  return (
    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <line x1="18" y1="6" x2="6" y2="18"/>
      <line x1="6" y1="6" x2="18" y2="18"/>
    </svg>
  );
}

// Download icon
function DownloadIcon() {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
      <polyline points="7 10 12 15 17 10"/>
      <line x1="12" y1="15" x2="12" y2="3"/>
    </svg>
  );
}

export interface ImagePreviewModalProps {
  jobId: string;
  filename: string;
  phiCount?: number;
  onClose: () => void;
}

export function ImagePreviewModal({ jobId, filename, phiCount, onClose }: ImagePreviewModalProps) {
  const imageUrl = getRedactedImageUrl(jobId);
  
  // Handle escape key
  const handleKeyDown = useCallback((e: KeyboardEvent) => {
    if (e.key === 'Escape') {
      onClose();
    }
  }, [onClose]);
  
  useEffect(() => {
    document.addEventListener('keydown', handleKeyDown);
    // Prevent body scroll when modal is open
    document.body.style.overflow = 'hidden';
    
    return () => {
      document.removeEventListener('keydown', handleKeyDown);
      document.body.style.overflow = '';
    };
  }, [handleKeyDown]);
  
  // Handle backdrop click
  const handleBackdropClick = (e: React.MouseEvent) => {
    if (e.target === e.currentTarget) {
      onClose();
    }
  };
  
  // Handle download
  const handleDownload = () => {
    const link = document.createElement('a');
    link.href = imageUrl;
    link.download = `redacted_${filename}`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };
  
  // Use portal to render at document root, avoiding any transform/filter ancestors
  // that would break position: fixed
  return createPortal(
    <div className="image-preview-backdrop" onClick={handleBackdropClick}>
      <div className="image-preview-modal">
        <div className="image-preview-header">
          <div className="image-preview-title">
            <span className="image-preview-filename">{filename}</span>
            {phiCount !== undefined && phiCount > 0 && (
              <span className="image-preview-phi-badge">
                🛡️ {phiCount} region{phiCount !== 1 ? 's' : ''} redacted
              </span>
            )}
          </div>
          <div className="image-preview-actions">
            <button 
              className="image-preview-download-btn"
              onClick={handleDownload}
              title="Download redacted image"
            >
              <DownloadIcon />
              <span>Download</span>
            </button>
            <button 
              className="image-preview-close-btn"
              onClick={onClose}
              title="Close (Esc)"
            >
              <CloseIcon />
            </button>
          </div>
        </div>
        <div className="image-preview-content">
          <img 
            src={imageUrl} 
            alt={`Redacted ${filename}`}
            className="image-preview-image"
          />
        </div>
        <div className="image-preview-footer">
          <span className="image-preview-notice">
            ✓ Faces blurred · PHI redacted · Safe to share
          </span>
        </div>
      </div>
    </div>,
    document.body
  );
}
