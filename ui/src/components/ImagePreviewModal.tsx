import { useEffect, useCallback } from 'react';
import { createPortal } from 'react-dom';
import { X, Download } from 'lucide-react';
import { getRedactedImageUrl } from '../api';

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
  
  return createPortal(
    <div 
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/90 p-4"
      onClick={handleBackdropClick}
      style={{ animation: 'fadeIn 150ms ease-out' }}
    >
      <div 
        className="flex flex-col bg-zinc-900 rounded-xl max-w-[90vw] max-h-[90vh] shadow-2xl border border-zinc-700"
        style={{ animation: 'scaleIn 150ms ease-out' }}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-4 py-3 border-b border-zinc-700 gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <span className="font-medium text-zinc-100 truncate">{filename}</span>
            {phiCount !== undefined && phiCount > 0 && (
              <span className="inline-flex items-center gap-1 px-2.5 py-1 bg-emerald-500/20 text-emerald-400 rounded-full text-xs font-medium whitespace-nowrap">
                🛡️ {phiCount} region{phiCount !== 1 ? 's' : ''} redacted
              </span>
            )}
          </div>
          
          <div className="flex items-center gap-2 shrink-0">
            <button 
              onClick={handleDownload}
              className="inline-flex items-center gap-2 px-3 py-1.5 bg-amber-600 hover:bg-amber-500 text-white rounded-lg text-sm font-medium transition-colors"
              title="Download redacted image"
            >
              <Download className="w-4 h-4" />
              <span>Download</span>
            </button>
            <button 
              onClick={onClose}
              className="flex items-center justify-center w-9 h-9 text-zinc-400 hover:text-zinc-100 hover:bg-zinc-700 rounded-lg transition-colors"
              title="Close (Esc)"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        </div>
        
        {/* Image content */}
        <div className="flex-1 overflow-auto p-4 flex items-center justify-center bg-zinc-950 min-h-[200px]">
          <img 
            src={imageUrl} 
            alt={`Redacted ${filename}`}
            className="max-w-full max-h-[calc(90vh-140px)] object-contain rounded-lg shadow-lg"
          />
        </div>
        
        {/* Footer */}
        <div className="px-4 py-2.5 border-t border-zinc-700 text-center">
          <span className="text-sm text-emerald-400 font-medium">
            ✓ Faces blurred · PHI redacted · Safe to share
          </span>
        </div>
      </div>
    </div>,
    document.body
  );
}

export default ImagePreviewModal;
