import { useEffect, useCallback, useState } from 'react';
import { createPortal } from 'react-dom';
import { X, Download, ZoomIn, ZoomOut, RotateCw } from 'lucide-react';
import { getRedactedImageUrl } from '../api';

// API base for constructing PDF URL
const API_BASE = '/api';

export interface ImagePreviewModalProps {
  jobId: string;
  filename: string;
  phiCount?: number;
  onClose: () => void;
  isPdf?: boolean;
  hasRedactedImage?: boolean;
}

export function ImagePreviewModal({ 
  jobId, 
  filename, 
  phiCount, 
  onClose, 
  isPdf = false,
  hasRedactedImage = true,
}: ImagePreviewModalProps) {
  const imageUrl = getRedactedImageUrl(jobId);
  const pdfUrl = `${API_BASE}/uploads/${jobId}/pdf`;
  const [zoom, setZoom] = useState(1);
  const [rotation, setRotation] = useState(0);
  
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
    link.href = isPdf ? pdfUrl : imageUrl;
    link.download = `redacted_${filename}`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };
  
  // Zoom controls
  const handleZoomIn = () => setZoom(prev => Math.min(prev + 0.25, 3));
  const handleZoomOut = () => setZoom(prev => Math.max(prev - 0.25, 0.5));
  const handleRotate = () => setRotation(prev => (prev + 90) % 360);
  
  return createPortal(
    <div 
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/90 p-4"
      onClick={handleBackdropClick}
      style={{ animation: 'fadeIn 150ms ease-out' }}
    >
      <div 
        className="flex flex-col bg-zinc-900 rounded-xl max-w-[90vw] max-h-[90vh] shadow-2xl border border-zinc-700 w-full"
        style={{ animation: 'scaleIn 150ms ease-out' }}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-4 py-3 border-b border-zinc-700 gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <span className="font-medium text-white truncate">{filename}</span>
            {phiCount !== undefined && phiCount > 0 && (
              <span className="inline-flex items-center gap-1 px-2.5 py-1 bg-emerald-500/20 text-emerald-400 rounded-full text-xs font-medium whitespace-nowrap">
                🛡️ {phiCount} region{phiCount !== 1 ? 's' : ''} redacted
              </span>
            )}
          </div>
          
          <div className="flex items-center gap-2 shrink-0">
            {/* Zoom/rotate controls for images */}
            {!isPdf && hasRedactedImage && (
              <>
                <button
                  onClick={handleZoomOut}
                  className="p-1.5 text-zinc-400 hover:text-white hover:bg-zinc-700 rounded transition-colors"
                  title="Zoom out"
                >
                  <ZoomOut className="w-4 h-4" />
                </button>
                <span className="text-xs text-zinc-500 w-12 text-center">{Math.round(zoom * 100)}%</span>
                <button
                  onClick={handleZoomIn}
                  className="p-1.5 text-zinc-400 hover:text-white hover:bg-zinc-700 rounded transition-colors"
                  title="Zoom in"
                >
                  <ZoomIn className="w-4 h-4" />
                </button>
                <button
                  onClick={handleRotate}
                  className="p-1.5 text-zinc-400 hover:text-white hover:bg-zinc-700 rounded transition-colors"
                  title="Rotate"
                >
                  <RotateCw className="w-4 h-4" />
                </button>
                <div className="w-px h-6 bg-zinc-700 mx-1" />
              </>
            )}
            
            <button 
              onClick={handleDownload}
              className="inline-flex items-center gap-2 px-3 py-1.5 bg-amber-600 hover:bg-amber-500 text-white rounded-lg text-sm font-medium transition-colors"
              title="Download redacted file"
            >
              <Download className="w-4 h-4" />
              <span>Download</span>
            </button>
            <button 
              onClick={onClose}
              className="flex items-center justify-center w-9 h-9 text-zinc-400 hover:text-white hover:bg-zinc-700 rounded-lg transition-colors"
              title="Close (Esc)"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        </div>
        
        {/* Content */}
        <div className="flex-1 overflow-auto p-4 flex items-center justify-center bg-zinc-950 min-h-[400px]">
          {isPdf ? (
            /* PDF Embed */
            <iframe
              src={`${pdfUrl}#toolbar=0&navpanes=0`}
              className="w-full h-[calc(90vh-180px)] rounded-lg border border-zinc-800"
              title={`Preview: ${filename}`}
            />
          ) : hasRedactedImage ? (
            /* Image Preview */
            <img 
              src={imageUrl} 
              alt={`Redacted ${filename}`}
              className="max-w-full max-h-[calc(90vh-180px)] object-contain rounded-lg shadow-lg transition-transform duration-200"
              style={{ 
                transform: `scale(${zoom}) rotate(${rotation}deg)`,
              }}
            />
          ) : (
            /* No preview available */
            <div className="text-center text-zinc-500">
              <p className="text-lg mb-2">Preview not available</p>
              <p className="text-sm">Download the file to view its contents</p>
            </div>
          )}
        </div>
        
        {/* Footer */}
        <div className="px-4 py-2.5 border-t border-zinc-700 text-center">
          <span className="text-sm text-emerald-400 font-medium">
            ✓ {isPdf ? 'Text redacted' : 'Faces blurred · PHI redacted'} · Safe to share
          </span>
        </div>
      </div>
    </div>,
    document.body
  );
}

export default ImagePreviewModal;
