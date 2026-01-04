import { useState } from 'react';
import { X, Eye, FileText, Image, FileSpreadsheet, File, Download } from 'lucide-react';
import { getUploadStatus, getUploadResult, getRedactedImageUrl, UploadResultResponse } from '../api';
import { usePollingEffect } from '../hooks/usePollingEffect';
import { ImagePreviewModal } from './ImagePreviewModal';
import { cn } from '@/lib/utils';

// File type icons using Lucide
function FileIcon({ type }: { type: string }) {
  const iconClass = "w-5 h-5 text-zinc-400";
  
  if (type.startsWith('image/')) {
    return <Image className={iconClass} />;
  }
  if (type === 'application/pdf') {
    return <FileText className={cn(iconClass, "text-red-400")} />;
  }
  if (type.includes('spreadsheet') || type.includes('excel')) {
    return <FileSpreadsheet className={cn(iconClass, "text-green-400")} />;
  }
  if (type.includes('word') || type.includes('document')) {
    return <FileText className={cn(iconClass, "text-blue-400")} />;
  }
  return <File className={iconClass} />;
}

// Status config with Tailwind colors
const STATUS_CONFIG: Record<string, { colorClass: string; label: string }> = {
  pending: { colorClass: 'text-zinc-400', label: 'Pending' },
  uploading: { colorClass: 'text-amber-400', label: 'Uploading' },
  queued: { colorClass: 'text-amber-400', label: 'Queued' },
  loading_models: { colorClass: 'text-amber-400', label: 'Loading models' },
  processing: { colorClass: 'text-amber-500', label: 'Processing' },
  extracting: { colorClass: 'text-amber-500', label: 'Extracting' },
  ocr: { colorClass: 'text-amber-500', label: 'OCR' },
  detecting: { colorClass: 'text-amber-600', label: 'Detecting PHI' },
  complete: { colorClass: 'text-emerald-400', label: 'Ready' },
  failed: { colorClass: 'text-red-400', label: 'Failed' },
};

// File types that can be previewed
const PREVIEWABLE_TYPES = [
  'image/jpeg',
  'image/png',
  'image/gif',
  'image/webp',
  'application/pdf',
];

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
  privacyMode?: boolean;
}

export default function FileChip({ attachment, onRemove, onStatusUpdate, onComplete }: FileChipProps) {
  const { id, jobId, status, file, progress, error, result } = attachment;
  const [showPreview, setShowPreview] = useState(false);
  const [imageError, setImageError] = useState(false);
  
  // Should we be polling?
  const shouldPoll = !!jobId && !['complete', 'failed'].includes(status);

  // Poll for status updates
  usePollingEffect(
    async () => {
      const statusResponse = await getUploadStatus(jobId!);
      onStatusUpdate(id, statusResponse.status, statusResponse.progress || 0, statusResponse.error || undefined);
      
      if (statusResponse.status === 'complete') {
        const resultResponse = await getUploadResult(jobId!);
        onComplete(id, resultResponse);
        return false;
      }
      
      if (statusResponse.status === 'failed') {
        return false;
      }
      
      return true;
    },
    { interval: 500, enabled: shouldPoll }
  );

  const phiCount = result?.spans?.length || 0;
  const isProcessing = !['complete', 'failed', 'pending'].includes(status);
  const isImage = file.type.startsWith('image/');
  const isPdf = file.type === 'application/pdf';
  const hasRedactedImage = status === 'complete' && result?.has_redacted_image && jobId && !imageError;
  const canPreview = status === 'complete' && PREVIEWABLE_TYPES.includes(file.type) && jobId;
  const statusInfo = STATUS_CONFIG[status] || STATUS_CONFIG.pending;

  const formatSize = (bytes: number) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  return (
    <>
      <div 
        className={cn(
          "flex items-center gap-3 px-3 py-2 rounded-lg border transition-colors",
          "bg-zinc-800/50 border-zinc-700",
          status === 'complete' && "border-emerald-500/50 bg-emerald-500/10",
          status === 'failed' && "border-red-500/50 bg-red-500/10",
          isProcessing && "border-amber-500/30"
        )}
      >
        {/* Thumbnail or icon */}
        {hasRedactedImage ? (
          <img 
            src={getRedactedImageUrl(jobId!)} 
            alt="Preview"
            className="w-10 h-10 rounded object-cover cursor-pointer hover:ring-2 hover:ring-amber-500 transition-all shrink-0"
            onClick={() => setShowPreview(true)}
            onError={() => setImageError(true)}
            title="Click to preview"
          />
        ) : (
          <div className="w-10 h-10 rounded bg-zinc-700/50 flex items-center justify-center shrink-0">
            <FileIcon type={file.type} />
          </div>
        )}
        
        {/* File info */}
        <div className="flex flex-col min-w-0 flex-1">
          <span className="text-sm font-medium text-zinc-200 truncate" title={file.name}>
            {file.name}
          </span>
          <span className="text-xs text-zinc-500">
            {formatSize(file.size)}
            {result?.pages && result.pages > 1 && ` · ${result.pages} pages`}
          </span>
        </div>

        {/* Status area */}
        <div className="flex items-center gap-2 shrink-0">
          {/* Progress bar */}
          {isProcessing && (
            <div className="w-12 h-1 bg-zinc-700 rounded-full overflow-hidden">
              <div 
                className="h-full bg-amber-500 transition-all duration-200"
                style={{ width: `${progress * 100}%` }}
              />
            </div>
          )}
          
          {/* Status text */}
          <span className={cn("text-xs font-medium", statusInfo.colorClass)}>
            {status === 'complete' ? '✓' : status === 'failed' ? '✗' : '●'} {statusInfo.label}
          </span>
          
          {/* PHI badge */}
          {status === 'complete' && phiCount > 0 && (
            <span 
              className="inline-flex items-center gap-1 px-1.5 py-0.5 bg-zinc-900 text-zinc-300 rounded text-xs"
              title={`${phiCount} PHI entities detected`}
            >
              🛡️ {phiCount}
            </span>
          )}

          {/* Preview button */}
          {canPreview && (
            <button
              onClick={() => setShowPreview(true)}
              className="inline-flex items-center gap-1 px-2 py-1 text-xs text-zinc-400 hover:text-white hover:bg-zinc-700 rounded transition-colors"
              title={`Preview ${isPdf ? 'PDF' : 'image'}`}
            >
              <Eye className="w-3 h-3" />
              <span>Preview</span>
            </button>
          )}

          {/* Error text */}
          {error && (
            <span className="text-xs text-red-400 truncate max-w-[100px]" title={error}>
              {error}
            </span>
          )}
        </div>

        {/* Remove button */}
        <button 
          onClick={() => onRemove(id)}
          disabled={isProcessing}
          className={cn(
            "p-1 rounded text-zinc-500 hover:text-zinc-200 hover:bg-zinc-700 transition-colors",
            isProcessing && "opacity-50 cursor-not-allowed"
          )}
          title="Remove file"
        >
          <X className="w-4 h-4" />
        </button>
      </div>
      
      {/* Image/PDF Preview Modal */}
      {showPreview && canPreview && (
        <ImagePreviewModal
          jobId={jobId!}
          filename={file.name}
          phiCount={phiCount}
          onClose={() => setShowPreview(false)}
          isPdf={isPdf}
          hasRedactedImage={hasRedactedImage}
        />
      )}
    </>
  );
}
