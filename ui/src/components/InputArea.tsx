import { useState, useRef, useEffect, useCallback } from 'react';
import { Paperclip, Send, Loader2 } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { uploadFile, UploadResultResponse, FileInfo } from '@/api';
import FileChip, { FileAttachment } from './FileChip';
import { cn } from '@/lib/utils';

const ALLOWED_EXTENSIONS = [
  '.pdf', '.docx', '.doc', '.xlsx', '.xls', '.csv', '.txt', '.rtf',
  '.jpg', '.jpeg', '.png', '.tiff', '.tif', '.heic', '.gif', '.bmp', '.webp'
];

interface InputAreaProps {
  onSubmit: (text: string, fileIds: string[], fileInfos: FileInfo[]) => void;
  modelsReady: boolean;
  isProcessing: boolean;
  conversationId: string | null;
  selectedProvider: string;
}

export default function InputArea({
  onSubmit,
  modelsReady,
  isProcessing,
  conversationId,
  selectedProvider,
}: InputAreaProps) {
  const [input, setInput] = useState('');
  const [attachments, setAttachments] = useState<FileAttachment[]>([]);
  const [isDragging, setIsDragging] = useState(false);
  
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const dropZoneRef = useRef<HTMLDivElement>(null);

  const canUpload = modelsReady && !isProcessing;

  // Auto-grow textarea
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = textareaRef.current.scrollHeight + 'px';
    }
  }, [input]);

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

  // Drag and drop handlers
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

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  }

  function handleSubmit() {
    const completedFiles = attachments.filter(a => a.status === 'complete' && a.result && a.jobId);
    const hasFiles = completedFiles.length > 0;
    const hasText = input.trim().length > 0;
    
    if ((!hasText && !hasFiles) || isProcessing) return;

    const fileInfos: FileInfo[] = completedFiles.map(attachment => ({
      name: attachment.file.name,
      size: attachment.file.size,
      pages: attachment.result?.pages,
      phiCount: attachment.result?.spans?.length || 0,
      jobId: attachment.jobId,
      hasRedactedImage: attachment.result?.has_redacted_image,
    }));
    
    const fileIds = completedFiles.map(a => a.jobId!);
    
    onSubmit(input.trim(), fileIds, fileInfos);
    setInput('');
    setAttachments([]);
  }

  function getProviderName(provider: string): string {
    switch (provider) {
      case 'anthropic': return 'Claude';
      case 'openai': return 'OpenAI';
      default: return provider;
    }
  }

  const canSubmit = 
    !attachments.some(a => !['complete', 'failed'].includes(a.status)) &&
    (input.trim() || attachments.filter(a => a.status === 'complete').length > 0) &&
    !isProcessing;

  return (
    <div 
      ref={dropZoneRef}
      className={cn(
        "px-6 py-4 border-t border-zinc-800",
        isDragging && "bg-zinc-800/50"
      )}
      onDragEnter={handleDragEnter}
      onDragLeave={handleDragLeave}
      onDragOver={handleDragOver}
      onDrop={handleDrop}
    >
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
            />
          ))}
        </div>
      )}

      {/* Input form */}
      <div className="flex items-end gap-2 bg-zinc-900 rounded-xl border border-zinc-800 p-2">
        {/* Hidden file input */}
        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept={ALLOWED_EXTENSIONS.join(',')}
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
          type="button"
          size="icon"
          disabled={!canSubmit}
          onClick={handleSubmit}
          className="bg-zinc-100 text-zinc-900 hover:bg-zinc-200 disabled:opacity-50 shrink-0"
        >
          {isProcessing ? (
            <Loader2 className="w-4 h-4 animate-spin" />
          ) : (
            <Send className="w-4 h-4" />
          )}
        </Button>
      </div>

      {/* Footer */}
      <div className="flex items-center gap-2 mt-2 text-xs text-zinc-600">
        {!modelsReady ? (
          <span className="text-amber-500 flex items-center gap-1.5">
            <span className="w-1.5 h-1.5 bg-amber-500 rounded-full animate-pulse" />
            Loading detection models... This may take 10-30 seconds.
          </span>
        ) : (
          <>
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
          </>
        )}
      </div>

      {/* Drag overlay */}
      {isDragging && (
        <div className="absolute inset-0 bg-zinc-900/80 border-2 border-dashed border-amber-500 rounded-xl flex items-center justify-center pointer-events-none">
          <div className="text-center">
            <Paperclip className="w-8 h-8 text-amber-500 mx-auto mb-2" />
            <p className="text-amber-500 font-medium">Drop files here</p>
          </div>
        </div>
      )}
    </div>
  );
}
