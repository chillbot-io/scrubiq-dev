import { useState, useRef, useCallback, useEffect, KeyboardEvent } from 'react';
import { ChevronRight, ChevronLeft, Shield, Lock } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { ScrollArea } from '@/components/ui/scroll-area';
import { Badge } from '@/components/ui/badge';
import { SpanInfo } from '@/api';
import { cn } from '@/lib/utils';

interface RedactionPanelProps {
  collapsed: boolean;
  onToggle: () => void;
  spans: SpanInfo[];
  privacyMode: boolean;
}

const TYPE_LABELS: Record<string, string> = {
  NAME: 'Name',
  NAME_PATIENT: 'Patient',
  NAME_PROVIDER: 'Provider',
  NAME_RELATIVE: 'Relative',
  SSN: 'SSN',
  SSN_PARTIAL: 'SSN-4',
  DATE: 'Date',
  DATE_DOB: 'DOB',
  PHONE: 'Phone',
  FAX: 'Fax',
  EMAIL: 'Email',
  ADDRESS: 'Address',
  ZIP: 'ZIP',
  MRN: 'MRN',
  CREDIT_CARD: 'Card',
  NPI: 'NPI',
  DEA: 'DEA',
  MEDICARE_ID: 'Medicare',
  HEALTH_PLAN_ID: 'Health Plan',
  IP_ADDRESS: 'IP',
  AGE: 'Age',
};

function getTypeLabel(type: string): string {
  return TYPE_LABELS[type] || type.replace(/_/g, ' ').toLowerCase();
}

function getConfidenceColor(confidence: number): string {
  if (confidence >= 0.95) return 'bg-emerald-500';
  if (confidence >= 0.85) return 'bg-green-500';
  if (confidence >= 0.7) return 'bg-amber-500';
  return 'bg-orange-500';
}

export default function RedactionPanel({
  collapsed,
  onToggle,
  spans,
  privacyMode,
}: RedactionPanelProps) {
  // Keyboard navigation state
  const [focusedIndex, setFocusedIndex] = useState(-1);
  const listRef = useRef<HTMLDivElement>(null);
  const itemRefs = useRef<(HTMLDivElement | null)[]>([]);

  // Group spans by token to avoid duplicates
  const uniqueSpans = spans.reduce((acc, span) => {
    const key = span.token || `${span.entity_type}-${span.start}`;
    if (!acc.has(key)) {
      acc.set(key, span);
    }
    return acc;
  }, new Map<string, SpanInfo>());

  const spanList = Array.from(uniqueSpans.values());

  // Reset item refs when span list changes
  useEffect(() => {
    itemRefs.current = itemRefs.current.slice(0, spanList.length);
  }, [spanList.length]);

  // Scroll focused item into view
  useEffect(() => {
    if (focusedIndex >= 0 && itemRefs.current[focusedIndex]) {
      itemRefs.current[focusedIndex]?.scrollIntoView({
        behavior: 'smooth',
        block: 'nearest',
      });
    }
  }, [focusedIndex]);

  const handleKeyDown = useCallback((e: KeyboardEvent<HTMLDivElement>) => {
    if (spanList.length === 0) return;

    switch (e.key) {
      case 'ArrowDown':
      case 'j': // vim-style navigation
        e.preventDefault();
        setFocusedIndex(prev => Math.min(prev + 1, spanList.length - 1));
        break;
      case 'ArrowUp':
      case 'k': // vim-style navigation
        e.preventDefault();
        setFocusedIndex(prev => Math.max(prev - 1, 0));
        break;
      case 'Home':
        e.preventDefault();
        setFocusedIndex(0);
        break;
      case 'End':
        e.preventDefault();
        setFocusedIndex(spanList.length - 1);
        break;
      case 'Escape':
        e.preventDefault();
        setFocusedIndex(-1);
        listRef.current?.blur();
        break;
    }
  }, [spanList.length]);

  if (collapsed) {
    return (
      <div className="w-12 min-w-[48px] border-l border-zinc-800 bg-zinc-900/30 flex flex-col items-center py-4">
        <Button
          variant="ghost"
          size="icon"
          onClick={onToggle}
          className="text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800"
        >
          <ChevronLeft className="w-4 h-4" />
        </Button>
        {spanList.length > 0 && (
          <Badge variant="secondary" className="mt-4 bg-zinc-800 text-zinc-300">
            {spanList.length}
          </Badge>
        )}
      </div>
    );
  }

  return (
    <div className="w-72 min-w-[288px] max-w-[288px] border-l border-zinc-800 bg-zinc-900/30 flex flex-col overflow-hidden">
      {/* Header */}
      <div className="p-4 border-b border-zinc-800 flex items-center justify-between shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <h3 className="text-sm font-mono text-zinc-300 uppercase tracking-wider truncate">
            Redaction Index
          </h3>
          <Badge variant="secondary" className="bg-zinc-800 text-zinc-300 font-mono shrink-0">
            {spanList.length}
          </Badge>
        </div>
        <Button
          variant="ghost"
          size="icon"
          onClick={onToggle}
          className="text-zinc-500 hover:text-zinc-300 hover:bg-zinc-800 shrink-0"
        >
          <ChevronRight className="w-4 h-4" />
        </Button>
      </div>

      {/* Redaction list with keyboard navigation */}
      <ScrollArea className="flex-1 min-h-0">
        <div
          ref={listRef}
          className="p-3 space-y-2"
          role="listbox"
          aria-label="Detected PHI items"
          tabIndex={spanList.length > 0 ? 0 : -1}
          onKeyDown={handleKeyDown}
          onFocus={() => {
            if (focusedIndex === -1 && spanList.length > 0) {
              setFocusedIndex(0);
            }
          }}
        >
          {spanList.length === 0 ? (
            <div className="text-center py-8">
              <Shield className="w-8 h-8 text-zinc-700 mx-auto mb-3" strokeWidth={1.5} />
              <p className="text-sm text-zinc-600">No PHI detected yet</p>
            </div>
          ) : (
            spanList.map((span, idx) => (
              <div
                key={span.token || idx}
                ref={(el) => { itemRefs.current[idx] = el; }}
                role="option"
                aria-selected={focusedIndex === idx}
                tabIndex={-1}
                onClick={() => setFocusedIndex(idx)}
                className={cn(
                  "bg-zinc-800/50 rounded-lg p-3 border overflow-hidden cursor-pointer transition-all",
                  focusedIndex === idx
                    ? "border-emerald-500 ring-1 ring-emerald-500/50"
                    : "border-zinc-700/50 hover:border-zinc-600"
                )}
              >
                {/* Token and Type row */}
                <div className="flex items-center gap-2 mb-2 min-w-0">
                  <code className="text-sm font-mono text-emerald-400 truncate flex-1 min-w-0">
                    {span.token || `[${span.entity_type}]`}
                  </code>
                  <Badge
                    variant="outline"
                    className="text-xs font-mono border-zinc-600 text-zinc-400 shrink-0"
                  >
                    {getTypeLabel(span.entity_type)}
                  </Badge>
                </div>

                {/* Original value */}
                <div className="text-sm text-zinc-400 mb-2 font-mono truncate">
                  {privacyMode ? (
                    <span className="text-zinc-600">██████████</span>
                  ) : (
                    span.text || '(no text)'
                  )}
                </div>

                {/* Confidence bar */}
                <div className="flex items-center gap-2">
                  <div
                    className="h-1.5 bg-zinc-700 rounded-full overflow-hidden flex-1"
                    role="progressbar"
                    aria-valuenow={Math.round(span.confidence * 100)}
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-label={`${Math.round(span.confidence * 100)}% confidence`}
                  >
                    <div
                      className={cn('h-full rounded-full transition-all', getConfidenceColor(span.confidence))}
                      style={{ width: `${span.confidence * 100}%` }}
                    />
                  </div>
                  <span className="text-xs font-mono text-zinc-500 w-8 text-right shrink-0">
                    {(span.confidence * 100).toFixed(0)}%
                  </span>
                </div>
              </div>
            ))
          )}
        </div>
      </ScrollArea>

      {/* Footer */}
      <div className="p-4 border-t border-zinc-800 space-y-1 shrink-0">
        <div className="flex items-center gap-2 text-xs text-zinc-600">
          <Lock className="w-3 h-3 shrink-0" />
          <span className="truncate">AES-256-GCM encrypted</span>
        </div>
        <div className="flex items-center gap-2 text-xs text-zinc-600">
          <Shield className="w-3 h-3 shrink-0" />
          <span className="truncate">HIPAA Safe Harbor compliant</span>
        </div>
      </div>
    </div>
  );
}
