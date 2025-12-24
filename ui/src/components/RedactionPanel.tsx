import { SpanInfo } from '../api';

interface RedactionPanelProps {
  collapsed: boolean;
  onToggle: () => void;
  spans: SpanInfo[];
  privacyMode: boolean;
}

// Map entity types to friendly display names
const TYPE_LABELS: Record<string, string> = {
  NAME: 'Name',
  NAME_PATIENT: 'Patient Name',
  NAME_PROVIDER: 'Provider Name',
  NAME_RELATIVE: 'Relative Name',
  SSN: 'SSN',
  SSN_PARTIAL: 'SSN (Last 4)',
  DATE: 'Date',
  DATE_DOB: 'Date of Birth',
  PHONE: 'Phone',
  FAX: 'Fax',
  EMAIL: 'Email',
  ADDRESS: 'Address',
  ZIP: 'ZIP Code',
  MRN: 'MRN',
  CREDIT_CARD: 'Credit Card',
  NPI: 'NPI',
  DEA: 'DEA Number',
  MEDICARE_ID: 'Medicare ID',
  HEALTH_PLAN_ID: 'Health Plan ID',
  IP_ADDRESS: 'IP Address',
  AGE: 'Age',
};

function getTypeLabel(type: string): string {
  return TYPE_LABELS[type] || type.replace(/_/g, ' ');
}

export default function RedactionPanel({
  collapsed,
  onToggle,
  spans,
  privacyMode,
}: RedactionPanelProps) {
  // Group spans by token to avoid duplicates
  const uniqueSpans = spans.reduce((acc, span) => {
    const key = span.token || `${span.entity_type}-${span.start}`;
    if (!acc.has(key)) {
      acc.set(key, span);
    }
    return acc;
  }, new Map<string, SpanInfo>());

  const spanList = Array.from(uniqueSpans.values());

  return (
    <aside className={`redaction-panel ${collapsed ? 'collapsed' : ''}`}>
      <button className="panel-toggle" onClick={onToggle} title="Toggle redaction panel">
        <svg width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
          <path d="M4 1L9 6L4 11"/>
        </svg>
      </button>

      <div className="panel-content">
        <header className="panel-header">
          <h3 className="panel-title">Redaction Index</h3>
          <span className="panel-count">{spanList.length}</span>
        </header>

        <div className="redaction-list">
          {spanList.length === 0 && (
            <div className="empty-state">
              <p>No PHI detected yet.</p>
            </div>
          )}

          {spanList.map((span, idx) => (
            <div key={span.token || idx} className="redaction-item">
              <div className="redaction-token">
                {span.token || `[${span.entity_type}]`}
              </div>
              <div className="redaction-type">
                {getTypeLabel(span.entity_type)}
              </div>
              <div className="redaction-original">
                {privacyMode ? '██████' : (span.text || '(no text)')}
              </div>
              <div className="confidence-bar">
                <div
                  className="confidence-fill"
                  style={{ width: `${span.confidence * 100}%` }}
                />
              </div>
              <div className="confidence-label">
                {(span.confidence * 100).toFixed(0)}%
              </div>
            </div>
          ))}
        </div>

        <div className="panel-footer">
          <div>AES-256-GCM encrypted</div>
          <div>HIPAA Safe Harbor compliant</div>
        </div>
      </div>
    </aside>
  );
}
