import { useState } from 'react';
import { unlock } from '../api';

// Provider config - one model per provider
const PROVIDERS = [
  { id: 'openai', name: 'OpenAI', model: 'gpt-4o' },
  { id: 'anthropic', name: 'Anthropic Claude', model: 'claude-3.5-sonnet' },
  { id: 'gemini', name: 'Google Gemini', model: 'gemini-1.5-flash' },
  { id: 'azure', name: 'Azure OpenAI', model: 'azure:gpt-4o' },
  { id: 'ollama', name: 'Ollama (Local)', model: 'llama3.2' },
];

interface VaultScreenProps {
  onUnlock: () => void;
  isInitialized: boolean;
  isNewVault: boolean;
  vaultNeedsUpgrade: boolean;
  provider: string;
  onProviderChange: (provider: string) => void;
}

export default function VaultScreen({ 
  onUnlock, 
  isInitialized, 
  isNewVault,
  vaultNeedsUpgrade,
  provider, 
  onProviderChange 
}: VaultScreenProps) {
  const [pin, setPin] = useState('');
  const [error, setError] = useState('');
  const [isLoading, setIsLoading] = useState(false);

  // Determine what message to show during unlock
  function getLoadingMessage(): string {
    if (isNewVault) {
      return 'Creating your secure vault...';
    }
    if (vaultNeedsUpgrade) {
      return 'Upgrading vault security (one-time)...';
    }
    return 'Unlocking...';
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError('');
    setIsLoading(true);

    try {
      const result = await unlock(pin);
      if (result.success) {
        onUnlock();
      } else {
        setError(result.error || 'Invalid PIN');
        setPin('');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Connection failed');
      setPin('');
    } finally {
      setIsLoading(false);
    }
  }

  function handlePinChange(e: React.ChangeEvent<HTMLInputElement>) {
    // Only allow digits, max 12 characters
    const value = e.target.value.replace(/\D/g, '').slice(0, 12);
    setPin(value);
    setError('');
  }

  return (
    <div className="vault-screen">
      <div className="vault-container">
        {/* Simple shield icon */}
        <div className="vault-lock">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
            <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
            <path d="M9 12l2 2 4-4"/>
          </svg>
        </div>

        <h1 className="vault-title">Chief Resident</h1>
        <p className="vault-subtitle">PHI Detection & Redaction</p>

        <div className="vault-card">
          <form onSubmit={handleSubmit}>
            <div className="form-group">
              <label className="form-label">LLM Provider</label>
              <select 
                className="form-select"
                value={provider}
                onChange={(e) => onProviderChange(e.target.value)}
              >
                {PROVIDERS.map(p => (
                  <option key={p.id} value={p.id}>{p.name}</option>
                ))}
              </select>
            </div>

            <div className="form-group">
              <label className="form-label">
                {isInitialized ? 'Enter PIN' : 'Create PIN'}
              </label>
              <input
                type="password"
                className="pin-input"
                placeholder="••••••"
                value={pin}
                onChange={handlePinChange}
                autoFocus
                disabled={isLoading}
              />
              <p className="pin-hint">
                {isInitialized 
                  ? 'Enter your 6-digit PIN to unlock' 
                  : 'Create a 6-12 digit PIN to secure your vault'}
              </p>
              {error && (
                <p className="pin-hint" style={{ color: 'var(--alert)' }}>
                  {error}
                </p>
              )}
            </div>

            <button
              type="submit"
              className="unlock-btn"
              disabled={pin.length < 6 || isLoading}
            >
              {isLoading ? getLoadingMessage() : (isInitialized ? 'Unlock Vault' : 'Create Vault')}
            </button>
          </form>

          {isInitialized && (
            <>
              <div className="divider">or</div>
              <button className="secondary-btn">
                Reset Vault
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
