import { useState } from 'react';
import { Shield, Loader2 } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { unlock } from '@/api';

interface VaultScreenProps {
  onUnlock: () => void;
  isInitialized: boolean;
  isNewVault: boolean;
  vaultNeedsUpgrade: boolean;
}

export default function VaultScreen({
  onUnlock,
  isInitialized,
  isNewVault,
  vaultNeedsUpgrade,
}: VaultScreenProps) {
  const [pin, setPin] = useState('');
  const [error, setError] = useState('');
  const [isLoading, setIsLoading] = useState(false);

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
    const value = e.target.value.replace(/\D/g, '').slice(0, 12);
    setPin(value);
    setError('');
  }

  return (
    <div className="h-screen w-screen bg-zinc-950 flex items-center justify-center">
      <div className="w-full max-w-sm px-8">
        {/* Logo */}
        <div className="flex flex-col items-center mb-8">
          <div className="w-16 h-16 rounded-2xl bg-gradient-to-br from-zinc-800 to-zinc-900 border border-zinc-700 flex items-center justify-center mb-4">
            <Shield className="w-8 h-8 text-zinc-400" strokeWidth={1.5} />
          </div>
          <h1 className="text-2xl font-semibold text-zinc-100">Chief Resident</h1>
          <p className="text-sm text-zinc-500 mt-1">PHI Detection & Redaction</p>
        </div>

        {/* Card */}
        <div className="bg-zinc-900/50 border border-zinc-800 rounded-xl p-6">
          <form onSubmit={handleSubmit}>
            <div className="space-y-4">
              <div>
                <label className="text-sm text-zinc-400 block mb-2">
                  {isInitialized ? 'Enter PIN' : 'Create PIN'}
                </label>
                <Input
                  type="password"
                  placeholder="••••••"
                  value={pin}
                  onChange={handlePinChange}
                  autoFocus
                  disabled={isLoading}
                  className="bg-zinc-800 border-zinc-700 text-zinc-100 text-center text-xl tracking-[0.5em] placeholder:tracking-normal placeholder:text-zinc-600 h-12"
                />
                <p className="text-xs text-zinc-600 mt-2 text-center">
                  {isInitialized
                    ? 'Enter your 6-digit PIN to unlock'
                    : 'Create a 6-12 digit PIN to secure your vault'}
                </p>
                {error && (
                  <p className="text-xs text-red-400 mt-2 text-center">{error}</p>
                )}
              </div>

              <Button
                type="submit"
                disabled={pin.length < 6 || isLoading}
                className="w-full bg-zinc-100 text-zinc-900 hover:bg-zinc-200 disabled:opacity-50 h-11"
              >
                {isLoading ? (
                  <>
                    <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                    {getLoadingMessage()}
                  </>
                ) : isInitialized ? (
                  'Unlock Vault'
                ) : (
                  'Create Vault'
                )}
              </Button>
            </div>
          </form>

          {isInitialized && (
            <>
              <div className="relative my-6">
                <div className="absolute inset-0 flex items-center">
                  <div className="w-full border-t border-zinc-800" />
                </div>
                <div className="relative flex justify-center text-xs">
                  <span className="bg-zinc-900/50 px-2 text-zinc-600">or</span>
                </div>
              </div>
              <Button
                variant="ghost"
                className="w-full text-zinc-500 hover:text-zinc-300 hover:bg-zinc-800"
              >
                Reset Vault
              </Button>
            </>
          )}
        </div>

        {/* Footer */}
        <p className="text-xs text-zinc-700 text-center mt-6">
          Your vault is encrypted locally with AES-256-GCM
        </p>
      </div>
    </div>
  );
}
