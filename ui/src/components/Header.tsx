import { Lock, Circle } from 'lucide-react';
import { Button } from '@/components/ui/button';
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { ProviderInfo } from '@/api';

interface HeaderProps {
  providers: Record<string, ProviderInfo>;
  selectedProvider: string;
  selectedModel: string;
  onProviderChange: (provider: string, model: string) => void;
  onLock: () => void;
  modelsReady: boolean;
}

export default function Header({
  providers,
  selectedProvider,
  selectedModel,
  onProviderChange,
  onLock,
  modelsReady,
}: HeaderProps) {
  // Combine provider and model into single value for select
  const currentValue = `${selectedProvider}:${selectedModel}`;

  function handleValueChange(value: string) {
    const [provider, model] = value.split(':');
    onProviderChange(provider, model);
  }

  // Get display name for current selection
  function getDisplayName() {
    const provider = providers[selectedProvider];
    if (!provider) return selectedModel;
    
    return formatModelName(selectedModel);
  }
  
  // Format model name for display
  function formatModelName(model: string): string {
    // Handle Claude models
    if (model.startsWith('claude-')) {
      // claude-sonnet-4 → Claude Sonnet 4
      // claude-opus-4 → Claude Opus 4
      // claude-3.5-sonnet → Claude 3.5 Sonnet
      // claude-3-opus → Claude 3 Opus
      return model
        .replace('claude-', 'Claude ')
        .replace('-sonnet', ' Sonnet')
        .replace('-opus', ' Opus')
        .replace('-haiku', ' Haiku')
        .replace(/-/g, '.');  // remaining hyphens become dots (e.g., 3.5)
    }
    
    // Handle GPT models
    if (model.startsWith('gpt-')) {
      return model.replace('gpt-', 'GPT-');
    }
    
    // Handle o1 models
    if (model.startsWith('o1')) {
      return model.toUpperCase().replace('-', ' ');
    }
    
    // Default: capitalize first letter
    return model.charAt(0).toUpperCase() + model.slice(1);
  }

  return (
    <header className="h-14 border-b border-zinc-800 bg-zinc-900/50 flex items-center justify-between px-4">
      {/* Logo */}
      <div className="flex items-center gap-3">
        <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-zinc-700 to-zinc-800 flex items-center justify-center">
          <span className="text-sm font-bold text-zinc-300">CR</span>
        </div>
        <span className="text-xl font-semibold text-zinc-300 hidden sm:block">
          Chief Resident
        </span>
      </div>

      {/* Center - Model selector */}
      <div className="flex-1 flex justify-center">
        <Select value={currentValue} onValueChange={handleValueChange}>
          <SelectTrigger className="w-[200px] bg-zinc-800/50 border-zinc-700 text-zinc-200 focus:ring-zinc-600">
            <SelectValue>{getDisplayName()}</SelectValue>
          </SelectTrigger>
          <SelectContent className="bg-zinc-900 border-zinc-700">
            {Object.entries(providers).map(([providerKey, provider]) => (
              <SelectGroup key={providerKey}>
                <SelectLabel className="text-zinc-500 text-xs font-mono uppercase tracking-wider">
                  {provider.name}
                  {!provider.available && (
                    <span className="ml-2 text-zinc-600">(no key)</span>
                  )}
                </SelectLabel>
                {provider.models.map((model) => (
                  <SelectItem
                    key={`${providerKey}:${model}`}
                    value={`${providerKey}:${model}`}
                    disabled={!provider.available}
                    className="text-zinc-300 focus:bg-zinc-800 focus:text-zinc-100"
                  >
                    {formatModelName(model)}
                  </SelectItem>
                ))}
              </SelectGroup>
            ))}
          </SelectContent>
        </Select>
      </div>

      {/* Right side - Status and Lock */}
      <div className="flex items-center gap-4">
        {/* Status indicator */}
        <div className="flex items-center gap-2 text-xs font-mono text-zinc-500">
          <span>STATUS</span>
          <Circle
            className={`w-2 h-2 ${
              modelsReady ? 'fill-emerald-500 text-emerald-500' : 'fill-amber-500 text-amber-500'
            }`}
          />
        </div>

        {/* Lock button */}
        <Button
          variant="ghost"
          size="sm"
          onClick={onLock}
          className="text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800 gap-2 font-mono text-xs"
        >
          <Lock className="w-3 h-3" />
          LOCK
        </Button>
      </div>
    </header>
  );
}
