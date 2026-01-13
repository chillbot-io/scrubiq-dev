import { useState, useEffect, useCallback } from 'react';
import { Save, Trash2, Key, Shield, Brain, Sparkles, ChevronDown, ChevronRight, AlertCircle, X } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Switch } from '@/components/ui/switch';
import { Slider } from '@/components/ui/slider';
import { Separator } from '@/components/ui/separator';
import { Badge } from '@/components/ui/badge';
import { ScrollArea } from '@/components/ui/scroll-area';
import {
  getSettings,
  updateSettings,
  getEntityTypes,
  getAllowlist,
  updateAllowlist,
  getTokens,
  deleteToken,
  getMemories,
  deleteMemory,
  getMemoryStats,
  SettingsResponse,
  EntityTypesResponse,
  TokenInfo,
  Memory,
  MemoryStats,
} from '@/api';
import { cn } from '@/lib/utils';

// Inline toast component for settings page
function SettingsToast({ message, type, onClose }: { message: string; type: 'error' | 'success'; onClose: () => void }) {
  useEffect(() => {
    const timer = setTimeout(onClose, 5000);
    return () => clearTimeout(timer);
  }, [onClose]);

  const bgColor = type === 'error' ? 'bg-red-900/90 border-red-700' : 'bg-emerald-900/90 border-emerald-700';
  const textColor = type === 'error' ? 'text-red-100' : 'text-emerald-100';
  const hoverColor = type === 'error' ? 'hover:bg-red-800' : 'hover:bg-emerald-800';

  return (
    <div
      role="alert"
      aria-live="assertive"
      className={`fixed bottom-4 right-4 z-50 flex items-center gap-3 ${bgColor} ${textColor} px-4 py-3 rounded-lg shadow-lg border max-w-md`}
    >
      <AlertCircle className="w-5 h-5 shrink-0" aria-hidden="true" />
      <span className="text-sm">{message}</span>
      <button
        onClick={onClose}
        className={`shrink-0 p-1 ${hoverColor} rounded transition-colors`}
        aria-label="Dismiss notification"
      >
        <X className="w-4 h-4" />
      </button>
    </div>
  );
}

export default function SettingsPage() {
  const [settings, setSettings] = useState<SettingsResponse | null>(null);
  const [entityTypes, setEntityTypes] = useState<EntityTypesResponse | null>(null);
  const [allowlist, setAllowlist] = useState<string[]>([]);
  const [newAllowlistItem, setNewAllowlistItem] = useState('');
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [dirty, setDirty] = useState(false);
  
  // Token management state
  const [tokens, setTokens] = useState<TokenInfo[]>([]);
  const [tokensLoading, setTokensLoading] = useState(false);
  const [deletingToken, setDeletingToken] = useState<string | null>(null);

  // Memory management state
  const [memories, setMemories] = useState<Memory[]>([]);
  const [memoryStats, setMemoryStats] = useState<MemoryStats | null>(null);
  const [memoriesLoading, setMemoriesLoading] = useState(false);
  const [deletingMemory, setDeletingMemory] = useState<string | null>(null);
  const [memoriesExpanded, setMemoriesExpanded] = useState(false);
  const [categoryFilter, setCategoryFilter] = useState<string | null>(null);

  // Toast notification state
  const [toast, setToast] = useState<{ message: string; type: 'error' | 'success' } | null>(null);

  const showToast = useCallback((message: string, type: 'error' | 'success' = 'error') => {
    setToast({ message, type });
  }, []);

  const clearToast = useCallback(() => {
    setToast(null);
  }, []);

  useEffect(() => {
    loadSettings();
    loadTokens();
    loadMemories();
  }, []);

  async function loadMemories() {
    setMemoriesLoading(true);
    try {
      const [memoryList, stats] = await Promise.all([
        getMemories({ limit: 100 }),
        getMemoryStats(),
      ]);
      setMemories(memoryList);
      setMemoryStats(stats);
    } catch (err) {
      console.error('Failed to load memories:', err);
      showToast('Failed to load memories');
    } finally {
      setMemoriesLoading(false);
    }
  }

  async function handleDeleteMemory(memoryId: string) {
    setDeletingMemory(memoryId);
    try {
      await deleteMemory(memoryId);
      setMemories(prev => prev.filter(m => m.id !== memoryId));
      // Update stats
      if (memoryStats) {
        setMemoryStats({ ...memoryStats, total: memoryStats.total - 1 });
      }
    } catch (err) {
      console.error('Failed to delete memory:', err);
      showToast('Failed to delete memory');
    } finally {
      setDeletingMemory(null);
    }
  }

  async function loadTokens() {
    setTokensLoading(true);
    try {
      const tokenList = await getTokens();
      setTokens(tokenList);
    } catch (err) {
      console.error('Failed to load tokens:', err);
      showToast('Failed to load tokens');
    } finally {
      setTokensLoading(false);
    }
  }

  async function handleDeleteToken(token: string) {
    setDeletingToken(token);
    try {
      await deleteToken(token);
      setTokens(prev => prev.filter(t => t.token !== token));
    } catch (err) {
      console.error('Failed to delete token:', err);
      showToast('Failed to delete token');
    } finally {
      setDeletingToken(null);
    }
  }

  async function loadSettings() {
    try {
      const [settingsData, typesData, allowlistData] = await Promise.all([
        getSettings(),
        getEntityTypes(),
        getAllowlist(),
      ]);
      setSettings(settingsData);
      setEntityTypes(typesData);
      setAllowlist(allowlistData);
    } catch (err) {
      console.error('Failed to load settings:', err);
      showToast('Failed to load settings. Please try refreshing the page.');
    } finally {
      setLoading(false);
    }
  }

  async function handleSave() {
    if (!settings) return;
    setSaving(true);
    try {
      await updateSettings(settings);
      setDirty(false);
      showToast('Settings saved successfully', 'success');
    } catch (err) {
      console.error('Failed to save settings:', err);
      showToast('Failed to save settings. Please try again.');
    } finally {
      setSaving(false);
    }
  }

  async function handleAddAllowlistItem() {
    if (!newAllowlistItem.trim()) return;
    try {
      const result = await updateAllowlist('add', [newAllowlistItem.trim()]);
      setAllowlist(result.allowlist);
      setNewAllowlistItem('');
    } catch (err) {
      console.error('Failed to add to allowlist:', err);
      showToast('Failed to add term to allowlist');
    }
  }

  async function handleRemoveAllowlistItem(item: string) {
    try {
      const result = await updateAllowlist('remove', [item]);
      setAllowlist(result.allowlist);
    } catch (err) {
      console.error('Failed to remove from allowlist:', err);
      showToast('Failed to remove term from allowlist');
    }
  }

  function updateSetting<K extends keyof SettingsResponse>(key: K, value: SettingsResponse[K]) {
    setSettings(prev => prev ? { ...prev, [key]: value } : null);
    setDirty(true);
  }

  // Filter memories by category
  const filteredMemories = categoryFilter
    ? memories.filter(m => m.category === categoryFilter)
    : memories;

  // Group memories by category for display
  const categories = memoryStats?.by_category || {};

  if (loading) {
    return (
      <div className="flex-1 flex items-center justify-center">
        <div className="w-8 h-8 border-2 border-zinc-700 border-t-zinc-400 rounded-full animate-spin" />
      </div>
    );
  }

  if (!settings) {
    return (
      <div className="flex-1 flex items-center justify-center text-zinc-500">
        Failed to load settings
      </div>
    );
  }

  return (
    <div className="flex-1 flex flex-col bg-zinc-950">
      {/* Toast notification */}
      {toast && <SettingsToast message={toast.message} type={toast.type} onClose={clearToast} />}

      {/* Header */}
      <div className="px-8 py-6 border-b border-zinc-800 flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-semibold text-zinc-100">Settings</h1>
          <p className="text-sm text-zinc-500 mt-1">Configure detection and redaction behavior</p>
        </div>
        <Button
          onClick={handleSave}
          disabled={!dirty || saving}
          className="bg-zinc-100 text-zinc-900 hover:bg-zinc-200 disabled:opacity-50"
        >
          <Save className="w-4 h-4 mr-2" />
          {saving ? 'Saving...' : 'Save Changes'}
        </Button>
      </div>

      <ScrollArea className="flex-1">
        <div className="max-w-3xl mx-auto px-8 py-8 space-y-8">
          {/* Detection Settings */}
          <section>
            <h2 className="text-lg font-medium text-zinc-200 mb-4">Detection</h2>
            <div className="space-y-6 bg-zinc-900/50 rounded-lg p-6 border border-zinc-800">
              {/* Confidence Threshold */}
              <div>
                <div className="flex items-center justify-between mb-2">
                  <label className="text-sm text-zinc-300">Confidence Threshold</label>
                  <span className="text-sm font-mono text-zinc-500">
                    {Math.round(settings.confidence_threshold * 100)}%
                  </span>
                </div>
                <Slider
                  value={[settings.confidence_threshold * 100]}
                  onValueChange={([v]) => updateSetting('confidence_threshold', v / 100)}
                  min={50}
                  max={100}
                  step={1}
                  className="w-full"
                />
                <p className="text-xs text-zinc-600 mt-2">
                  Minimum confidence required to redact detected PHI
                </p>
              </div>

              <Separator className="bg-zinc-800" />

              {/* Review Threshold */}
              <div>
                <div className="flex items-center justify-between mb-2">
                  <label className="text-sm text-zinc-300">Review Threshold</label>
                  <span className="text-sm font-mono text-zinc-500">
                    {Math.round(settings.review_threshold * 100)}%
                  </span>
                </div>
                <Slider
                  value={[settings.review_threshold * 100]}
                  onValueChange={([v]) => updateSetting('review_threshold', v / 100)}
                  min={30}
                  max={90}
                  step={1}
                  className="w-full"
                />
                <p className="text-xs text-zinc-600 mt-2">
                  Detections below this threshold require manual review
                </p>
              </div>

              <Separator className="bg-zinc-800" />

              {/* Toggles */}
              <div className="flex items-center justify-between">
                <div>
                  <label className="text-sm text-zinc-300">Safe Harbor Mode</label>
                  <p className="text-xs text-zinc-600">
                    Apply HIPAA Safe Harbor de-identification rules
                  </p>
                </div>
                <Switch
                  checked={settings.safe_harbor}
                  onCheckedChange={(v) => updateSetting('safe_harbor', v)}
                />
              </div>

              <div className="flex items-center justify-between">
                <div>
                  <label className="text-sm text-zinc-300">Coreference Resolution</label>
                  <p className="text-xs text-zinc-600">
                    Track pronouns and references to detected entities
                  </p>
                </div>
                <Switch
                  checked={settings.coreference}
                  onCheckedChange={(v) => updateSetting('coreference', v)}
                />
              </div>
            </div>
          </section>

          {/* Memory System */}
          <section>
            <h2 className="text-lg font-medium text-zinc-200 mb-4 flex items-center gap-2">
              <Brain className="w-5 h-5 text-purple-400" />
              Memory
              <Badge variant="outline" className="text-xs font-mono border-purple-600/30 text-purple-400 ml-2">
                {memoryStats?.total || 0} facts
              </Badge>
            </h2>
            <div className="bg-zinc-900/50 rounded-lg p-6 border border-zinc-800">
              <p className="text-sm text-zinc-500 mb-4">
                Extracted facts from your conversations that help provide context across sessions.
                These are stored locally and use tokens (not actual PHI).
              </p>

              {/* Stats */}
              {memoryStats && memoryStats.total > 0 && (
                <div className="flex flex-wrap gap-2 mb-4">
                  <button
                    onClick={() => setCategoryFilter(null)}
                    className={cn(
                      "px-3 py-1 rounded-full text-xs font-mono transition-colors",
                      categoryFilter === null
                        ? "bg-purple-600/20 text-purple-400 border border-purple-600/30"
                        : "bg-zinc-800 text-zinc-500 hover:text-zinc-300"
                    )}
                  >
                    All ({memoryStats.total})
                  </button>
                  {Object.entries(categories).map(([cat, count]) => (
                    <button
                      key={cat}
                      onClick={() => setCategoryFilter(categoryFilter === cat ? null : cat)}
                      className={cn(
                        "px-3 py-1 rounded-full text-xs font-mono transition-colors capitalize",
                        categoryFilter === cat
                          ? "bg-purple-600/20 text-purple-400 border border-purple-600/30"
                          : "bg-zinc-800 text-zinc-500 hover:text-zinc-300"
                      )}
                    >
                      {cat} ({count})
                    </button>
                  ))}
                </div>
              )}

              {memoriesLoading ? (
                <div className="flex items-center justify-center py-8">
                  <div className="w-6 h-6 border-2 border-zinc-700 border-t-purple-400 rounded-full animate-spin" />
                </div>
              ) : memories.length === 0 ? (
                <div className="text-center py-8">
                  <Sparkles className="w-8 h-8 text-zinc-700 mx-auto mb-3" />
                  <p className="text-sm text-zinc-600">No memories yet</p>
                  <p className="text-xs text-zinc-700 mt-1">Facts are extracted automatically from conversations</p>
                </div>
              ) : (
                <div>
                  {/* Collapsible memory list */}
                  <button
                    onClick={() => setMemoriesExpanded(!memoriesExpanded)}
                    className="flex items-center gap-2 text-sm text-zinc-400 hover:text-zinc-200 mb-3"
                  >
                    {memoriesExpanded ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
                    {memoriesExpanded ? 'Hide' : 'Show'} {filteredMemories.length} memories
                  </button>

                  {memoriesExpanded && (
                    <div className="space-y-2 max-h-96 overflow-y-auto">
                      {filteredMemories.map((memory) => (
                        <div
                          key={memory.id}
                          className="flex items-start justify-between bg-zinc-800/50 rounded-lg px-3 py-2 border border-zinc-700/50 gap-2"
                        >
                          <div className="flex-1 min-w-0">
                            <div className="flex items-center gap-2 mb-1">
                              {memory.entity_token && (
                                <code className="text-xs font-mono text-emerald-400 bg-emerald-500/10 px-1.5 py-0.5 rounded">
                                  {memory.entity_token}
                                </code>
                              )}
                              <Badge
                                variant="outline"
                                className="text-xs font-mono border-zinc-600 text-zinc-500 capitalize"
                              >
                                {memory.category}
                              </Badge>
                              <span className="text-xs text-zinc-600">
                                {Math.round(memory.confidence * 100)}%
                              </span>
                            </div>
                            <p className="text-sm text-zinc-300 break-words">
                              {memory.fact}
                            </p>
                          </div>
                          <Button
                            variant="ghost"
                            size="icon"
                            onClick={() => handleDeleteMemory(memory.id)}
                            disabled={deletingMemory === memory.id}
                            className="text-zinc-500 hover:text-red-400 hover:bg-red-500/10 h-8 w-8 shrink-0"
                          >
                            {deletingMemory === memory.id ? (
                              <div className="w-3 h-3 border border-zinc-500 border-t-transparent rounded-full animate-spin" />
                            ) : (
                              <Trash2 className="w-3.5 h-3.5" />
                            )}
                          </Button>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          </section>

          {/* Allowlist */}
          <section>
            <h2 className="text-lg font-medium text-zinc-200 mb-4">Allowlist</h2>
            <div className="bg-zinc-900/50 rounded-lg p-6 border border-zinc-800">
              <p className="text-sm text-zinc-500 mb-4">
                Terms on the allowlist will not be redacted, even if detected as PHI
              </p>

              {/* Add new item */}
              <div className="flex gap-2 mb-4">
                <Input
                  placeholder="Add term (e.g., Mayo Clinic, Tylenol)"
                  value={newAllowlistItem}
                  onChange={(e) => setNewAllowlistItem(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && handleAddAllowlistItem()}
                  className="bg-zinc-800 border-zinc-700 text-zinc-200 placeholder:text-zinc-600"
                />
                <Button
                  variant="secondary"
                  onClick={handleAddAllowlistItem}
                  className="bg-zinc-800 hover:bg-zinc-700"
                >
                  Add
                </Button>
              </div>

              {/* Current items */}
              <div className="flex flex-wrap gap-2">
                {allowlist.length === 0 ? (
                  <p className="text-sm text-zinc-600">No items in allowlist</p>
                ) : (
                  allowlist.map((item) => (
                    <Badge
                      key={item}
                      variant="secondary"
                      className="bg-zinc-800 text-zinc-300 hover:bg-zinc-700 cursor-pointer"
                      onClick={() => handleRemoveAllowlistItem(item)}
                    >
                      {item}
                      <span className="ml-1 text-zinc-500">×</span>
                    </Badge>
                  ))
                )}
              </div>
            </div>
          </section>

          {/* Entity Types */}
          <section>
            <h2 className="text-lg font-medium text-zinc-200 mb-4">Entity Types</h2>
            <div className="bg-zinc-900/50 rounded-lg p-6 border border-zinc-800">
              <p className="text-sm text-zinc-500 mb-4">
                PHI/PII types that will be detected and redacted
              </p>

              {entityTypes && (
                <div className="space-y-4">
                  {Object.entries(entityTypes.categories).map(([category, types]) => (
                    <div key={category}>
                      <h3 className="text-xs font-mono text-zinc-600 uppercase tracking-wider mb-2">
                        {category}
                      </h3>
                      <div className="flex flex-wrap gap-2">
                        {types.map((type) => (
                          <Badge
                            key={type}
                            variant="outline"
                            className="border-zinc-700 text-zinc-400 text-xs font-mono"
                          >
                            {type}
                          </Badge>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </section>

          {/* Device */}
          <section>
            <h2 className="text-lg font-medium text-zinc-200 mb-4">Performance</h2>
            <div className="bg-zinc-900/50 rounded-lg p-6 border border-zinc-800">
              <div className="flex items-center justify-between">
                <div>
                  <label className="text-sm text-zinc-300">Device</label>
                  <p className="text-xs text-zinc-600">
                    Hardware for ML inference
                  </p>
                </div>
                <span className="text-sm font-mono text-zinc-400 uppercase">
                  {settings.device}
                </span>
              </div>
            </div>
          </section>

          {/* Token Vault */}
          <section>
            <h2 className="text-lg font-medium text-zinc-200 mb-4 flex items-center gap-2">
              <Key className="w-5 h-5" />
              Token Vault
            </h2>
            <div className="bg-zinc-900/50 rounded-lg p-6 border border-zinc-800">
              <p className="text-sm text-zinc-500 mb-4">
                Tokens are encrypted mappings between detected PHI and their redacted form. 
                Deleting a token will make it impossible to restore that value.
              </p>

              {tokensLoading ? (
                <div className="flex items-center justify-center py-8">
                  <div className="w-6 h-6 border-2 border-zinc-700 border-t-zinc-400 rounded-full animate-spin" />
                </div>
              ) : tokens.length === 0 ? (
                <div className="text-center py-8">
                  <Shield className="w-8 h-8 text-zinc-700 mx-auto mb-3" />
                  <p className="text-sm text-zinc-600">No tokens stored yet</p>
                  <p className="text-xs text-zinc-700 mt-1">Tokens are created when PHI is detected</p>
                </div>
              ) : (
                <div className="space-y-2 max-h-64 overflow-y-auto">
                  <div className="text-xs text-zinc-500 mb-2">
                    {tokens.length} token{tokens.length !== 1 ? 's' : ''} stored
                  </div>
                  {tokens.map((token) => (
                    <div
                      key={token.token}
                      className="flex items-center justify-between bg-zinc-800/50 rounded-lg px-3 py-2 border border-zinc-700/50"
                    >
                      <div className="flex items-center gap-3 min-w-0">
                        <code className="text-sm font-mono text-emerald-400">
                          {token.token}
                        </code>
                        <Badge
                          variant="outline"
                          className="text-xs font-mono border-zinc-600 text-zinc-400 shrink-0"
                        >
                          {token.type}
                        </Badge>
                      </div>
                      <Button
                        variant="ghost"
                        size="icon"
                        onClick={() => handleDeleteToken(token.token)}
                        disabled={deletingToken === token.token}
                        className="text-zinc-500 hover:text-red-400 hover:bg-red-500/10 h-8 w-8 shrink-0"
                      >
                        {deletingToken === token.token ? (
                          <div className="w-3 h-3 border border-zinc-500 border-t-transparent rounded-full animate-spin" />
                        ) : (
                          <Trash2 className="w-3.5 h-3.5" />
                        )}
                      </Button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </section>
        </div>
      </ScrollArea>
    </div>
  );
}
