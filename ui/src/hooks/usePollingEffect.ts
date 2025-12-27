import { useEffect, useRef } from 'react';

interface UsePollingEffectOptions {
  /** Polling interval in milliseconds */
  interval: number;
  /** Whether polling is enabled. Set to false to stop. */
  enabled?: boolean;
}

/**
 * Async-safe polling hook. Waits for each async callback to complete
 * before scheduling the next poll. Automatically cleans up on unmount
 * or when enabled becomes false.
 * 
 * @param callback - Async function to call. Return false to stop polling.
 * @param options - { interval: ms, enabled: boolean }
 * 
 * @example
 * usePollingEffect(
 *   async () => {
 *     const status = await fetchStatus(id);
 *     if (status === 'complete') return false; // stop
 *     return true; // continue
 *   },
 *   { interval: 500, enabled: !!id }
 * );
 */
export function usePollingEffect(
  callback: () => Promise<boolean | void>,
  options: UsePollingEffectOptions
) {
  const { interval, enabled = true } = options;
  
  // Store callback in ref so we always call the latest version
  const callbackRef = useRef(callback);
  callbackRef.current = callback;

  useEffect(() => {
    if (!enabled) return;

    let stopped = false;
    let timeoutId: ReturnType<typeof setTimeout>;

    async function poll() {
      if (stopped) return;
      
      try {
        const shouldContinue = await callbackRef.current();
        
        // Stop if callback returns false or component unmounted
        if (stopped || shouldContinue === false) return;
        
        // Schedule next poll after this one completes
        timeoutId = setTimeout(poll, interval);
      } catch (error) {
        console.error('[usePollingEffect] Error:', error);
        
        // On error, retry after interval (could add exponential backoff later)
        if (!stopped) {
          timeoutId = setTimeout(poll, interval);
        }
      }
    }

    // Start polling immediately
    poll();

    // Cleanup on unmount or when deps change
    return () => {
      stopped = true;
      clearTimeout(timeoutId);
    };
  }, [interval, enabled]);
}

export default usePollingEffect;
