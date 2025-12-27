import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      // Proxy API calls to FastAPI backend
      // Note: No rewrite - /api/unlock proxies to backend at /api/unlock
      '/api': {
        target: 'http://127.0.0.1:8741',
        changeOrigin: true,
      }
    }
  }
})
