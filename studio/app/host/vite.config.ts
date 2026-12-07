import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const HOST = process.env.Q4RT_HOST_URL ?? 'http://127.0.0.1:47811';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true,
    host: '127.0.0.1',
    proxy: { '/api': { target: HOST, changeOrigin: false } },
  },
  build: { outDir: 'dist', chunkSizeWarningLimit: 4096 },
});
