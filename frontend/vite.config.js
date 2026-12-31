import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8000',
      '/sample-video': 'http://127.0.0.1:8000',
      '/upload-video': 'http://127.0.0.1:8000',
      '/model': 'http://127.0.0.1:8000',
    },
  },
});
