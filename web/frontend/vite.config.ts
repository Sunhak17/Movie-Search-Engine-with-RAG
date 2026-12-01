import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// FastAPI backend: python -m uvicorn web.backend.main:app --port 8000 (run from the Project folder)
const backend = 'http://localhost:8000'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    // Forward API calls to FastAPI. '/image' also covers '/image-text'.
    proxy: {
      '/search': backend,
      '/image': backend,
      '/ask': backend,
      '/health': backend,
      '/movie': backend,
    },
  },
})
