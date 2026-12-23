import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// GitHub Pages serves the site from /LunarLander/
export default defineConfig({
  base: '/LunarLander/',
  plugins: [react()],
})
