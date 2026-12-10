import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Dev: `npm run dev` on :5173 proxies /api to rion_web.py (:8770).
// Prod: `npm run build` -> dist/, served by rion_web.py itself.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  build: {
    // split the big vendor libs so a UI change doesn't bust their cache (and the 500 kB warning goes away)
    rollupOptions: {
      output: {
        manualChunks(id: string) {
          if (!id.includes('node_modules')) return undefined
          if (/react-markdown|remark|rehype|micromark|mdast|hast|unified|vfile/.test(id)) return 'markdown'
          if (/motion|framer/.test(id)) return 'motion'
          if (/react-dom|scheduler|\/react\//.test(id)) return 'react'
          return 'vendor'
        },
      },
    },
  },
  server: {
    proxy: { '/api': { target: 'http://127.0.0.1:8770', changeOrigin: true } },
  },
})
