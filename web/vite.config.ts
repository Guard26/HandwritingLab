import path from 'node:path';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { viteSingleFile } from 'vite-plugin-singlefile';

export default defineConfig({
  plugins: [react(), {
    name: 'offline-math-fonts',
    enforce: 'pre',
    transform(code, id) {
      if (id.endsWith('/katex/dist/katex.min.css')) {
        return code.replace(/,url\(fonts\/[^}]+(?=\})/g, '');
      }
    },
  }, viteSingleFile()],
  build: {
    target: 'es2022',
    outDir: path.resolve(__dirname, '../hwlab/ui'),
    emptyOutDir: false,
    assetsInlineLimit: 100000000,
    cssCodeSplit: false,
    rollupOptions: {
      input: path.resolve(__dirname, 'studio.html'),
      output: {
        entryFileNames: 'assets/[name].js',
      },
    },
  },
});
