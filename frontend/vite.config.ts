import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// 開発時は API をバックエンドに転送し, ビルドはバックエンドのパッケージの中に出力
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      // バックエンドのポートは make dev-frontend PORT=... で揃える. Host を画面のまま渡し,
      // バックエンドの Origin の確認 (Origin と Host の一致) を通す
      '/api': { target: `http://127.0.0.1:${process.env.API_PORT ?? '8765'}`, changeOrigin: false },
    },
    // テストだけは, ML-Found の config の型を読む (設定の名前の表のキーが実在するかを確かめるため).
    // 開発用のサーバーでは画面の外のファイルを出さない
    ...(process.env.VITEST ? { fs: { allow: ['.', '../ML-Found/src/ml_found/config'] } } : {}),
  },
  build: {
    outDir: '../backend/src/ml_dashboard/static',
    emptyOutDir: true,
    chunkSizeWarningLimit: 1500,
  },
  test: {
    globals: true,
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    // e2e/ は Playwright の E2E テストなので, Vitest では src/ だけを実行
    include: ['src/**/*.test.{ts,tsx}'],
  },
})
