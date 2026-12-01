import { defineConfig } from '@playwright/test'
export default defineConfig({
  testDir: './tests',
  testMatch: 'editor-browser.spec.mjs',
  use: { browserName: 'chromium', headless: true },
  webServer: {
    command: 'npm run preview -- --host 127.0.0.1 --port 4173',
    url: 'http://127.0.0.1:4173/knowledge-base/',
    timeout: 30000,
    reuseExistingServer: false
  },
  workers: 1,
  timeout: 180000
})
