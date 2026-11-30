import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'
import { resolve } from 'node:path'

export default defineConfig({
  plugins: [react()],
  resolve: { alias: { '@shared': resolve('src/shared') } },
  test: {
    environment: 'jsdom',
    include: ['tests/renderer/**/*.test.{ts,tsx}'],
    setupFiles: ['tests/renderer/setup.ts'],
    restoreMocks: true,
    coverage: {
      provider: 'v8',
      include: ['src/renderer/src/**/*.{ts,tsx}', 'src/shared/**/*.ts'],
      exclude: ['**/*.d.ts'],
      all: true,
      thresholds: {
        'src/renderer/src/DocumentFolderPreparation.tsx': { lines: 90, branches: 80 },
        'src/renderer/src/PreparationModels.tsx': { lines: 90, branches: 80 },
        'src/renderer/src/CloudGeneratorDialog.tsx': { lines: 95, branches: 85 },
        'src/renderer/src/LibraryWorkspace.tsx': { lines: 95, branches: 80 }
      },
      reporter: ['text', 'json', 'json-summary'],
      reportsDirectory: '.coverage-reports/renderer'
    }
  }
})
