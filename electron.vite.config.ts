import { resolve } from 'node:path'
import { defineConfig, externalizeDepsPlugin } from 'electron-vite'
import react from '@vitejs/plugin-react'

const coverageBuild = process.env.TOKENSMITH_DESKTOP_COVERAGE === '1'

export default defineConfig({
  main: {
    build: { sourcemap: coverageBuild },
    plugins: [externalizeDepsPlugin({ exclude: ['decimal.js'] })]
  },
  preload: {
    build: { sourcemap: coverageBuild },
    plugins: [externalizeDepsPlugin()]
  },
  renderer: {
    build: { sourcemap: coverageBuild },
    root: 'src/renderer',
    resolve: {
      alias: {
        '@renderer': resolve('src/renderer/src'),
        '@shared': resolve('src/shared')
      }
    },
    plugins: [react()]
  }
})
