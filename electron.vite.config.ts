import { cp } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { defineConfig, externalizeDepsPlugin } from 'electron-vite'
import react from '@vitejs/plugin-react'

const coverageBuild = process.env.TOKENSMITH_DESKTOP_COVERAGE === '1'

export default defineConfig({
  main: {
    build: { sourcemap: coverageBuild },
    plugins: [
      externalizeDepsPlugin(),
      {
        name: 'package-math-runtime',
        async writeBundle({ dir }) {
          // Each desktop installer copies out/. Keep the runtime's native Node module
          // layout so its loader can locate the release WASM beside its JavaScript.
          if (!dir) throw new Error('Expected a main-process output directory for the math runtime.')
          const target = join(dir, 'node_modules')
          for (const name of ['quickjs-emscripten-core', '@jitl/quickjs-wasmfile-release-sync', '@jitl/quickjs-ffi-types']) {
            await cp(resolve('node_modules', name), join(target, name), { recursive: true })
          }
        }
      }
    ]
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
