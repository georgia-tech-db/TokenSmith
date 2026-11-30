import { spawnSync } from 'node:child_process'
import { mkdirSync, rmSync } from 'node:fs'
import { resolve } from 'node:path'
import { desktopReportArguments } from './desktop-coverage-options.mjs'

const directory = resolve('.coverage-reports/desktop')
rmSync(directory, { recursive: true, force: true }); mkdirSync(directory, { recursive: true })
function run(command, args, extra = {}) {
  const result = spawnSync(command, args, { stdio: 'inherit', env: { ...process.env, TOKENSMITH_DESKTOP_COVERAGE: '1', ...extra } })
  if (result.error) throw result.error
  if (result.status !== 0) process.exit(result.status || 1)
}
run('npm', ['run', 'build'])
run('npm', ['run', 'test:setup:native'], { NODE_V8_COVERAGE: resolve(directory, 'raw') })
run(process.execPath, ['node_modules/c8/bin/c8.js', ...desktopReportArguments(resolve(directory, 'raw'), resolve(directory, 'bundles'))])
run(process.execPath, ['scripts/merge-typescript-coverage.mjs', '--desktop'])
