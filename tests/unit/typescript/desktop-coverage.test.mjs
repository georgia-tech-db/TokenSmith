import assert from 'node:assert/strict'
import test from 'node:test'
import { mkdtemp, writeFile, readFile, rm, realpath } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { spawnSync } from 'node:child_process'
import { rollup } from 'rollup'
import coverage from 'istanbul-lib-coverage'
import { desktopReportArguments } from '../../../scripts/desktop-coverage-options.mjs'

test('real bundled V8 coverage maps executed and uncalled functions to the original sources', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'tokensmith-coverage-contract-')))
  try {
    const source = join(root, 'subject.ts'), entry = join(root, 'entry.js'), bundle = join(root, 'bundle.js')
    await writeFile(source, 'export function called() {\n  return 42;\n}\nexport function neverCalled() {\n  throw new Error("untested");\n}\n')
    await writeFile(entry, 'import { called, neverCalled } from "./subject.ts";\nexport { neverCalled };\ncalled();\n')
    const built = await rollup({ input: entry })
    await built.write({ file: bundle, format: 'cjs', sourcemap: true }); await built.close()
    const ran = spawnSync(process.execPath, [bundle], { env: { ...process.env, NODE_V8_COVERAGE: join(root, 'raw') }, encoding: 'utf8' })
    assert.equal(ran.status, 0, ran.stderr)
    const report = spawnSync(process.execPath, [resolve('node_modules/c8/bin/c8.js'),
      ...desktopReportArguments(join(root, 'raw'), join(root, 'report'), bundle), '--allow-external'], { encoding: 'utf8' })
    assert.equal(report.status, 0, report.stderr)
    const map = coverage.createCoverageMap(JSON.parse(await readFile(join(root, 'report/coverage-final.json'), 'utf8')))
    const file = map.fileCoverageFor(source), lines = file.getLineCoverage()
    assert.ok(lines[2] > 0, 'Executed source line must be covered')
    assert.equal(lines[5], 0, 'An uncalled function must never become covered merely because its bundle loaded')
    assert.ok(Object.keys(file.fnMap).length > 0, 'Function mappings must survive remapping')
    assert.ok(file.toSummary().lines.pct < 100)
  } finally { await rm(root, { recursive: true, force: true }) }
})
