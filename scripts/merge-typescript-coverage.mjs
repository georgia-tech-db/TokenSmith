import { readFileSync, mkdirSync, existsSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import libCoverage from 'istanbul-lib-coverage'
import libReport from 'istanbul-lib-report'
import reports from 'istanbul-reports'
import { removeTypeOnlyCoverage } from './coverage-source.mjs'

// Keep the same source-line inventory for before/after comparisons. Bundled V8 maps
// can include comments and erased types; these are not additional executable lines.
// All application files already exist in the all-files unit/renderer map.
export function desktopCoverageForSources(input, sourceMap) {
  const desktop = libCoverage.createCoverageMap({})
  const available = new Set(sourceMap.files())
  for (const [path, data] of Object.entries(input)) {
    const absolute = resolve(path)
    if (!available.has(absolute)) continue
    const lines = new Set(Object.keys(sourceMap.fileCoverageFor(absolute).getLineCoverage()).map(Number))
    const file = libCoverage.createFileCoverage(structuredClone(data))
    file.data.path = absolute
    for (const [id, statement] of Object.entries(file.data.statementMap)) {
      if (!lines.has(statement.start.line)) { delete file.data.statementMap[id]; delete file.data.s[id] }
    }
    desktop.addFileCoverage(file)
  }
  return desktop
}

// Merge execution maps, never percentages or summary totals. Both runners remap to source.
export function mergeTypescriptCoverage(inputs) {
  const merged = libCoverage.createCoverageMap({})
  for (const input of inputs) {
    const map = libCoverage.createCoverageMap(input)
    for (const path of map.files()) {
      const file = map.fileCoverageFor(path)
      file.data.path = resolve(path)
      merged.addFileCoverage(file)
    }
  }
  if (!merged.files().length) throw new Error('No TypeScript coverage was collected')
  return removeTypeOnlyCoverage(merged, path => existsSync(path) ? readFileSync(path, 'utf8') : undefined)
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const desktop = process.argv.includes('--desktop')
  const read = directory => JSON.parse(readFileSync(`.coverage-reports/${directory}/coverage-final.json`, 'utf8'))
  const inputs = ['typescript-node', 'renderer'].map(read)
  function report(map, dir) {
    mkdirSync(dir, { recursive: true })
    const context = libReport.createContext({ dir, coverageMap: map })
    for (const reporter of ['json', 'json-summary', 'lcovonly', 'text-summary']) reports.create(reporter).execute(context)
  }
  report(mergeTypescriptCoverage(inputs), '.coverage-reports/typescript-unit')
  if (desktop) {
    const measured = desktopCoverageForSources(read('desktop/bundles'), mergeTypescriptCoverage(inputs))
    if (!measured.files().length) throw Error('No desktop coverage mapped to application sources')
    report(measured, '.coverage-reports/desktop')
    inputs.push(measured.toJSON())
  }
  report(mergeTypescriptCoverage(inputs), '.coverage-reports/typescript')
  writeFileSync('.coverage-reports/typescript/suites.json', JSON.stringify({ desktop }))
}
