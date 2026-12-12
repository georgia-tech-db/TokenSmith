import { appendFileSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { join, relative, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

function count(covered, total) {
  if (!Number.isInteger(covered) || !Number.isInteger(total) || covered < 0 || total < covered) {
    throw new Error('Invalid coverage counts')
  }
  return { covered, total, percent: total ? 100 * covered / total : 0 }
}

function sum(files) {
  const result = count(files.reduce((n, file) => n + file.covered, 0), files.reduce((n, file) => n + file.total, 0))
  if (!result.total) throw new Error('Coverage report is empty')
  return result
}

export function summarizeCoverage(ts, python, unit = ts, desktop = false) {
  const tsFiles = Object.entries(ts).filter(([path]) => path !== 'total').map(([path, data]) => ({
    path: relative(process.cwd(), resolve(path)).replaceAll('\\', '/'),
    ...count(data.lines.covered, data.lines.total)
  }))
  const pythonFiles = Object.entries(python.files).map(([path, data]) => ({
    path: path.replaceAll('\\', '/'), ...count(data.summary.covered_lines, data.summary.num_statements)
  }))
  const typescript = sum(tsFiles)
  const rendererFiles = tsFiles.filter(file => file.path.startsWith('src/renderer/'))
  const renderer = count(rendererFiles.reduce((n, file) => n + file.covered, 0), rendererFiles.reduce((n, file) => n + file.total, 0))
  const py = sum(pythonFiles)
  const unitRenderer = sum(Object.entries(unit).filter(([path]) => path !== 'total').map(([, data]) => count(data.lines.covered, data.lines.total)))
  const badge = (label, value) => ({ schemaVersion: 1, label, message: `${value.percent.toFixed(1)}%`,
    color: value.percent >= 80 ? 'brightgreen' : value.percent >= 60 ? 'yellow' : 'orange' })
  return {
    typescript, renderer, python: py, unitRenderer, desktop,
    files: [...tsFiles, ...pythonFiles].sort((a, b) => a.path.localeCompare(b.path)),
    badges: {
      typescript: badge('frontend TS coverage', typescript),
      python: badge('backend Python coverage', py)
    }
  }
}

function sourceFiles(directory, matches) {
  return readdirSync(directory, { withFileTypes: true }).flatMap(entry => {
    const path = join(directory, entry.name)
    return entry.isDirectory() ? sourceFiles(path, matches) : matches(path) ? [path.replaceAll('\\', '/')] : []
  })
}

export function checkInventory(report, expected) {
  const paths = report.files.map(file => file.path)
  const missing = expected.filter(path => !paths.includes(path))
  const extra = paths.filter(path => !expected.includes(path))
  if (missing.length || extra.length || new Set(paths).size !== paths.length) {
    throw new Error(`Coverage scope mismatch: missing ${missing.join(', ')}; unexpected ${extra.join(', ')}`)
  }
}

export function formatReport(report) {
  const row = (label, data) => `| ${label} | ${data.covered}/${data.total} | ${data.total ? `${data.percent.toFixed(1)}%` : '—'} |`
  return [
    '## Automated-Test Line Coverage', '',
    '| Scope | Covered / total lines | Coverage |', '| --- | ---: | ---: |',
    row('Frontend / Electron (TypeScript / TSX)', report.typescript), row('Renderer only (included above)', report.renderer),
    ...(report.desktop ? [row('TypeScript unit + renderer suites alone', report.unitRenderer)] : []), row('Backend (Python)', report.python), '',
    'Includes untested runtime files in `src/` and `python_engine/`; excludes TypeScript declaration files. Type-only modules remain in the inventory with zero executable lines.',
    'TypeScript coverage includes the UI, Electron main/preload, and shared modules, not only the renderer.',
    `TypeScript combines source-mapped c8 unit tests and Vitest renderer tests${report.desktop ? ', plus Electron main and cloud-journey renderer execution from the desktop suite' : ''}; Python uses coverage.py.`,
    report.desktop ? 'Desktop execution is merged by source location, never by adding percentages. Browser-only setup checks remain outside this report. This is not an answer-accuracy score.'
      : 'Desktop coverage was not collected for this report. Run test:coverage:desktop after test:coverage:ts to include it. This is not an answer-accuracy score.', '',
    '<details><summary>Per-file coverage</summary>', '',
    '| File | Covered / total lines | Coverage |', '| --- | ---: | ---: |',
    ...report.files.map(file => row(`\`${file.path}\``, file)), '', '</details>', ''
  ].join('\n')
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const read = path => JSON.parse(readFileSync(path, 'utf8'))
  const report = summarizeCoverage(read('.coverage-reports/typescript/coverage-summary.json'), read('.coverage-reports/python.json'),
    read('.coverage-reports/typescript-unit/coverage-summary.json'), read('.coverage-reports/typescript/suites.json').desktop)
  checkInventory(report, [
    ...sourceFiles('src', path => /\.tsx?$/.test(path) && !path.endsWith('.d.ts')),
    ...sourceFiles('python_engine', path => path.endsWith('.py'))
  ])
  const summary = formatReport(report)
  writeFileSync('.coverage-reports/summary.md', summary)
  for (const [language, badge] of Object.entries(report.badges)) {
    writeFileSync(`.coverage-reports/${language}-coverage.json`, JSON.stringify(badge))
  }
  if (process.env.GITHUB_STEP_SUMMARY) appendFileSync(process.env.GITHUB_STEP_SUMMARY, summary)
  if (process.env.GITHUB_OUTPUT) appendFileSync(process.env.GITHUB_OUTPUT, `report=${JSON.stringify({ badges: report.badges, summary })}\n`)
  console.log(summary.split('<details>')[0])
}
