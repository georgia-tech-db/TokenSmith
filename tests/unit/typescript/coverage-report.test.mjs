import assert from 'node:assert/strict'
import test from 'node:test'
import { checkInventory, formatReport, summarizeCoverage } from '../../../scripts/coverage-report.mjs'

function fixture() {
  return summarizeCoverage({
    total: { lines: { covered: 90, total: 100 } },
    'src/test.ts': { lines: { covered: 90, total: 100 } },
    'src/untested.tsx': { lines: { covered: 0, total: 800 } }
  }, { files: { 'python_engine/test.py': { summary: { covered_lines: 40, num_statements: 100, percent_covered: 70 } } } })
}

test('coverage reports languages separately, including untested files, not branch percentages', () => {
  const report = fixture()
  assert.equal(report.typescript.percent, 10)
  assert.equal(report.typescript.total, 900)
  assert.equal(report.badges.typescript.message, '10.0%')
  assert.equal(report.badges.python.message, '40.0%')
  assert.equal(report.python.percent, 40)
  assert.doesNotMatch(formatReport(report), /Combined/)
  assert.match(formatReport(report), /src\/untested.tsx/)
})

test('coverage fails closed for empty, invalid, incomplete or unexpected reports', () => {
  assert.throws(() => summarizeCoverage({}, { files: {} }), /empty/)
  assert.throws(() => summarizeCoverage({ a: { lines: { covered: 10, total: 2 } } }, { files: {} }), /Invalid/)
  const report = fixture()
  const paths = report.files.map(file => file.path)
  checkInventory(report, paths)
  assert.throws(() => checkInventory(report, [...paths, 'src/missing.ts']), /missing.ts/)
  assert.throws(() => checkInventory(report, paths.slice(1)), /unexpected/)
  assert.throws(() => checkInventory({ files: [...report.files, report.files[0]] }, paths), /mismatch/)
})

test('desktop reporting keeps the comparable unit/renderer measurement separate', () => {
  const unit = { 'src/renderer/view.tsx': { lines: { covered: 30, total: 100 } } }
  const combined = { 'src/renderer/view.tsx': { lines: { covered: 80, total: 100 } } }
  const python = { files: { 'python_engine/test.py': { summary: { covered_lines: 1, num_statements: 1 } } } }
  const report = summarizeCoverage(combined, python, unit, true)
  assert.equal(report.typescript.percent, 80)
  assert.equal(report.unitRenderer.percent, 30)
  assert.equal(report.renderer.percent, 80)
  const text = formatReport(report)
  assert.match(text, /TypeScript unit \+ renderer suites alone.*30\/100/)
  assert.match(text, /Desktop execution is merged by source location/)
  assert.doesNotMatch(text, /Desktop coverage was not collected/)
})

test('type-only zero-line entries retain inventory without depressing runtime coverage', () => {
  const report = summarizeCoverage({
    'src/runtime.ts': { lines: { covered: 1, total: 2 } },
    'src/types.ts': { lines: { covered: 0, total: 0 } }
  }, { files: { 'python_engine/test.py': { summary: { covered_lines: 1, num_statements: 1 } } } })
  assert.equal(report.typescript.percent, 50)
  checkInventory(report, ['src/runtime.ts', 'src/types.ts', 'python_engine/test.py'])
  assert.match(formatReport(report), /Type-only modules remain in the inventory with zero executable lines/)
  assert.match(formatReport(report), /`src\/types.ts` \| 0\/0 \| —/)
  assert.match(formatReport(report), /Desktop coverage was not collected/)
})
