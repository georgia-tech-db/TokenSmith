import assert from 'node:assert/strict'
import test from 'node:test'
import { resolve } from 'node:path'
import { mergeTypescriptCoverage, desktopCoverageForSources } from '../../../scripts/merge-typescript-coverage.mjs'
function fixture(path, hits) {
  return { [path]: { path, statementMap: { 0: { start: { line: 2, column: 0 }, end: { line: 2, column: 10 } }, 1: { start: { line: 5, column: 0 }, end: { line: 5, column: 10 } } }, s: { 0: hits[0], 1: hits[1] }, fnMap: {}, f: {}, branchMap: {}, b: {} } }
}
test('overlapping runner coverage counts each source line once', () => {
  const map = mergeTypescriptCoverage([fixture('src/shared/preparation.ts', [1, 0]), fixture(resolve('src/shared/preparation.ts'), [0, 1])])
  assert.equal(map.files().length, 1)
  assert.deepEqual(map.getCoverageSummary().lines, { total: 2, covered: 2, skipped: 0, pct: 100 })
})
test('untested files stay in the combined denominator', () => {
  const map = mergeTypescriptCoverage([fixture('src/test.ts', [1, 1]), fixture('src/untested.tsx', [0, 0])])
  assert.equal(map.getCoverageSummary().lines.total, 4); assert.equal(map.getCoverageSummary().lines.pct, 50)
  assert.throws(() => mergeTypescriptCoverage([{}]), /No TypeScript/)
})
test('desktop hits preserve the executable-line inventory and cannot add dependency, comment, or type lines', () => {
  const path = resolve('src/example.ts')
  const base = mergeTypescriptCoverage([fixture(path, [1, 0]), fixture('src/untested.tsx', [0, 0])])
  const input = fixture(path, [1, 1])
  input[path].statementMap[2] = { start: { line: 3, column: 0 }, end: { line: 3, column: 30 } }
  input[path].s[2] = 1
  Object.assign(input, fixture('node_modules/dependency.ts', [1, 1]))
  const measured = desktopCoverageForSources(input, base)
  const merged = mergeTypescriptCoverage([base.toJSON(), measured.toJSON()])
  assert.equal(merged.getCoverageSummary().lines.total, 4)
  assert.equal(merged.getCoverageSummary().lines.covered, 2)
  assert.equal(measured.files().length, 1)
  assert.equal(measured.fileCoverageFor(path).getLineCoverage()[3], undefined)
  assert.equal(merged.fileCoverageFor(resolve('src/untested.tsx')).toSummary().lines.covered, 0)
})
