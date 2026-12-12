import assert from 'node:assert/strict'
import test from 'node:test'
import coverage from 'istanbul-lib-coverage'
import { hasRuntimeCode, removeTypeOnlyCoverage } from '../../../scripts/coverage-source.mjs'

for (const source of [
  'export interface Model { name: string }; export type Id = string',
  'import type { X } from "./x"; export type { X };',
  'declare const runtime: string; export { type Missing } from "./types";',
  '// documentation only\nexport {};'
]) test(`type-only modules have no executable lines: ${source}`, () => assert.equal(hasRuntimeCode(source, 'types.ts'), false))
for (const source of [
  'import "./register";', 'export { model } from "./models";', 'export const enabled = true;',
  'export enum Mode { Basic, AI }', 'export function neverCalled() { return 1 }',
  'export const View = () => <button>Upload</button>;'
]) test(`runtime code remains in coverage: ${source}`, () => assert.equal(hasRuntimeCode(source, 'component.tsx'), true))
test('type-only normalization retains inventory and never removes an untested runtime module', () => {
  const make = path => ({ path, statementMap: { 0: { start: { line: 1, column: 0 }, end: { line: 1, column: 40 } } }, s: { 0: 0 }, fnMap: {}, f: {}, branchMap: {}, b: {} })
  const map = coverage.createCoverageMap({ 'types.ts': make('types.ts'), 'untested.ts': make('untested.ts') })
  removeTypeOnlyCoverage(map, path => path === 'types.ts' ? 'export interface Model {}' : 'export const model = 1')
  assert.deepEqual(map.files(), ['types.ts', 'untested.ts'])
  assert.equal(map.fileCoverageFor('types.ts').toSummary().lines.total, 0)
  assert.equal(map.fileCoverageFor('untested.ts').toSummary().lines.total, 1)
  assert.equal(map.getCoverageSummary().lines.pct, 0)
})
