import assert from 'node:assert/strict'
import { test } from 'node:test'
import { mkdtemp, readFile, realpath, symlink, writeFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { macDistribution } from '../../../scripts/mac-distribution.mjs'
import { requireTranspiledTs } from './ts-module-loader.mjs'
const { SecurityScopedFiles } = requireTranspiledTs('src/main/security-scoped-files.ts')
const { assertOllamaManagementAllowed, isMacAppStore } = requireTranspiledTs('src/main/distribution.ts')

test('MAS signing fails closed without credentials; unsigned and DMG channels stay separate', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'mas-signing-')); t.after(() => rm(dir, { recursive: true, force: true }))
  assert.equal(macDistribution([], {}).channel, 'mac')
  assert.equal(macDistribution(['--mas-unsigned'], {}).channel, 'mas-unsigned')
  assert.throws(() => macDistribution(['--mas'], {}), /requires/)
  assert.throws(() => macDistribution(['--mas', '--mas-unsigned'], {}), /not both/)
  assert.throws(() => macDistribution(['--mas'], { TOKENSMITH_SKIP_CODESIGN: '1' }), /cannot skip/)
  const profile = join(dir, 'test.provisionprofile'); await writeFile(profile, 'test fixture')
  const env = { TOKENSMITH_MAS_IDENTITY: 'Apple Development: Test', TOKENSMITH_MAS_PROFILE: profile }
  assert.equal(macDistribution(['--mas'], env).channel, 'mas-development')
  assert.throws(() => macDistribution(['--mas'], { ...env, TOKENSMITH_MAS_TYPE: 'distribution' }), /INSTALLER/)
  assert.throws(() => macDistribution(['--mas'], { ...env, TOKENSMITH_MAS_BUNDLE_ID: 'invalid/id' }), /Invalid/)
})

test('MAS management policy uses Electron runtime, never environment overrides', () => {
  const before = process.mas
  try {
    process.mas = false; assert.doesNotThrow(assertOllamaManagementAllowed)
    process.mas = true; assert.equal(isMacAppStore(), true)
    assert.throws(assertOllamaManagementAllowed, /outside TokenSmith/)
  } finally { if (before === undefined) delete process.mas; else process.mas = before }
})

test('selected file access persists, restores independently, and releases replaced grants', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'mas-files-')); t.after(() => rm(dir, { recursive: true, force: true }))
  const file = join(dir, 'selected.json'), started = [], stopped = [], errors = []
  const start = token => { if (token === 'expired') throw Error('stale'); started.push(token); return () => stopped.push(token) }
  const access = new SecurityScopedFiles(file, start)
  await access.restore()
  await access.remember(['/book'], ['one'])
  await access.remember(['/book'], ['one'])
  await access.remember(['/book'], ['two'])
  assert.deepEqual(started, ['one', 'two']); assert.deepEqual(stopped, ['one'])
  await assert.rejects(access.remember(['/no-grant'], []), /select/)
  await access.remember(['/folder'], ['three'])
  assert.deepEqual(JSON.parse(await readFile(file, 'utf8')), [['/book', 'two'], ['/folder', 'three']])
  access.close(); assert.deepEqual(stopped, ['one', 'two', 'three'])
  await writeFile(file, JSON.stringify([['/bad', 'expired'], ['/good', 'four']]))
  const restored = new SecurityScopedFiles(file, start, path => errors.push(path))
  await restored.restore(); assert.deepEqual(errors, ['/bad']); assert.equal(started.at(-1), 'four')
  restored.close(); assert.equal(stopped.at(-1), 'four')
})

test('workers receive fresh transferable bookmarks, never persistent app-scoped bookmarks', async t => {
  const { pythonFileAccess, setPythonFileAccess } = requireTranspiledTs('src/main/python/file-access.ts')
  assert.deepEqual(pythonFileAccess({}), {})
  const dir = await mkdtemp(join(tmpdir(), 'mas-transfer-')); t.after(() => rm(dir, { recursive: true, force: true }))
  const file = join(dir, 'selected.json'), released = []
  const grants = new SecurityScopedFiles(file, token => () => released.push(token), () => {}, path => `transfer:${path}`)
  setPythonFileAccess(paths => grants.workerBookmarks(paths))
  await grants.remember(['/first'], ['persistent-one'])
  assert.deepEqual(pythonFileAccess({path: '/first/note.md'}), { fileAccessBookmarks: ['transfer:/first'] })
  await grants.remember(['/second'], ['persistent-two'])
  assert.deepEqual(pythonFileAccess({path: '/second/new.pdf'}).fileAccessBookmarks, ['transfer:/second'])
  assert.deepEqual(pythonFileAccess({path: '/second-backup/note'}).fileAccessBookmarks, [])
  assert.deepEqual(pythonFileAccess({userDataPath: '/first', sources: {a: '/second/a.pdf'}}).fileAccessBookmarks,
    ['transfer:/first', 'transfer:/second'])
  grants.close()
  const restored = new SecurityScopedFiles(file, () => () => {}, () => {}, path => `new-session:${path}`)
  await restored.restore()
  assert.deepEqual(restored.workerBookmarks(['/first', '/second']), ['new-session:/first', 'new-session:/second'])
  restored.close()
  assert.deepEqual(pythonFileAccess({path: '/first'}).fileAccessBookmarks, [])
})

test('failed bookmark sharing releases the new grant and permits a later selection', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'mas-transfer-error-')); t.after(() => rm(dir, { recursive: true, force: true }))
  const stopped = []
  const grants = new SecurityScopedFiles(join(dir, 'selected.json'), token => () => stopped.push(token), () => {},
    path => { if (path === '/bad') throw Error('Select again'); return path })
  await assert.rejects(grants.remember(['/bad'], ['bad-token']), /Select again/)
  assert.deepEqual(stopped, ['bad-token'])
  assert.deepEqual(grants.workerBookmarks(['/bad', '/good']), [])
  await grants.remember(['/good'], ['good-token'])
  assert.deepEqual(grants.workerBookmarks(['/bad', '/good']), ['/good'])
  grants.close()
})

test('a selected library alias matches the canonical path used by the collection registry', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'mas-library-')); t.after(() => rm(dir, { recursive: true, force: true }))
  const alias = join(dir, 'library-alias')
  await symlink(dir, alias, 'junction')
  const grants = new SecurityScopedFiles(join(dir, 'selected.json'), () => () => {}, () => {}, () => 'library-grant')
  await grants.remember([alias], ['persistent'])
  assert.deepEqual(grants.workerBookmarks([join(await realpath(dir), 'collection.json')]), ['library-grant'])
})
