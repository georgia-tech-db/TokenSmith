import assert from 'node:assert/strict'
import { test } from 'node:test'
import { mkdtemp, writeFile, readFile, readdir, rm } from 'node:fs/promises'
import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { requireTranspiledTs } from './ts-module-loader.mjs'
const { exportViaContainer } = requireTranspiledTs('src/main/selected-file-export.ts')

test('MAS export creates a new destination without giving Python the external path', async t => {
  const root = await mkdtemp(join(tmpdir(), 'mas-export-')); t.after(() => rm(root, { recursive: true, force: true }))
  const destination = join(root, 'new.tokensmith')
  await exportViaContainer(root, destination, async path => {
    assert.notEqual(path, destination)
    assert.ok(path.startsWith(join(root, 'library-export-')))
    await writeFile(path, 'complete archive')
  })
  assert.equal(await readFile(destination, 'utf8'), 'complete archive')
  assert.deepEqual(await readdir(root), ['new.tokensmith'])
})

test('failed export retains the existing destination and removes staging files', async t => {
  const root = await mkdtemp(join(tmpdir(), 'mas-export-error-')); t.after(() => rm(root, { recursive: true, force: true }))
  const destination = join(root, 'existing.tokensmith'); await writeFile(destination, 'previous archive')
  await assert.rejects(exportViaContainer(root, destination, async path => {
    await writeFile(path, 'incomplete'); throw Error('Export failed')
  }), /Export failed/)
  assert.equal(await readFile(destination, 'utf8'), 'previous archive')
  assert.deepEqual(await readdir(root), ['existing.tokensmith'])
})
