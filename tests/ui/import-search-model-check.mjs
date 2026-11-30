import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createRequire } from 'node:module'
import { mkdir, mkdtemp, realpath, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { startDesktopCoverage } from '../helpers/desktop-coverage.mjs'
import { onboardingModelServer } from '../helpers/cloud-onboarding-server.mjs'

const { _electron: electron } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright')
const root = await realpath(await mkdtemp(join(tmpdir(), 'tokensmith-import-model-')))
const local = await onboardingModelServer('ollama')
const cloud = await onboardingModelServer()
const python = process.env.PYTHON_PATH || resolve(process.platform === 'win32' ? 'app_runtime/python/python.exe' : 'app_runtime/python/bin/python')
const app = await electron.launch({ executablePath: createRequire(import.meta.url)('electron'), args: [process.cwd(), '--user-data-dir=' + join(root, 'student')] })
let finishCoverage
try {
  const page = await app.firstWindow()
  finishCoverage = await startDesktopCoverage(app, page)
  page.setDefaultTimeout(20000)
  await page.getByRole('navigation', { name: 'Primary navigation' }).getByRole('button', { name: 'Libraries', exact: true }).click()
  const warning = page.getByRole('alert').filter({ hasText: 'TS-PREP-004' })
  async function importModel(name, spec) {
    const folder = join(root, name)
    await mkdir(folder)
    execFileSync(python, ['-c', `import json, sys
from pathlib import Path
from tests.python.test_tokensmith_library_archive import LibraryArchiveTests
LibraryArchiveTests().export(Path(sys.argv[1]), json.loads(sys.argv[2]))`, folder, JSON.stringify({ ...spec, role: 'embedder', id: 'exporter-' + name })])
    // Recovery must use the portable copy, even after losing access to the author's computer.
    await rm(join(folder, 'originals'), { recursive: true })
    await app.evaluate(({ dialog }, file) => { dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [file] }) }, join(folder, 'abc.tokensmith'))
    await page.getByRole('button', { name: 'Import Existing Library' }).click()
    await page.getByText('Library imported.', { exact: true }).waitFor()
    return page.evaluate(async () => {
      const [library] = await window.tokensmith.listCollections()
      return (await window.tokensmith.listMaterials()).find(m => m.collectionId === library.id)
    })
  }
  async function search(materialId, mode) {
    return page.evaluate(async ({ materialId, mode }) => {
      const material = (await window.tokensmith.listMaterials()).find(m => m.id === materialId)
      const state = await window.tokensmith.loadAppState()
      return (await window.tokensmith.searchLibrary('Buffer pools', [material], 4, state.models, mode)).sources
    }, { materialId, mode })
  }
  const cloudSpec = { name: 'Study cloud embedder', engine: 'remote', providerId: 'custom', apiKey: 'exporter-only-fixture', baseUrl: cloud.baseUrl, remoteModelName: 'study-embedding' }
  const first = await importModel('cloud', cloudSpec)
  await warning.getByText(cloudSpec.name, { exact: true }).waitFor()
  assert.ok((await search(first.id, 'keyword')).length)
  await warning.getByRole('button', { name: 'Connect search model' }).click()
  const dialog = page.getByRole('dialog')
  await dialog.getByRole('button', { name: /^Custom connection/ }).click()
  await dialog.getByLabel('API address').fill(cloud.baseUrl)
  await dialog.getByLabel('Custom connection API key', { exact: true }).fill('fixture-only')
  await dialog.getByLabel('Save connection').selectOption('session')
  await dialog.getByRole('button', { name: 'Connect and find models' }).click()
  await dialog.getByRole('radio', { name: 'study-embedding', exact: true }).check()
  await dialog.getByRole('button', { name: 'Use this model' }).click()
  await warning.waitFor({ state: 'hidden' })
  assert.ok((await search(first.id, 'vector')).length)
  const inventory = await page.evaluate(async () => {
    const state = await window.tokensmith.loadAppState()
    const model = state.models.find(m => m.engine === 'remote')
    return window.tokensmith.libraryEmbeddingModels([model, { ...model, id: 'another-endpoint', baseUrl: model.baseUrl + '/other' },
      { ...model, id: 'lost-key', connectionId: 'missing-connection' }])
  })
  assert.deepEqual(inventory.map(m => m.available), [true, false, false])
  assert.deepEqual(inventory.map(m => m.key === first.embeddingModel), [true, false, true])

  await page.getByRole('button', { name: 'All libraries' }).click()
  const localName = 'course-embedding:v1'
  local.installedModels.add('course-embedding:v2')
  const second = await importModel('local', { name: 'Ollama ' + localName, engine: 'ollama', ollamaBaseUrl: local.baseUrl, ollamaModelName: localName })
  await warning.getByText('Ollama ' + localName).waitFor()
  await warning.getByLabel('Original Ollama address').fill(local.baseUrl)
  await warning.getByRole('button', { name: 'Install search model' }).click()
  await warning.waitFor({ state: 'hidden' })
  assert.ok(local.requests.some(r => r.url === '/api/pull' && r.body.model === localName))
  assert.ok((await search(second.id, 'vector')).length)
  assert.ok(local.requests.some(r => r.kind === 'embeddings' && r.body.model === localName))

  // Reopening must check the actual installation, even when the saved profile still says ready.
  local.installedModels.delete(localName)
  await page.getByRole('button', { name: 'All libraries' }).click()
  await page.getByRole('button', { name: 'View documents' }).first().click()
  await warning.getByRole('button', { name: 'Reindex with another model' }).click()
  await page.getByRole('button', { name: 'Basic Chunking', exact: true }).click()
  const replacement = inventory[0].id
  await page.getByLabel('Search model', { exact: true }).selectOption(replacement)
  await page.getByRole('button', { name: 'Reindex with selected model' }).click()
  await page.waitForFunction(async ({ id, key }) => (await window.tokensmith.listMaterials()).some(m => m.id === id && m.embeddingModel === key),
    { id: second.id, key: first.embeddingModel }, { timeout: 30000 })
  await warning.waitFor({ state: 'hidden' })
  assert.ok((await search(second.id, 'vector')).length)
  assert.equal((await page.evaluate(() => window.tokensmith.studyDocuments())).length, 2)
  console.log('PASS: imported cloud and local search, exact model and credential checks, installation, and reindex from portable originals.')
} finally {
  try { await finishCoverage?.() } finally { await app.close() }
  await Promise.all([local.close(), cloud.close()])
  await rm(root, { recursive: true, force: true })
}
