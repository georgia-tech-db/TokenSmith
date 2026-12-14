import assert from 'node:assert/strict'
import { mkdtemp, writeFile, readFile, realpath, mkdir, rm, rename } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createRequire } from 'node:module'
import { execFileSync } from 'node:child_process'
import { onboardingModelServer, documentText } from '../helpers/cloud-onboarding-server.mjs'
import { startDesktopCoverage } from '../helpers/desktop-coverage.mjs'
const { _electron: electron } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright')
const require = createRequire(import.meta.url)
const root = await realpath(await mkdtemp(join(tmpdir(), 'tokensmith-pdf-recovery-')))
const provider = await onboardingModelServer()
let application, page
let finishCoverage = async () => {}
function pdf(path, kind = 'valid') {
  execFileSync('app_runtime/python/bin/python', ['tests/helpers/pdf-fixtures.py', path, kind, documentText])
}
async function stateWhen(check) {
  const deadline = Date.now() + 30000
  let state
  do {
    state = await page.evaluate(() => window.tokensmith.loadAppState())
    if (check(state)) return state
    await new Promise(resolve => setTimeout(resolve, 50))
  } while (Date.now() < deadline)
  throw Error(`State never recovered: ${JSON.stringify(state.materials)}`)
}
async function select(path) {
  await application.evaluate(({ dialog }, path) => { dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [path] }) }, path)
}
async function add(path, kind = 'file') {
  await select(path)
  await page.getByRole('button', { name: 'Add documents', exact: true }).click()
  const form = page.getByRole('region', { name: 'Prepare document folder' })
  await form.getByRole('button', { name: kind === 'folder' ? 'Choose folder' : 'Choose file', exact: true }).click()
  await form.getByRole('button', { name: 'Basic Chunking', exact: true }).click()
  await form.getByRole('button', { name: 'Add documents', exact: true }).click()
  await form.waitFor({ state: 'hidden' })
}
async function details(title) {
  await page.locator('.library-collection-row').filter({ hasText: title }).getByRole('button', { name: 'Details', exact: true }).click()
}
async function allDocuments() {
  const back = page.getByRole('button', { name: 'All documents', exact: true })
  if (await back.isVisible()) await back.click()
  await page.getByRole('button', { name: 'Add documents', exact: true }).waitFor()
}
try {
  application = await electron.launch({ executablePath: require('electron'), args: [process.cwd(), `--user-data-dir=${join(root, 'profile')}`] })
  page = await application.firstWindow(); page.setDefaultTimeout(15000)
  finishCoverage = await startDesktopCoverage(application, page)
  const errors = []; page.on('pageerror', error => errors.push(error.message))
  await application.evaluate(({ ipcMain }) => {
    globalThis.localModelCalls = []
    ipcMain.removeHandler('ollama:status'); ipcMain.handle('ollama:status', () => ({ running: false, installedApp: false, models: [] }))
    for (const channel of ['ollama:pull-model', 'ollama:start-service', 'ollama:open-app', 'ollama:open-download-page']) {
      ipcMain.removeHandler(channel); ipcMain.handle(channel, () => { globalThis.localModelCalls.push(channel); throw Error('Local models forbidden in cloud recovery tests') })
    }
  })
  await page.getByRole('button', { name: 'Add documents', exact: true }).waitFor()
  // Existing accounts are connected through the real credential service; UI connection creation
  // is covered by cloud-onboarding-check. Nothing intercepts preparation, storage, or search.
  await page.evaluate(async baseUrl => {
    const connect = async (role, modelName) => {
      const result = await window.tokensmith.connectCloudGenerator({ providerId: 'custom', baseUrl, apiKey: 'fixture-only', remember: false, role, modelName })
      if (!result.ok) throw Error(result.error.message)
      return result.value
    }
    const chat = await connect('generator', 'gemma-fixture'), search = await connect('embedder', 'study-embedding')
    const state = await window.tokensmith.loadAppState()
    state.models = [chat, search]; state.selectedModelId = chat.id; state.selectedEmbeddingModelId = search.id
    state.settings.application.defaultModelId = chat.id; state.settings.application.suggestionMode = 'off'
    await window.tokensmith.saveAppState(state)
  }, provider.baseUrl)
  await page.reload()
  const originalPath = join(root, 'Original.pdf'); pdf(originalPath)
  const originalBytes = await readFile(originalPath)
  await select(originalPath)
  await page.getByRole('button', { name: 'Add documents', exact: true }).click()
  const form = page.getByRole('region', { name: 'Prepare document folder' })
  await form.getByRole('button', { name: 'Choose file' }).click()
  await form.getByRole('button', { name: 'Basic Chunking' }).click()
  await form.getByRole('button', { name: 'Create library' }).click()
  // The first library is ready before its document selection is persisted.
  const initial = await stateWhen(s => s.materials.some(m => m.path === originalPath && m.status === 'ready' &&
    s.studyScope?.length === 1 && s.studyScope[0].materialId === m.id))
  const original = initial.materials[0]
  await page.getByRole('button', { name: 'View documents', exact: true }).click()

  // Exercise the real source resolver, IPC error code, native picker, and mapping repair.
  const moved = join(root, 'Moved'); await mkdir(moved)
  const movedOriginal = join(moved, 'Original.pdf'); await rename(originalPath, movedOriginal)
  await page.locator('.library-collection-row').filter({ hasText: 'Original' }).getByRole('button', { name: 'Read', exact: true }).click()
  await page.getByText('Error code: TS-FILE-002').waitFor()
  const wrong = join(root, 'Wrong'); await mkdir(wrong); await select(wrong)
  await page.getByRole('button', { name: 'Locate original folder' }).click()
  await page.getByText(/original file is not in this folder/).waitFor()
  await select(moved)
  await page.getByRole('button', { name: 'Locate original folder' }).click()
  await page.getByRole('button', { name: 'Close PDF viewer' }).waitFor()
  await page.getByRole('button', { name: 'Close PDF viewer' }).click()
  await rename(movedOriginal, originalPath)
  await page.evaluate(({ id, root, sourcePath }) => window.tokensmith.locateCollectionFolder(id, root, sourcePath), {id: original.id, root, sourcePath: originalPath})
  console.log('PASS: missing-file recovery rejects a wrong folder and reopens the relocated PDF')

  for (const kind of ['corrupt', 'empty', 'encrypted', 'blank', 'scanned']) {
    const path = join(root, `${kind}.pdf`); pdf(path, kind)
    const brokenBytes = await readFile(path)
    const beforeRequests = provider.requests.length
    await add(path)
    const failed = await stateWhen(s => s.materials.some(m => m.path === path && m.status === 'needsReview'))
    assert.equal(failed.materials.find(m => m.id === original.id).status, 'ready')
    assert.deepEqual(failed.studyScope, initial.studyScope, 'A failed second import must not change the selected study documents')
    assert.equal(provider.requests.slice(beforeRequests).filter(r => ['embeddings', 'ocr', 'chunking'].includes(r.kind)).length, 0, 'Unreadable PDFs must fail before billable preparation')
    assert.deepEqual(await readFile(path), brokenBytes, 'Preparation never modifies the source PDF')
    await details(kind)
    const message = kind === 'encrypted' ? /Save an unlocked copy/ : ['blank', 'scanned'].includes(kind) ? /PDF needs OCR|Set OCR to Yes/ : /new copy|could not be read/i
    await page.getByText(message).first().waitFor()
    const replacement = kind === 'encrypted' ? join(root, 'unlocked.pdf') : path
    if (kind === 'scanned') {
      await page.getByRole('group', { name: 'OCR', exact: true }).getByRole('button', { name: 'Yes' }).click()
      await page.getByRole('button', { name: 'Gemma OCR', exact: true }).click()
    } else pdf(replacement)
    if (kind === 'encrypted') {
      await select(replacement)
      await page.getByRole('button', { name: 'Choose replacement file' }).click()
    } else await page.getByRole('button', { name: 'Resume preparation', exact: true }).first().click()
    const repaired = await stateWhen(s => s.materials.some(m => m.path === replacement && m.status === 'ready'))
    const originalFailure = failed.materials.find(m => m.path === path)
    assert.equal(repaired.materials.find(m => m.path === replacement).collectionId, originalFailure.collectionId)
    assert.equal(repaired.materials.length, failed.materials.length, 'A replacement must recover the existing upload')
    if (kind === 'encrypted') assert.deepEqual(await readFile(path), brokenBytes)
    assert.equal(repaired.materials.filter(m => m.path === replacement).length, 1, 'Retry must not duplicate the material')
    assert.equal((await page.evaluate(() => window.tokensmith.listCollections())).length, 1, 'Retry must not create another library')
    const docs = await page.evaluate(() => window.tokensmith.studyDocuments())
    assert.equal(docs.filter(d => d.path === replacement).length, 1)
    if (kind === 'scanned') {
      assert.ok(provider.requests.slice(beforeRequests).some(r => r.kind === 'ocr'), 'Scanned PDF uses cloud image transcription')
      assert.deepEqual(await readFile(path), brokenBytes)
    }
    await allDocuments()
    console.log(`PASS: ${kind} PDF fails before search, preserves the existing library, and recovers without duplicates`)
  }

  const embedPath = join(root, 'Embedding retry.md'); await writeFile(embedPath, documentText)
  provider.failures.embeddings = 1
  await add(embedPath)
  await stateWhen(s => s.materials.some(m => m.path === embedPath && m.status === 'needsReview'))
  const beforeDocs = await page.evaluate(() => window.tokensmith.studyDocuments())
  assert.ok(!beforeDocs.some(d => d.path === embedPath), 'A failed embedding must not publish an incomplete document')
  await details('Embedding retry'); await page.getByRole('button', { name: 'Resume preparation', exact: true }).first().click()
  await stateWhen(s => s.materials.some(m => m.path === embedPath && m.status === 'ready'))
  assert.equal((await page.evaluate(() => window.tokensmith.studyDocuments())).filter(d => d.path === embedPath).length, 1)
  await allDocuments()
  console.log('PASS: embedding failure preserves existing sources and retries into one searchable document')

  const folder = join(root, 'Mixed folder'); await mkdir(folder)
  const good = join(folder, 'good.md'), bad = join(folder, 'broken.pdf')
  await writeFile(good, documentText); pdf(bad, 'corrupt')
  await add(folder, 'folder')
  const partial = await stateWhen(s => s.materials.some(m => m.path === folder && m.status === 'ready'))
  const mixed = partial.materials.find(m => m.path === folder)
  assert.equal(mixed.preparationIssueCount, 1)
  let report = await page.evaluate(m => window.tokensmith.preparationReport(m.path, undefined, m.id), mixed)
  assert.equal(report.documents.find(d => d.path === bad).status, 'needsReview')
  assert.ok((await page.evaluate(() => window.tokensmith.studyDocuments())).some(d => d.path === good))
  await details('good')
  await page.getByRole('button', { name: 'Review failed document' }).click()
  await page.getByRole('heading', { name: 'broken', exact: true }).first().waitFor()
  pdf(bad)
  await page.getByRole('button', { name: 'Retry with corrected file in folder' }).click()
  await stateWhen(s => s.materials.some(m => m.path === folder && m.status === 'ready' && m.preparationIssueCount === 0))
  const beforeUpdate = await page.evaluate(() => window.tokensmith.studyDocuments())
  pdf(bad, 'corrupt')
  await page.locator('.library-preparation-settings').getByText('Model and preparation settings').click()
  await page.locator('.library-preparation-settings').getByRole('button', { name: 'Save and prepare', exact: true }).click()
  await stateWhen(s => s.materials.some(m => m.path === folder && m.status === 'needsReview'))
  assert.deepEqual(await page.evaluate(() => window.tokensmith.studyDocuments()), beforeUpdate, 'A failed folder update must preserve the previous published index')
  await page.getByText(/previous index is still available/).first().waitFor()
  pdf(bad)
  await page.getByRole('button', { name: 'Resume preparation', exact: true }).first().click()
  await stateWhen(s => s.materials.some(m => m.path === folder && m.status === 'ready'))
  console.log('PASS: partial folder import, repaired PDF, failed replacement, and recovery preserve published sources')

  await page.getByRole('button', { name: 'Reconnect chat and search', exact: true }).click()
  let dialog = page.getByRole('dialog')
  await dialog.getByRole('button', { name: 'Forget key', exact: true }).click()
  await dialog.getByText(/All 2 connected models/).waitFor()
  await dialog.getByRole('button', { name: 'Forget key', exact: true }).click()
  const forgotten = await stateWhen(s => s.models.every(m => m.status === 'needsRuntime'))
  assert.ok(forgotten.materials.every(m => m.status === 'ready'))
  assert.equal((await page.evaluate(() => window.tokensmith.getCloudConnections())).connections.length, 0)
  await dialog.getByLabel('Custom connection API key', { exact: true }).fill('fixture-only')
  await dialog.getByLabel('Save connection').selectOption('session')
  await dialog.getByRole('button', { name: 'Connect and find models' }).click()
  await dialog.getByRole('button', { name: 'Enter a model name manually' }).click()
  await dialog.getByLabel('Cloud model name').fill('gemma-fixture')
  await dialog.getByRole('button', { name: 'Use this model' }).click()
  await dialog.waitFor({ state: 'hidden' })
  const reconnected = await stateWhen(s => s.models.every(m => m.status === 'ready'))
  assert.equal(reconnected.models.length, 2); assert.equal(new Set(reconnected.models.map(m => m.connectionId)).size, 1)
  assert.deepEqual(reconnected.studyScope, initial.studyScope)
  assert.deepEqual(await readFile(originalPath), originalBytes)
  assert.deepEqual(await application.evaluate(() => globalThis.localModelCalls), [])
  assert.deepEqual(errors, [])
  console.log('PASS: forgetting and reconnecting shared cloud credentials repairs chat and search without removing libraries')
} catch (error) {
  if (page) {
    console.error((await page.locator('body').innerText()).slice(-10000))
    console.error(JSON.stringify((await page.evaluate(() => window.tokensmith.loadAppState())).materials))
    console.error((await page.evaluate(() => window.tokensmith.getLogFile())).text.slice(-6000))
  }
  throw error
} finally {
  if (application) { await finishCoverage(); await application.close() }
  await provider.close(); await rm(root, { recursive: true, force: true })
}
