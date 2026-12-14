import assert from 'node:assert/strict'
import { mkdtemp, writeFile, readFile, realpath, mkdir, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createRequire } from 'node:module'
import { execFileSync } from 'node:child_process'
import { onboardingModelServer, documentText } from '../helpers/cloud-onboarding-server.mjs'
import { startDesktopCoverage } from '../helpers/desktop-coverage.mjs'
const { _electron: electron } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright')
const require = createRequire(import.meta.url)
async function waitForState(page, ready) {
  const deadline = Date.now() + 30000
  let state
  while (Date.now() < deadline) {
    state = await page.evaluate(() => window.tokensmith.loadAppState())
    if (ready(state)) return state
    await new Promise(resolve => setTimeout(resolve, 50))
  }
  throw Error(`Timed out waiting for saved state: ${JSON.stringify(state?.materials)}`)
}
const provider = await onboardingModelServer()
const root = await realpath(await mkdtemp(join(tmpdir(), 'tokensmith-cloud-onboarding-')))
const output = process.env.CLOUD_ONBOARDING_OUTPUT || '/tmp/tokensmith-cloud-onboarding'
await mkdir(output, { recursive: true })
let application
let finishCoverage = async () => {}
try {
  for (const extension of ['md', 'pdf']) {
    provider.requests.length = 0
    const path = join(root, `First lesson.${extension}`)
    if (extension === 'md') await writeFile(path, `# B+ tree range scans\n\n${documentText}\n`)
    else execFileSync('app_runtime/python/bin/python', ['-c', `from pathlib import Path; from tests.python.test_tokensmith_pdf_preparation import write_pdf; write_pdf(Path(${JSON.stringify(path)}), [${JSON.stringify(documentText)}])`])
    const original = await readFile(path)
    application = await electron.launch({ executablePath: require('electron'), args: [process.cwd(), `--user-data-dir=${join(root, extension)}`] })
    let page = await application.firstWindow(); page.setDefaultTimeout(20000)
    finishCoverage = await startDesktopCoverage(application, page)
    const errors = []; page.on('pageerror', error => errors.push(error.message))
    await application.evaluate(({ ipcMain, dialog }, source) => {
      globalThis.localModelCalls = []
      ipcMain.removeHandler('ollama:status')
      ipcMain.handle('ollama:status', () => ({ running: false, installedApp: false, models: [] }))
      for (const channel of ['ollama:pull-model', 'ollama:start-service', 'ollama:open-app', 'ollama:open-download-page']) {
        ipcMain.removeHandler(channel)
        ipcMain.handle(channel, () => { globalThis.localModelCalls.push(channel); throw Error('No local models allowed in this test') })
      }
      dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [source] })
    }, path)
    await page.getByRole('button', { name: 'Add documents', exact: true }).waitFor()
    const empty = await page.evaluate(() => window.tokensmith.loadAppState())
    assert.equal(empty.models.length, 0); assert.equal(empty.materials.length, 0)
    // Disable optional follow-up generation so calls describe only the requested journey.
    await page.evaluate(async () => { const state = await window.tokensmith.loadAppState(); state.settings.application.suggestionMode = 'off'; await window.tokensmith.saveAppState(state) })
    await page.reload()
    await page.evaluate(() => { window.onboardingProgress = []; window.tokensmith.onMaterialIndexProgress(event => window.onboardingProgress.push(event)) })
    if (extension === 'md') await page.getByRole('button', { name: 'Add documents', exact: true }).click()
    else {
      await page.getByRole('navigation', { name: 'Primary navigation' }).getByRole('button', { name: 'Libraries', exact: true }).click()
      await page.getByRole('button', { name: 'Create New Library', exact: true }).click()
    }
    const form = page.getByRole('region', { name: 'Prepare document folder' })
    await form.getByRole('button', { name: 'Choose folder or file' }).click()
    await form.getByRole('button', { name: 'LLM-Based Chunking' }).click()
    async function connect(role, badKey = false) {
      await form.getByLabel(role === 'chat' ? 'Preparation and chat model' : 'Search model', { exact: true }).selectOption({ label: 'Connect a cloud model…' })
      const dialog = page.getByRole('dialog')
      await dialog.getByRole('button', { name: /^Custom connection/ }).click()
      await dialog.getByLabel('API address', { exact: true }).fill(provider.baseUrl)
      if (role === 'chat') await dialog.getByLabel('Custom connection API key', { exact: true }).fill(badKey ? 'wrong-key' : 'fixture-only')
      else await dialog.getByText(/Using your saved connection/).waitFor()
      await dialog.getByLabel('Save connection').selectOption('session')
      await dialog.getByRole('button', { name: 'Connect and find models' }).click()
      if (badKey) {
        await dialog.getByRole('alert').waitFor()
        assert.equal((await page.evaluate(() => window.tokensmith.loadAppState())).models.length, 0)
        await dialog.getByLabel('Custom connection API key', { exact: true }).fill('fixture-only')
        await dialog.getByRole('button', { name: 'Connect and find models' }).click()
      }
      await dialog.getByRole('radio', { name: role === 'chat' ? 'study-chat' : 'study-embedding', exact: true }).check()
      await dialog.getByRole('button', { name: 'Use this model' }).click()
      await dialog.waitFor({ state: 'hidden' })
    }
    await connect('chat', extension === 'md'); await connect('search')
    assert.equal(await form.getByLabel('Name', { exact: true }).inputValue(), 'First lesson')
    assert.ok((await form.innerText()).includes(path))
    await page.setViewportSize({ width: 390, height: 844 })
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'Creation form fits a narrow window')
    await form.getByRole('region', { name: 'Library models' }).scrollIntoViewIfNeeded()
    await page.screenshot({ path: join(output, `create-${extension}-narrow.png`), fullPage: true })
    await page.setViewportSize({ width: 1280, height: 900 })
    await page.screenshot({ path: join(output, `create-${extension}.png`), fullPage: true })
    if (extension === 'md') provider.failures.topics = 1
    await form.getByRole('button', { name: 'Create library', exact: true }).click()
    await form.waitFor({ state: 'hidden' })
    if (extension === 'md') {
      await waitForState(page, state => state.materials.some(m => m.status === 'needsReview' && m.error?.includes('TS-CLOUD-003')))
      const failed = (await page.evaluate(() => window.tokensmith.loadAppState())).materials[0]
      assert.equal(failed.indexing?.resumePhase, 'topics', JSON.stringify(failed))
      assert.match(failed.error, /TS-CLOUD-003/, 'Injected quota error must be the failure we recover from')
      assert.ok(failed.chunkCount > 0, 'Completed index metadata survives the topic failure')
      console.log('PASS: cloud topic failure leaves a recoverable document')
      await page.getByRole('button', { name: 'View documents', exact: true }).click()
      await page.getByRole('button', { name: 'Details', exact: true }).first().click()
      const beforeRetry = provider.requests.filter(r => r.kind === 'chunking' || r.kind === 'embeddings').length
      await page.getByRole('button', { name: 'Resume preparation', exact: true }).first().click()
      await waitForState(page, state => state.materials.some(m => m.status === 'ready'))
      assert.equal(provider.requests.filter(r => r.kind === 'chunking' || r.kind === 'embeddings').length, beforeRetry, 'Topic retry reuses prepared passages')
    }
    await waitForState(page, state => state.materials.some(m => m.status === 'ready'))
    const prepared = await page.evaluate(() => window.tokensmith.loadAppState())
    assert.equal(prepared.materials.length, 1)
    assert.equal(prepared.materials[0].preparation.modelId, prepared.models.find(m => m.role === 'generator').id)
    const docs = await page.evaluate(() => window.tokensmith.studyDocuments())
    assert.equal(docs.length, 1); assert.equal(docs[0].path, path)
    const report = await page.evaluate(async () => { const [m] = (await window.tokensmith.loadAppState()).materials; return window.tokensmith.preparationReport(m.path, m.path, m.id) })
    assert.ok(report.documents[0].chunks.some(chunk => chunk.text.includes('leaf pages linked')))
    const chunk = report.documents[0].chunks[0]
    assert.ok(extension === 'pdf' ? chunk.pageStart === 1 : chunk.lineFrom >= 1)
    assert.ok(provider.requests.some(r => r.kind === 'chunking'))
    assert.ok(provider.requests.some(r => r.kind === 'topics'))
    await page.reload()
    await page.getByRole('navigation', { name: 'Primary navigation' }).getByRole('button', { name: 'Chat', exact: true }).click()
    const composer = page.getByRole('textbox', { name: 'Message', exact: true })
    await composer.fill('Why do linked leaves help B+ tree range scans?')
    if (extension === 'pdf') provider.failures.answer = 1
    await page.getByRole('button', { name: 'Send message', exact: true }).click()
    if (extension === 'pdf') {
      await page.getByText(/TS-CLOUD-003/).first().waitFor()
      await page.getByRole('button', { name: 'Retry answer', exact: true }).click()
    }
    await page.getByText(/Linked leaf pages let a range scan read consecutive keys/).first().waitFor()
    const answered = await waitForState(page, state => state.conversations.some(c => c.messages.some(m => m.role === 'assistant' && m.text.includes('Linked leaf pages'))))
    const answer = answered.conversations.flatMap(c => c.messages).find(m => m.role === 'assistant' && m.text.includes('Linked leaf pages'))
    assert.ok(answer); assert.equal(answer.sources[0].path, path)
    assert.ok(provider.requests.some(r => r.kind === 'answer' && JSON.stringify(r.body.messages || []).includes('B+ trees keep their leaf pages linked')))
    assert.deepEqual(await application.evaluate(() => globalThis.localModelCalls), [])
    assert.ok(answered.models.every(m => m.engine === 'remote'))
    assert.deepEqual(await readFile(path), original)
    assert.equal(JSON.stringify(answered).includes('fixture-only'), false)
    assert.deepEqual(errors, [])
    await page.screenshot({ path: join(output, `answer-${extension}.png`) })
    console.log(`PASS: first ${extension.toUpperCase()} import, cloud AI preparation and topics, reload, source-backed first answer, no Ollama`)
    {
      const preparations = provider.requests.filter(r => ['chunking', 'topics'].includes(r.kind)).length
      await finishCoverage(); await application.close()
      application = await electron.launch({ executablePath: require('electron'), args: [process.cwd(), `--user-data-dir=${join(root, extension)}`] })
      page = await application.firstWindow(); page.setDefaultTimeout(20000)
      finishCoverage = await startDesktopCoverage(application, page)
      if (process.env.TOKENSMITH_DESKTOP_COVERAGE === '1') await page.reload()
      await application.evaluate(({ ipcMain, dialog }) => {
        globalThis.filePicks = 0
        dialog.showOpenDialog = async () => { globalThis.filePicks++; return { canceled: true, filePaths: [] } }
        globalThis.localModelCalls = []
        ipcMain.removeHandler('ollama:status')
        ipcMain.handle('ollama:status', () => ({ running: false, installedApp: false, models: [] }))
        for (const channel of ['ollama:pull-model', 'ollama:start-service', 'ollama:open-app', 'ollama:open-download-page']) {
          ipcMain.removeHandler(channel)
          ipcMain.handle(channel, () => { globalThis.localModelCalls.push(channel); throw Error('No local models allowed') })
        }
      })
      const nav = page.getByRole('navigation', { name: 'Primary navigation' })
      await nav.waitFor()
      const restarted = await page.evaluate(() => window.tokensmith.loadAppState())
      assert.ok(restarted.models.every(m => m.status === 'needsRuntime'), 'Session-only credentials require reconnect after restart')
      assert.equal(restarted.materials[0].id, answered.materials[0].id)
      await nav.getByRole('button', { name: 'Libraries', exact: true }).click()
      await page.getByRole('button', { name: 'View documents', exact: true }).click()
      await page.getByRole('button', { name: 'Details', exact: true }).first().click()
      await page.getByRole('button', { name: 'Reconnect chat and search', exact: true }).click()
      const dialog = page.getByRole('dialog')
      await dialog.getByLabel('Custom connection API key', { exact: true }).fill('fixture-only')
      await dialog.getByLabel('Save connection').selectOption('session')
      const chatModel = dialog.getByRole('radio', { name: 'study-chat', exact: true })
      const alert = dialog.getByRole('alert')
      // Exercise the retry on Markdown and leave PDF on the ordinary reconnect path.
      if (extension === 'md') provider.failures.discovery = 1
      await dialog.getByRole('button', { name: 'Connect and find models' }).click()
      await chatModel.or(alert).waitFor()
      const failed = await alert.isVisible()
      if (extension === 'md') assert.ok(failed, 'Expected a discovery error before retrying')
      if (failed) {
        const message = await alert.innerText()
        if (!/\bTS-CLOUD-005\b/.test(message)) assert.fail(`Model discovery failed after restart: ${message}`)
        // A dropped connection can fail before reaching the test server.
        provider.failures.discovery = 0
        if (extension !== 'md') console.warn(`Retrying model discovery after restart: ${message}`)
        await dialog.getByRole('button', { name: 'Retry connection', exact: true }).click()
        await chatModel.or(alert).waitFor()
        if (await alert.isVisible()) assert.fail(`Model discovery failed on retry: ${await alert.innerText()}`)
      }
      await chatModel.check()
      await dialog.getByRole('button', { name: 'Use this model' }).click()
      await dialog.waitFor({ state: 'hidden' })
      const restored = await waitForState(page, state => state.models.length === 2 && state.models.every(m => m.status === 'ready'))
      assert.deepEqual(restored.models.map(m => m.id).sort(), answered.models.map(m => m.id).sort(), 'Reconnect restores the original chat and search models')
      assert.equal(restored.materials[0].indexedAt, answered.materials[0].indexedAt)
      if (failed) console.log('PASS: retrying model discovery restores chat and search after TS-CLOUD-005')
      const previousIds = new Set(answered.conversations.flatMap(c => c.messages.map(m => m.id)))
      await nav.getByRole('button', { name: 'Chat', exact: true }).click()
      await page.getByRole('textbox', { name: 'Message', exact: true }).fill('Why do linked leaves help B+ tree range scans?')
      await page.getByRole('button', { name: 'Send message', exact: true }).click()
      await waitForState(page, state => {
        const replies = state.conversations.flatMap(c => c.messages).filter(m => m.role === 'assistant')
        return replies.some(m => !previousIds.has(m.id) && m.text.includes('Linked leaf pages') && m.sources?.some(source => source.path === path))
      })
      assert.equal(await application.evaluate(() => globalThis.filePicks), 0)
      assert.equal(provider.requests.filter(r => ['chunking', 'topics'].includes(r.kind)).length, preparations, 'Reconnect does not reprepare documents')
      assert.deepEqual(await application.evaluate(() => globalThis.localModelCalls), [])
      console.log('PASS: app restart, expired session credentials, reconnect shared cloud connection, answer without reimport')
    }
    await finishCoverage(); await application.close(); application = undefined
  }
} catch (error) {
  if (application) {
    const page = await application.firstWindow()
    console.error((await page.locator('body').innerText()).slice(-12000))
    console.error('PROGRESS', await page.evaluate(() => window.onboardingProgress))
    console.error('STATE', JSON.stringify((await page.evaluate(() => window.tokensmith.loadAppState()))?.materials))
    console.error('LOG', (await page.evaluate(() => window.tokensmith.getLogFile())).text.slice(-12000))
    console.error(JSON.stringify(provider.requests.map(r => ({ kind: r.kind, body: r.kind === 'topics' ? r.body : undefined }))).slice(-18000))
  }
  throw error
} finally {
  if (application) { await finishCoverage(); await application.close() }
  await provider.close(); await rm(root, { recursive: true, force: true })
}
