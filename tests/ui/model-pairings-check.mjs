import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtemp, realpath, rm, writeFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { onboardingModelServer, documentText, answerText } from '../helpers/cloud-onboarding-server.mjs'
import { startDesktopCoverage } from '../helpers/desktop-coverage.mjs'

const { _electron: electron } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright')
const executablePath = createRequire(import.meta.url)('electron')
const root = await realpath(await mkdtemp(join(tmpdir(), 'tokensmith-model-pairings-')))
const local = await onboardingModelServer('ollama')
const cloud = await onboardingModelServer()

async function savedState(page, check) {
  const deadline = Date.now() + 30000
  while (Date.now() < deadline) {
    const state = await page.evaluate(() => window.tokensmith.loadAppState())
    if (check(state)) return state
    await delay(75)
  }
  throw Error('Timed out waiting for saved state: ' + await page.locator('body').innerText())
}

// The final progress event can mark a library ready before the worker returns
// its saved metadata. Compare the same published index on both sides of reload.
function hasSavedIndex({ materials }) {
  return materials.length === 1 && materials[0].status === 'ready' && Boolean(materials[0].indexedAt)
}

async function journey(chat, search, extension) {
  const path = join(root, 'Range scans.' + extension)
  const app = await electron.launch({ executablePath, args: [process.cwd(), '--user-data-dir=' + join(root, [chat, search, extension].join('-'))] })
  let finishCoverage
  try {
    const page = await app.firstWindow()
    page.setDefaultTimeout(15000)
    finishCoverage = await startDesktopCoverage(app, page)
    await app.evaluate(({ ipcMain, dialog }, { path, baseUrl, localChat, localSearch }) => {
      const names = [localChat && 'study-chat:latest', localSearch && 'study-embedding:latest'].filter(Boolean)
      ipcMain.removeHandler('ollama:status')
      ipcMain.handle('ollama:status', () => ({ baseUrl, running: !!names.length, installedApp: !!names.length, models: names.map(name => ({ name, model: name })) }))
      globalThis.filePicks = 0
      dialog.showOpenDialog = async () => { globalThis.filePicks++; return { canceled: false, filePaths: [path] } }
    }, { path, baseUrl: local.baseUrl, localChat: chat === 'local', localSearch: search === 'local' })
    await page.getByRole('button', { name: 'Add documents', exact: true }).waitFor()
    // Start with configured model accounts and an empty library. Cloud credentials still
    // go through the desktop credential service. Indexing and retrieval use the bundled worker.
    const [chatId, searchId] = await page.evaluate(async ({ chat, search, localUrl, cloudUrl }) => {
      async function configure(engine, role, modelName) {
        if (engine === 'cloud') {
          const result = await window.tokensmith.connectCloudGenerator({ providerId: 'custom', baseUrl: cloudUrl,
            apiKey: 'fixture-only', remember: false, role, modelName })
          if (!result.ok) throw Error(result.error.message)
          return result.value
        }
        return { id: 'ollama:' + modelName, name: modelName, engine: 'ollama', role, status: 'ready',
          ollamaModelName: modelName + ':latest', ollamaBaseUrl: localUrl, contextLength: 8192, addedAt: new Date().toISOString() }
      }
      const generator = await configure(chat, 'generator', 'study-chat')
      const embedder = await configure(search, 'embedder', 'study-embedding')
      const state = await window.tokensmith.loadAppState()
      state.models = [generator, embedder]
      state.settings.application.defaultModelId = generator.id
      state.selectedEmbeddingModelId = embedder.id
      state.settings.application.suggestionMode = 'off'
      await window.tokensmith.saveAppState(state)
      return [generator.id, embedder.id]
    }, { chat, search, localUrl: local.baseUrl, cloudUrl: cloud.baseUrl })
    await page.reload()
    const nav = page.getByRole('navigation', { name: 'Primary navigation' })
    await nav.getByRole('button', { name: 'Libraries', exact: true }).click()
    await page.getByRole('button', { name: 'Create New Library' }).click()
    const form = page.getByRole('region', { name: 'Prepare document folder' })
    await form.getByRole('button', { name: 'Choose file' }).click()
    await form.getByRole('button', { name: 'LLM-Based Chunking' }).click()
    await form.getByLabel('Preparation and chat model').selectOption(chatId)
    await form.getByLabel('Search model', { exact: true }).selectOption(searchId)
    local.requests.length = cloud.requests.length = 0
    const retrySearch = chat === 'local' && search === 'cloud' && extension === 'md'
    if (retrySearch) cloud.failures.embeddings = 1
    await form.getByRole('button', { name: 'Create library' }).click()
    await form.waitFor({ state: 'hidden' })
    if (retrySearch) {
      const failed = await savedState(page, s => s.materials.some(m => m.status === 'needsReview'))
      assert.match(failed.materials[0].error, /TS-CLOUD-003/)
      await page.getByRole('button', { name: 'Details', exact: true }).click()
      await page.getByRole('button', { name: 'Resume preparation', exact: true }).first().click()
      const recovered = await savedState(page, hasSavedIndex)
      // The worker assigns a permanent material ID when it first publishes the index.
      assert.equal(recovered.materials[0].collectionId, failed.materials[0].collectionId)
      assert.equal(recovered.materials[0].path, path)
      const catalog = await page.evaluate(() => window.tokensmith.studyDocuments())
      assert.deepEqual(catalog.map(d => d.path), [path])
    }
    const prepared = await savedState(page, hasSavedIndex)
    assert.equal(prepared.materials[0].embeddingModelId, searchId)
    assert.equal(prepared.materials[0].preparation.modelId, chatId)

    function traffic(kind, selected, model, includes) {
      const expected = selected === 'local' ? local : cloud
      const other = selected === 'local' ? cloud : local
      const requests = expected.requests.filter(r => r.kind === kind)
      assert.ok(requests.some(r => JSON.stringify(r.body).includes(includes)), selected + ' ' + kind + ' missing expected input')
      assert.ok(requests.every(r => r.body.model === model + (selected === 'local' ? ':latest' : '')), 'Wrong model for ' + kind)
      assert.ok(!other.requests.some(r => r.kind === kind), 'Unexpected provider for ' + kind)
    }
    traffic('chunking', chat, 'study-chat', 'leaf pages linked')
    traffic('topics', chat, 'study-chat', 'sourceKeys')
    traffic('embeddings', search, 'study-embedding', 'leaf pages linked')
    local.requests.length = cloud.requests.length = 0
    await page.reload()
    await nav.getByRole('button', { name: 'Chat', exact: true }).click()
    await page.getByRole('button', { name: 'Choose chat model', exact: true }).click()
    await page.getByRole('button', { name: chat === 'local' ? 'study-chat:latest' : 'study-chat', exact: true }).click()
    await page.getByRole('textbox', { name: 'Message', exact: true }).fill('Why do linked leaves help B+ tree range scans?')
    const retryChat = chat === 'cloud' && search === 'local' && extension === 'pdf'
    if (retryChat) cloud.failures.answer = 1
    await page.getByRole('button', { name: 'Send message', exact: true }).click()
    if (retryChat) {
      await page.getByText(/TS-CLOUD-003/).first().waitFor()
      await page.getByRole('button', { name: 'Retry answer', exact: true }).click()
    }
    const answered = await savedState(page, s => s.conversations.some(c => c.messages.some(m => m.role === 'assistant' && m.text.includes('Linked leaf pages'))))
    assert.equal(answered.materials.length, 1)
    assert.equal(answered.materials[0].indexedAt, prepared.materials[0].indexedAt)
    const answer = answered.conversations.flatMap(c => c.messages).find(m => m.role === 'assistant')
    assert.ok(answer.text.includes(answerText.split(' [1]')[0]))
    const citation = answer.sources.find(s => s.path === path)
    assert.ok(citation, 'Answer must cite the imported document')
    assert.ok(extension === 'pdf' ? citation.pageStart === 1 : citation.lineFrom >= 1)
    traffic('answer', chat, 'study-chat', 'leaf pages linked')
    traffic('embeddings', search, 'study-embedding', 'range scans')
    assert.equal(await app.evaluate(() => globalThis.filePicks), 1)
    console.log('PASS:', chat, 'chat /', search, 'search /', extension)
  } finally {
    try { await finishCoverage?.() } finally { await app.close() }
  }
}

try {
  await writeFile(join(root, 'Range scans.md'), '# Range scans\n\n' + documentText)
  execFileSync('app_runtime/python/bin/python', ['-c',
    'from pathlib import Path; import sys; from tests.python.test_tokensmith_pdf_preparation import write_pdf; write_pdf(Path(sys.argv[1]), [sys.argv[2]])',
    join(root, 'Range scans.pdf'), documentText])
  for (const chat of ['local', 'cloud']) for (const search of ['local', 'cloud']) {
    for (const extension of ['pdf', 'md']) await journey(chat, search, extension)
  }
} finally {
  await Promise.all([local.close(), cloud.close()])
  await rm(root, { recursive: true, force: true })
}
