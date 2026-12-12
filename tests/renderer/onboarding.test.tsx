import React from 'react'
import { describe, expect, it, vi } from 'vitest'
import { render, screen, within, waitFor, act } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { App } from '../../src/renderer/src/App'
import type { TokenSmithBridge } from '../../src/shared/bridge'

// Canvas rendering is verified in the native reader; jsdom exercises import and chat.
vi.mock('pdfjs-dist', () => ({ GlobalWorkerOptions: {}, getDocument: vi.fn() }))

describe.each(['direct', 'mas'] as const)('%s onboarding', distribution => {
function fixture(extension = 'md') {
  let state: any = { models: [
    { id: 'cloud-chat', name: 'Cloud chat', engine: 'remote', role: 'generator', status: 'ready', remoteModelName: 'study-chat', providerId: 'custom', baseUrl: 'https://fixture.example/v1', connectionId: 'fixture', cloudCredentialStatus: 'connected', addedAt: '' },
    { id: 'cloud-search', name: 'Cloud search', engine: 'remote', role: 'embedder', status: 'ready', remoteModelName: 'study-embedding', providerId: 'custom', baseUrl: 'https://fixture.example/v1', connectionId: 'fixture', cloudCredentialStatus: 'connected', addedAt: '' }
  ], selectedModelId: 'cloud-chat', selectedEmbeddingModelId: 'cloud-search', settings: { application: { suggestionMode: 'off', showSources: true } }, materials: [], conversations: [] }
  let collections: any[] = [], indexed: any[] = []
  const listeners = new Set<(value: any) => void>()
  const jobs: { id: string; path: string; model: any; options: any; resolve: (value: any) => void; reject: (error: Error) => void }[] = []
  const source = () => ({ materialId: indexed[0]?.id, collectionId: 'course', collectionRevision: 'r1', documentId: 1,
    path: `/source/notes.${extension}`, title: 'Notes', documentTitle: 'Notes', excerpt: 'B+ trees use linked leaves for range scans.', context: 'B+ trees use linked leaves for range scans.',
    locator: extension === 'pdf' ? 'Page 1' : 'Lines 1–3', ...(extension === 'pdf' ? { pageStart: 1 } : { lineFrom: 1, lineTo: 3 }) })
  const bridge = {
    distribution,
    getAppVersion: async () => 'test', loadAppState: async () => state,
    saveAppState: vi.fn(async next => { state = next; return next }),
    listEngines: async () => [], listCollections: async () => collections,
    listMaterials: async () => indexed,
    studyDocuments: vi.fn(async () => indexed.map(m => ({ ...source(), materialId: m.id }))),
    getOllamaStatus: vi.fn(async () => ({ running: false, installedApp: false, models: [] })),
    pullOllamaModel: vi.fn(() => { throw Error('No Ollama permitted') }),
    onMaterialIndexProgress: (fn: (value: any) => void) => { listeners.add(fn); return () => listeners.delete(fn) },
    onOllamaPullProgress: () => () => {},
    pickDocumentFolder: vi.fn(async () => ({ canceled: false, path: `/source/notes.${extension}`, title: 'Notes', kind: 'document' })),
    createLibrary: vi.fn(async name => { collections = [{ id: 'course', name, loaded: true, indexRevision: 'r1' }]; return collections }),
    indexMaterial: vi.fn((id, path, model, options) => new Promise((resolve, reject) => jobs.push({ id, path, model, options, resolve, reject }))),
    cancelMaterialIndexing: vi.fn(async () => {}),
    removeMaterial: vi.fn(async () => { indexed = []; return [] }),
    preparationReport: vi.fn(async () => ({ documents: [] })),
    resolveChatQuestion: vi.fn(async () => ({ mode: 'standalone', query: 'linked leaves', clarification: '', reasoning: false })),
    searchLibrary: vi.fn(async () => ({ sources: [source()] })),
    sendChatMessage: vi.fn(async request => ({ engineId: 'tokensmith', text: 'Linked leaves support efficient range scans.', sources: request.retrievedSources, followUpSuggestions: [] })),
    cancelChatRequest: vi.fn(async () => {}), cancelQuestionSuggestions: vi.fn(async () => {}),
    loadTopicInventory: vi.fn(async () => null)
  }
  window.tokensmith = bridge as unknown as TokenSmithBridge
  return { bridge, jobs, state: () => state, collections: () => collections, source,
    progress(value: any) { listeners.forEach(fn => fn(value)) },
    finish(job = jobs.at(-1)!) {
      const material = { id: 'course/document-1', collectionId: 'course', collectionTitle: 'Notes', collectionRevision: 'r1', path: job.path,
        title: 'Notes', kind: 'document', status: 'ready', isActive: true, chunkCount: 1, indexedAt: new Date().toISOString(),
        preparation: job.options.preparation, embeddingModelId: job.model.id, addedAt: '' }
      indexed = [material]; job.resolve(material)
    }
  }
}
async function importDocument(entry = 'setup') {
  const user = userEvent.setup()
  await screen.findByRole('heading', { name: 'Setup TokenSmith' })
  if (entry === 'library') {
    await user.click(within(screen.getByRole('navigation', { name: 'Primary navigation' })).getByRole('button', { name: 'Libraries' }))
    await user.click(screen.getByRole('button', { name: 'Create New Library' }))
  } else await user.click(screen.getByRole('button', { name: 'Add documents' }))
  await user.click(screen.getByRole('button', { name: 'Choose folder or file' }))
  await user.click(screen.getByRole('button', { name: 'LLM-Based Chunking' }))
  await user.click(screen.getByRole('button', { name: 'Create library' }))
  return user
}
async function chat(user: ReturnType<typeof userEvent.setup>) {
  await user.click(within(screen.getByRole('navigation', { name: 'Primary navigation' })).getByRole('button', { name: 'Chat' }))
  await user.type(await screen.findByRole('textbox', { name: 'Message' }), 'How do linked leaves help?')
  await user.click(screen.getByRole('button', { name: 'Send message' }))
}
for (const extension of ['md', 'pdf']) for (const entry of ['setup', 'library']) it(`${extension} upload through ${entry} becomes a source-backed cloud answer`, async () => {
  const f = fixture(extension); render(<App />); const user = await importDocument(entry)
  await waitFor(() => expect(f.jobs).toHaveLength(1))
  expect(f.jobs[0].model.id).toBe('cloud-search'); expect(f.jobs[0].options.preparationModel.id).toBe('cloud-chat')
  await act(async () => f.finish())
  await waitFor(() => expect(f.state().materials[0].status).toBe('ready'))
  await chat(user)
  await screen.findByText('Linked leaves support efficient range scans.')
  expect(f.bridge.sendChatMessage).toHaveBeenCalledOnce()
  expect(f.bridge.sendChatMessage.mock.calls[0][0].model.id).toBe('cloud-chat')
  expect(f.bridge.sendChatMessage.mock.calls[0][0].retrievedSources[0].path).toBe(`/source/notes.${extension}`)
  expect(f.bridge.pullOllamaModel).not.toHaveBeenCalled()
})
it('preparation rejection shows a recoverable error and retries using the same models', async () => {
  const f = fixture(); render(<App />); const user = await importDocument()
  await waitFor(() => expect(f.jobs).toHaveLength(1))
  await act(async () => f.jobs[0].reject(Error('Cloud quota exceeded. Try again.')))
  await user.click(screen.getByRole('button', { name: 'View documents' }))
  await user.click(screen.getByRole('button', { name: 'Details' }))
  expect(await screen.findByText(/Your cloud account has no API credit/)).toBeTruthy()
  await user.click(screen.getByRole('button', { name: 'Resume preparation' }))
  await waitFor(() => expect(f.jobs).toHaveLength(2))
  expect(f.jobs[1].model.id).toBe('cloud-search'); expect(f.jobs[1].options.preparationModel.id).toBe('cloud-chat')
  await act(async () => f.finish())
  await waitFor(() => expect(f.state().materials).toHaveLength(1))
  expect(f.bridge.createLibrary).toHaveBeenCalledOnce()
})
for (const phase of ['chunking', 'complete'] as const) it(`late ${phase} progress cannot restart or mark a failed PDF ready`, async () => {
  const f = fixture('pdf'); render(<App />); const user = await importDocument()
  await waitFor(() => expect(f.jobs).toHaveLength(1))
  const id = f.jobs[0].id
  await act(async () => f.jobs[0].reject(Error('PDF is password-protected. Replace the file and retry.')))
  await waitFor(() => expect(f.state().materials[0].status).toBe('needsReview'))
  await act(async () => f.progress({ materialId: id, phase, percent: 100, message: 'Late worker event' }))
  // Exercise another render too; restoring persisted jobs must not restart an attempted job.
  await user.click(within(screen.getByRole('navigation', { name: 'Primary navigation' })).getByRole('button', { name: 'Settings' }))
  expect(f.state().materials[0]).toMatchObject({ status: 'needsReview', error: 'PDF is password-protected. Replace the file and retry.' })
  expect(f.jobs).toHaveLength(1)
  await user.click(within(screen.getByRole('navigation', { name: 'Primary navigation' })).getByRole('button', { name: 'Libraries' }))
  await user.click(screen.getByRole('button', { name: 'View documents' }))
  await user.click(screen.getByRole('button', { name: 'Details' }))
  await user.click(screen.getByRole('button', { name: 'Resume preparation' }))
  await waitFor(() => expect(f.jobs).toHaveLength(2))
  await act(async () => f.finish()); await waitFor(() => expect(f.state().materials[0].status).toBe('ready'))
})
it('an interrupted preparation stays paused after reopening until the user resumes it once', async () => {
  const f = fixture('pdf')
  f.collections().push({ id: 'course', name: 'Notes', loaded: true, indexRevision: 'r1' })
  f.state().materials = [{ id: 'course/pending', collectionId: 'course', title: 'Notes', path: '/source/notes.pdf',
    status: 'indexing', kind: 'document', addedAt: '', detail: 'Preparing', embeddingModelId: 'cloud-search',
    preparation: { mode: 'ai', modelId: 'cloud-chat', ocr: 'none', extractTopics: true, instructions: '', documentInstructions: {} } }]
  render(<App />); const user = userEvent.setup()
  await waitFor(() => expect(f.state().materials[0].status).toBe('paused'))
  expect(f.jobs).toHaveLength(0)
  await user.click(within(screen.getByRole('navigation', { name: 'Primary navigation' })).getByRole('button', { name: 'Libraries' }))
  await user.click(screen.getByRole('button', { name: 'View documents' }))
  await user.click(screen.getByRole('button', { name: 'Details' }))
  await user.click(screen.getByRole('button', { name: 'Resume' }))
  await waitFor(() => expect(f.jobs).toHaveLength(1))
  expect(f.jobs[0]).toMatchObject({ id: 'course/pending', options: { resume: true }, model: { id: 'cloud-search' } })
  await user.click(within(screen.getByRole('navigation', { name: 'Primary navigation' })).getByRole('button', { name: 'Settings' }))
  await act(async () => f.progress({ materialId: 'course/pending', phase: 'embedding', percent: 50, message: 'Resumed search preparation' }))
  expect(f.jobs).toHaveLength(1)
  await act(async () => f.finish()); await waitFor(() => expect(f.state().materials[0].status).toBe('ready'))
  expect(f.bridge.createLibrary).not.toHaveBeenCalled()
})
it('navigation while preparing keeps one job and completion becomes available in Chat', async () => {
  const f = fixture(); render(<App />); const user = await importDocument()
  await waitFor(() => expect(f.jobs).toHaveLength(1))
  const nav = within(screen.getByRole('navigation', { name: 'Primary navigation' }))
  await user.click(nav.getByRole('button', { name: 'Settings' }))
  await act(async () => f.progress({ materialId: f.jobs[0].id, phase: 'embedding', percent: 60, message: 'Preparing search' }))
  expect(f.jobs).toHaveLength(1)
  await user.click(nav.getByRole('button', { name: 'Libraries' }))
  const job = within(screen.getByRole('region', { name: `${f.state().materials[0].title} preparation` }))
  expect(job.getByRole('progressbar').getAttribute('value')).toBe('60')
  expect(job.getByText('Preparing search')).toBeTruthy()
  expect(f.jobs).toHaveLength(1)
  await act(async () => f.finish())
  await waitFor(() => expect(screen.queryByRole('region', { name: `${f.state().materials[0].title} preparation` })).toBeNull())
  await chat(user); await screen.findByText('Linked leaves support efficient range scans.')
})
it('pause ignores late completion and resume starts one new job', async () => {
  const f = fixture(); render(<App />); const user = await importDocument()
  await waitFor(() => expect(f.jobs).toHaveLength(1))
  const job = within(screen.getByRole('region', { name: `${f.state().materials[0].title} preparation` }))
  await user.click(job.getByRole('button', { name: 'Pause' }))
  await act(async () => f.finish(f.jobs[0]))
  expect(f.state().materials[0].status).toBe('paused')
  expect(job.getByRole('status').textContent).toBe('Paused')
  await user.click(job.getByRole('button', { name: 'Resume' }))
  await waitFor(() => expect(f.jobs).toHaveLength(2))
  await act(async () => f.finish()); await waitFor(() => expect(f.state().materials[0].status).toBe('ready'))
})
it('failed first answer can be sent again without reimporting', async () => {
  const f = fixture(); f.bridge.sendChatMessage.mockRejectedValueOnce(Error('Cloud connection unavailable. Retry.'))
  render(<App />); const user = await importDocument(); await waitFor(() => expect(f.jobs).toHaveLength(1))
  await act(async () => f.finish()); await chat(user)
  await screen.findByText(/cloud service could not be reached/i)
  await user.click(screen.getByRole('button', { name: 'Retry answer' }))
  await screen.findByText('Linked leaves support efficient range scans.')
  expect(f.bridge.createLibrary).toHaveBeenCalledOnce(); expect(f.bridge.indexMaterial).toHaveBeenCalledOnce()
})
it('cloud setup replaces an unavailable first-run default after a failed local download', async () => {
  const f = fixture()
  const cloud = f.state().models[0]
  f.state().models[0] = { ...cloud, id: 'failed-local', engine: 'ollama', status: 'downloadError', ollamaModelName: 'gemma4:e4b' }
  f.state().selectedModelId = 'failed-local'
  Object.assign(f.bridge, {
    getCloudConnections: async () => ({ connections: [], secureStorageAvailable: false }),
    discoverCloudModels: async () => ({ ok: true, value: ['study-chat'] }),
    connectCloudGenerator: async () => ({ ok: true, value: cloud }),
    cancelCloudSetup: async () => {}
  })
  render(<App />); const user = userEvent.setup()
  await user.click(await screen.findByRole('button', { name: 'Add documents' }))
  await user.click(screen.getByRole('button', { name: 'Choose folder or file' }))
  await user.click(screen.getByRole('button', { name: 'LLM-Based Chunking' }))
  await user.selectOptions(screen.getByLabelText('Preparation and chat model'), 'action:connect-cloud')
  const dialog = within(screen.getByRole('dialog'))
  await user.click(dialog.getByRole('button', { name: /Custom connection/ }))
  await user.type(dialog.getByLabelText('API address'), 'https://fixture.example/v1')
  await user.type(dialog.getByLabelText(/API key$/, { selector: 'input' }), 'fixture-key')
  await user.click(dialog.getByRole('button', { name: 'Connect and find models' }))
  await user.click(await dialog.findByRole('radio', { name: 'study-chat' }))
  await user.click(dialog.getByRole('button', { name: 'Use this model' }))
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  await user.click(screen.getByRole('button', { name: 'Create library' }))
  await waitFor(() => expect(f.jobs).toHaveLength(1))
  expect(f.jobs[0].options.preparationModel.id).toBe('cloud-chat')
  expect(f.state().settings.application.defaultModelId).toBe('cloud-chat')
  await act(async () => f.finish()); await chat(user)
  await screen.findByText('Linked leaves support efficient range scans.')
  expect(f.bridge.sendChatMessage.mock.calls[0][0].model.id).toBe('cloud-chat')
  expect(f.bridge.pullOllamaModel).not.toHaveBeenCalled()
})

for (const [failure, code] of [
  ['The model requires more system memory.', 'TS-MODEL-004'],
  ['The model does not support this operation.', 'TS-MODEL-008'],
  ['The answer reached its length limit before finishing.', 'TS-MODEL-007']
]) it(`changes models and recovers the original question after ${code}`, async () => {
  const f = fixture()
  f.state().models.push({ ...f.state().models[0], id: 'alternate', remoteModelName: 'alternate-chat' })
  f.bridge.sendChatMessage.mockRejectedValueOnce(Error(failure))
  render(<App />); const user = await importDocument()
  await waitFor(() => expect(f.jobs).toHaveLength(1))
  await act(async () => f.finish()); await chat(user)
  expect((await screen.findByRole('alert')).textContent).toContain(code)
  await user.click(screen.getByRole('button', { name: 'Choose another model' }))
  await user.click(screen.getByRole('button', { name: 'alternate-chat' }))
  await user.click(screen.getByRole('button', { name: 'Retry answer' }))
  await screen.findByText('Linked leaves support efficient range scans.')
  const [first, retry] = f.bridge.sendChatMessage.mock.calls.map(call => call[0])
  expect(retry).toMatchObject({ prompt: first.prompt, retrievedSources: first.retrievedSources, model: { id: 'alternate' } })
  expect(f.bridge.indexMaterial).toHaveBeenCalledOnce()
  await waitFor(() => {
    const saved = f.state().conversations.find((c: { messages: unknown[] }) => c.messages.length)
    expect(saved?.messages.map((message: { role: string }) => message.role)).toEqual(['user', 'assistant'])
  })
})

})
