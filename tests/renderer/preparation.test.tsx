import React, { useState } from 'react'
import { describe, expect, it, vi } from 'vitest'
import { render, screen, within, waitFor, act } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useDocumentFolderPreparation, type PreparedFolder } from '../../src/renderer/src/DocumentFolderPreparation'
import { PreparationModels } from '../../src/renderer/src/PreparationModels'
import { defaultPreparation } from '../../src/shared/preparation'
import { LibraryWorkspace } from '../../src/renderer/src/LibraryWorkspace'
import { CollectionLibrary } from '../../src/renderer/src/CollectionLibrary'
import type { LocalModel } from '../../src/shared/app-state'
import type { TokenSmithBridge } from '../../src/shared/bridge'

const cloud: LocalModel = { id: 'cloud', name: 'Study chat', engine: 'remote', role: 'generator', status: 'ready', providerId: 'custom', remoteModelName: 'study-chat', connectionId: 'account', addedAt: '' }
const search: LocalModel = { ...cloud, id: 'search', name: 'Study search', role: 'embedder', remoteModelName: 'study-embed' }
function fixture() {
  const bridge = {
    pickDocumentFolder: vi.fn().mockResolvedValue({ path: '/course/Notes.md', title: 'Notes', kind: 'document', canceled: false }),
    pickMaterialFolder: vi.fn().mockResolvedValue({ path: '/course', title: 'Course', kind: 'folder', canceled: false }),
    getCloudConnections: vi.fn().mockResolvedValue({ connections: [], secureStorageAvailable: true }),
    discoverCloudModels: vi.fn().mockImplementation(async input => ({ ok: true, value: [input.role === 'embedder' ? 'study-embed' : 'study-chat'] })),
    connectCloudGenerator: vi.fn().mockImplementation(async input => ({ ok: true, value: { ...(input.role === 'embedder' ? search : cloud), baseUrl: input.baseUrl } })),
    cancelCloudSetup: vi.fn(),
    createLibrary: vi.fn().mockResolvedValue([{ id: 'library', name: 'Notes', loaded: true }]),
    listCollections: vi.fn().mockResolvedValue([]),
    preparationReport: vi.fn().mockResolvedValue({ documents: [] })
  }
  window.tokensmith = bridge as unknown as TokenSmithBridge
  return bridge
}
function Harness({ models = [], confirm = async () => {}, names = [] }: { models?: LocalModel[]; confirm?: (value: PreparedFolder) => Promise<void>; names?: string[] }) {
  const [configured, setConfigured] = useState(models)
  const [result, setResult] = useState<PreparedFolder>()
  const picker = useDocumentFolderPreparation({ models: configured, selectedModelId: configured[0]?.id,
    selectedEmbeddingModelId: configured.find(m => m.role === 'embedder')?.id,
    onModelConnected: model => setConfigured(all => [...all.filter(m => m.id !== model.id), model]) })
  return <><button onClick={async () => setResult(await picker.pick(true, names, confirm))}>New library</button>{picker.panel}<output data-testid="result">{JSON.stringify(result)}</output></>
}
async function open() {
  const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: 'New library' }))
  return user
}
async function choose(user: ReturnType<typeof userEvent.setup>, mode = 'Basic Chunking') {
  await user.click(screen.getByRole('button', { name: 'Choose file' }))
  await user.click(screen.getByRole('button', { name: mode }))
}
async function connect(user: ReturnType<typeof userEvent.setup>, role = 'chat') {
  await user.selectOptions(screen.getByLabelText(role === 'chat' ? 'Preparation and chat model' : 'Search model'), 'action:connect-cloud')
  const dialog = within(screen.getByRole('dialog'))
  await user.click(dialog.getByRole('button', { name: /Custom connection/ }))
  await user.type(dialog.getByLabelText(/API address/), 'https://fixture.example/v1')
  await user.type(dialog.getByLabelText(/API key$/, { selector: 'input' }), 'fixture-key')
  await user.click(dialog.getByRole('button', { name: 'Connect and find models' }))
  await user.click(await dialog.findByRole('radio', { name: role === 'chat' ? 'study-chat' : 'study-embed' }))
  await user.click(dialog.getByRole('button', { name: 'Use this model' }))
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
}

describe('library preparation choices', () => {
  it('discloses cloud text processing when Basic Chunking requests plain-language terms', async () => {
    fixture()
    const confirm = vi.fn()
    render(<Harness models={[cloud, { ...search, engine: 'ollama' }]} confirm={confirm} />)
    const user = await open()
    await choose(user)
    const toggle = screen.getByRole('checkbox', { name: 'Plain-language search terms' })
    expect(toggle).toHaveProperty('checked', false)
    expect(screen.queryByText(/Your provider receives document text/)).toBeNull()
    await user.click(toggle)
    expect(screen.getByText(/Your provider receives document text/)).toBeTruthy()
    await user.click(screen.getByRole('button', { name: 'Create library' }))
    expect(confirm).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({
      preparation: expect.objectContaining({ mode: 'basic', extractTopics: false, plainLanguageTerms: true, modelId: cloud.id })
    }))
  })

  it('chooses a folder through the directory picker without invoking the file picker', async () => {
    const bridge = fixture(); const confirm = vi.fn()
    render(<Harness confirm={confirm} />); const user = await open()
    await user.click(screen.getByRole('button', { name: 'Choose folder' }))
    expect(bridge.pickMaterialFolder).toHaveBeenCalledOnce()
    expect(bridge.pickDocumentFolder).not.toHaveBeenCalled()
    await user.click(screen.getByRole('button', { name: 'Basic Chunking' }))
    await user.click(screen.getByRole('button', { name: 'Create library' }))
    expect(confirm).toHaveBeenCalledWith(expect.objectContaining({ path: '/course', kind: 'folder' }))
  })

  it('retries a failed folder selection using the directory picker', async () => {
    const bridge = fixture(); bridge.pickMaterialFolder.mockRejectedValueOnce(Error('File permission denied.'))
    render(<Harness />); const user = await open()
    await user.click(screen.getByRole('button', { name: 'Choose folder' }))
    await user.click(screen.getByRole('button', { name: 'Choose another file or folder' }))
    expect(bridge.pickMaterialFolder).toHaveBeenCalledTimes(2)
    expect(bridge.pickDocumentFolder).not.toHaveBeenCalled()
    expect(screen.getByText('/course')).toBeTruthy()
  })

  it('offers one shared reconnect from search when Basic Chunking has no saved chat model', async () => {
    fixture()
    const offlineChat: LocalModel = { ...cloud, status: 'needsRuntime' }
    const offlineSearch: LocalModel = { ...search, status: 'needsRuntime' }
    const props = { selectedModelId: cloud.id, embeddingId: search.id, onSettings: vi.fn(), onEmbedding: vi.fn(),
      settings: { ...defaultPreparation(), mode: 'basic' as const, extractTopics: false }, onModelConnected: vi.fn() }
    const view = render(<PreparationModels {...props} models={[offlineChat, offlineSearch]} />)
    const shared = screen.getByRole('button', { name: 'Reconnect chat and search' })
    expect(screen.queryByRole('button', { name: 'Check search connection' })).toBeNull()
    await userEvent.setup().click(shared)
    expect(within(await screen.findByRole('dialog')).getByLabelText('Model type')).toHaveProperty('value', 'embedder')
    view.unmount()
    render(<PreparationModels {...props} settings={{ ...props.settings, modelId: cloud.id }}
      models={[offlineChat, { ...offlineSearch, connectionId: 'other-account' }]} />)
    expect(screen.queryByRole('button', { name: 'Reconnect chat and search' })).toBeNull()
    expect(screen.getByRole('button', { name: 'Check search connection' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Check chat connection' })).toBeTruthy()
  })

  it('retries model discovery after a network failure when reconnecting chat and search after restart', async () => {
    const bridge = fixture()
    bridge.discoverCloudModels.mockResolvedValueOnce({ ok: false, error: { code: 'network', message: 'Could not reach the service.' } })
    const baseUrl = 'https://provider.example/v1'
    const models: LocalModel[] = [cloud, search].map(model => ({
      ...model, baseUrl, status: 'needsRuntime', cloudCredentialStatus: 'reconnect'
    }))
    const onModelConnected = vi.fn()
    render(<PreparationModels models={models} selectedModelId={cloud.id} embeddingId={search.id}
      settings={{ ...defaultPreparation(), mode: 'ai', modelId: cloud.id }}
      onSettings={vi.fn()} onEmbedding={vi.fn()} onModelConnected={onModelConnected} />)
    const user = userEvent.setup()
    await user.click(screen.getByRole('button', { name: 'Reconnect chat and search' }))
    const dialog = within(await screen.findByRole('dialog'))
    await user.type(dialog.getByLabelText('Custom connection API key'), 'fixture-only')
    await user.selectOptions(dialog.getByLabelText('Save connection'), 'session')
    await user.click(dialog.getByRole('button', { name: 'Connect and find models' }))
    expect((await dialog.findByRole('alert')).textContent).toContain('TS-CLOUD-005')
    expect(dialog.queryByRole('radio')).toBeNull()
    expect(bridge.connectCloudGenerator).not.toHaveBeenCalled()
    expect(onModelConnected).not.toHaveBeenCalled()

    await user.click(dialog.getByRole('button', { name: 'Retry connection' }))
    await user.click(await dialog.findByRole('radio', { name: 'study-chat' }))
    expect(dialog.queryByRole('alert')).toBeNull()
    expect(bridge.discoverCloudModels).toHaveBeenCalledTimes(2)
    expect(bridge.discoverCloudModels.mock.calls[1][0]).toMatchObject({ baseUrl, apiKey: 'fixture-only', role: 'generator' })
    await user.click(dialog.getByRole('button', { name: 'Use this model' }))
    expect(bridge.connectCloudGenerator).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({
      baseUrl, apiKey: 'fixture-only', remember: false, modelId: cloud.id, modelName: 'study-chat'
    }))
    expect(onModelConnected).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ id: cloud.id }))
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  for (const chatEngine of ['local', 'cloud'] as const) for (const searchEngine of ['local', 'cloud'] as const) {
    it(`saves ${chatEngine} chat with ${searchEngine} search from a catalog containing both providers`, async () => {
      fixture()
      const localChat: LocalModel = { id: 'ollama:study', name: 'Study chat', role: 'generator', engine: 'ollama', status: 'ready', addedAt: '' }
      const localSearch: LocalModel = { ...localChat, id: 'ollama:search', name: 'Study search', role: 'embedder' }
      const confirm = vi.fn()
      render(<Harness models={[cloud, localChat, search, localSearch]} confirm={confirm} />)
      const user = await open()
      await choose(user, 'LLM-Based Chunking')
      const chatPicker = screen.getByLabelText('Preparation and chat model')
      const searchPicker = screen.getByLabelText('Search model')
      const chosenChat = chatEngine === 'local' ? localChat : cloud
      const chosenSearch = searchEngine === 'local' ? localSearch : search
      await user.selectOptions(chatPicker, chosenChat.id)
      await user.selectOptions(searchPicker, chosenSearch.id)
      expect(chatPicker).toHaveProperty('value', chosenChat.id)
      expect(searchPicker).toHaveProperty('value', chosenSearch.id)
      await user.click(screen.getByRole('button', { name: 'Create library' }))
      expect(confirm).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({
        path: '/course/Notes.md', embeddingModelId: chosenSearch.id,
        preparation: expect.objectContaining({ mode: 'ai', modelId: chosenChat.id })
      }))
    })
  }

  it('requires a source, a name and an explicit mode', async () => {
    fixture(); render(<Harness />); const user = await open()
    const confirm = screen.getByRole('button', { name: 'Create library' }) as HTMLButtonElement
    expect(confirm.disabled).toBe(true)
    const guidance = document.getElementById(confirm.getAttribute('aria-describedby')!)!
    expect(guidance.textContent).toContain('TS-LIB-008')
    expect(guidance.textContent).toContain('Choose a folder or file')
    await user.click(screen.getByRole('button', { name: 'Choose file' }))
    expect(confirm.disabled).toBe(true)
    await user.click(screen.getByRole('button', { name: 'Basic Chunking' }))
    expect(confirm.disabled).toBe(false)
    await user.clear(screen.getByLabelText('Name')); await user.type(screen.getByLabelText('Name'), '   ')
    expect(confirm.disabled).toBe(true)
  })
  for (const name of [' NOTES ', 'Ｎｏｔｅｓ', 'Notes']) it(`rejects duplicate library name ${name}`, async () => {
    fixture(); render(<Harness names={['Notes']} />); const user = await open(); await choose(user)
    expect((screen.getByLabelText('Name') as HTMLInputElement).value).toBe('Notes (2)')
    await user.clear(screen.getByLabelText('Name')); await user.type(screen.getByLabelText('Name'), name)
    expect((screen.getByRole('button', { name: 'Create library' }) as HTMLButtonElement).disabled).toBe(true)
    expect(screen.getByRole('alert').textContent).toContain('already exists')
  })
  it('preserves an edited name when the source changes', async () => {
    const bridge = fixture(); render(<Harness />); const user = await open(); await choose(user)
    await user.clear(screen.getByLabelText('Name')); await user.type(screen.getByLabelText('Name'), 'My course')
    bridge.pickDocumentFolder.mockResolvedValue({ path: '/Other.pdf', title: 'Other', canceled: false, kind: 'document' })
    await user.click(screen.getByRole('button', { name: 'Choose file' }))
    expect((screen.getByLabelText('Name') as HTMLInputElement).value).toBe('My course')
  })
  it('canceled native picker leaves the form recoverable', async () => {
    const bridge = fixture(); bridge.pickDocumentFolder.mockResolvedValueOnce({ canceled: true })
    render(<Harness />); const user = await open()
    await user.click(screen.getByRole('button', { name: 'Choose file' }))
    expect((screen.getByLabelText('Name') as HTMLInputElement).value).toBe('')
    await choose(user)
    expect((screen.getByLabelText('Name') as HTMLInputElement).value).toBe('Notes')
  })
  it('shows picker errors and allows another selection', async () => {
    const bridge = fixture(); bridge.pickDocumentFolder.mockRejectedValueOnce(Error('File unavailable'))
    render(<Harness />); const user = await open()
    await user.click(screen.getByRole('button', { name: 'Choose file' }))
    expect(screen.getByRole('alert').textContent).toContain('TS-FILE-002')
    await user.click(screen.getByRole('button', { name: 'Choose another file or folder' })); expect(screen.queryByRole('alert')).toBeNull()
  })
  it('ignores a picker response after cancellation and reopening', async () => {
    const bridge = fixture(); let release!: (value: unknown) => void
    bridge.pickDocumentFolder.mockImplementationOnce(() => new Promise(done => { release = done }))
    render(<Harness />); const user = await open()
    await user.click(screen.getByRole('button', { name: 'Choose file' }))
    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    await user.click(screen.getByRole('button', { name: 'New library' }))
    await act(async () => release({ path: '/stale.pdf', title: 'Stale' }))
    expect(screen.queryByText('/stale.pdf')).toBeNull()
  })
  it('resets preparation options on reopening', async () => {
    fixture(); render(<Harness />); const user = await open(); await choose(user, 'LLM-Based Chunking')
    await user.click(within(screen.getByRole('group', { name: 'OCR' })).getByRole('button', { name: 'Yes' }))
    await user.click(screen.getByRole('button', { name: 'Cancel' }))
    await user.click(screen.getByRole('button', { name: 'New library' }))
    expect(screen.queryByRole('group', { name: 'OCR engine' })).toBeNull()
    expect(screen.getByRole('button', { name: 'LLM-Based Chunking' }).getAttribute('aria-pressed')).toBe('false')
  })
  for (const [mode, topics] of [['Basic Chunking', false], ['LLM-Based Chunking', true]] as const)
    it(`${mode} sets topic extraction and preserves an override`, async () => {
      fixture(); const confirm = vi.fn(); render(<Harness confirm={confirm} />); const user = await open(); await choose(user, mode)
      const group = within(screen.getByRole('group', { name: 'Topic Extraction' }))
      expect(group.getByRole('button', { name: topics ? 'Yes' : 'No' }).getAttribute('aria-pressed')).toBe('true')
      await user.click(group.getByRole('button', { name: topics ? 'No' : 'Yes' }))
      await user.click(screen.getByRole('button', { name: 'Create library' }))
      expect(confirm.mock.calls[0][0].preparation.extractTopics).toBe(!topics)
    })
  it('saves documents with explicit missing-model guidance', async () => {
    fixture(); const confirm = vi.fn(); render(<Harness confirm={confirm} />); const user = await open(); await choose(user, 'LLM-Based Chunking')
    expect(screen.getByText(/You can save your documents/).textContent).toContain('search model')
    await user.click(screen.getByRole('button', { name: 'Create library' })); expect(confirm).toHaveBeenCalledOnce()
  })
  it('retains every choice after creation fails and retries once', async () => {
    fixture(); const confirm = vi.fn().mockRejectedValueOnce(Error('Disk full')).mockResolvedValue(undefined)
    render(<Harness confirm={confirm} models={[cloud, search]} />); const user = await open(); await choose(user, 'LLM-Based Chunking')
    await user.click(screen.getByRole('button', { name: 'Create library' }))
    expect((await screen.findByRole('alert')).textContent).toBe('Error code: TS-APP-003 Free up disk space, then try saving again.')
    expect((screen.getByLabelText('Name') as HTMLInputElement).value).toBe('Notes')
    expect(screen.getByText('/course/Notes.md')).toBeTruthy()
    await user.click(screen.getByRole('button', { name: 'Create library' }))
    expect(confirm).toHaveBeenCalledTimes(2); expect(confirm.mock.calls[0]).toEqual(confirm.mock.calls[1])
  })
  it('prevents duplicate submission while creation is pending', async () => {
    fixture(); let finish!: () => void
    const confirm = vi.fn(() => new Promise<void>(resolve => { finish = resolve }))
    render(<Harness confirm={confirm} />); const user = await open(); await choose(user)
    await user.dblClick(screen.getByRole('button', { name: 'Create library' }))
    expect(confirm).toHaveBeenCalledOnce()
    expect((screen.getByRole('button', { name: 'Saving…' }) as HTMLButtonElement).disabled).toBe(true)
    await act(async () => finish())
  })
  for (const role of ['chat', 'search']) it(`connects a cloud ${role} model without losing the selected document`, async () => {
    const bridge = fixture(); const confirm = vi.fn(); render(<Harness confirm={confirm} />); const user = await open(); await choose(user)
    await connect(user, role)
    expect(screen.getByText('/course/Notes.md')).toBeTruthy()
    expect((screen.getByLabelText('Name') as HTMLInputElement).value).toBe('Notes')
    expect(bridge.discoverCloudModels.mock.calls[0][0].role).toBe(role === 'chat' ? 'generator' : 'embedder')
    await user.click(screen.getByRole('button', { name: 'Create library' }))
    expect(role === 'chat' ? confirm.mock.calls[0][0].preparation.modelId : confirm.mock.calls[0][0].embeddingModelId).toBe(role === 'chat' ? 'cloud' : 'search')
  })
  it('canceling cloud setup preserves the file and preparation options', async () => {
    fixture(); render(<Harness />); const user = await open(); await choose(user, 'LLM-Based Chunking')
    await user.selectOptions(screen.getByLabelText('Preparation and chat model'), 'action:connect-cloud')
    await user.click(screen.getByRole('button', { name: 'Close cloud setup' }))
    expect(screen.getByText('/course/Notes.md')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'LLM-Based Chunking' }).getAttribute('aria-pressed')).toBe('true')
  })
  it('uses models connected while the Libraries creation form was already open', async () => {
    fixture(); const start = vi.fn(), add = vi.fn()
    function Library() {
      const [models, setModels] = useState<LocalModel[]>([])
      return <CollectionLibrary collections={[]} onCollectionsChange={async () => {}} onUnloadCollection={async () => {}} onDeleteLibrary={async () => {}}
        models={models} onModelConnected={model => setModels(old => [...old, model])} selectedModelId="" selectedEmbeddingModelId=""
        createRequest={0} materials={[]} documents={[]} onAddMaterials={add} onStartMaterialIndexing={start}
        onPauseMaterialIndexing={() => {}} onResumeMaterialIndexing={() => {}} onRemoveMaterial={() => {}} onOpenSource={() => {}} />
    }
    render(<Library />); const user = userEvent.setup()
    await user.click(screen.getByRole('button', { name: 'Create New Library' })); await choose(user, 'LLM-Based Chunking')
    await connect(user); await connect(user, 'search')
    await user.click(screen.getByRole('button', { name: 'Create library' }))
    await waitFor(() => expect(start).toHaveBeenCalledOnce())
    expect(start.mock.calls[0][2].id).toBe('search'); expect(start.mock.calls[0][3].preparationModel.id).toBe('cloud')
    expect(add).toHaveBeenCalledOnce()
  })
})

for (const [code, stage] of [['credentials', 'discover'], ['network', 'discover'], ['quota', 'connect'], ['rate_limit', 'connect']] as const) {
  it(`recovers from cloud ${code} errors without losing the library form`, async () => {
    const bridge = fixture()
    const failed = { ok: false, error: { code, message: `${code}: correct the connection and retry` } }
    if (stage === 'discover') bridge.discoverCloudModels.mockResolvedValueOnce(failed)
    else bridge.connectCloudGenerator.mockResolvedValueOnce(failed)
    const confirm = vi.fn(); render(<Harness confirm={confirm} />); const user = await open(); await choose(user, 'LLM-Based Chunking')
    await user.selectOptions(screen.getByLabelText('Preparation and chat model'), 'action:connect-cloud')
    const dialog = within(screen.getByRole('dialog'))
    await user.click(dialog.getByRole('button', { name: /Custom connection/ }))
    await user.type(dialog.getByLabelText('API address'), 'https://fixture.example/v1')
    await user.type(dialog.getByLabelText(/API key$/, { selector: 'input' }), 'fixture-key')
    await user.click(dialog.getByRole('button', { name: 'Connect and find models' }))
    if (stage === 'discover') {
      expect((await dialog.findByRole('alert')).textContent).toContain(failed.error.message)
      await user.click(dialog.getByRole('button', { name: code === 'network' ? 'Retry connection' : 'Connect and find models' }))
    }
    await user.click(await dialog.findByRole('radio', { name: 'study-chat' }))
    await user.click(dialog.getByRole('button', { name: 'Use this model' }))
    if (stage === 'connect') {
      expect((await dialog.findByRole('alert')).textContent).toContain(failed.error.message)
      await user.click(dialog.getByRole('button', { name: 'Use this model' }))
    }
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    expect(screen.getByText('/course/Notes.md')).toBeTruthy()
    expect(confirm).not.toHaveBeenCalled()
    await user.click(screen.getByRole('button', { name: 'Create library' }))
    expect(confirm.mock.calls[0][0].preparation.modelId).toBe('cloud')
  })
}
it('cloud remains available after a local model download fails', async () => {
  fixture(); const confirm = vi.fn()
  render(<Harness confirm={confirm} models={[{ ...cloud, id: 'failed-local', name: 'Local download', engine: 'ollama', status: 'downloadError' }]} />)
  const user = await open(); await choose(user, 'LLM-Based Chunking'); await connect(user)
  await user.click(screen.getByRole('button', { name: 'Create library' }))
  expect(confirm.mock.calls[0][0].preparation.modelId).toBe('cloud')
})
it('a late successful connection after closing the dialog cannot select a model', async () => {
  const bridge = fixture(); let resolve!: (value: unknown) => void
  bridge.connectCloudGenerator.mockImplementationOnce(() => new Promise(done => { resolve = done }))
  render(<Harness />); const user = await open(); await choose(user)
  await user.selectOptions(screen.getByLabelText('Preparation and chat model'), 'action:connect-cloud')
  const dialog = within(screen.getByRole('dialog'))
  await user.click(dialog.getByRole('button', { name: /Custom connection/ }))
  await user.type(dialog.getByLabelText('API address'), 'https://fixture.example/v1')
  await user.type(dialog.getByLabelText(/API key$/, { selector: 'input' }), 'fixture-key')
  await user.click(dialog.getByRole('button', { name: 'Connect and find models' }))
  await user.click(await dialog.findByRole('radio', { name: 'study-chat' }))
  await user.click(dialog.getByRole('button', { name: 'Use this model' }))
  await user.click(dialog.getByRole('button', { name: 'Close cloud setup' }))
  await act(async () => resolve({ ok: true, value: cloud }))
  expect(bridge.cancelCloudSetup).toHaveBeenCalledOnce()
  expect((screen.getByLabelText('Preparation and chat model') as HTMLSelectElement).value).toBe('')
})

it('resuming with a newly chosen search model applies the visible choice', async () => {
  fixture()
  const start = vi.fn(), resume = vi.fn()
  render(<LibraryWorkspace createRequest={0} models={[cloud, search]} selectedModelId="cloud" selectedEmbeddingModelId="old-search"
    materials={[{ id: 'library/1', collectionId: 'library', title: 'Notes', path: '/notes.md', kind: 'document', status: 'paused', addedAt: '', detail: '',
      embeddingModelId: 'old-search', preparation: { mode: 'ai', modelId: 'cloud', ocr: 'none', extractTopics: true, instructions: '', documentInstructions: {} } }]}
    documents={[]} onAddMaterials={() => {}} onStartMaterialIndexing={start} onPauseMaterialIndexing={() => {}}
    onResumeMaterialIndexing={resume} onRemoveMaterial={() => {}} onOpenSource={() => {}} />)
  const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: 'Details' }))
  await user.selectOptions(screen.getByLabelText('Search model'), 'search')
  await user.click(screen.getByRole('button', { name: 'Resume' }))
  expect(start).toHaveBeenCalledOnce(); expect(start.mock.calls[0][2].id).toBe('search')
  expect(resume).not.toHaveBeenCalled()
})
