import React, { type ComponentProps } from 'react'
import { expect, it, vi } from 'vitest'
import { act, render, screen, within, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { LibraryWorkspace } from '../../src/renderer/src/LibraryWorkspace'
import { CollectionLibrary } from '../../src/renderer/src/CollectionLibrary'
import type { CourseMaterial, LocalModel } from '../../src/shared/app-state'
import type { TokenSmithBridge } from '../../src/shared/bridge'
import type { Collection } from '../../src/shared/collections'
import type { PreparationReport } from '../../src/shared/preparation'
import type { StudyDocument } from '../../src/shared/study-scope'

const collection: Collection = { id: 'course', name: 'Existing course', format: 'tokensmith-collection', version: 1, indexRevision: 'r1', loaded: true, path: '/libraries/course' }
const cloud: LocalModel = { id: 'chat', name: 'Cloud chat', engine: 'remote', role: 'generator', status: 'ready', addedAt: '' }
const search: LocalModel = { ...cloud, id: 'search', name: 'Cloud search', role: 'embedder' }
const material: CourseMaterial = { id: 'course/old', collectionId: 'course', collectionTitle: collection.name, title: 'Existing PDF', path: '/existing.pdf',
  status: 'ready', detail: '', kind: 'pdf', addedAt: '', chunkCount: 12, embeddingModelId: 'search',
  preparation: { mode: 'ai', ocr: 'none', modelId: 'chat', extractTopics: true, instructions: '', documentInstructions: {} } }
const document: StudyDocument = { materialId: material.id, documentId: 1, collectionId: 'course', collectionName: collection.name, title: material.title, path: material.path!, chunkCount: 12 }
function fixture(overrides: Partial<ComponentProps<typeof LibraryWorkspace>> = {}) {
  const report: PreparationReport = { documents: [{ title: material.title, path: material.path!, status: 'ready', chunkCount: 12, pageCount: 12,
    chunks: Array.from({ length: 12 }, (_, i) => ({ text: `Passage content ${i + 1}`, pageStart: i + 1, pageEnd: i + 1, reason: 'A new section starts here.' })) }] }
  const bridge = { pickDocumentFolder: vi.fn().mockResolvedValue({ canceled: false, path: '/next.md', title: 'Next notes', kind: 'document' }),
    preparationReport: vi.fn().mockResolvedValue(report), createLibrary: vi.fn(), getCloudConnections: vi.fn().mockResolvedValue({ secureStorageAvailable: true, connections: [] }) }
  window.tokensmith = bridge as unknown as TokenSmithBridge
  const props = { collection, createRequest: 0, materials: [material], documents: [document], models: [cloud, search], selectedModelId: 'chat', selectedEmbeddingModelId: 'search',
    ...overrides,
    onAddMaterials: vi.fn<ComponentProps<typeof LibraryWorkspace>['onAddMaterials']>(),
    onStartMaterialIndexing: vi.fn<ComponentProps<typeof LibraryWorkspace>['onStartMaterialIndexing']>(),
    onRemoveMaterial: vi.fn(), onResumeMaterialIndexing: vi.fn(), onPauseMaterialIndexing: vi.fn(),
    onOpenSource: vi.fn<ComponentProps<typeof LibraryWorkspace>['onOpenSource']>(),
    onReloadDocuments: vi.fn(), onExtractTopics: vi.fn().mockResolvedValue(undefined) }
  return { bridge, props, report }
}
async function add(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getByRole('button', { name: 'Add documents' }))
  const form = within(await screen.findByRole('region', { name: 'Prepare document folder' }))
  await user.click(form.getByRole('button', { name: 'Choose file' }))
  await user.click(form.getByRole('button', { name: 'Basic Chunking' }))
  await user.click(form.getByRole('button', { name: 'Add documents' }))
  return form
}

it('adds a second document to the selected library without recreating or reindexing the first', async () => {
  const f = fixture(); render(<LibraryWorkspace {...f.props} />); await add(userEvent.setup())
  await waitFor(() => expect(f.props.onAddMaterials).toHaveBeenCalledOnce())
  const [added] = f.props.onAddMaterials.mock.calls[0][0]
  expect(added).toMatchObject({ collectionId: 'course', collectionTitle: collection.name, path: '/next.md', status: 'paused', embeddingModelId: 'search' })
  expect(added.id).toMatch(/^course\//); expect(added.id).not.toBe(material.id)
  expect(f.props.onStartMaterialIndexing).toHaveBeenCalledExactlyOnceWith(added.id, '/next.md', search, expect.objectContaining({ preparationModel: undefined }))
  expect(f.bridge.createLibrary).not.toHaveBeenCalled(); expect(f.props.materials).toEqual([material])
})

it('duplicate selection keeps the form open and accepts a different file on retry', async () => {
  const f = fixture(); f.bridge.pickDocumentFolder.mockResolvedValueOnce({ canceled: false, path: material.path, title: 'Duplicate', kind: 'pdf' })
  render(<LibraryWorkspace {...f.props} />); const user = userEvent.setup(); const form = await add(user)
  expect(await form.findByRole('alert')).toHaveProperty('textContent', 'Error code: TS-LIB-008 These documents are already in this library.')
  expect(f.props.onAddMaterials).not.toHaveBeenCalled(); expect(f.props.onStartMaterialIndexing).not.toHaveBeenCalled()
  await user.click(form.getByRole('button', { name: 'Choose file' }))
  await user.click(form.getByRole('button', { name: 'Add documents' }))
  await waitFor(() => expect(f.props.onAddMaterials).toHaveBeenCalledOnce())
})

for (const canceled of [false, true]) it(`existing-library native picker ${canceled ? 'cancellation' : 'failure'} leaves existing documents intact`, async () => {
  const f = fixture()
  if (canceled) f.bridge.pickDocumentFolder.mockResolvedValueOnce({ canceled: true })
  else f.bridge.pickDocumentFolder.mockRejectedValueOnce(Error('File permission denied.'))
  render(<LibraryWorkspace {...f.props} />); const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: 'Add documents' }))
  await user.click(screen.getByRole('button', { name: 'Choose file' }))
  if (!canceled) expect((await screen.findByRole('alert')).textContent).toContain('TS-FILE-003')
  expect(screen.getByRole('button', { name: 'Read' })).toBeTruthy(); expect(f.props.onAddMaterials).not.toHaveBeenCalled()
  await user.click(screen.getByRole('button', { name: 'Cancel' }))
  await add(user); await waitFor(() => expect(f.props.onAddMaterials).toHaveBeenCalledOnce())
})

it('an unavailable selected search model saves the new document for repair without silently changing provider', async () => {
  const f = fixture({ selectedEmbeddingModelId: 'expired-search', models: [cloud, search, { ...search, id: 'expired-search', status: 'needsRuntime' }] })
  render(<LibraryWorkspace {...f.props} />); await add(userEvent.setup())
  expect(f.props.onAddMaterials.mock.calls[0][0][0].embeddingModelId).toBe('expired-search')
  expect(f.props.onStartMaterialIndexing).not.toHaveBeenCalled()
})

for (const extension of ['pdf', 'md']) it(`Read opens the correct ${extension} source and sibling navigation`, async () => {
  const doc = { ...document, path: `/existing.${extension}` }
  const sibling = { ...doc, documentId: 2, path: '/other.md', title: 'Other notes' }
  const f = fixture({ documents: [doc, sibling] }); render(<LibraryWorkspace {...f.props} />)
  await userEvent.setup().click(screen.getAllByRole('button', { name: 'Read' })[0])
  expect(f.props.onOpenSource.mock.calls[0][0]).toMatchObject({ path: doc.path, materialId: material.id, locator: extension === 'pdf' ? 'Page 1' : 'Start of document' })
  expect(f.props.onOpenSource.mock.calls[0][1].map(source => source.path)).toEqual([doc.path, sibling.path])
})

it('passage pagination keeps boundaries and opens the exact cited page', async () => {
  const f = fixture(); render(<LibraryWorkspace {...f.props} />); const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: 'Details' }))
  await screen.findByText('Passage content 1')
  expect((screen.getByRole('button', { name: 'Previous' }) as HTMLButtonElement).disabled).toBe(true)
  await user.click(screen.getByRole('button', { name: 'Next' }))
  expect(screen.queryByText('Passage content 1')).toBeNull(); expect(screen.getByText('Passage content 11')).toBeTruthy()
  expect((screen.getByRole('button', { name: 'Next' }) as HTMLButtonElement).disabled).toBe(true)
  await user.click(screen.getByRole('button', { name: 'Page 11 ↗' }))
  expect(f.props.onOpenSource.mock.calls[0][0]).toMatchObject({ path: material.path, pageStart: 11, excerpt: 'Passage content 11' })
  await user.click(screen.getByRole('button', { name: 'Previous' })); expect(screen.getByText('Passage content 1')).toBeTruthy()
})

it('per-document instructions reprepare only the selected material and clearing restores shared instructions', async () => {
  const f = fixture(); render(<LibraryWorkspace {...f.props} />); const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: 'Details' })); await screen.findByText('Passage content 1')
  await user.click(screen.getByText(/Using shared instructions/))
  const section = within(documentElement('.library-document-instructions'))
  await user.type(section.getByRole('textbox'), 'Keep proofs together')
  await user.click(section.getByRole('button', { name: 'Save and prepare' }))
  expect(f.props.onStartMaterialIndexing.mock.calls[0]).toEqual([material.id, material.path, search, expect.objectContaining({ preparation: expect.objectContaining({ documentInstructions: { '/existing.pdf': 'Keep proofs together' } }) })])
  await user.clear(section.getByRole('textbox')); await user.click(section.getByRole('button', { name: 'Save and prepare' }))
  expect(f.props.onStartMaterialIndexing.mock.calls[1][3]?.preparation?.documentInstructions).toEqual({})
})
function documentElement(selector: string) { return globalThis.document.querySelector(selector) as HTMLElement }

function libraryProps(items: CourseMaterial[]) {
  const f = fixture({ materials: items })
  return { ...f, props: { ...f.props, collections: [collection], onCollectionsChange: vi.fn().mockResolvedValue(undefined),
    onDeleteLibrary: vi.fn().mockResolvedValue(undefined), onUnloadCollection: vi.fn().mockResolvedValue(undefined) } }
}

for (const stage of ['OCR', 'Chunking', 'Embedding', 'Topics']) it(`shows live ${stage} progress in the library list and targets pause to that document`, async () => {
  const item: CourseMaterial = { ...material, status: 'indexing', indexing: { materialId: material.id, phase: 'chunking', percent: 27,
    stage, stagePercent: 81, stageCompleted: 507, stageTotal: 626, estimatedRemainingMs: 20000, message: `${stage} — page 507 of 626` } }
  const f = libraryProps([item]); const view = render(<CollectionLibrary {...f.props} />)
  const job = within(screen.getByRole('region', { name: `${material.title} preparation` }))
  expect(job.getByRole('progressbar').getAttribute('value')).toBe('81')
  expect(job.getByText('507 of 626')).toBeTruthy(); expect(job.getByText(/81% · About/)).toBeTruthy()
  await userEvent.setup().click(job.getByRole('button', { name: 'Pause' }))
  expect(f.props.onPauseMaterialIndexing).toHaveBeenCalledExactlyOnceWith(material.id)
  view.rerender(<CollectionLibrary {...f.props} materials={[{ ...item, status: 'paused' }]} />)
  expect(job.getByRole('status').textContent).toBe('Paused'); expect(job.queryByText(/About|Estimating time/)).toBeNull()
  await userEvent.setup().click(job.getByRole('button', { name: 'Resume' }))
  expect(f.props.onResumeMaterialIndexing).toHaveBeenCalledExactlyOnceWith(material.id)
  view.rerender(<CollectionLibrary {...f.props} materials={[{ ...item, status: 'ready' }]} />)
  expect(screen.queryByRole('region', { name: `${material.title} preparation` })).toBeNull()
})

it('shows queued jobs without inventing a percentage or completion estimate', () => {
  const f = libraryProps([{ ...material, status: 'indexing', indexing: { materialId: material.id, phase: 'parsing', percent: 0, message: 'Queued for preparation' } }])
  render(<CollectionLibrary {...f.props} />)
  const job = within(screen.getByRole('region', { name: `${material.title} preparation` }))
  expect(job.getByRole('status').textContent).toBe('Queued')
  expect(job.queryByRole('progressbar')).toBeNull(); expect(job.queryByText(/%|About|Estimating time/)).toBeNull()
})

it('shows indeterminate running progress until the worker reports a stage percentage', () => {
  const f = libraryProps([{ ...material, status: 'indexing', indexing: { materialId: material.id, phase: 'parsing', percent: 5, stage: 'OCR', message: 'Reading PDF pages' } }])
  render(<CollectionLibrary {...f.props} />)
  const job = within(screen.getByRole('region', { name: `${material.title} preparation` }))
  expect(job.getByRole('progressbar').hasAttribute('value')).toBe(false)
  expect(job.getByText(/Estimating time/)).toBeTruthy()
})

it('keeps multiple jobs with their own libraries and opens recovery settings for the failed document', async () => {
  const other = { ...collection, id: 'other', name: 'Another library' }
  const failed: CourseMaterial = { ...material, id: 'course/failed', title: 'Failed upload', status: 'needsReview', error: 'Cloud credentials expired.' }
  const f = libraryProps([failed, { ...material, id: 'other/paused', title: 'Other paused document', collectionId: 'other', status: 'paused' }])
  f.bridge.preparationReport.mockResolvedValue({ documents: [] })
  render(<CollectionLibrary {...f.props} collections={[collection, other]} />)
  const course = within(screen.getByRole('article', { name: collection.name }))
  expect(course.queryByText('Other paused document')).toBeNull()
  expect(course.getByText('Cloud credentials expired.')).toBeTruthy()
  const user = userEvent.setup()
  await user.click(course.getByRole('button', { name: 'Review settings' }))
  expect(screen.getByRole('heading', { name: 'Failed upload' })).toBeTruthy()
  expect(f.bridge.preparationReport).toHaveBeenCalledWith(failed.path, '', failed.id)
  await user.click(screen.getByRole('button', { name: 'All libraries' }))
  await user.click(within(screen.getByRole('article', { name: collection.name })).getByRole('button', { name: 'View documents' }))
  expect(screen.getByRole('heading', { name: 'Documents' })).toBeTruthy()
})

it('closed libraries show no running jobs or pause/resume controls', () => {
  const f = libraryProps([{ ...material, status: 'indexing' }])
  render(<CollectionLibrary {...f.props} collections={[{ ...collection, loaded: false }]} />)
  expect(screen.queryByRole('region', { name: `${material.title} preparation` })).toBeNull()
  expect(screen.getByRole('button', { name: 'Open library' })).toBeTruthy()
  expect(screen.queryByRole('button', { name: 'Pause' })).toBeNull()
})

it('a late report for the previous document cannot replace the current document', async () => {
  const sibling = { ...document, documentId: 2, path: '/other.md', title: 'Other notes' }
  const f = fixture({ documents: [document, sibling] }); let finish!: (value: PreparationReport) => void
  f.bridge.preparationReport.mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
  render(<LibraryWorkspace {...f.props} />); const user = userEvent.setup()
  await user.click(screen.getAllByRole('button', { name: 'Details' })[0])
  await user.click(screen.getByRole('button', { name: 'All documents' }))
  f.bridge.preparationReport.mockResolvedValue({ documents: [{ path: '/other.md', title: 'Other notes', status: 'ready', chunkCount: 1, chunks: [{ text: 'Current document passage', lineFrom: 1, lineTo: 3 }] }] })
  await user.click(screen.getAllByRole('button', { name: 'Details' })[1])
  await screen.findByText('Current document passage'); await act(async () => finish(f.report))
  expect(screen.getByText('Current document passage')).toBeTruthy(); expect(screen.queryByText('Passage content 1')).toBeNull()
})

it('an unreadable PDF offers OCR recovery and resumes with the newly selected mode', async () => {
  const f = fixture({ materials: [{ ...material, status: 'needsReview', chunkCount: 0, error: 'No readable study text was found.' }] })
  render(<LibraryWorkspace {...f.props} />); const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: 'Details' }))
  expect(await screen.findByText(/This PDF needs OCR/)).toBeTruthy()
  await user.click(within(screen.getByRole('group', { name: 'OCR' })).getByRole('button', { name: 'Yes' }))
  await user.click(screen.getByRole('button', { name: 'Rapid OCR' }))
  await user.click(screen.getByRole('button', { name: 'Resume preparation' }))
  expect(f.props.onStartMaterialIndexing.mock.calls[0][3]?.preparation).toMatchObject({ ocr: 'rapid', modelId: 'chat' })
  expect(f.props.onResumeMaterialIndexing).not.toHaveBeenCalled()
})

it('catalog errors offer retry while preserving existing document actions', async () => {
  const f = fixture({ documentsError: 'Library changed while loading.' }); render(<LibraryWorkspace {...f.props} />)
  await userEvent.setup().click(screen.getByRole('button', { name: 'Retry' }))
  expect(f.props.onReloadDocuments).toHaveBeenCalledOnce(); expect(screen.getByRole('button', { name: 'Read' })).toBeTruthy()
})

for (const [failure, guidance] of [
  ['Failed to load document (PDFium: Incorrect password error).', /Save an unlocked copy/],
  ['Failed to load document (PDFium: Data format error).', /Download or save a new copy/]
] as const) it(`PDF failure gives a concrete recovery step: ${failure}`, async () => {
  const f = fixture({ materials: [{ ...material, status: 'needsReview', error: failure }] })
  render(<LibraryWorkspace {...f.props} />); const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: 'Details' }))
  expect(await screen.findByText(guidance)).toBeTruthy()
  await user.click(screen.getByRole('button', { name: 'Resume preparation' }))
  expect(f.props.onResumeMaterialIndexing).toHaveBeenCalledExactlyOnceWith(material.id)
  expect(f.props.onRemoveMaterial).not.toHaveBeenCalled()
})

it('opening an existing library isolates its documents and additions from another library', async () => {
  const other = { ...collection, id: 'other', name: 'Other course', path: '/libraries/other' }
  const f = fixture()
  render(<CollectionLibrary {...f.props} materials={[material, { ...material, id: 'other/1', collectionId: 'other' }]}
    documents={[document, { ...document, materialId: 'other/1', collectionId: 'other', title: 'Hidden other course' }]}
    collections={[collection, other]} onCollectionsChange={async () => {}} onDeleteLibrary={async () => {}} onUnloadCollection={async () => {}} />)
  const user = userEvent.setup(); await user.click(screen.getByRole('button', { name: collection.name }))
  expect(screen.queryByText('Hidden other course')).toBeNull()
  await add(user); expect(f.props.onAddMaterials.mock.calls[0][0][0].collectionId).toBe('course')
})

it('enables OCR and resumes the same PDF with its existing model choices', async () => {
  const f = fixture({ materials: [{ ...material, status: 'needsReview', error: 'TOKENSMITH_ERROR:{"code":"TS-FILE-006"}' }] })
  render(<LibraryWorkspace {...f.props} />); const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: 'Details' }))
  await user.click(await screen.findByRole('button', { name: 'Use Rapid OCR and resume' }))
  expect(f.props.onStartMaterialIndexing).toHaveBeenCalledExactlyOnceWith(material.id, material.path, search,
    expect.objectContaining({ preparation: expect.objectContaining({ ocr: 'rapid', mode: 'ai' }), preparationModel: cloud }))
  expect(f.props.onRemoveMaterial).not.toHaveBeenCalled()
})

it('locates a missing preparation input and resumes its existing library; picker cancellation changes nothing', async () => {
  const f = fixture({ materials: [{ ...material, status: 'needsReview', error: 'TOKENSMITH_ERROR:{"code":"TS-FILE-002"}' }] })
  f.bridge.pickDocumentFolder.mockResolvedValueOnce({ canceled: true, path: '', title: '', kind: 'pdf' })
    .mockResolvedValueOnce({ canceled: false, path: '/moved/existing.pdf', title: 'Existing PDF', kind: 'pdf' })
  render(<LibraryWorkspace {...f.props} />); const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: 'Details' }))
  await user.click(await screen.findByRole('button', { name: 'Locate file or folder and resume' }))
  expect(f.props.onStartMaterialIndexing).not.toHaveBeenCalled()
  await user.click(screen.getByRole('button', { name: 'Locate file or folder and resume' }))
  expect(f.props.onStartMaterialIndexing).toHaveBeenCalledExactlyOnceWith(material.id, '/moved/existing.pdf', search, expect.anything())
  expect(f.bridge.createLibrary).not.toHaveBeenCalled()
})

it('recovers from invalid AI boundaries in the same library without another generation request', async () => {
  const f = fixture({ materials: [{ ...material, status: 'needsReview', error: 'AI preparation could not produce valid boundaries after three attempts.' }] })
  render(<LibraryWorkspace {...f.props} />)
  const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: 'Details' }))
  await user.click(await screen.findByRole('button', { name: 'Use Basic Chunking and resume' }))
  expect(f.props.onStartMaterialIndexing).toHaveBeenCalledExactlyOnceWith(material.id, material.path, search, expect.objectContaining({
    preparation: expect.objectContaining({ mode: 'basic', extractTopics: false, ocr: 'none' }), preparationModel: undefined
  }))
  expect(f.props.onRemoveMaterial).not.toHaveBeenCalled()
})

it('lets a student switch the failing search model and resume with the chosen model', async () => {
  const larger = { ...search, id: 'larger-search' }
  const f = fixture({ models: [cloud, search, larger], materials: [{ ...material, status: 'needsReview', error: 'TOKENSMITH_ERROR:{"code":"TS-PREP-003","operation":"embedding"}' }] })
  render(<LibraryWorkspace {...f.props} />)
  const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: 'Details' }))
  await user.click(screen.getByRole('button', { name: 'Choose search model' }))
  const picker = screen.getByLabelText('Search model')
  expect(globalThis.document.activeElement).toBe(picker)
  await user.selectOptions(picker, larger.id)
  await user.click(screen.getByRole('button', { name: 'Resume with selected models' }))
  expect(f.props.onStartMaterialIndexing).toHaveBeenCalledExactlyOnceWith(material.id, material.path, larger, expect.anything())
})

it('imports a different backup after a damaged archive without removing an existing library', async () => {
  const f = libraryProps([material])
  const restored = { ...collection, id: 'restored', name: 'Restored library' }
  const importLibrary = vi.fn().mockRejectedValueOnce(Error('This .tokensmith file is damaged or incomplete.'))
    .mockResolvedValueOnce(null).mockResolvedValueOnce([restored, collection])
  Object.assign(f.bridge, { importLibrary })
  render(<CollectionLibrary {...f.props} />)
  const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: 'Import Existing Library' }))
  expect((await screen.findByRole('alert')).textContent).toContain('TS-LIB-006')
  await user.click(screen.getByRole('button', { name: 'Choose another library archive' }))
  expect(f.props.onCollectionsChange).not.toHaveBeenCalled()
  await user.click(screen.getByRole('button', { name: 'Import Existing Library' }))
  await screen.findByText('Library imported.')
  expect(f.props.onCollectionsChange).toHaveBeenCalledExactlyOnceWith([restored, collection])
  expect(f.props.onDeleteLibrary).not.toHaveBeenCalled()
})

it('opens a fresh creation form after finding a corrupt closed library and leaves its originals available', async () => {
  const f = libraryProps([material])
  Object.assign(f.bridge, { loadCollection: vi.fn().mockRejectedValue(Error('The collection index is damaged.')) })
  render(<CollectionLibrary {...f.props} collections={[{ ...collection, loaded: false }]} />)
  const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: 'Open library' }))
  await user.click(await screen.findByRole('button', { name: 'Create from original documents' }))
  await user.click(screen.getByRole('button', { name: 'Choose file' }))
  expect(screen.getByLabelText('Name')).toHaveProperty('value', 'Next notes')
  expect(f.props.onDeleteLibrary).not.toHaveBeenCalled()
  expect(f.props.onCollectionsChange).not.toHaveBeenCalled()
})

it('restarts a stopped worker using the selected material and rebuilds an incompatible index from its originals', async () => {
  const f = fixture({ materials: [{ ...material, status: 'needsReview', error: 'The Python engine stopped.' }] })
  const view = render(<LibraryWorkspace {...f.props} />)
  const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: 'Details' }))
  expect((await screen.findByRole('alert')).textContent).toContain('TS-APP-001')
  await user.click(screen.getByRole('button', { name: 'Resume preparation' }))
  expect(f.props.onResumeMaterialIndexing).toHaveBeenCalledExactlyOnceWith(material.id)
  view.rerender(<LibraryWorkspace {...f.props} materials={[{ ...material, status: 'needsReview', error: 'The collection has inconsistent embedding dimensions.' }]} />)
  await user.click(screen.getByRole('button', { name: 'Prepare search index again' }))
  expect(f.props.onStartMaterialIndexing).toHaveBeenCalledExactlyOnceWith(material.id, material.path, search, expect.anything())
  expect(f.props.onRemoveMaterial).not.toHaveBeenCalled()
})

it('opens the empty library’s document form after an export fails', async () => {
  const f = libraryProps([])
  Object.assign(f.bridge, { exportLibrary: vi.fn().mockRejectedValue(Error('Add and prepare documents before exporting this library.')) })
  render(<CollectionLibrary {...f.props} documents={[]} />)
  const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: 'Export Library' }))
  expect((await screen.findByRole('alert')).textContent).toContain('TS-LIB-007')
  await user.click(screen.getByRole('button', { name: 'Review or add documents' }))
  await user.click(screen.getByRole('button', { name: 'Add documents' }))
  await screen.findByRole('region', { name: 'Prepare document folder' })
  expect(f.bridge.createLibrary).not.toHaveBeenCalled()
})

it('retries timed-out topic extraction for the same PDF without rebuilding its index', async () => {
  const f = fixture()
  f.props.onExtractTopics.mockRejectedValueOnce(new Error('The model timed out.'))
  render(<LibraryWorkspace {...f.props} />)
  const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: 'Details' }))
  await user.click(screen.getByRole('button', { name: 'Extract topics' }))
  const notice = await screen.findByRole('alert')
  expect(notice.textContent).toContain('TS-MODEL-003')
  await user.click(within(notice).getByRole('button', { name: 'Retry topic extraction' }))
  await waitFor(() => expect(screen.queryByRole('alert')).toBeNull())
  expect(f.props.onExtractTopics.mock.calls).toEqual([[material.id, cloud.id], [material.id, cloud.id]])
  expect(f.props.onStartMaterialIndexing).not.toHaveBeenCalled()
})

it('reloads a failed document report and restores its passages without reindexing', async () => {
  const f = fixture()
  f.bridge.preparationReport.mockRejectedValueOnce(new Error('Could not read document details.'))
  render(<LibraryWorkspace {...f.props} />)
  const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: 'Details' }))
  await user.click(await screen.findByRole('button', { name: 'Reload document details' }))
  await screen.findByText('Passage content 1')
  expect(f.bridge.preparationReport.mock.calls).toEqual(Array(2).fill([material.path, document.path, material.id]))
  expect(screen.queryByRole('alert')).toBeNull()
  expect(f.props.onStartMaterialIndexing).not.toHaveBeenCalled()
})

it('guides a student to a failed file inside a folder and retries the original folder', async () => {
  const folder: CourseMaterial = { ...material, kind: 'folder', path: '/course', status: 'needsReview', error: 'Some documents need attention.' }
  const f = fixture({ materials: [folder], documents: [] })
  f.bridge.preparationReport.mockResolvedValue({ documents: [f.report.documents[0], {
    title: 'Locked PDF', path: '/course/locked.pdf', status: 'needsReview', chunkCount: 0, chunks: [],
    error: 'Failed to load document (PDFium: Incorrect password error).'
  }] })
  render(<LibraryWorkspace {...f.props} inspectMaterialId={folder.id} />)
  const user = userEvent.setup()
  await user.click(await screen.findByRole('button', { name: 'Review failed document' }))
  const reader = within(screen.getByRole('region', { name: 'Prepared document' }))
  const heading = reader.getByRole('heading', { name: 'Locked PDF' })
  await waitFor(() => expect(globalThis.document.activeElement).toBe(heading))
  expect(reader.getByText('Replace locked.pdf in the original folder, then retry the folder.')).toBeTruthy()
  await user.click(reader.getByRole('button', { name: 'Retry with corrected file in folder' }))
  expect(f.props.onResumeMaterialIndexing).toHaveBeenCalledExactlyOnceWith(folder.id)
  expect(f.bridge.pickDocumentFolder).not.toHaveBeenCalled()
  expect(f.props.onRemoveMaterial).not.toHaveBeenCalled()
})

it('uses the folder picker to relocate a missing library folder and preserve its settings', async () => {
  const folder: CourseMaterial = { ...material, path: '/missing', kind: 'folder', status: 'needsReview', error: 'TOKENSMITH_ERROR:{"code":"TS-FILE-002"}' }
  const f = fixture({ materials: [folder], documents: [] })
  const pickMaterialFolder = vi.fn().mockResolvedValue({ canceled: false, path: '/moved/course', kind: 'folder' })
  Object.assign(f.bridge, { pickMaterialFolder })
  render(<LibraryWorkspace {...f.props} inspectMaterialId={folder.id} />)
  await userEvent.setup().click(await screen.findByRole('button', { name: 'Choose original folder and resume' }))
  expect(pickMaterialFolder).toHaveBeenCalledOnce()
  expect(f.bridge.pickDocumentFolder).not.toHaveBeenCalled()
  expect(f.props.onStartMaterialIndexing).toHaveBeenCalledExactlyOnceWith(folder.id, '/moved/course', search,
    expect.objectContaining({ preparation: expect.objectContaining(folder.preparation!), preparationModel: cloud }))
})

it('recovers from choosing a folder as the replacement for a missing PDF', async () => {
  const f = fixture({ materials: [{ ...material, status: 'needsReview', error: 'TOKENSMITH_ERROR:{"code":"TS-FILE-002"}' }] })
  f.bridge.pickDocumentFolder.mockResolvedValueOnce({ canceled: false, path: '/wrong', kind: 'folder' })
    .mockResolvedValueOnce({ canceled: false, path: '/restored.pdf', kind: 'pdf' })
  render(<LibraryWorkspace {...f.props} inspectMaterialId={material.id} />)
  const user = userEvent.setup()
  const locate = await screen.findByRole('button', { name: 'Locate file or folder and resume' })
  await user.click(locate)
  await screen.findByText('Choose a replacement document file.')
  expect(f.props.onStartMaterialIndexing).not.toHaveBeenCalled()
  await user.click(locate)
  expect(f.props.onStartMaterialIndexing).toHaveBeenCalledExactlyOnceWith(material.id, '/restored.pdf', search, expect.anything())
})

it('offers a working model switch when Ollama cannot open', async () => {
  const local: LocalModel = { ...cloud, id: 'offline', name: 'Local chat', engine: 'ollama' }
  const failed: CourseMaterial = { ...material, status: 'needsReview', preparation: { ...material.preparation!, modelId: local.id },
    error: 'TOKENSMITH_ERROR:{"code":"TS-MODEL-001","modelId":"offline","operation":"preparation"}' }
  const f = fixture({ models: [local, cloud, search], materials: [failed] })
  const openOllamaApp = vi.fn().mockResolvedValue({ opened: false, message: 'Ollama is not installed.' })
  Object.assign(f.bridge, { openOllamaApp })
  render(<LibraryWorkspace {...f.props} inspectMaterialId={failed.id} />)
  const user = userEvent.setup()
  await user.click(await screen.findByRole('button', { name: 'Open Ollama' }))
  await screen.findByText('Ollama is not installed.')
  expect(f.props.onStartMaterialIndexing).not.toHaveBeenCalled()
  await user.click(screen.getByRole('button', { name: 'Choose preparation model' }))
  const picker = screen.getByLabelText('Preparation and chat model')
  expect(globalThis.document.activeElement).toBe(picker)
  await user.selectOptions(picker, cloud.id)
  await user.click(screen.getByRole('button', { name: 'Resume with selected models' }))
  expect(f.props.onStartMaterialIndexing).toHaveBeenCalledExactlyOnceWith(failed.id, failed.path, search,
    expect.objectContaining({ preparationModel: cloud }))
})

it('checks each indexed document in an imported library and retries a failed check without importing again', async () => {
  const localKey = 'ollama:nomic-embed-text'
  const cloudKey = 'remote-openai:openai:imported'
  const documents = [
    { ...material, id: 'course/local', embeddingModel: localKey, embeddingModelName: 'Ollama nomic-embed-text' },
    { ...material, id: 'course/cloud', title: 'Cloud notes', embeddingModel: cloudKey, embeddingModelName: 'Course search' },
    { ...material, id: 'course/empty', chunkCount: 0, embeddingModel: 'unused-model' }
  ]
  const f = fixture({ collection: { ...collection, imported: true }, materials: documents, onModelConnected: vi.fn() })
  const check = vi.fn()
    .mockRejectedValueOnce(Error('Worker unavailable'))
    .mockResolvedValue([{ key: localKey, id: 'student-local-profile', available: true },
      { key: cloudKey, id: 'student-cloud-profile', available: false }])
  Object.assign(f.bridge, { libraryEmbeddingModels: check })
  const view = render(<LibraryWorkspace {...f.props} />)
  const user = userEvent.setup()
  await user.click(await screen.findByRole('button', { name: 'Check again' }))
  const warning = await screen.findByRole('alert')
  expect(warning.textContent).toContain('TS-PREP-004')
  expect(warning.textContent).toContain('Cloud notes')
  expect(warning.textContent).toContain('Course search')
  expect(screen.queryByText('Ollama nomic-embed-text')).toBeNull()
  expect(screen.getAllByRole('button', { name: 'Reindex with another model' })).toHaveLength(1)
  check.mockResolvedValue([{ key: localKey, id: 'student-local-profile', available: true },
    { key: cloudKey, id: 'new-cloud-profile', available: true }])
  view.rerender(<LibraryWorkspace {...f.props} models={[...f.props.models]} />)
  await waitFor(() => expect(screen.queryByRole('alert')).toBeNull())
  expect(f.props.onStartMaterialIndexing).not.toHaveBeenCalled()
})

it('offers reindexing for an older imported index with no recorded search model', async () => {
  const f = fixture({ collection: { ...collection, imported: true }, materials: [{ ...material, embeddingModelId: undefined }] })
  Object.assign(f.bridge, { libraryEmbeddingModels: vi.fn().mockResolvedValue([]) })
  render(<LibraryWorkspace {...f.props} />)
  expect((await screen.findByRole('alert')).textContent).toContain('the original search model')
  expect(screen.queryByRole('button', { name: 'Install search model' })).toBeNull()
  const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: 'Reindex with another model' }))
  expect((screen.getByRole('button', { name: 'Reindex with selected model' }) as HTMLButtonElement).disabled).toBe(true)
  await user.selectOptions(screen.getByLabelText('Search model', { exact: true }), search.id)
  await user.click(screen.getByRole('button', { name: 'Reindex with selected model' }))
  expect(f.props.onStartMaterialIndexing).toHaveBeenCalledWith(material.id, material.path, search, expect.anything())
})
