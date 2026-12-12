import assert from 'node:assert/strict'
import test from 'node:test'
import { requireTranspiledTs } from './ts-module-loader.mjs'
const { addLibraryDocuments, pickDocumentFolder, librarySearchModel, libraryError } = requireTranspiledTs('src/renderer/src/library-documents.ts')
const { preparationSearchModel, preparationGenerator } = requireTranspiledTs('src/shared/preparation.ts')
const search = { id: 'search', name: 'Cloud search', engine: 'remote', role: 'embedder', status: 'ready' }
const cloud = { id: 'cloud', name: 'Cloud chat', engine: 'remote', role: 'generator', status: 'ready' }
const local = { id: 'local', name: 'Gemma', engine: 'ollama', role: 'generator', status: 'ready', ollamaModelName: 'gemma4:e4b' }
const preparation = { mode: 'ai', modelId: cloud.id, ocr: 'none', extractTopics: true, instructions: '', documentInstructions: {} }
const picked = (extra = {}) => ({ id: 'pending', title: 'Notes', path: '/study/notes.md', kind: 'document', preparation, embeddingModelId: 'search', ...extra })
function target(extra = {}) {
  const added = [], started = []
  return { models: [local, cloud, search], materials: [], documents: [], selectedEmbeddingModelId: search.id,
    selectedModelId: local.id, collection: { id: 'library', name: 'Course' },
    onAddMaterials: items => added.push(...items), onStartMaterialIndexing: (...args) => started.push(args), added, started, ...extra }
}
for (const result of [{ canceled: true }, { path: '/notes.md' }, { preparation }, { canceled: true, path: '/notes.md', preparation }])
  test(`incomplete selection creates no material: ${JSON.stringify(result)}`, async () => {
    assert.deepEqual(await pickDocumentFolder(async () => result), [])
  })
for (const [path, kind] of [['/study/book.pdf', 'document'], ['/study/notes.md', 'document'], ['/study/course', 'folder']])
  test(`selection preserves source and chosen models: ${path}`, async () => {
    const [item] = await pickDocumentFolder(async () => ({ path, kind, title: 'Course', preparation, embeddingModelId: 'search' }))
    assert.equal(item.path, path); assert.equal(item.kind, kind); assert.equal(item.title, 'Course')
    assert.deepEqual(item.preparation, preparation); assert.notEqual(item.preparation, preparation)
    assert.equal(item.embeddingModelId, 'search'); assert.equal(item.status, 'paused'); assert.ok(item.id)
  })
test('picker errors propagate for an actionable retry', async () => {
  await assert.rejects(pickDocumentFolder(async () => { throw Error('File disappeared') }), /File disappeared/)
})
test('explicit cloud selection wins over an installed default Gemma', () => {
  const t = target(); addLibraryDocuments([picked()], t)
  assert.equal(t.started.length, 1); assert.equal(t.started[0][2], search)
  assert.equal(t.started[0][3].preparationModel, cloud)
  assert.equal(t.started[0][3].preparation.modelId, cloud.id)
  assert.equal(t.added[0].collectionId, 'library'); assert.match(t.added[0].id, /^library\//)
  assert.equal(t.added[0].isActive, false)
})
for (const kind of ['materials', 'documents']) test(`deduplicates previously imported ${kind} without starting work`, () => {
  const t = target({ [kind]: [{ path: '/study/notes.md' }] })
  assert.throws(() => addLibraryDocuments([picked()], t), /already/)
  assert.equal(t.added.length, 0); assert.equal(t.started.length, 0)
})
test('deduplicates one batch while preserving distinct sources', () => {
  const t = target(); addLibraryDocuments([picked(), picked(), picked({ path: '/study/other.pdf' }), picked({ path: '' })], t)
  assert.equal(t.added.length, 2); assert.equal(t.started.length, 2)
  assert.notEqual(t.added[0].id, t.added[1].id)
})
for (const models of [[], [cloud], [search], [local, search], [{ ...cloud, status: 'needsRuntime' }, search]])
  test(`unavailable selected models preserve a paused document: ${models.map(m => m.id + m.status).join(',')}`, () => {
    const t = target({ models }); addLibraryDocuments([picked()], t)
    assert.equal(t.added.length, 1); assert.equal(t.added[0].status, 'paused'); assert.equal(t.started.length, 0)
    assert.equal(t.added[0].preparation.modelId, 'cloud')
  })
test('Basic without topics starts with cloud search and no preparation model', () => {
  const t = target({ models: [search] }); addLibraryDocuments([picked({ preparation: { ...preparation, mode: 'basic', extractTopics: false } })], t)
  assert.equal(t.started.length, 1); assert.equal(t.started[0][3].preparationModel, undefined)
})
for (const overrides of [{ extractTopics: true }, { ocr: 'gemma' }]) test(`Basic still checks required generation: ${JSON.stringify(overrides)}`, () => {
  const t = target({ models: [search] }); addLibraryDocuments([picked({ preparation: { ...preparation, mode: 'basic', extractTopics: false, ...overrides } })], t)
  assert.equal(t.started.length, 0)
})
for (const status of ['needsRuntime', 'downloading', 'missing']) test(`does not substitute a different search provider when selected model is ${status}`, () => {
  const t = target({ models: [cloud, { ...search, status }, { ...search, id: 'other' }] })
  addLibraryDocuments([picked()], t); assert.equal(t.started.length, 0)
  assert.equal(preparationSearchModel(t.models, 'search'), undefined)
})
test('a generator cannot be mistaken for an embedder', () => {
  const t = target({ selectedEmbeddingModelId: cloud.id }); addLibraryDocuments([picked({ embeddingModelId: cloud.id })], t)
  assert.equal(t.started.length, 0); assert.throws(() => librarySearchModel(t), /search model/)
})
test('search default and dual-purpose models remain supported', () => {
  assert.equal(preparationSearchModel([cloud, search]), search)
  const both = { ...cloud, role: 'both' }
  assert.equal(preparationSearchModel([both], both.id), both)
  assert.equal(librarySearchModel(target()), search)
})
test('an explicitly selected incompatible OCR model cannot fall back to local Gemma', () => {
  assert.equal(preparationGenerator([local, cloud], cloud.id, local.id, 'gemma'), undefined)
})
test('library errors remove Electron wrappers and retain the reason', () => {
  assert.equal(libraryError(Error("Error invoking remote method 'cloud:connect': Error: Quota exceeded")), 'Quota exceeded')
  assert.equal(libraryError('Connection lost'), 'Connection lost')
})
