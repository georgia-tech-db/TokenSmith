import assert from 'node:assert/strict'
import test from 'node:test'
import { requireTranspiledTs } from './ts-module-loader.mjs'

const { studyScopeKey, scopeRefs, sourcesInScope, changeStudyScope, initializeStudyScopes } = requireTranspiledTs('src/shared/study-scope.ts')
const documents = [
  { materialId: 'db', documentId: 1, title: 'Trees.md' },
  { materialId: 'db', documentId: 2, title: 'Buffer.txt' },
  { materialId: 'poems', documentId: 3, title: 'Trees.md' }
]
const base = { materials: [{ id: 'db', isActive: true }, { id: 'poems', isActive: false }],
  activeConversationId: 'a', conversations: [{ id: 'a' }, { id: 'b', documentScope: [] }],
  practice: { mode: 'chat', sessions: [] } }

test('old chats inherit the old collection selection once; explicit empty selection survives', () => {
  const next = initializeStudyScopes(base, documents)
  assert.deepEqual(next.conversations[0].documentScope, scopeRefs(documents.slice(0, 2)))
  assert.deepEqual(next.conversations[1].documentScope, [])
  assert.deepEqual(next.practice.draftScope, next.studyScope)
  assert.equal(initializeStudyScopes(next, documents), next)
})

test('one selection updates Chat and Practice without rewriting saved exercises or other chats', () => {
  const a = scopeRefs([documents[0]]), b = scopeRefs([documents[2]])
  const session = { id: 'p', documents: [documents[0]], questions: [{ draft: 'Keep this answer' }] }
  const state = { ...base, studyScope: a, conversations: [{ id: 'a', documentScope: a }, { id: 'b', documentScope: a }],
    practice: { mode: 'chat', draftScope: a, draftTopic: { title: 'Trees' }, sessions: [session], activeSessionId: 'p' } }
  for (const mode of ['chat', 'practice']) {
    const next = changeStudyScope({ ...state, practice: { ...state.practice, mode } }, b)
    assert.deepEqual(next.studyScope, b)
    assert.deepEqual(next.conversations[0].documentScope, b)
    assert.equal(next.conversations[1], state.conversations[1])
    assert.deepEqual(next.practice.draftScope, b)
    assert.equal(next.practice.activeSessionId, undefined)
    assert.equal(next.practice.draftTopic, undefined)
    assert.equal(next.practice.sessions[0], session)
    assert.equal(next.practice.mode, mode)
  }
  assert.equal(changeStudyScope(state, [...a, ...a]).practice.activeSessionId, 'p')
  assert.equal(changeStudyScope(state, [...a, ...a]).practice.draftTopic.title, 'Trees')
  const empty = changeStudyScope(state, [])
  assert.deepEqual(initializeStudyScopes(empty, documents).studyScope, [])
  assert.equal(empty.practice.activeSessionId, undefined)
  const fresh = initializeStudyScopes({ ...state, studyScope: b, conversations: [{ id: 'new' }] }, documents)
  assert.deepEqual(fresh.conversations[0].documentScope, b)
  assert.equal(fresh.practice.activeSessionId, undefined)
  assert.equal(fresh.practice.sessions[0], session)
})

test('restoring an older state detaches a practice session with a different document scope', () => {
  const state = { ...initializeStudyScopes(base, documents), practice: {
    mode: 'practice', draftScope: [], sessions: [{ id: 'p', documents: [documents[2]] }], activeSessionId: 'p'
  } }
  const next = initializeStudyScopes(state, documents)
  assert.deepEqual(next.studyScope, scopeRefs(documents.slice(0, 2)))
  assert.equal(next.practice.activeSessionId, undefined)
  assert.equal(next.practice.sessions, state.practice.sessions)
  assert.equal(initializeStudyScopes(next, documents), next)
})

test('an imported practice file resumes at the same question with a library open', () => {
  const session = { id: 'file', assessment: { packId: 'logic' }, documents: [], currentIndex: 1 }
  const restored = initializeStudyScopes({ ...base, practice: {
    sessions: [session], activeSessionId: session.id
  } }, documents)
  assert.deepEqual(restored.studyScope, scopeRefs(documents.slice(0, 2)))
  assert.equal(restored.practice.activeSessionId, session.id)
  assert.equal(initializeStudyScopes(restored, documents), restored)
  const changed = changeStudyScope(restored, [documents[2]])
  assert.equal(changed.practice.activeSessionId, session.id)
  assert.equal(changed.practice.sessions[0], session)
})

test('scope keys are order-independent and references contain no document content', () => {
  assert.equal(studyScopeKey(documents), studyScopeKey([...documents].reverse()))
  assert.deepEqual(scopeRefs([documents[0], documents[0]]), [{ materialId: 'db', documentId: 1 }])
  assert.notEqual(studyScopeKey([documents[0]]), studyScopeKey([{ ...documents[0], materialId: 'other' }]))
})

test('practice discussion evidence is restricted to the selected collection/document pair', () => {
  const sources = [...documents, { materialId: 'poems', documentId: 1 }, { title: 'No identity' }]
  assert.deepEqual(sourcesInScope(sources, [documents[0]]), [documents[0]])
  assert.deepEqual(sourcesInScope(sources, []), [])
  const stringId = { materialId: 'db', documentId: '1' }
  assert.deepEqual(sourcesInScope([stringId], [documents[0]]), [stringId])
})

const { selectInitialLibraryDocuments } = requireTranspiledTs('src/shared/study-scope.ts')
const firstImport = { ...base, pendingInitialLibraryId: 'course', studyScope: [],
  materials: [{ id: 'db', collectionId: 'course', status: 'ready' }],
  conversations: [{ id: 'a', messages: [], documentScope: [] }], practice: { sessions: [] } }
test('first library becomes the initial Chat and Practice scope exactly once', () => {
  const next = selectInitialLibraryDocuments(firstImport, documents)
  assert.deepEqual(next.studyScope, scopeRefs(documents.slice(0, 2)))
  assert.equal(next.pendingInitialLibraryId, undefined)
  assert.deepEqual(next.conversations[0].documentScope, next.studyScope)
  assert.equal(selectInitialLibraryDocuments(next, documents), next)
})
for (const status of ['indexing', 'paused', 'needsReview']) test(`first import waits while preparation is ${status}`, () => {
  const state = { ...firstImport, materials: [{ ...firstImport.materials[0], status }] }
  assert.equal(selectInitialLibraryDocuments(state, documents), state)
})
test('pending first-library selection survives an empty catalog and never includes another library', () => {
  assert.equal(selectInitialLibraryDocuments(firstImport, []), firstImport)
  assert.deepEqual(selectInitialLibraryDocuments(firstImport, documents).studyScope, scopeRefs(documents.slice(0, 2)))
})
test('a user-selected scope or existing question is not replaced by a late import', () => {
  for (const state of [{ ...firstImport, studyScope: [documents[2]] },
    { ...firstImport, conversations: [{ id: 'a', messages: [{ role: 'user', text: 'Already asked' }], documentScope: [] }] }]) {
    const next = selectInitialLibraryDocuments(state, documents)
    assert.equal(next.pendingInitialLibraryId, undefined); assert.deepEqual(next.studyScope, state.studyScope)
  }
})

test('a mixed saved selection keeps the first available library and preserves the original history', () => {
  const saved = ['closed/1', 'db/1', 'poems/1', 'db/2'].map(materialId => ({ materialId, documentId: 1 }))
  const session = { id: 'old', documents: saved, questions: [{ draft: 'My answer' }] }
  const state = { ...base, studyScope: saved, conversations: [{ id: 'a', documentScope: saved }, { id: 'b', documentScope: saved }],
    practice: { activeSessionId: 'old', sessions: [session], draftScope: saved, draftTopic: { title: 'Old topic' } } }
  const catalog = saved.slice(1).reverse()
  const next = initializeStudyScopes(state, catalog)
  assert.deepEqual(next.studyScope, [saved[1], saved[3]])
  assert.deepEqual(next.conversations[0].documentScope, next.studyScope)
  assert.equal(next.conversations[1], state.conversations[1])
  assert.deepEqual(next.practice.draftScope, next.studyScope)
  assert.equal(next.practice.draftTopic, undefined)
  assert.equal(next.practice.activeSessionId, undefined)
  assert.equal(next.practice.sessions[0], session)
  assert.equal(initializeStudyScopes(next, catalog), next)
})

test('legacy active materials and programmatic selection stay within one library, even with local material IDs', () => {
  const state = { ...base, materials: [
    { id: 'first', collectionId: 'db' }, { id: 'other', collectionId: 'poems' }, { id: 'second', collectionId: 'db' }
  ] }
  const refs = state.materials.map(({ id }) => ({ materialId: id, documentId: 1 }))
  const next = initializeStudyScopes(state, refs)
  assert.deepEqual(next.studyScope, [refs[0], refs[2]])
  assert.deepEqual(changeStudyScope(next, [refs[1], ...refs]).studyScope, [refs[1]])
  assert.deepEqual(initializeStudyScopes(changeStudyScope(next, []), refs).studyScope, [])
})
