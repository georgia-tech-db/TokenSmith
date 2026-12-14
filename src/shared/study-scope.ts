import type { AppStateSnapshot, ChatSource, CourseMaterial } from './app-state'
import { materialCollectionId } from './collections'
import type { EmbeddingOptions } from './embedding-settings'
import type { PracticeSession } from './practice'

export interface StudyDocumentRef { materialId: string; documentId: number }
export interface StudyDocument extends StudyDocumentRef {
  collectionId?: string
  collectionTitle?: string
  title: string
  path: string
  collectionName: string
  chunkCount: number
}
export interface LibrarySearchOptions extends EmbeddingOptions { documents?: StudyDocumentRef[]; requestId?: string }
export const studyDocumentKey = (document: StudyDocumentRef) => `${document.materialId}:${document.documentId}`
export const studyScopeKey = (documents: StudyDocumentRef[]) => [...new Set(documents.map(studyDocumentKey))].sort().join('|')
export const scopeRefs = (documents: StudyDocumentRef[]): StudyDocumentRef[] =>
  [...new Map(documents.map(({ materialId, documentId }) => [studyDocumentKey({ materialId, documentId }), { materialId, documentId }])).values()]

export function studyLibraryId(document: StudyDocumentRef & { collectionId?: string }): string {
  return document.collectionId ?? materialCollectionId(document.materialId) ?? document.materialId
}

// Keep the first available library from an older mixed selection. A missing
// document in that library stays selected so Chat can offer recovery.
export function singleLibraryScope(scope: StudyDocumentRef[], materials: CourseMaterial[], catalog?: StudyDocument[]): StudyDocumentRef[] {
  if (scope.length < 2) return scope
  const libraries = new Map(materials.map(item => [item.id, item.collectionId]))
  const library = (item: StudyDocumentRef) => libraries.get(item.materialId) ?? studyLibraryId(item)
  const first = library(scope[0])
  if (scope.every(item => library(item) === first)) return scope
  const available = new Set(catalog?.map(studyDocumentKey))
  const selected = library(scope.find(item => available.has(studyDocumentKey(item))) ?? scope[0])
  return scope.filter(item => library(item) === selected)
}

export function sourcesInScope(sources: ChatSource[], scope: StudyDocumentRef[]): ChatSource[] {
  const keys = new Set(scope.map(studyDocumentKey))
  return sources.filter(source => source.materialId && source.documentId != null &&
    keys.has(studyDocumentKey({ materialId: source.materialId, documentId: Number(source.documentId) })))
}

function sessionUsesScope(session: PracticeSession, key: string) {
  // Imported practice files supply their own questions and are independent of library selection.
  return Boolean(session.assessment) || studyScopeKey(session.documents) === key
}

export function changeStudyScope(state: AppStateSnapshot, documents: StudyDocumentRef[]): AppStateSnapshot {
  const scope = scopeRefs(singleLibraryScope(documents, state.materials))
  const key = studyScopeKey(scope)
  const practice = state.practice
  const session = practice?.sessions.find(item => item.id === practice.activeSessionId)
  const activeSessionId = session && sessionUsesScope(session, key) ? session.id : undefined
  return { ...state, studyScope: scope,
    conversations: state.conversations.map(chat => chat.id === state.activeConversationId ? { ...chat, documentScope: scope } : chat),
    practice: practice ? { ...practice, draftScope: scope, activeSessionId,
      draftTopic: studyScopeKey(state.studyScope ?? []) === key ? practice.draftTopic : undefined } : practice }
}

// Older chats inherit the former collection selection once; an explicit empty scope stays empty.
export function initializeStudyScopes(state: AppStateSnapshot, documents: StudyDocument[]): AppStateSnapshot {
  const saved = state.studyScope ?? scopeRefs(documents.filter(document =>
    state.materials.some(material => material.id === document.materialId && material.isActive !== false)))
  const initial = singleLibraryScope(saved, state.materials, documents)
  const session = state.practice?.sessions.find(item => item.id === state.practice?.activeSessionId)
  if (initial === state.studyScope && state.conversations.every(chat => chat.documentScope !== undefined) &&
      (!state.practice || (state.practice.draftScope && studyScopeKey(state.practice.draftScope) === studyScopeKey(initial))) &&
      (!session || sessionUsesScope(session, studyScopeKey(initial)))) return state
  return changeStudyScope({ ...state,
    conversations: state.conversations.map(chat => chat.documentScope === undefined ? { ...chat, documentScope: initial } : chat),
  }, initial)
}

/** Select the first imported library once it is ready, without changing an existing conversation. */
export function selectInitialLibraryDocuments(state: AppStateSnapshot, documents: StudyDocument[]): AppStateSnapshot {
  if (!state.pendingInitialLibraryId) return state
  const chat = state.conversations.find(item => item.id === state.activeConversationId)
  if (state.studyScope?.length || chat?.messages.length) return { ...state, pendingInitialLibraryId: undefined }
  const ready = documents.filter(document => state.materials.some(material => material.id === document.materialId &&
    material.collectionId === state.pendingInitialLibraryId && material.status === 'ready'))
  if (!ready.length) return state
  return { ...changeStudyScope(state, ready), pendingInitialLibraryId: undefined }
}
