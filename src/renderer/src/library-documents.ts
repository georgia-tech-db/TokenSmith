import { errorMessage } from '../../shared/app-errors'
import type { CourseMaterial, LocalModel } from '../../shared/app-state'
import type { Collection } from '../../shared/collections'
import { collectionMaterialId } from '../../shared/collections'
import { preparationNeedsModel, preparationGenerator, preparationSearchModel, type IndexMaterialOptions } from '../../shared/preparation'
import type { StudyDocument } from '../../shared/study-scope'

export const libraryError = errorMessage

export interface DocumentImportTarget {
  collection?: Collection
  materials: CourseMaterial[]
  documents?: StudyDocument[]
  models: LocalModel[]
  selectedModelId?: string
  selectedEmbeddingModelId: string
  onAddMaterials: (items: CourseMaterial[]) => void
  onStartMaterialIndexing: (id: string, path: string, model?: LocalModel, options?: IndexMaterialOptions) => void
}
export function librarySearchModel(target: Pick<DocumentImportTarget, 'models' | 'selectedEmbeddingModelId'>) {
  const model = preparationSearchModel(target.models, target.selectedEmbeddingModelId)
  if (!model) throw new Error('Add a search model in Models before adding documents.')
  return model
}
export async function pickDocumentFolder(pick: () => Promise<import('./DocumentFolderPreparation').PreparedFolder>): Promise<CourseMaterial[]> {
  const picked = await pick()
  if (picked.canceled || !picked.path || !picked.preparation) return []
  return [{ id: crypto.randomUUID(), title: picked.title || 'Document folder', path: picked.path,
    kind: picked.kind ?? 'folder', status: 'paused', detail: 'Ready to prepare', addedAt: new Date().toISOString(),
    preparation: { ...picked.preparation }, embeddingModelId: picked.embeddingModelId }]
}
export function addLibraryDocuments(picked: CourseMaterial[], target: DocumentImportTarget) {
  const paths = new Set([...target.materials.map(m => m.path), ...(target.documents ?? []).map(d => d.path)])
  const items = picked.filter(item => {
    if (!item.path || paths.has(item.path)) return false
    paths.add(item.path)
    return true
  }).map(item => ({ ...item, id: target.collection ? collectionMaterialId(target.collection.id, `document-${crypto.randomUUID()}`) : item.id,
    collectionId: target.collection?.id, collectionTitle: target.collection?.name,
    kind: item.kind, status: 'paused' as const, isActive: false, preparation: item.preparation, detail: 'Set up models to prepare this folder.' }))
  if (!items.length) throw new Error('These documents are already in this library.')
  target.onAddMaterials(items)
  for (const item of items) {
    const embedder = preparationSearchModel(target.models, item.embeddingModelId || target.selectedEmbeddingModelId)
    if (!embedder) continue
    const generator = item.preparation && preparationNeedsModel(item.preparation)
      ? preparationGenerator(target.models, item.preparation.modelId, target.selectedModelId, item.preparation.ocr) : undefined
    if (!generator && item.preparation && preparationNeedsModel(item.preparation)) continue
    if (item.preparation) target.onStartMaterialIndexing(item.id, item.path!, embedder, {
      title: item.title, preparation: { ...item.preparation, modelId: generator?.id, modelName: generator?.name }, preparationModel: generator
    })
  }
}
