import { useEffect, useRef } from 'react'
import { FileText, Library } from 'lucide-react'
import { scopeRefs, studyDocumentKey, studyLibraryId, type StudyDocument, type StudyDocumentRef } from '@shared/study-scope'

export interface StudyDocumentExpansion {
  collectionExpansion: Record<string, boolean>
  onCollectionExpansionChange: (id: string, expanded: boolean) => void
}

function CollectionCheckbox({ checked, partial, onChange, title, disabled }: { checked: boolean; partial: boolean; onChange: () => void; title: string; disabled: boolean }) {
  const input = useRef<HTMLInputElement>(null)
  useEffect(() => { if (input.current) input.current.indeterminate = partial }, [partial])
  return <label><input ref={input} type="checkbox" checked={checked} disabled={disabled} onChange={onChange} /><Library size={17} aria-hidden="true" /><span>{title}</span></label>
}

export function StudyDocumentPicker({ documents, scope, disabled, onChange, collectionExpansion, onCollectionExpansionChange }: {
  documents: StudyDocument[]; scope: StudyDocumentRef[]; disabled: boolean; onChange: (scope: StudyDocumentRef[]) => void
} & StudyDocumentExpansion) {
  const selected = scope.map(studyDocumentKey)
  const collections = [...new Set(documents.map(studyLibraryId))]
  const toggle = (files: StudyDocument[], checked: boolean) => {
    const keys = new Set(files.map(studyDocumentKey))
    const remaining = scope.filter(item => !keys.has(studyDocumentKey(item)))
    if (!checked) return onChange(remaining)
    const library = studyLibraryId(files[0])
    const libraries = new Map(documents.map(doc => [doc.materialId, studyLibraryId(doc)]))
    const kept = remaining.filter(item => (libraries.get(item.materialId) ?? studyLibraryId(item)) === library)
    onChange([...kept, ...scopeRefs(files)])
  }
  return <div className="study-document-picker" aria-label="Study documents">
    {collections.length > 1 && <p className="study-scope-note">Select documents from one library at a time.</p>}
    {collections.map(id => {
      const files = documents.filter(document => studyLibraryId(document) === id)
      const keys = files.map(studyDocumentKey)
      const count = keys.filter(key => selected.includes(key)).length
      return <div className="study-collection" key={id}>
        <CollectionCheckbox title={files[0].collectionTitle ?? files[0].collectionName} checked={count === keys.length}
          partial={count > 0 && count < keys.length} disabled={disabled} onChange={() => toggle(files, count !== keys.length)} />
        <details open={collectionExpansion[id] ?? true} onToggle={event => onCollectionExpansionChange(id, event.currentTarget.open)}><summary>Documents ({files.length})</summary><div className="study-document-list">
          {files.map(document => <label key={studyDocumentKey(document)}>
            <input type="checkbox" disabled={disabled} checked={selected.includes(studyDocumentKey(document))}
              onChange={event => toggle([document], event.target.checked)} />
            <FileText size={16} aria-hidden="true" /><span>{document.title}</span>
          </label>)}
        </div></details>
      </div>
    })}
  </div>
}
