import { Pause, Play, Settings2 } from 'lucide-react'
import type { CourseMaterial } from '@shared/app-state'
import { preparationProgress } from '@shared/preparation-progress'
import { PreparationProgressText } from './PreparationProgressText'
import { libraryError } from './library-documents'

interface Props {
  material: CourseMaterial
  onPause: (id: string) => void
  onResume: (id: string) => void
  onReview: (id: string) => void
  disabled?: boolean
}

/** Keep each background job visible even when its document is not open. */
export function LibraryPreparationStatus({ material, onPause, onResume, onReview, disabled }: Props) {
  const issues = material.preparationIssueCount ?? 0
  if (material.status === 'ready' && !issues) return null
  const running = material.status === 'indexing'
  const queued = running && /^Queued\b/i.test(material.indexing?.message ?? '')
  const progress = preparationProgress(material.indexing)
  const phases = { parsing: 'Reading documents', chunking: 'Chunking', embedding: 'Indexing for search', saving: 'Saving', topics: 'Extracting topics', complete: 'Finishing', error: 'Needs attention' }
  const stage = material.indexing?.stage || (material.indexing && phases[material.indexing.phase]) || 'Preparing'
  const state = queued ? 'Queued' : running ? stage : material.status === 'paused' ? 'Paused' : 'Needs attention'
  return <section className={`library-job library-job-${material.status}`} aria-label={`${material.title} preparation`}>
    <div className="library-job-heading">
      <strong>{material.title}</strong><span role="status">{state}</span>
    </div>
    {running && material.indexing?.message && <p>{material.indexing.message}</p>}
    {material.indexing && !queued && material.status !== 'needsReview' && <>
      <progress max={100} value={progress.percent} aria-label={`${material.title}: ${progress.label} progress`} />
      <div className="library-job-progress"><PreparationProgressText status={material.indexing} active={running} />
        {material.indexing.stageCompleted !== undefined && (material.indexing.stageTotal ?? 0) > 0 &&
          <span>{material.indexing.stageCompleted} of {material.indexing.stageTotal}</span>}
      </div>
    </>}
    {material.status === 'ready' && issues > 0 && <p>{issues} {issues === 1 ? 'document needs' : 'documents need'} review.</p>}
    {material.error && <p className="inline-error">{libraryError(material.error)}</p>}
    {queued && <p>Preparation will start when the current job finishes.</p>}
    <div className="library-job-actions">
      {running ? <button className="secondary-action" disabled={disabled} onClick={() => onPause(material.id)}><Pause size={15} aria-hidden="true" />Pause</button>
        : material.status === 'paused' && material.preparation && <button className="secondary-action" disabled={disabled} onClick={() => onResume(material.id)}><Play size={15} aria-hidden="true" />Resume</button>}
      <button className="secondary-action" disabled={disabled} onClick={() => onReview(material.id)}><Settings2 size={15} aria-hidden="true" />{issues > 0 ? 'Review documents' : material.status === 'needsReview' || !material.preparation ? 'Review settings' : 'View progress'}</button>
    </div>
  </section>
}
