import { MessageSquareText, RefreshCw, X } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { CourseMaterial, LocalModel } from '../../shared/app-state'
import type { Collection } from '@shared/collections'
import type { EdSyncInfo, EdSyncProgress } from '@shared/ed-discussion'
import { defaultPreparation, preparationGenerator, preparationNeedsModel, type IndexMaterialOptions, type PreparationSettings } from '../../shared/preparation'
import type { StudyDocument } from '@shared/study-scope'
import { addLibraryDocuments, libraryError } from './library-documents'
import './library-workspace.css'

export interface EdImportTarget {
  collection?: Collection
  materials: CourseMaterial[]
  documents?: StudyDocument[]
  models: LocalModel[]
  selectedModelId?: string
  selectedEmbeddingModelId: string
  onAddMaterials: (items: CourseMaterial[]) => void
  onStartMaterialIndexing: (id: string, path: string, model?: LocalModel, options?: IndexMaterialOptions) => void
}

export function useEdDiscussionImport(target: EdImportTarget) {
  const [open, setOpen] = useState(false)
  const [resyncMaterial, setResyncMaterial] = useState<CourseMaterial | null>(null)
  const [resyncInfo, setResyncInfo] = useState<EdSyncInfo | null>(null)
  const [courseInput, setCourseInput] = useState('')
  const [apiToken, setApiToken] = useState('')
  const [settings, setSettings] = useState<PreparationSettings>(() => ({ ...defaultPreparation(), mode: 'basic', extractTopics: false }))
  const [syncing, setSyncing] = useState(false)
  const [progress, setProgress] = useState<EdSyncProgress | null>(null)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  useEffect(() => {
    if (!window.tokensmith?.onEdSyncProgress) return
    return window.tokensmith.onEdSyncProgress(value => {
      setProgress(value)
    })
  }, [])

  function openImport() {
    setResyncMaterial(null)
    setResyncInfo(null)
    setCourseInput('')
    setApiToken('')
    setSettings({ ...defaultPreparation(), mode: 'basic', extractTopics: false })
    setProgress(null)
    setError('')
    setNotice('')
    setOpen(true)
  }

  function openResync(material: CourseMaterial, info: EdSyncInfo) {
    setResyncMaterial(material)
    setResyncInfo(info)
    setCourseInput(`https://edstem.org/${info.region}/courses/${info.courseId}/discussion/`)
    setApiToken('')
    setSettings(material.preparation ?? { ...defaultPreparation(), mode: 'basic', extractTopics: false })
    setProgress(null)
    setError('')
    setNotice('')
    setOpen(true)
  }

  function close() {
    if (syncing) return
    setOpen(false)
    setResyncMaterial(null)
    setResyncInfo(null)
    setError('')
  }

  const canSubmit = Boolean(
    target.collection &&
    courseInput.trim() &&
    (apiToken.trim() || resyncInfo?.hasSavedToken) &&
    !syncing
  )

  async function submit() {
    if (!target.collection || !canSubmit || !window.tokensmith?.syncEdDiscussion) return
    setSyncing(true)
    setError('')
    setNotice('')
    setProgress({ stage: 'authenticating', message: 'Connecting to Ed Discussion…' })

    try {
      const result = await window.tokensmith.syncEdDiscussion({
        collectionId: target.collection.id,
        courseInput: courseInput.trim(),
        apiToken: apiToken.trim() || undefined
      })

      if (resyncMaterial) {
        const embedder = target.models.find(m => m.id === (resyncMaterial.embeddingModelId || target.selectedEmbeddingModelId) && m.status === 'ready')
          ?? target.models.find(m => (m.role === 'embedder' || m.role === 'both') && m.status === 'ready')
        if (!embedder) {
          throw new Error('Add a search model in Models before re-indexing Ed Discussion posts.')
        }
        const generator = preparationGenerator(target.models, settings.modelId, target.selectedModelId, settings.ocr)
        const preparationModel = preparationNeedsModel(settings) ? generator : undefined
        target.onStartMaterialIndexing(resyncMaterial.id, result.folderPath, embedder, {
          title: resyncMaterial.title || result.courseTitle,
          preparation: { ...settings, modelId: preparationModel?.id, modelName: preparationModel?.name },
          preparationModel
        })
        setNotice(`Synced ${result.totalThreads} resolved Q&A threads (${result.addedThreads} new, ${result.updatedThreads} updated).`)
      } else {
        const existing = target.materials.find(m => m.path === result.folderPath)
        if (existing) {
          const embedder = target.models.find(m => m.id === (existing.embeddingModelId || target.selectedEmbeddingModelId) && m.status === 'ready')
            ?? target.models.find(m => (m.role === 'embedder' || m.role === 'both') && m.status === 'ready')
          if (!embedder) {
            throw new Error('Add a search model in Models before indexing Ed Discussion posts.')
          }
          const generator = preparationGenerator(target.models, settings.modelId, target.selectedModelId, settings.ocr)
          const preparationModel = preparationNeedsModel(settings) ? generator : undefined
          target.onStartMaterialIndexing(existing.id, result.folderPath, embedder, {
            title: existing.title || result.courseTitle,
            preparation: { ...settings, modelId: preparationModel?.id, modelName: preparationModel?.name },
            preparationModel
          })
        } else {
          addLibraryDocuments([{
            id: crypto.randomUUID(),
            title: result.courseTitle,
            path: result.folderPath,
            kind: 'folder',
            status: 'paused',
            detail: 'Ready to prepare',
            addedAt: new Date().toISOString(),
            preparation: { ...settings }
          }], target)
        }
      }

      setOpen(false)
      setResyncMaterial(null)
      setResyncInfo(null)
    } catch (reason) {
      setError(libraryError(reason))
    } finally {
      setSyncing(false)
      setProgress(null)
    }
  }

  const panel = open && <section className="folder-preparation" aria-label={resyncMaterial ? 'Re-sync Ed Discussion' : 'Import from Ed Discussion'}>
    <h2>{resyncMaterial ? `Re-sync ${resyncMaterial.title}` : 'Import from Ed Discussion'}</h2>
    <p className="library-hint">Only answered/resolved Q&A threads are indexed. Tokens are stored encrypted on this device and never written to library exports.</p>

    <label className="folder-preparation-name">
      Ed Course URL or ID
      <input
        value={courseInput}
        disabled={syncing || Boolean(resyncMaterial)}
        placeholder="https://edstem.org/us/courses/62622/discussion/ or 62622"
        onChange={event => setCourseInput(event.target.value)}
      />
    </label>

    <label className="folder-preparation-name" style={{ marginTop: 14 }}>
      Ed API Token
      <input
        type="password"
        value={apiToken}
        disabled={syncing}
        placeholder={resyncInfo?.hasSavedToken ? 'Using saved token (leave blank or paste a new token)' : 'Paste your Ed API token'}
        onChange={event => setApiToken(event.target.value)}
      />
    </label>
    <p className="library-hint">Generate a token in Ed Discussion under Account Settings → API Tokens.</p>

    <div className="folder-preparation-row"><strong>Chunking Mode</strong><div role="group" aria-label="Ed Chunking Mode">
      {(['basic', 'ai'] as const).map(mode => <button key={mode} type="button" className="secondary-action" disabled={syncing}
        aria-pressed={settings.mode === mode}
        onClick={() => setSettings({ ...settings, mode, extractTopics: mode === 'ai' })}>{mode === 'basic' ? 'Basic Chunking (Recommended)' : 'LLM-Based Chunking'}</button>)}
    </div></div>

    <div className="folder-preparation-row"><strong>Topic Extraction</strong><div role="group" aria-label="Ed Topic Extraction">
      {[true, false].map(extractTopics => <button key={String(extractTopics)} type="button" className="secondary-action" disabled={syncing}
        aria-pressed={(settings.extractTopics !== false) === extractTopics}
        onClick={() => setSettings({ ...settings, extractTopics })}>{extractTopics ? 'Yes' : 'No'}</button>)}
    </div></div>

    {progress && <p role="status" className="folder-preparation-required">{progress.message}</p>}
    {error && <p className="inline-error" role="alert">{error}</p>}

    <div className="folder-preparation-actions">
      <button type="button" className="secondary-action" disabled={syncing} onClick={close}><X size={16} aria-hidden="true" />Cancel</button>
      <button type="button" className="primary-action" disabled={!canSubmit} onClick={() => void submit()}>
        {resyncMaterial ? <RefreshCw size={16} aria-hidden="true" /> : <MessageSquareText size={16} aria-hidden="true" />}
        {syncing ? 'Syncing…' : resyncMaterial ? 'Sync & Re-index' : 'Sync & Index'}
      </button>
    </div>
  </section>

  return { openImport, openResync, panel, notice, syncing }
}
