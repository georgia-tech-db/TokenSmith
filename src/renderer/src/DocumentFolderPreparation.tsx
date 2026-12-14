import { FileText, FolderOpen, Plus, X } from 'lucide-react'
import { libraryNameKey, uniqueLibraryName } from '@shared/library-name'
import { useEffect, useId, useRef, useState } from 'react'
import { defaultPreparation, preparationGenerator, preparationSearchModel, type PreparationSettings } from '@shared/preparation'
import type { PickMaterialFolderResult } from '@shared/engine'
import { PreparationModels, type LibraryModelOptions } from './PreparationModels'
import { classifyFailure, errorMessage } from '@shared/app-errors'
import { ErrorMessageLine } from './ErrorMessageLine'
import { RecoveryNotice } from './RecoveryNotice'
import './library-workspace.css'

export type PreparedFolder = PickMaterialFolderResult & { preparation?: PreparationSettings; embeddingModelId?: string }

/** Folder selection is native; preparation choices stay together in the app. */
export function useDocumentFolderPreparation(options: LibraryModelOptions = { models: [] }) {
  const confirmationHintId = useId()
  const [open, setOpen] = useState(false)
  const [existingNames, setExistingNames] = useState<string[]>([])
  const [choosing, setChoosing] = useState(false)
  const [error, setError] = useState('')
  const [pickerFailed, setPickerFailed] = useState(false)
  const editedName = useRef(false)
  const [name, setName] = useState('')
  const [creatingLibrary, setCreatingLibrary] = useState(false)
  const [folder, setFolder] = useState<PickMaterialFolderResult>()
  const [settings, setSettings] = useState(defaultPreparation)
  const [modeChosen, setModeChosen] = useState(false)
  const [embeddingId, setEmbeddingId] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const submit = useRef<((value: PreparedFolder) => Promise<void>) | undefined>(undefined)
  const pending = useRef(false)
  const selectionSequence = useRef(0)
  const sourceKind = useRef<'document' | 'folder'>('document')
  const resolve = useRef<((value: PreparedFolder) => void) | undefined>(undefined)
  useEffect(() => () => { selectionSequence.current++; resolve.current?.({ canceled: true }) }, [])
  async function pick(createLibrary = false, names: string[] = [], onConfirm?: (value: PreparedFolder) => Promise<void>): Promise<PreparedFolder> {
    if (pending.current) return { canceled: true }
    resolve.current?.({ canceled: true })
    setCreatingLibrary(createLibrary); setExistingNames(names); setError(''); editedName.current = false
    selectionSequence.current++; submit.current = onConfirm
    const generator = preparationGenerator(options.models, options.selectedModelId) ?? preparationGenerator(options.models)
    sourceKind.current = 'document'
    setName(''); setSettings({ ...defaultPreparation(), modelId: generator?.id }); setModeChosen(false); setFolder(undefined); setOpen(true)
    setEmbeddingId(options.selectedEmbeddingModelId || preparationSearchModel(options.models)?.id || '')
    return new Promise(done => { resolve.current = done })
  }
  async function chooseSource(kind = sourceKind.current) {
    sourceKind.current = kind
    const sequence = ++selectionSequence.current
    setChoosing(true); setPickerFailed(false); setError('')
    try {
      const picked = await (kind === 'folder' ? window.tokensmith!.pickMaterialFolder() : window.tokensmith!.pickDocumentFolder())
      if (sequence !== selectionSequence.current) return
      if (picked.canceled || !picked.path) return
      setFolder(picked)
      if (!editedName.current) setName(creatingLibrary ? uniqueLibraryName(picked.title || 'Library', existingNames) : picked.title || 'Document Folder')
    } catch (reason) { if (sequence === selectionSequence.current) { setPickerFailed(true); setError(reason instanceof Error ? reason.message : 'Could not select documents.') } }
    finally { if (sequence === selectionSequence.current) setChoosing(false) }
  }
  const duplicate = creatingLibrary && existingNames.some(existing => libraryNameKey(existing) === libraryNameKey(name))
  const canConfirm = Boolean(folder?.path && modeChosen && name.trim() && !duplicate && !choosing && !submitting)
  const confirmationHint = choosing ? 'Choosing documents…' : !folder?.path ? 'Choose a folder or file to continue.' : !name.trim() ? 'Enter a library name to continue.' : duplicate ? 'A library with this name already exists. Choose another name.' : !modeChosen ? 'Choose a chunking mode to continue.' : ''
  async function finish(confirmed: boolean) {
    if (pending.current) return
    if (confirmed && !canConfirm) return
    const value: PreparedFolder = confirmed && folder ? { ...folder, title: name.trim(), preparation: settings, embeddingModelId: embeddingId } : { canceled: true }
    if (confirmed && submit.current) {
      pending.current = true; setPickerFailed(false); setSubmitting(true); setError('')
      try { await submit.current(value) }
      catch (reason) { setError((reason instanceof Error ? reason.message : String(reason)).replace(/^Error invoking remote method '[^']+':\s*(?:Error:\s*)?/, '')); return }
      finally { pending.current = false; setSubmitting(false) }
    }
    selectionSequence.current++; setChoosing(false)
    resolve.current?.(value)
    resolve.current = undefined; setFolder(undefined); setOpen(false)
  }
  const submitCode = error && !pickerFailed ? classifyFailure(error, 'library').code : undefined
  const submitMessage = submitCode === 'TS-APP-003' ? 'Free up disk space, then try saving again.' : errorMessage(error)
  const panel = open && <section className="folder-preparation" aria-label="Prepare document folder">
    <h2>{creatingLibrary ? 'Create New Library' : 'Add documents'}</h2>
    <fieldset disabled={submitting} className="folder-preparation-fields">
    <div className="folder-preparation-source">
      <div className="folder-preparation-pickers">
        <button type="button" className="secondary-action folder-preparation-choose" disabled={choosing} onClick={() => void chooseSource('document')}><FileText size={22} aria-hidden="true" />Choose file</button>
        <button type="button" className="secondary-action folder-preparation-choose" disabled={choosing} onClick={() => void chooseSource('folder')}><FolderOpen size={22} aria-hidden="true" />Choose folder</button>
      </div>
      {folder?.path && <p className="folder-preparation-selected-path">{folder.path}</p>}
    </div>
    <label className="folder-preparation-name">Name<input value={name} maxLength={200} onChange={event => { editedName.current = true; setName(event.target.value) }} /></label>
    <div className="folder-preparation-row"><strong>OCR</strong><div role="group" aria-label="OCR">
      <button type="button" className="secondary-action" aria-pressed={settings.ocr !== 'none'} onClick={() => setSettings({ ...settings, ocr: 'rapid' })}>Yes</button>
      <button type="button" className="secondary-action" aria-pressed={settings.ocr === 'none'} onClick={() => setSettings({ ...settings, ocr: 'none' })}>No</button>
    </div></div>
    {settings.ocr !== 'none' && <div className="folder-preparation-row"><strong>OCR engine</strong><div role="group" aria-label="OCR engine">
      {(['rapid', 'gemma'] as const).map(ocr => <button key={ocr} type="button" className="secondary-action" aria-pressed={settings.ocr === ocr}
        onClick={() => setSettings({ ...settings, ocr })}>{ocr === 'rapid' ? 'Rapid OCR' : 'Gemma OCR'}</button>)}
    </div></div>}
    <div className="folder-preparation-row"><strong>Chunking Mode</strong><div role="group" aria-label="Chunking Mode">
      {(['basic', 'ai'] as const).map(mode => <button key={mode} type="button" className="secondary-action" aria-pressed={modeChosen && settings.mode === mode}
        onClick={() => { setSettings({ ...settings, mode, extractTopics: mode === 'ai' }); setModeChosen(true) }}>{mode === 'basic' ? 'Basic Chunking' : 'LLM-Based Chunking'}</button>)}
    </div></div>
    <div className="folder-preparation-row"><strong>Topic Extraction</strong><div role="group" aria-label="Topic Extraction">
      {[true, false].map(extractTopics => <button key={String(extractTopics)} type="button" className="secondary-action" disabled={!modeChosen} aria-pressed={modeChosen && (settings.extractTopics !== false) === extractTopics}
        onClick={() => setSettings({ ...settings, extractTopics })}>{extractTopics ? 'Yes' : 'No'}</button>)}
    </div></div>
    <PreparationModels {...options} settings={settings} onSettings={setSettings} embeddingId={embeddingId} onEmbedding={setEmbeddingId} />
    {error && (pickerFailed ? <RecoveryNotice failure={classifyFailure(error, 'file')} actions={{
      locate: { label: 'Choose another file or folder', run: () => chooseSource() }, retry: { label: 'Retry file selection', run: () => chooseSource() }
    }} /> : <p className="library-status-box" role="alert"><ErrorMessageLine code={submitCode ?? 'TS-APP-999'}>{submitMessage}</ErrorMessageLine></p>)}
    {!error && confirmationHint && <p id={confirmationHintId} className="library-status-box" role={duplicate ? 'alert' : 'status'}>
      {choosing ? confirmationHint : <ErrorMessageLine code="TS-LIB-008">{confirmationHint}</ErrorMessageLine>}
    </p>}
    <div className="folder-preparation-actions"><button type="button" className="secondary-action" onClick={() => void finish(false)}><X size={16} aria-hidden="true" />Cancel</button>
      <button type="button" className="primary-action" disabled={!canConfirm} aria-describedby={!error && confirmationHint ? confirmationHintId : undefined} onClick={() => void finish(true)}><Plus size={16} aria-hidden="true" />{submitting ? 'Saving…' : creatingLibrary ? 'Create library' : 'Add documents'}</button></div>
    </fieldset>
  </section>
  return { pick, panel }
}
