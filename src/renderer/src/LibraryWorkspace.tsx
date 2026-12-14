import { ImportedSearchModels, type RegisterImportedOllamaModel } from './ImportedSearchModels'
import { CloudGeneratorDialog } from './CloudGeneratorDialog'
import { appError, classifyFailure, legacyPreparationFailure, type AppFailure } from '@shared/app-errors'
import { RecoveryNotice } from './RecoveryNotice'
import { preparationProgress } from '@shared/preparation-progress'
import { PreparationProgressText } from './PreparationProgressText'
import { useDocumentFolderPreparation } from './DocumentFolderPreparation'
import type { Collection } from '@shared/collections'
import { useEffect, useRef, useState } from 'react'
import { PreparationModels, type LibraryModelOptions } from './PreparationModels'
import { ArrowLeft, FileText, Pause, Play, Plus, RefreshCw, Settings2, Trash2 } from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import type { ChatSource, CourseMaterial, LocalModel } from '../../shared/app-state'
import { preparationNeedsModel, preparationGenerator, defaultPreparation, type IndexMaterialOptions, type PreparationReport, type PreparationSettings } from '../../shared/preparation'
import { collectionDocumentSources } from './source-navigation'
import './library-workspace.css'
import type { StudyDocument } from '@shared/study-scope'
import { addLibraryDocuments, libraryError, pickDocumentFolder } from './library-documents'

interface Props extends LibraryModelOptions {
  onLocalSearchInstalled?: RegisterImportedOllamaModel
  collection?: Collection
  onLibraryRefresh?: () => Promise<void>
  createRequest: number
  inspectMaterialId?: string
  materials: CourseMaterial[]
  documents?: StudyDocument[]
  documentsLoading?: boolean
  documentsError?: string
  onReloadDocuments?: () => void
  models: LocalModel[]
  selectedModelId: string
  selectedEmbeddingModelId: string
  onExtractTopics?: (id: string, modelId?: string) => Promise<void>
  onAddMaterials: (items: CourseMaterial[]) => void
  onStartMaterialIndexing: (id: string, path: string, model?: LocalModel, options?: IndexMaterialOptions) => void
  onRemoveMaterial: (id: string) => void
  onResumeMaterialIndexing: (id: string) => void
  onPauseMaterialIndexing: (id: string) => void
  onOpenSource: (source: ChatSource, sources: ChatSource[]) => void
}

const leaf = (path: string) => path.replace(/[\\/]+$/, '').split(/[\\/]/).pop() || 'Documents'
const label = (item: CourseMaterial) => item.status === 'ready' ? 'Ready for chat and practice' : item.status === 'paused' ? 'Paused'
  : item.status === 'needsReview' ? 'Needs attention' : item.indexing?.message || 'Preparing'

export function LibraryWorkspace(props: Props) {
  const { materials, models } = props
  const embedders = models.filter(m => (m.role === 'embedder' || m.role === 'both') && m.status === 'ready')
  const folderPreparation = useDocumentFolderPreparation(props)
  const latestProps = useRef(props)
  latestProps.current = props
  const [reconnecting, setReconnecting] = useState<LocalModel>()
  const [adding, setAdding] = useState(false)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const selected = materials.find(m => m.id === selectedId)
  const [replacingModel, setReplacingModel] = useState<{ key?: string }>()
  const [modeChosen, setModeChosen] = useState(false)
  const [preparation, setPreparation] = useState<PreparationSettings>(defaultPreparation)
  const [embedderId, setEmbedderId] = useState(props.selectedEmbeddingModelId)
  const [error, setError] = useState('')
  const [reportRequest, reloadReport] = useState(0)
  const [failedAction, setFailedAction] = useState<'add' | 'report' | 'extract' | 'settings'>()
  const [report, setReport] = useState<PreparationReport | null>(null)
  const [documentPath, setDocumentPath] = useState('')
  const [chunkPage, setChunkPage] = useState(0)
  const [documentOverride, setDocumentOverride] = useState('')
  const [reportLoading, setReportLoading] = useState(false)
  const generator = preparationGenerator(models, preparation.modelId, props.selectedModelId, preparation.ocr)
  const modelId = preparation.modelId || generator?.id || ''
  const embedder = embedders.find(m => m.id === embedderId)
  const document = report?.documents.find(d => d.path === documentPath)
  const documents = props.documents ?? []
  const pending = materials.filter(item => !documents.some(d => d.materialId === item.id))

  useEffect(() => {
    const item = materials.find(material => material.id === props.inspectMaterialId)
    if (item) inspect(item)
  }, [props.inspectMaterialId])

  useEffect(() => {
    if (!selected?.path || !window.tokensmith) return
    let cancelled = false
    setReportLoading(true)
    window.tokensmith!.preparationReport(selected.path, documentPath, selected.id).then(value => {
      if (!cancelled) { setReport(value); if (!documentPath && value.documents.length === 1) setDocumentPath(value.documents[0].path) }
    }).catch(err => { if (!cancelled) { setFailedAction('report'); setError(err instanceof Error ? err.message : String(err)) } }).finally(() => { if (!cancelled) setReportLoading(false) })
    return () => { cancelled = true }
  }, [selected?.id, selected?.path, selected?.indexedAt, selected?.status, selected?.indexing?.processedFiles, documentPath, reportRequest])

  function inspect(item: CourseMaterial, path = '') {
    setReplacingModel(undefined)
    setFailedAction(undefined); setSelectedId(item.id); setError(''); setReport(null); setDocumentPath(path); setChunkPage(0)
    setModeChosen(Boolean(item.preparation)); setPreparation(item.preparation || defaultPreparation()); setEmbedderId(item.embeddingModelId || props.selectedEmbeddingModelId)
  }
  async function addDocuments() {
    setAdding(true); setFailedAction(undefined); setError('')
    try {
      await folderPreparation.pick(false, [], async picked => {
        const folders = await pickDocumentFolder(async () => picked)
        if (folders.length) addLibraryDocuments(folders, latestProps.current)
      })
    } catch (reason) { setFailedAction('add'); setError(reason instanceof Error ? reason.message : String(reason)) }
    finally { setAdding(false) }
  }
  function openDocument(document: StudyDocument) {
    const source: ChatSource = { ...document, excerpt: '', documentTitle: document.title,
      locator: /\.pdf$/i.test(document.path) ? 'Page 1' : 'Start of document',
      ...(/\.pdf$/i.test(document.path) ? { pageStart: 1 } : { lineFrom: 1, lineTo: 1 }) }
    props.onOpenSource(source, collectionDocumentSources(source, documents))
  }
  function chooseDocument(value: string) {
    setDocumentPath(value); setChunkPage(0)
    setDocumentOverride(preparation.documentInstructions[value] || '')
  }
  function start(next: PreparationSettings = preparation, recoveredPath?: string, hasMode = modeChosen) {
    setFailedAction(undefined)
    if (!hasMode) { setError('Choose a chunking mode before starting preparation.'); return }
    const sourcePath = recoveredPath || selected?.path
    if (!sourcePath) { setError('Select a document first.'); return }
    if (!embedder) { setFailedAction('settings'); setError(appError('TS-MODEL-002', { operation: 'embedding', modelId: embedderId }).message); return }
    if (preparationNeedsModel(next) && !generator) { setFailedAction('settings'); setError(appError('TS-MODEL-002', { operation: 'preparation', modelId }).message); return }
    const preparationModel = preparationNeedsModel(next) ? generator : undefined
    const configuration = { ...next, modelId: preparationModel?.id, modelName: preparationModel?.name }
    if (!selected) return
    props.onStartMaterialIndexing(selected.id, sourcePath, embedder, { title: selected.title, preparation: configuration, preparationModel })
    setError('')
  }
  function resumeSelected() {
    if (!selected) return
    if (!selected.preparation && !modeChosen) { controls.current?.querySelector<HTMLButtonElement>('[aria-labelledby="preparation-method-label"] button')?.focus(); return }
    // Apply the visible choices when resuming, rather than silently restoring saved settings.
    if (embedderId !== (selected.embeddingModelId || props.selectedEmbeddingModelId) || JSON.stringify({ ...defaultPreparation(), ...preparation }) !== JSON.stringify({ ...defaultPreparation(), ...selected.preparation })) start()
    else props.onResumeMaterialIndexing(selected.id)
  }
  const selectedFailure = selected?.error ? (/documents need attention/i.test(selected.error) ? { code: 'TS-PREP-005' as const }
    : selected.error === 'No readable study text was found.' && /\.pdf$/i.test(selected.path || '') && (!selected.preparation?.ocr || selected.preparation.ocr === 'none')
      ? { code: 'TS-FILE-006' as const } : legacyPreparationFailure(selected.error)) : undefined
  const failedDocument = report?.documents.find(d => d.status === 'needsReview' || d.error)
  const controls = useRef<HTMLDivElement>(null)
  const readerHeading = useRef<HTMLHeadingElement>(null)
  async function enableOcr() {
    const next = { ...preparation, ocr: 'rapid' as const }
    setPreparation(next)
    start(next)
  }
  async function locateInput() {
    if (!selected || !window.tokensmith) return
    const picked = await (selected.kind === 'folder' ? window.tokensmith.pickMaterialFolder() : window.tokensmith.pickDocumentFolder())
    if (picked.canceled || !picked.path) return
    if (selected.kind !== 'folder' && picked.kind === 'folder') throw new Error('Choose a replacement document file.')
    start(preparation, picked.path)
  }
  function preparationNotice(failure: AppFailure, path?: string) {
    if (!selected) return null
    const searchFailure = failure.operation === 'embedding' || failure.code === 'TS-PREP-003' || failure.code === 'TS-PREP-004'
    const model = models.find(m => m.id === failure.modelId) ?? (searchFailure ? models.find(m => m.id === embedderId) : generator)
    const focusModel = () => controls.current?.querySelector<HTMLSelectElement>(`select[id$="-${searchFailure ? 'embedder' : 'generator'}"]`)?.focus()
    const isFileInFolder = selected.kind === 'folder' && path && path !== selected.path
    return <RecoveryNotice failure={failure} disabled={selected.status === 'indexing'} actions={{
      ocr: !/\.(?:md|markdown|txt)$/i.test(path || selected.path || '') ? { label: 'Use Rapid OCR and resume', run: enableOcr } : undefined,
      locate: isFileInFolder ? { label: 'Retry with corrected file in folder', run: resumeSelected } : { label: selected.kind === 'folder' ? 'Choose original folder and resume' :
        failure.code === 'TS-FILE-002' ? 'Locate file or folder and resume' : 'Choose replacement file', run: locateInput },
      retry: failedAction === 'extract' && error && props.onExtractTopics ? { label: 'Retry topic extraction', run: async () => { await props.onExtractTopics!(selected.id, modelId); setError('') } } : { label: 'Resume preparation', run: resumeSelected },
      basic: { label: 'Use Basic Chunking and resume', run: () => {
        const next = { ...preparation, mode: 'basic' as const, extractTopics: false, plainLanguageTerms: false }
        setModeChosen(true); setPreparation(next); start(next, undefined, true)
      } },
      'choose-model': { label: searchFailure ? 'Choose search model' : 'Choose preparation model', run: focusModel },
      rebuild: { label: 'Prepare search index again', run: () => start() },
      review: failedDocument ? { label: 'Review failed document', run: () => { chooseDocument(failedDocument.path); requestAnimationFrame(() => readerHeading.current?.focus()) } } : undefined,
      connect: { label: model?.engine === 'ollama' ? 'Open Ollama' : model?.engine === 'remote' ? 'Reconnect cloud model' : 'Choose available model', run: async () => {
        if (model?.engine === 'ollama') { const result = await window.tokensmith?.openOllamaApp(); if (!result?.opened) throw new Error(result?.message || 'Open Ollama, then retry preparation.') }
        else if (model?.engine === 'remote') setReconnecting(model)
        else focusModel()
      } }
    }}>
      {isFileInFolder && <p>Replace {leaf(path)} in the original folder, then retry the folder.</p>}
      {failure.code === 'TS-PREP-005' && selected.status === 'needsReview' && <p>The previous index is still available.</p>}
    </RecoveryNotice>
  }
  function settings() {
    return <div className="library-preparation" ref={controls}>
      <div className="library-preparation-choice">
        <span id="ocr-label">OCR</span>
        <div className="library-preparation-modes" role="group" aria-labelledby="ocr-label">
          <button type="button" aria-pressed={Boolean(preparation.ocr && preparation.ocr !== 'none')} onClick={() => setPreparation({ ...preparation, ocr: 'rapid' })}>Yes</button>
          <button type="button" aria-pressed={!preparation.ocr || preparation.ocr === 'none'} onClick={() => setPreparation({ ...preparation, ocr: 'none' })}>No</button>
        </div>
        {preparation.ocr && preparation.ocr !== 'none' && <div className="library-preparation-modes" role="group" aria-label="OCR engine">
          {(['rapid', 'gemma'] as const).map(ocr => <button key={ocr} type="button" aria-pressed={preparation.ocr === ocr}
            onClick={() => setPreparation({ ...preparation, ocr })}>{ocr === 'rapid' ? 'Rapid OCR' : 'Gemma OCR'}</button>)}
        </div>}
      </div>
      <div className="library-preparation-choice">
        <span id="preparation-method-label">Chunking Mode</span>
        <div className="library-preparation-modes" role="group" aria-labelledby="preparation-method-label">
          {(['basic', 'ai'] as const).map(mode => <button key={mode} type="button" aria-pressed={modeChosen && preparation.mode === mode}
            onClick={() => { setModeChosen(true); setPreparation({ ...preparation, mode, extractTopics: mode === 'ai' }); setError('') }}>{mode === 'basic' ? 'Basic Chunking' : 'LLM-Based Chunking'}</button>)}
        </div>
      </div>
      <div className="library-preparation-choice"><span id="topic-extraction-label">Topic Extraction</span>
        <div className="library-preparation-modes" role="group" aria-labelledby="topic-extraction-label">
          {[true, false].map(extractTopics => <button key={String(extractTopics)} type="button" disabled={!modeChosen} aria-pressed={modeChosen && (preparation.extractTopics !== false) === extractTopics}
            onClick={() => setPreparation({ ...preparation, extractTopics })}>{extractTopics ? 'Yes' : 'No'}</button>)}
        </div>
      </div>
      {!selected?.preparation && <button className="primary-action" disabled={!modeChosen || selected?.status === 'indexing'} onClick={() => start()}>Start preparation</button>}
      <p className="library-hint">OCR applies to PDFs only. Markdown and text are read directly.</p>
      <PreparationModels {...props} settings={preparation} onSettings={setPreparation} embeddingId={embedderId} onEmbedding={setEmbedderId} />
      {replacingModel && replacingModel.key === selected?.embeddingModel && <button className="primary-action" disabled={!embedder || !modeChosen || selected?.status === 'indexing'} onClick={() => start()}>Reindex with selected model</button>}
      <details className="library-preparation-settings">
        <summary><Settings2 size={15} /> Model and preparation settings</summary>
        {preparationNeedsModel(preparation) && <>
          <p className="library-hint">Gemma OCR uses the selected Gemma model to read PDF page images. LLM-Based Chunking groups extracted text without rewriting it.</p>
          <p className="library-hint">{generator?.engine === 'remote' ? 'PDF page images or document text will be processed by the selected cloud provider.' : 'Processing uses your local model.'}</p>
          <label>Additional instructions <span className="library-hint">Optional</span><textarea rows={4} value={preparation.instructions}
            placeholder="Describe what should stay together, where to split, or what context to retain…"
            onChange={e => setPreparation({ ...preparation, instructions: e.target.value })} /></label>
        </>}
        {selected && <button className="primary-action" disabled={!modeChosen || selected.status === 'indexing'} onClick={() => start()}>Save and prepare</button>}
      </details>
    </div>
  }

  return <div className="view-frame standard-frame library-workspace">
    <header className="screen-header"><div>
      {selected && <button className="library-back" onClick={() => { setSelectedId(null); setError('') }}><ArrowLeft size={16} />All documents</button>}
      <h1>{selected ? (document?.title || (documentPath ? leaf(documentPath) : selected.title)) : 'Documents'}</h1>
      {!selected && <p>{props.documentsLoading ? 'Loading documents…' : `${documents.length + pending.length} document${documents.length + pending.length === 1 ? '' : 's'}`}</p>}
    </div>{!selected && <button className="primary-action" disabled={adding} onClick={() => void addDocuments()}><Plus size={16} />Add documents</button>}</header>
    {props.collection?.imported && <ImportedSearchModels {...props} onReindex={item => {
      inspect(item); setReplacingModel({ key: item.embeddingModel }); setEmbedderId('')
      requestAnimationFrame(() => controls.current?.querySelector<HTMLSelectElement>('select[id$="-embedder"]')?.focus())
    }} />}
    {folderPreparation.panel}
    {reconnecting && <CloudGeneratorDialog model={reconnecting} purpose="preparation" configuredModels={models} localSearch={embedder?.engine === 'ollama'} onForgotten={ids => props.onConnectionsForgotten?.(ids)}
      onClose={() => setReconnecting(undefined)} onConnected={model => {
        props.onModelConnected?.(model)
        if (model.role === 'embedder') setEmbedderId(model.id)
        else setPreparation(current => ({ ...current, modelId: model.id, modelName: model.name }))
        setReconnecting(undefined)
      }} />}

    {error && (failedAction === 'add' ? <RecoveryNotice failure={classifyFailure(error, 'file')} actions={{
      locate: { label: 'Choose accessible file or folder', run: addDocuments }, retry: { label: 'Choose documents again', run: addDocuments }
    }} /> : failedAction === 'extract' || failedAction === 'settings' ? preparationNotice(classifyFailure(error, 'preparation'), selected?.path) :
      <div className="inline-error" role="alert"><p>{libraryError(error)}</p>{failedAction === 'report' &&
        <button type="button" onClick={() => { setError(''); reloadReport(value => value + 1) }}>Reload document details</button>}</div>)}
    {props.documentsError && <p className="inline-error" role="alert">{props.documentsError} <button onClick={props.onReloadDocuments}>Retry</button></p>}
    {selected ? <>
      {settings()}
      <div className="library-preparation-actions">
      {props.onExtractTopics && (selected.chunkCount ?? 0) > 0 && <button className="secondary-action" disabled={selected.status === 'indexing'}
        onClick={() => { setFailedAction('extract'); setError(''); void props.onExtractTopics!(selected.id, modelId).catch(reason => setError(reason instanceof Error ? reason.message : String(reason))) }}>Extract topics</button>}

      {selected.status === 'indexing' ? <button className="secondary-action" onClick={() => props.onPauseMaterialIndexing(selected.id)}><Pause size={16} />Pause</button> : selected.status === 'paused' && selected.preparation && <button className="secondary-action" onClick={resumeSelected}><Play size={16} />Resume</button>}
      </div>
      {selected.indexing && <section className="library-preparation-status" aria-label="Preparation progress">
        <p role="status">{selected.indexing.message}</p>
        <progress max={100} value={preparationProgress(selected.indexing).percent} aria-label={`${preparationProgress(selected.indexing).label} progress`} />
        <strong>{selected.status === 'paused' && 'Paused · '}<PreparationProgressText status={selected.indexing} active={selected.status === 'indexing'} /></strong>
      </section>}
      {selectedFailure && selected.status !== 'indexing' && (embedderId !== (selected.embeddingModelId || props.selectedEmbeddingModelId) ||
        preparation.modelId !== selected.preparation?.modelId) && <button type="button" className="primary-action" onClick={() => start()}>Resume with selected models</button>}
      {selectedFailure ? preparationNotice(selectedFailure, selected.path) :
        failedDocument && preparationNotice({ code: 'TS-PREP-005' })}
      <div className="library-document-workspace">
        <aside aria-label="Documents"><h2>Documents</h2>
          {report?.documents.map(d => <button key={d.path} className={d.path === documentPath ? 'selected' : ''} onClick={() => chooseDocument(d.path)}>
            <FileText size={16} /><span>{d.title}<small>{d.status === 'ready' ? `${d.chunkCount} ${d.chunkCount === 1 ? 'chunk' : 'chunks'}` : 'Needs attention'}{d.warning ? ' · Check extraction' : ''}</small></span>
          </button>)}
          {!report?.documents.length && <p className="library-hint">{reportLoading ? 'Loading documents…' : 'Document details appear as preparation finishes. Use Settings to change preparation.'}</p>}
        </aside>
        <section className="library-document-reader" aria-label="Prepared document">
          {!document ? <div className="library-reader-empty"><FileText size={24} /><p>Select a document to view its passages.</p></div> : <>
            <header><h2 tabIndex={-1} ref={readerHeading}>{document.title}</h2><p>{document.pageCount ? `${document.pageCount} pages · ` : ''}{document.chunkCount} {document.chunkCount === 1 ? 'chunk' : 'chunks'}</p></header>
             {document.error && (selected.kind === 'folder' || !selectedFailure) && preparationNotice(classifyFailure(document.error, 'preparation'), document.path)}
            {document.warning && <p className="library-notice">{document.warning}</p>}
            {preparation.mode === 'ai' && <details className="library-document-instructions"><summary>{Object.hasOwn(preparation.documentInstructions, document.path) ? 'Document instructions' : 'Using shared instructions'} · Customize</summary>
              <label>Instructions for this document<textarea rows={3} value={documentOverride} onChange={e => setDocumentOverride(e.target.value)} placeholder="Leave blank to use the shared instructions." /></label>
              <button disabled={selected.status === 'indexing'} onClick={() => {
                const overrides = { ...preparation.documentInstructions }
                if (documentOverride.trim()) overrides[document.path] = documentOverride.trim(); else delete overrides[document.path]
                const next = { ...preparation, documentInstructions: overrides }; setPreparation(next); start(next)
              }}>Save and prepare</button>
            </details>}
            {reportLoading ? <p role="status">Loading passages…</p> : <>
              <div className="library-chunk-navigation"><span>Passages {document.chunks.length ? chunkPage * 10 + 1 : 0}–{Math.min((chunkPage + 1) * 10, document.chunks.length)} of {document.chunks.length}</span>
                <button disabled={chunkPage === 0} onClick={() => setChunkPage(v => v - 1)}>Previous</button><button disabled={(chunkPage + 1) * 10 >= document.chunks.length} onClick={() => setChunkPage(v => v + 1)}>Next</button></div>
              {document.chunks.slice(chunkPage * 10, (chunkPage + 1) * 10).map((chunk, i) => <article className="library-source-chunk" key={chunkPage * 10 + i}>
                <header><strong>{chunk.sectionHeader || `Passage ${chunkPage * 10 + i + 1}`}</strong><button onClick={() => {
                  const source: ChatSource = {
                    title: document.title, path: document.path, materialId: selected.id, documentTitle: document.title,
                    excerpt: chunk.text, locator: chunk.pageStart ? `Page ${chunk.pageStart}` : `Lines ${chunk.lineFrom}–${chunk.lineTo}`,
                    pageStart: chunk.pageStart, pageEnd: chunk.pageEnd, lineFrom: chunk.lineFrom, lineTo: chunk.lineTo
                  }
                  props.onOpenSource(source, collectionDocumentSources(source, documents.length ? documents : report?.documents ?? []))
                }}>{chunk.pageStart ? `Page ${chunk.pageStart}${chunk.pageEnd !== chunk.pageStart ? `–${chunk.pageEnd}` : ''}` : `Lines ${chunk.lineFrom}–${chunk.lineTo}`} ↗</button></header>
                <small>{chunk.tokensmithChunkKind}{(chunk.parts || 0) > 1 ? ` · Part ${chunk.part} of ${chunk.parts}` : ''}</small>
                <div className="library-source-text"><ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]} components={{ img: () => null, a: ({ children }) => <span>{children}</span> }}>{chunk.text}</ReactMarkdown></div>
                {chunk.keywords && <details><summary>Plain-language search terms</summary><p>{chunk.keywords}</p></details>}
                {chunk.reason && <details><summary>Why this boundary?</summary><p>{chunk.reason}</p></details>}
              </article>)}
            </>}
          </>}
        </section>
      </div>
    </> : <div className="library-collections">
      {!materials.length && !props.documentsLoading && <div className="library-reader-empty"><FileText size={30} /><h2>No documents yet</h2><p>Add documents to start studying.</p></div>}
      {documents.map(document => {
        const item = materials.find(m => m.id === document.materialId)
        if (!item) return null
        return <article key={`${document.materialId}:${document.documentId}`} className="library-collection-row">
          <div><button className="library-title" onClick={() => openDocument(document)}><FileText size={18} /> {document.title}</button><p>{label(item)}</p></div>
          <div className="library-collection-actions"><div>
            <button onClick={() => openDocument(document)}>Read</button>
            <button onClick={() => inspect(item, document.path)}>Details</button>
            {(item.status === 'needsReview' || item.status === 'paused') && <button className="secondary-action"
              onClick={() => item.preparation ? props.onResumeMaterialIndexing(item.id) : inspect(item, document.path)}>
              {item.preparation ? 'Resume preparation' : 'Choose preparation settings'}</button>}
            {item.status === 'indexing' && <button onClick={() => props.onPauseMaterialIndexing(item.id)}><Pause size={14} />Pause</button>}
            {documents.filter(d => d.materialId === item.id).length === 1 && (item.fileCount ?? 1) <= 1 &&
              <button aria-label={`Remove ${document.title}`} onClick={() => props.onRemoveMaterial(item.id)}><Trash2 size={14} /></button>}
          </div></div>
        </article>
      })}
      {pending.map(item => <article key={item.id} className="library-collection-row">
        <div><span className="library-title">{item.title}</span><p>{label(item)}{item.status === 'indexing' ? ` · ${preparationProgress(item.indexing).text}` : ''}</p>
          {item.error && <p className="inline-error">{libraryError(item.error)}</p>}</div>
        <div className="library-collection-actions"><div>
          <button onClick={() => inspect(item)}>Details</button>
          {item.status === 'indexing' ? <button onClick={() => props.onPauseMaterialIndexing(item.id)}><Pause size={14} />Pause</button> :
            item.status !== 'ready' && (!item.preparation ? <button onClick={() => inspect(item)}>Choose preparation</button> : <button onClick={() => props.onResumeMaterialIndexing(item.id)}><RefreshCw size={14} />{item.status === 'paused' ? 'Resume' : 'Retry'}</button>)}
          {!props.documentsLoading && !props.documentsError && (item.fileCount ?? 1) <= 1 && <button aria-label={`Remove ${item.title}`} onClick={() => props.onRemoveMaterial(item.id)}><Trash2 size={14} /></button>}
        </div></div>
      </article>)}
    </div>}
  </div>
}
