import { useEffect, useState } from 'react'
import type { CourseMaterial, LocalModel } from '@shared/app-state'
import type { TokenSmithBridge } from '@shared/bridge'
import { defaultOllamaBaseUrl, installedEmbeddingModel, type OllamaModelInfo } from '@shared/ollama'
import { CloudGeneratorDialog } from './CloudGeneratorDialog'
import { ErrorMessageLine } from './ErrorMessageLine'
import type { LibraryModelOptions } from './PreparationModels'

type Inventory = Awaited<ReturnType<TokenSmithBridge['libraryEmbeddingModels']>>
export type RegisterImportedOllamaModel = (name: string, url: string, info: OllamaModelInfo, key: string, configuredId?: string) => void

type Props = LibraryModelOptions & {
  materials: CourseMaterial[]
  onReindex: (material: CourseMaterial) => void
  onLocalSearchInstalled?: RegisterImportedOllamaModel
}

export function ImportedSearchModels(props: Props) {
  const [inventory, setInventory] = useState<Inventory>()
  const [attempt, setAttempt] = useState(0)
  const [failed, setFailed] = useState(false)
  const indexed = props.materials.filter(item => (item.chunkCount ?? 0) > 0 && item.status !== 'indexing')
  const needsCheck = indexed.length > 0
  useEffect(() => {
    let active = true
    setFailed(false)
    if (needsCheck) window.tokensmith!.libraryEmbeddingModels(props.models).then(result => {
      if (active) setInventory(result)
    }).catch(() => { if (active) { setInventory(undefined); setFailed(true) } })
    return () => { active = false }
  }, [props.models, needsCheck, attempt])
  const retry = () => setAttempt(n => n + 1)
  if (!needsCheck) return null
  if (failed) return <div role="alert" className="library-status-box">Could not check this library’s search models. <button onClick={retry}>Check again</button></div>
  if (!inventory) return <p role="status">Checking the library’s search models…</p>
  return <>{indexed.filter(item => !inventory.some(entry => entry.available && entry.key && entry.key === item.embeddingModel)).map(item => {
    const match = inventory.find(entry => entry.key && entry.key === item.embeddingModel)
    return <MissingSearchModel key={item.id + item.embeddingModel} {...props} material={item} retry={retry}
      configured={match && props.models.find(model => model.id === match.id)} />
  })}</>
}

function MissingSearchModel({ material, configured, models, onModelConnected, onConnectionsForgotten, onLocalSearchInstalled, onReindex, retry }:
  Props & { material: CourseMaterial; configured?: LocalModel; retry: () => void }) {
  const key = material.embeddingModel || ''
  const local = key.startsWith('ollama:')
  const customLocal = local && /:[a-f0-9]{12}$/.test(key)
  const recordedName = key.slice('ollama:'.length)
  const localName = configured?.ollamaModelName || material.embeddingModelName?.match(/^Ollama (.+)$/)?.[1]
    || material.embeddingModelId?.match(/^ollama:(.+)$/)?.[1] || (customLocal ? recordedName.slice(0, -13) : recordedName)
  const name = material.embeddingModelName || configured?.name || (local ? localName : material.embeddingModelId || key || 'the original search model')
  const [url, setUrl] = useState(configured?.ollamaBaseUrl || configured?.baseUrl || (customLocal ? '' : defaultOllamaBaseUrl))
  const [cloud, setCloud] = useState(false)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const [ollamaAction, setOllamaAction] = useState<'open' | 'download'>()
  async function install() {
    const api = window.tokensmith!
    setBusy(true); setMessage(''); setOllamaAction(undefined)
    try {
      const candidate: LocalModel = { id: 'import-check', engine: 'ollama', role: 'embedder', name: localName, ollamaModelName: localName,
        ollamaBaseUrl: url.trim(), status: 'ready', addedAt: '' }
      const [match] = await api.libraryEmbeddingModels([candidate])
      if (match?.key !== key) throw new Error('Enter the Ollama address used to prepare this library, or choose another model to reindex.')
      const status = await api.getOllamaStatus(candidate.ollamaBaseUrl)
      if (!status.running) {
        if (!customLocal) setOllamaAction(status.installedApp ? 'open' : 'download')
        throw new Error('Start Ollama at the selected address, then try installing the search model again.')
      }
      let info = installedEmbeddingModel(status.models, localName)
      if (!info) {
        await api.pullOllamaModel(localName, url.trim())
        info = installedEmbeddingModel((await api.getOllamaStatus(url.trim())).models, localName)
        if (!info) throw new Error('Ollama has not finished installing this model. Try again when the download finishes.')
      }
      onLocalSearchInstalled?.(localName, url.trim(), info, key, configured?.id)
      retry()
    } catch (reason) { setMessage(reason instanceof Error ? reason.message : String(reason)) }
    finally { setBusy(false) }
  }
  return <section role="alert" className="library-status-box">
    <ErrorMessageLine code="TS-PREP-004">The search model for <strong>{material.title}</strong> is unavailable: <strong>{name}</strong>. Keyword search is available.</ErrorMessageLine>
    {customLocal && !configured && <label>Original Ollama address<input type="url" value={url} onChange={event => setUrl(event.target.value)} /></label>}
    <div className="collection-header-actions recovery-actions">
      {local && onLocalSearchInstalled && <button className="secondary-action" disabled={busy || !url.trim()} onClick={() => void install()}>{busy ? 'Checking installation…' : 'Install search model'}</button>}
      {key.startsWith('remote-openai:') && onModelConnected && <button className="secondary-action" onClick={() => setCloud(true)}>Connect search model</button>}
      <button className="secondary-action" disabled={busy} onClick={() => onReindex(material)}>Reindex with another model</button>
      {ollamaAction && <button onClick={async () => {
        try {
          if (ollamaAction === 'download') await window.tokensmith!.openOllamaDownloadPage()
          else { const result = await window.tokensmith!.openOllamaApp(); if (!result.opened) setMessage(result.message || 'Start Ollama and retry.') }
        } catch (reason) { setMessage(reason instanceof Error ? reason.message : String(reason)) }
      }}>{ollamaAction === 'download' ? 'Get Ollama' : 'Open Ollama'}</button>}
    </div>
    {message && <p>{message}</p>}
    {cloud && <CloudGeneratorDialog model={configured} requiredSearchModelName={name} initialRole="embedder" purpose="preparation" localSearch={false} configuredModels={models} onForgotten={onConnectionsForgotten || (() => {})}
      onClose={() => setCloud(false)} onConnected={model => { onModelConnected?.(model); setCloud(false); retry() }} />}
  </section>
}
