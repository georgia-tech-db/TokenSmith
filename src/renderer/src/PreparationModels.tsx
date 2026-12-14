import { useId, useState } from 'react'
import type { LocalModel } from '@shared/app-state'
import { preparationGenerator, preparationNeedsModel, preparationSearchModel, type PreparationSettings } from '@shared/preparation'
import { ErrorMessageLine } from './ErrorMessageLine'
import { CloudGeneratorDialog } from './CloudGeneratorDialog'

export interface LibraryModelOptions {
  models: LocalModel[]
  selectedModelId?: string
  selectedEmbeddingModelId?: string
  onModelConnected?: (model: LocalModel) => void
  onConnectionsForgotten?: (ids: string[]) => void
}

export function PreparationModels({ models, selectedModelId, settings, onSettings, embeddingId, onEmbedding, onModelConnected, onConnectionsForgotten }: LibraryModelOptions & {
  settings: PreparationSettings
  onSettings: (settings: PreparationSettings) => void
  embeddingId: string
  onEmbedding: (id: string) => void
}) {
  const fieldId = useId()
  const [connecting, setConnecting] = useState<{ role: 'generator' | 'embedder'; model?: LocalModel }>()
  const generator = preparationGenerator(models, settings.modelId, selectedModelId, settings.ocr)
  const embedder = preparationSearchModel(models, embeddingId)
  const generatorId = settings.modelId || generator?.id || ''
  // Basic chunking can omit the preparation model, and an expired default is absent from the ready models.
  const chatModel = models.find(model => model.id === (generatorId || selectedModelId) && model.role !== 'embedder')
  const searchModel = models.find(model => model.id === embeddingId && (model.role === 'embedder' || model.role === 'both'))
  const sharedConnection = chatModel?.engine === 'remote' && searchModel?.engine === 'remote' &&
    Boolean(chatModel.connectionId) && chatModel.connectionId === searchModel.connectionId
  const required = preparationNeedsModel(settings)
  const name = (model: LocalModel) => `${model.name} · ${model.engine === 'remote' ? 'Cloud' : 'Local'}${model.status === 'ready' ? '' : ' · Unavailable'}`
  function selection(role: 'generator' | 'embedder') {
    const id = role === 'generator' ? generatorId : embeddingId
    const choices = models.filter(model => role === 'embedder' ? model.role === 'embedder' || model.role === 'both' : model.role !== 'embedder')
    const selected = choices.find(model => model.id === id)
    const showCheck = selected?.engine === 'remote' && (!sharedConnection || role === 'generator' || !generatorId)
    const checkLabel = sharedConnection ? 'Reconnect chat and search' : role === 'generator' ? 'Check chat connection' : 'Check search connection'
    return <div className="preparation-model-field">
      <label htmlFor={`${fieldId}-${role}`}>{role === 'generator' ? 'Preparation and chat model' : 'Search model'}</label>
      <div className="preparation-model-controls">
        <select id={`${fieldId}-${role}`} value={id} onChange={event => {
          const value = event.target.value
          if (value === 'action:connect-cloud') setConnecting({ role })
          else if (role === 'generator') onSettings({ ...settings, modelId: value })
          else onEmbedding(value)
        }}>
          <option value="">{role === 'generator' ? 'Choose a chat model' : 'Choose an embedding model'}</option>
          {id && !selected && <option value={id}>Unavailable model</option>}
          {choices.some(model => model.engine !== 'remote') && <optgroup label="Local models">
            {choices.filter(model => model.engine !== 'remote').map(model => <option key={model.id} value={model.id}>{name(model)}</option>)}
          </optgroup>}
          {(onModelConnected || choices.some(model => model.engine === 'remote')) && <optgroup label="Cloud models">
            {choices.filter(model => model.engine === 'remote').map(model => <option key={model.id} value={model.id}>{name(model)}</option>)}
            {onModelConnected && <option value="action:connect-cloud">Connect a cloud model…</option>}
          </optgroup>}
        </select>
      {onModelConnected && showCheck && <button type="button" className="secondary-action preparation-model-check" onClick={() => setConnecting({ role, model: selected })}>{checkLabel}</button>}
      </div>
    </div>
  }
  return <section className="preparation-models" aria-label="Library models">
    <h3>Models for this library</h3>
    {selection('generator')}
    {selection('embedder')}
    <div>
      <label className="library-preparation-toggle">
        <input type="checkbox" checked={settings.plainLanguageTerms === true} aria-describedby={fieldId}
          onChange={event => onSettings({ ...settings, plainLanguageTerms: event.target.checked })} />
        Plain-language search terms
      </label>
      <p id={fieldId} className="library-hint">Find passages using everyday words. Adds one model request per eligible passage on first use.</p>
    </div>
    {(!embedder || (required && !generator)) && <p role="status" className="library-status-box"><ErrorMessageLine code="TS-MODEL-002">
      {!embedder && 'Choose an available search model. '}{required && !generator && 'Choose a compatible preparation model. '}You can save your documents and prepare them later.
    </ErrorMessageLine></p>}
    {(generator?.engine === 'remote' && required || embedder?.engine === 'remote') && <p className="library-hint">
      Your provider receives document text{settings.ocr === 'gemma' && generator?.engine === 'remote' && ', PDF page images'}{embedder?.engine === 'remote' && ' and search queries'}. API charges may apply.
    </p>}
    {connecting && <CloudGeneratorDialog model={connecting.model} initialRole={connecting.role} purpose="preparation"
      configuredModels={models} localSearch={embedder?.engine === 'ollama'} onClose={() => setConnecting(undefined)}
      onForgotten={ids => onConnectionsForgotten?.(ids)} onConnected={model => {
        onModelConnected?.(model)
        if (model.role === 'embedder') onEmbedding(model.id)
        else onSettings({ ...settings, modelId: model.id, modelName: model.name })
        setConnecting(undefined)
      }} />}
  </section>
}
