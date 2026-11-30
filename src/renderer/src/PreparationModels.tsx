import { useId, useState } from 'react'
import type { LocalModel } from '@shared/app-state'
import { preparationGenerator, preparationNeedsModel, preparationSearchModel, type PreparationSettings } from '@shared/preparation'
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
  const required = preparationNeedsModel(settings)
  const name = (model: LocalModel) => `${model.name} · ${model.engine === 'remote' ? 'Cloud' : 'Local'}${model.status === 'ready' ? '' : ' · Unavailable'}`
  function selection(role: 'generator' | 'embedder') {
    const id = role === 'generator' ? settings.modelId || generator?.id || '' : embeddingId
    const choices = models.filter(model => role === 'embedder' ? model.role === 'embedder' || model.role === 'both' : model.role !== 'embedder')
    const selected = choices.find(model => model.id === id)
    return <div className="preparation-model-field">
      <label htmlFor={`${fieldId}-${role}`}>{role === 'generator' ? 'Preparation and chat model' : 'Search model'}</label>
      <div className="preparation-model-controls">
        <select id={`${fieldId}-${role}`} value={id} onChange={event => role === 'generator' ? onSettings({ ...settings, modelId: event.target.value }) : onEmbedding(event.target.value)}>
          <option value="">{role === 'generator' ? 'Choose a chat model' : 'Choose an embedding model'}</option>
          {id && !selected && <option value={id}>Unavailable model</option>}
          {choices.map(model => <option key={model.id} value={model.id}>{name(model)}</option>)}
        </select>
      {onModelConnected && <button type="button" className="primary-action preparation-model-connect" onClick={() => setConnecting({ role })}>
        {role === 'generator' ? 'Connect cloud chat model' : 'Connect cloud search model'}
      </button>}
      {onModelConnected && selected?.engine === 'remote' && <button type="button" className="secondary-action preparation-model-check" onClick={() => setConnecting({ role, model: selected })}>Check {role === 'generator' ? 'chat' : 'search'} connection</button>}
      </div>
    </div>
  }
  return <section className="preparation-models" aria-label="Library models">
    <h3>Models for this library</h3>
    <p className="library-hint">Cloud models work without Ollama or a large model download. Connect with your provider’s API key; API usage may cost money.</p>
    {selection('generator')}
    <p className="library-hint">{required ? 'AI chunking, topic extraction, and Gemma OCR need a compatible preparation model.' : 'Basic chunking with topics off needs no chat model. Choose one when you want to ask questions.'}</p>
    {selection('embedder')}
    <p className="library-hint">A search (embedding) model makes your documents searchable. Choose local or cloud search independently of your chat model.</p>
    {(!embedder || (required && !generator)) && <p role="status" className="library-hint">{!embedder ? 'Choose an available search model. ' : ''}{required && !generator ? 'Choose a compatible preparation model. ' : ''}You can save your documents now and prepare them after connecting models.</p>}
    {(generator?.engine === 'remote' && required || embedder?.engine === 'remote') && <p className="library-hint">Document text{settings.ocr === 'gemma' && generator?.engine === 'remote' ? ' and PDF page images' : ''} will be sent to the selected cloud provider{generator?.engine === 'remote' && embedder?.engine === 'remote' && generator.providerId !== embedder.providerId ? 's' : ''} during preparation. Cloud search also sends search queries.</p>}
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
