export const defaultOllamaBaseUrl = 'http://127.0.0.1:11434'
export const recommendedOllamaChatModel = 'gemma4:e4b'
export const recommendedOllamaEmbeddingModel = 'nomic-embed-text'

export interface OllamaModelInfo {
  name: string
  model?: string
  size?: number
  digest?: string
  modifiedAt?: string
  details?: {
    family?: string
    parameterSize?: string
    quantizationLevel?: string
    contextLength?: number
  }
}

// An untagged Ollama request resolves to :latest, never to an arbitrary installed tag.
export function installedEmbeddingModel(models: OllamaModelInfo[], name: string) {
  const canonical = (value: string) => value.toLowerCase().replace(/:latest$/, '')
  return models.find(model => [model.name, model.model].some(value => value && canonical(value) === canonical(name)))
}

export interface OllamaStatus {
  baseUrl: string
  running: boolean
  installedApp: boolean
  models: OllamaModelInfo[]
  recommendedChatModel: string
  recommendedEmbeddingModel: string
  hasRecommendedChatModel: boolean
  hasRecommendedEmbeddingModel: boolean
  error?: string
}

export interface OllamaOpenResult {
  opened: boolean
  message?: string
}

export interface OllamaPullResult {
  model: string
  status: string
}

export interface OllamaDeleteResult {
  model: string
  status: string
}

export interface OllamaSearchResult {
  name: string
  description: string
  url: string
  capabilities: string[]
  sizes: string[]
  pulls?: string
  tagCount?: number
  updated?: string
}

export interface OllamaPullProgress {
  model: string
  status: 'starting' | 'downloading' | 'complete' | 'incomplete' | 'removed' | 'error'
  percent: number
  completed?: number
  total?: number
  message?: string
  digest?: string
  error?: string
}
