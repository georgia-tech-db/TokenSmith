import type { PreparationSettings } from './preparation'
import type { CleaningProfileId, CleaningRuleId } from './cleaning'
import type { LatencyTrace } from './latency-trace'
import type { PracticeReference, PracticeState } from './practice'
import type { StudyDocumentRef } from './study-scope'

export type ScreenId = 'chat' | 'practice' | 'library' | 'models' | 'settings'

export type MaterialStatus = 'ready' | 'indexing' | 'paused' | 'needsReview'
export type LocalModelRole = 'generator' | 'embedder' | 'both'

export interface MaterialIndexProgress {
  materialId: string
  phase: 'parsing' | 'chunking' | 'embedding' | 'saving' | 'topics' | 'complete' | 'error'
  percent: number
  resumePhase?: 'topics'
  stage?: string
  stagePercent?: number
  stageCompleted?: number
  stageTotal?: number
  stageElapsedMs?: number
  estimatedRemainingMs?: number
  processedFiles?: number
  totalFiles?: number
  processedEmbeddings?: number
  totalEmbeddings?: number
  message?: string
}

export interface ModelDownloadProgress {
  modelId: string
  filename: string
  status: 'downloading' | 'complete' | 'incomplete' | 'error' | 'removed'
  percent: number
  bytesReceived: number
  bytesTotal?: number
  speedBytesPerSecond?: number
  path?: string
  message?: string
  error?: string
}

export interface CourseMaterial {
  collectionRevision?: string
  collectionId?: string
  collectionTitle?: string
  id: string
  title: string
  detail: string
  status: MaterialStatus
  kind: 'pdf' | 'folder' | 'document'
  path?: string
  addedAt: string
  fileCount?: number
  sizeBytes?: number
  wordCount?: number
  pageCount?: number
  chunkCount?: number
  chunkSize?: number
  indexedAt?: string
  isActive?: boolean
  embeddingModel?: string
  embeddingModelId?: string
  embeddingModelName?: string
  cleaningProfileId?: CleaningProfileId
  cleaningProfileName?: string
  cleaningProfileVersion?: number
  cleaningRuleIds?: CleaningRuleId[]
  preparation?: PreparationSettings
  preparationModelName?: string
  preparationIssueCount?: number
  error?: string
  indexing?: MaterialIndexProgress
}

export interface LocalModel {
  id: string
  name: string
  engine: 'ollama' | 'remote'
  role?: LocalModelRole
  status: 'ready' | 'needsRuntime' | 'missing' | 'downloading' | 'incomplete' | 'downloadError'
  source?: 'bundled' | 'local' | 'downloaded' | 'ollama' | 'remote'
  filename?: string
  path?: string
  ollamaModelName?: string
  ollamaBaseUrl?: string
  providerId?: 'groq' | 'openai' | 'gemini' | 'mistral' | 'custom'
  providerName?: string
  baseUrl?: string
  apiKey?: string
  connectionId?: string
  cloudCredentialStatus?: 'connected' | 'reconnect'
  remoteModelName?: string
  url?: string
  sizeBytes?: number
  ramRequiredGb?: number
  contextLength?: number
  inputTokenLimit?: number
  maxOutputTokens?: number
  parameters?: string
  quant?: string
  type?: string
  description?: string[]
  download?: ModelDownloadProgress
  addedAt: string
}

export type AppTheme = 'light' | 'sarah-and-duck'
export type AppFontSize = 'extra-small' | 'small' | 'normal' | 'large' | 'extra-large'
export type SuggestionMode = 'on' | 'off'
export type SearchMode = 'vector' | 'keyword' | 'hybrid'
export type ExplanationDepth = 'simple' | 'standard' | 'detailed'
export type ReasoningMode = 'auto' | 'off' | 'on'

export interface ApplicationSettings {
  theme: AppTheme
  fontSize: AppFontSize
  defaultModelId: string
  suggestionMode: SuggestionMode
  searchMode: SearchMode
  explanationDepthEnabled: boolean
  explanationDepth: ExplanationDepth
  followUpSuggestionCount: number
  showSources: boolean
  practiceAutoAdvance: boolean
  readWhileWaiting: boolean
  embeddingGpuEnabled: boolean
}

export interface ModelRuntimeSettings {
  systemMessage: string
  suggestedFollowUpPrompt: string
  starterQuestionPrompt?: string
  contextLength: number
  contextLengthMode?: 'auto' | 'manual'
  maxLength: number
  thinking?: boolean
  reasoningMode?: ReasoningMode
  temperature: number
  topP: number
  topK: number
  minP: number
  repeatPenalty: number
}

export type MessageRole = 'user' | 'assistant'

export interface ChatSource {
  citationId?: number
  // Exact text if the generator clipped this source. Null records a whole passage. Older answers omit it.
  promptText?: string | null
  collectionRevision?: string
  title: string
  locator: string
  excerpt: string
  context?: string
  materialId?: string
  sourceId?: string
  chunkId?: string
  chunkRowid?: number | string
  chunkKind?: string
  sourceUnitId?: string
  sourceUnitComplete?: boolean
  sourceChunkIds?: string[]
  tokensmithChunkId?: string
  tokensmithChapter?: string
  tokensmithChunkKind?: string
  queryTerms?: string[]
  keywordTerms?: string[]
  documentId?: number | string
  documentTitle?: string
  collectionName?: string
  sectionHeader?: string
  path?: string
  lineFrom?: number
  lineTo?: number
  pageStart?: number
  pageEnd?: number
  thumbnailPath?: string
  chunkSize?: number
  score?: number
  retrievalMode?: 'vector' | 'keyword' | 'hybrid' | 'starter'
  // Searches that returned this passage, independent of the requested mode.
  matchedBy?: ('keyword' | 'semantic')[]
  embeddingModel?: string
  chunkEmbeddingModel?: string
}

export interface ChatSelectedPassage {
  messageId: string
  role: MessageRole
  text: string
  question?: string
}

export interface AnswerReasoning {
  modelId: string
  supported?: boolean
  used: boolean
}

export type AnswerView = 'original' | 'simple' | 'reasoning'

export interface AnswerVariant {
  modelId?: string
  text: string
  sources: ChatSource[]
  responseDurationMs: number
  reasoning?: AnswerReasoning
  followUpSuggestions?: string[]
  followUpError?: string
  latencyTrace?: LatencyTrace
}

export type ReviewVerdict = 'supported' | 'contradicted' | 'unsupported' | 'background' | 'unchecked'

export interface ReviewClaim {
  claim: string
  verdict: ReviewVerdict
  // 1-based numbers into the passages the answer was given (its displayed sources).
  passages: number[]
  // The reviewer's quote from those passages, checked to appear in them.
  evidence?: string
  note: string
  // A support score in (0, 1) from the confidence pass: 1 - P(no) from the one-call
  // check, or, for gemma4:e4b, the combined score (answer-review.ts), which equals 0.5
  // at its cutoff. A disagreement with the passage-based verdict is shown separately.
  supportedConfidence?: number
}

// A second pass by a generator model over one displayed answer. It is a review,
// not a correctness guarantee: the same model can repeat its own mistakes.
export interface AnswerReview {
  totalSentences?: number
  claims: ReviewClaim[]
  missingAssumptions: string[]
  correctedExplanation?: string
  // The sources the review was given, in the order its passage numbers refer to.
  sources: ChatSource[]
  modelId: string
  modelName: string
  // True when the reviewing model is the one that wrote the answer.
  sameModel: boolean
  durationMs: number
  createdAt: string
}

export interface ChatMessage {
  id: string
  role: MessageRole
  text: string
  selectedPassage?: ChatSelectedPassage
  sources?: ChatSource[]
  reasoning?: AnswerReasoning
  conversationContextMode?: 'standalone' | 'contextual' | 'clarify'
  // The depth this answer was written at, so the reader knows what produced it.
  explanationDepth?: ExplanationDepth
  answerContext?: {
    prompt: string
    selectedPassage?: ChatSelectedPassage
    answerPrompt?: string
    retrievalQuery?: string
    calculator?: boolean
    conversationContextMode?: 'standalone' | 'contextual'
    referenceExchange?: { question: string; answer: string }
    modelSettings?: ModelRuntimeSettings
    applicationSettings?: ApplicationSettings
    // The model that wrote this answer, so Verify answer can reuse it.
    modelId?: string
  }
  simplerExplanation?: AnswerVariant
  reasoningAnswer?: AnswerVariant
  explanationView?: AnswerView
  // One review per answer version, since each version is a different text.
  answerReviews?: Partial<Record<AnswerView, AnswerReview>>
  responseDurationMs?: number
  followUpSuggestions?: string[]
  followUpError?: string
  latencyTrace?: LatencyTrace
}

export interface Conversation {
  id: string
  modelId: string
  title: string
  period: 'Today' | 'This week'
  messages: ChatMessage[]
  practiceReference?: PracticeReference
  practiceSuggestions?: string[]
  documentScope?: StudyDocumentRef[]
}

export interface TokenSmithSettings {
  maxSources: number
  application: ApplicationSettings
  modelDefaults: ModelRuntimeSettings
  modelSettingsById: Record<string, Partial<ModelRuntimeSettings>>
}

export interface AppStateSnapshot {
  pendingInitialLibraryId?: string
  collectionFormatVersion?: 1
  version: 1
  appVersion: string
  activeScreen: ScreenId
  activeConversationId: string
  conversations: Conversation[]
  practice?: PracticeState
  studyScope?: StudyDocumentRef[]
  materials: CourseMaterial[]
  models: LocalModel[]
  selectedEmbeddingModelId: string
  settings: TokenSmithSettings
  updatedAt: string
}
