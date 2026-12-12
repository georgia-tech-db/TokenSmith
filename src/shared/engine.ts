import type {
  AnswerReasoning,
  ApplicationSettings,
  ChatMessage,
  ChatSelectedPassage,
  ChatSource,
  CourseMaterial,
  LocalModel,
  ModelRuntimeSettings,
  TokenSmithSettings
} from './app-state'
import type { CleaningProfileId, CleaningRuleId } from './cleaning'
import type { LatencySpan, LatencyTrace } from './latency-trace'

export type ConversationContextMode = 'standalone' | 'contextual'

export interface ChatReferenceExchange {
  question: string
  answer: string
}

export interface EngineQuestionRewriteRequest {
  requestId?: string
  prompt: string
  selectedPassage?: ChatSelectedPassage
  messages: ChatMessage[]
  model: LocalModel
  modelSettings?: ModelRuntimeSettings
  advancedMathEnabled?: boolean
  classifyAdvancedMath?: boolean
  resolveContext?: boolean
  settings?: TokenSmithSettings
}

export interface AdvancedMathPlan {
  prompt: string
  route: 'chat' | 'math'
  reason: string
  model?: LocalModel
  modelSettings?: ModelRuntimeSettings
}

export type QuestionRewrite = (
  | { mode: ConversationContextMode; query: string; clarification: ''; reasoning: boolean }
  | { mode: 'clarify'; query: ''; clarification: string; reasoning: false }
) & { answerRoute?: 'chat' | 'math'; routeReason?: string; advancedMathPlan?: AdvancedMathPlan }

export interface EngineInfo {
  id: 'tokensmith'
  name: string
  status: 'ready' | 'needsSetup' | 'unavailable'
  detail: string
}

export interface EngineChatRequest {
  practiceTask?: import('./quiz').PracticeTask
  practiceAllowedIds?: string[]
  requestId?: string
  prompt: string
  selectedPassage?: ChatSelectedPassage
  advancedMathEnabled?: boolean
  advancedMathPlan?: AdvancedMathPlan
  preparationTiming?: { contextAndRoutingMs: number; retrievalMs: number }
  answerPrompt?: string
  retrievalQuery?: string
  conversationContextMode?: ConversationContextMode
  reasoning?: boolean
  referenceExchange?: ChatReferenceExchange
  answerToSimplify?: string
  messages: ChatMessage[]
  materials: CourseMaterial[]
  model: LocalModel
  settings: TokenSmithSettings
  applicationSettings?: ApplicationSettings
  modelSettings?: ModelRuntimeSettings
  retrievedSources?: ChatSource[]
}

export interface EngineAnswerReviewRequest {
  requestId?: string
  question: string
  selectedPassage?: ChatSelectedPassage
  referenceExchange?: ChatReferenceExchange
  answer: string
  sources: ChatSource[]
  model: LocalModel
  modelSettings?: ModelRuntimeSettings
}

export interface EngineAnswerReviewResponse {
  totalSentences: number
  claims: import('./app-state').ReviewClaim[]
  missingAssumptions: string[]
  correctedExplanation?: string
  modelName: string
  durationMs: number
}

// Runtime callbacks stay in the main process; only answer payloads cross IPC.
export interface EngineRunOptions {
  signal?: AbortSignal
  onAnswer?: (answer: EngineChatResponse, hasFollowUps: boolean) => void
  onAnswerDelta?: (text: string) => void
}

export interface EngineChatResponse {
  engineId: EngineInfo['id']
  modelName: string
  advancedMathUsed?: boolean
  text: string
  sources: ChatSource[]
  reasoning?: AnswerReasoning
  latencyTrace?: LatencyTrace
  followUpSuggestions?: string[]
  followUpError?: string
}

export interface LibrarySearchResult {
  sources: ChatSource[]
  reason?: string
  retrievalChildren?: LatencySpan[]
}

export interface EngineQuestionSuggestionRequest {
  documents?: import('./study-scope').StudyDocumentRef[]
  messages: ChatMessage[]
  materials: CourseMaterial[]
  model: LocalModel
  settings: TokenSmithSettings
  applicationSettings?: ApplicationSettings
  modelSettings?: ModelRuntimeSettings
  retrievedSources?: ChatSource[]
}

export interface EngineQuestionSuggestionResponse {
  suggestions: string[]
}

export interface TokenSmithLogFile {
  path: string
  text: string
  sizeBytes: number
  maxBytes: number
  truncated: boolean
}

export interface PdfSourceDocument {
  title: string
  dataUrl: string
  path: string
  page?: number
}

export interface PdfSourceThumbnail {
  title: string
  dataUrl: string
  path: string
  page?: number
}

export interface MarkdownSourceDocument {
  title: string
  path: string
  text: string
  chunkText: string
  locator?: string
  sectionHeader?: string
  lineFrom?: number
  lineTo?: number
}

export interface CleaningPreviewPage {
  page?: number
  text: string
}

export interface CleaningPreviewChunk {
  text: string
  wordCount: number
  pageStart?: number
  pageEnd?: number
  chunkSize?: number
  sectionHeader?: string
}

export interface CleaningPreviewRule {
  id: CleaningRuleId
  name: string
  description: string
  enabled: boolean
  locked?: boolean
}

export interface CleaningPreviewResult {
  profile: {
    id: CleaningProfileId
    name: string
    description: string
    version: number
  }
  document: {
    title: string
    path: string
    kind: CourseMaterial['kind']
    pageCount?: number
  }
  rawPages: CleaningPreviewPage[]
  cleanedPages: CleaningPreviewPage[]
  chunks: CleaningPreviewChunk[]
  rules: CleaningPreviewRule[]
  cleaningRuleIds: CleaningRuleId[]
}

export interface PickMaterialsResult {
  canceled: boolean
  materials: CourseMaterial[]
}

export interface PickMaterialFolderResult {
  kind?: 'folder' | 'document'
  canceled: boolean
  path?: string
  title?: string
}
