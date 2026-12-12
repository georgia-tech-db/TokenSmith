import {
  getPythonEngineHealth,
  starterSourcesWithPython,
  writeTokenSmithLog
} from '../python/python-engine-service'
import type {
  EngineRunOptions,
  EngineChatRequest,
  EngineChatResponse,
  EngineInfo,
  EngineQuestionSuggestionRequest,
  EngineQuestionSuggestionResponse
} from '../../shared/engine'
import type { EngineAnswerReviewRequest, EngineAnswerReviewResponse, EngineQuestionRewriteRequest, QuestionRewrite } from '../../shared/engine'
import { modelWithRememberedRemoteApiKey } from './remote-model-secrets'
import { resolveRemoteChatQuestion, reviewRemoteAnswer } from './remote-chat-service'
import type { ChatSource } from '../../shared/app-state'
import { generateStudyQuestionSuggestions, listStudyEngines, sendStudyChatMessage } from './study-engine-core'
import { generateOllamaStudyQuestionSuggestions, resolveOllamaChatQuestion, reviewOllamaAnswer, runOllamaStudyEngine, getOllamaStatus } from './ollama-service'
import { createAdvancedMathService } from './advanced-math-service'
import { questionSuggestionMessages, sourceContextBudgetForRequest, studyChatMessages } from './study-chat-format'

async function withStarterSources(
  request: EngineQuestionSuggestionRequest,
  signal?: AbortSignal
): Promise<EngineQuestionSuggestionRequest> {
  if (request.messages.length > 0 || (request.retrievedSources?.length ?? 0) > 0) {
    return request
  }

  signal?.throwIfAborted()
  const starterSources = await starterSourcesWithPython(request.materials, 4, request.documents)
  signal?.throwIfAborted()
  if (starterSources.length === 0) {
    throw new Error('No indexed text was available in the selected documents for starter questions.')
  }

  return { ...request, retrievedSources: starterSources }
}

export async function listEngines(): Promise<EngineInfo[]> {
  return listStudyEngines({
    getPythonEngineHealth,
    generateOllamaStudyQuestionSuggestions,
    runOllamaStudyEngine
  })
}

export async function sendChatMessage(request: EngineChatRequest, options: EngineRunOptions = {}): Promise<EngineChatResponse> {
  const planned = await advancedMath.prepare(request, options.signal)
  if ('mode' in planned) {
    const response: EngineChatResponse = { engineId: 'tokensmith', modelName: request.model.name, text: planned.clarification, sources: [] }
    options.onAnswer?.(response, false)
    return response
  }
  request = planned
  writeTokenSmithLog('chat_request_context', {
    requestId: request.requestId,
    ...chatRequestLogDetails(request)
  })

  const response = await sendStudyChatMessage(request, {
    getPythonEngineHealth,
    generateOllamaStudyQuestionSuggestions,
    runOllamaStudyEngine
  }, options)

  writeTokenSmithLog('chat_response_context', {
    requestId: request.requestId,
    modelName: response.modelName,
    text: response.text,
    sourceCount: response.sources.length,
    sources: response.sources.map(logSource)
  })
  if (response.latencyTrace) {
    writeTokenSmithLog('chat_latency_trace', {
      requestId: request.requestId,
      trace: response.latencyTrace
    })
  }

  return response
}

async function resolveDefaultQuestion(request: EngineQuestionRewriteRequest, signal?: AbortSignal): Promise<QuestionRewrite> {
  if (request.model.engine === 'ollama') return resolveOllamaChatQuestion(request, signal)
  if (request.model.engine === 'remote') {
    return resolveRemoteChatQuestion({ ...request, model: modelWithRememberedRemoteApiKey(request.model) }, signal)
  }
  throw new Error('Question rewriting requires an Ollama or remote chat model.')
}

const advancedMath = createAdvancedMathService({ resolve: resolveDefaultQuestion, status: getOllamaStatus, log: writeTokenSmithLog })

export async function resolveChatQuestion(request: EngineQuestionRewriteRequest, signal?: AbortSignal): Promise<QuestionRewrite> {
  return advancedMath.resolve(request, signal)
}

// Run the review only when the student requests it.
export async function reviewAnswer(request: EngineAnswerReviewRequest, signal?: AbortSignal): Promise<EngineAnswerReviewResponse> {
  if (request.model.engine === 'ollama') return reviewOllamaAnswer(request, signal)
  if (request.model.engine === 'remote') {
    return reviewRemoteAnswer({ ...request, model: modelWithRememberedRemoteApiKey(request.model) }, signal)
  }
  throw new Error('Verify answer requires an Ollama or remote chat model.')
}

export async function suggestChatQuestions(
  request: EngineQuestionSuggestionRequest,
  signal?: AbortSignal
): Promise<EngineQuestionSuggestionResponse> {
  const suggestionRequest = await withStarterSources(request, signal)
  writeTokenSmithLog('question_suggestion_request_context', questionSuggestionLogDetails(suggestionRequest))
  return generateStudyQuestionSuggestions(suggestionRequest, {
    getPythonEngineHealth,
    generateOllamaStudyQuestionSuggestions,
    runOllamaStudyEngine
  }, signal)
}

function logSource(source: ChatSource): Record<string, unknown> {
  return {
    title: source.title,
    locator: source.locator,
    sourceId: source.sourceId,
    chunkId: source.chunkId,
    chunkRowid: source.chunkRowid,
    chunkKind: source.chunkKind,
    tokensmithChunkId: source.tokensmithChunkId,
    tokensmithChapter: source.tokensmithChapter,
    tokensmithChunkKind: source.tokensmithChunkKind,
    queryTerms: source.queryTerms,
    keywordTerms: source.keywordTerms,
    documentTitle: source.documentTitle,
    collectionName: source.collectionName,
    sectionHeader: source.sectionHeader,
    path: source.path,
    pageStart: source.pageStart,
    pageEnd: source.pageEnd,
    score: source.score,
    retrievalMode: source.retrievalMode,
    embeddingModel: source.embeddingModel,
    chunkEmbeddingModel: source.chunkEmbeddingModel,
    excerpt: source.excerpt
  }
}

function logModel(request: EngineChatRequest): Record<string, unknown> {
  return {
    id: request.model.id,
    name: request.model.name,
    engine: request.model.engine,
    source: request.model.source,
    role: request.model.role,
    status: request.model.status,
    ollamaModelName: request.model.ollamaModelName,
    remoteModelName: request.model.remoteModelName,
    providerId: request.model.providerId
  }
}

function chatRequestLogDetails(request: EngineChatRequest): Record<string, unknown> {
  const messages = studyChatMessages(request)
  const systemPrompt = request.modelSettings?.systemMessage?.trim() ?? ''

  return {
    prompt: request.prompt,
    selectedPassage: request.selectedPassage,
    advancedMathEnabled: request.advancedMathEnabled ?? request.applicationSettings?.advancedMathEnabled ?? false,
    advancedMathPlan: request.advancedMathPlan,
    preparationTiming: request.preparationTiming,
    answerPrompt: request.answerPrompt,
    retrievalQuery: request.retrievalQuery,
    conversationContextMode: request.conversationContextMode ?? 'standalone',
    referenceExchange: request.referenceExchange,
    model: logModel(request),
    contextBudget: sourceContextBudgetForRequest(request),
    systemPrompt,
    sourceCount: request.retrievedSources?.length ?? 0,
    sources: (request.retrievedSources ?? []).map(logSource),
    modelMessages: messages.map((message) => ({
      role: message.role,
      content: message.content
    }))
  }
}

function questionSuggestionLogDetails(request: EngineQuestionSuggestionRequest): Record<string, unknown> {
  const messages = questionSuggestionMessages(request)
  const systemPrompt = request.modelSettings?.systemMessage?.trim() ?? ''

  return {
    model: {
      id: request.model.id,
      name: request.model.name,
      engine: request.model.engine,
      source: request.model.source,
      role: request.model.role,
      status: request.model.status,
      ollamaModelName: request.model.ollamaModelName,
      remoteModelName: request.model.remoteModelName,
      providerId: request.model.providerId
    },
    systemPrompt,
    contextBudget: sourceContextBudgetForRequest(request),
    sourceCount: request.retrievedSources?.length ?? 0,
    sources: (request.retrievedSources ?? []).map(logSource),
    modelMessages: messages.map((message) => ({
      role: message.role,
      content: message.content
    }))
  }
}
