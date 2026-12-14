import { calculateForAnswer, calculatorPrompt } from './calculator'
import { appError, errorMessage as displayError, providerFailure, retryTime } from '../../shared/app-errors'
import type { LocalModel, ModelRuntimeSettings } from '../../shared/app-state'
import { writeTokenSmithLog } from '../python/python-engine-service'
import type {
  EngineRunOptions,
  EngineChatRequest,
  EngineChatResponse,
  EngineQuestionSuggestionRequest,
  EngineQuestionSuggestionResponse
} from '../../shared/engine'
import type { EngineAnswerReviewRequest, EngineAnswerReviewResponse, EngineQuestionRewriteRequest, QuestionRewrite } from '../../shared/engine'
import { answerReviewMessages, answerSentences, parseAnswerReview, reviewOutputTokens } from './answer-review'
import { createLatencyTrace, startLatencySpan, type LatencySpan } from '../../shared/latency-trace'
import { remoteChatParameters } from './remote-chat-parameters'
import { remoteGeneratorFetch } from './remote-generator-network'
import { withModelContextMetadata } from './model-context-metadata'
import { parseQuestionRewrite, questionRewriteMessages } from './question-rewrite'
import {
  answerWithOrderedSources,
  followUpSuggestionMessages,
  followUpSuggestionCount,
  modelAwareRuntimeSettings,
  parseFollowUpSuggestions,
  questionSuggestionCount,
  questionSuggestionMessages,
  suggestionMaxTokens,
  shouldGenerateFollowUps,
  type CalculatorPrompt,
  prepareStudyChatMessages,
  type StudyChatMessage,
  filterSuggestedQuestions
} from './study-chat-format'
import { promptPreparationSpan } from './study-engine-latency'

interface OpenAiCompatibleChatResponse {
  choices?: Array<{
    finish_reason?: string
    message?: {
      content?: string
    }
    text?: string
  }>
  usage?: {
    prompt_tokens?: number
    completion_tokens?: number
  }
}

interface RemoteCompletionOverrides {
  maxTokens?: number
  temperature?: number
  requireComplete?: boolean
  signal?: AbortSignal
  onComplete?: (payload: OpenAiCompatibleChatResponse) => void
}

interface RemoteCompletionConfig {
  endpoint: string
  modelName: string
  apiKey: string
  settings?: ModelRuntimeSettings
  maxOutputTokens?: number
}

function normalizeBaseUrl(baseUrl: string): string {
  return baseUrl.trim().replace(/\/+$/, '')
}

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof Error ? displayError(error) : fallback
}

function remoteCompletionDetails(payload?: OpenAiCompatibleChatResponse): Record<string, string | number> | undefined {
  if (!payload) return undefined
  const details: Record<string, string | number> = {}
  const promptTokens = payload.usage?.prompt_tokens
  const generatedTokens = payload.usage?.completion_tokens
  const finishReason = payload.choices?.[0]?.finish_reason
  if (typeof promptTokens === 'number' && Number.isFinite(promptTokens) && promptTokens >= 0) {
    details.prompt_tokens = promptTokens
  }
  if (typeof generatedTokens === 'number' && Number.isFinite(generatedTokens) && generatedTokens >= 0) {
    details.generated_tokens = generatedTokens
  }
  if (finishReason) details.finish_reason = finishReason
  return Object.keys(details).length ? details : undefined
}

function isGeminiOpenAiBaseUrl(baseUrl: string): boolean {
  try {
    return new URL(baseUrl).hostname === 'generativelanguage.googleapis.com'
  } catch {
    return false
  }
}

function normalizeListedModelId(modelId: string, baseUrl: string): string {
  const trimmedModelId = modelId.trim()

  if (isGeminiOpenAiBaseUrl(baseUrl) && trimmedModelId.startsWith('models/')) {
    return trimmedModelId.slice('models/'.length)
  }

  return trimmedModelId
}

function assertRemoteModel(model: LocalModel): asserts model is LocalModel & {
  apiKey: string
  baseUrl: string
  remoteModelName: string
} {
  if (model.engine === 'remote' && !model.apiKey) throw appError('TS-CLOUD-001', { modelId: model.id, modelName: model.name })
  if (model.engine !== 'remote' || !model.apiKey || !model.baseUrl || !model.remoteModelName) {
    throw appError('TS-CLOUD-007', { modelId: model.id })
  }
}

async function runRemoteChatCompletion(
  config: RemoteCompletionConfig,
  messages: StudyChatMessage[],
  overrides: RemoteCompletionOverrides = {}
): Promise<string> {
  const timeout = AbortSignal.timeout(180_000)
  try {
    const requestedTokens = overrides.maxTokens ?? config.settings?.maxLength
    const maxTokens = config.maxOutputTokens ? Math.min(requestedTokens ?? config.maxOutputTokens, config.maxOutputTokens) : requestedTokens
    const response = await remoteGeneratorFetch(config.endpoint, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${config.apiKey.trim()}`,
        'Content-Type': 'application/json',
        Accept: 'application/json'
      },
      signal: overrides.signal
        ? AbortSignal.any([overrides.signal, timeout])
        : timeout,
      body: JSON.stringify({
        model: config.modelName,
        messages,
        ...remoteChatParameters(config.endpoint, config.modelName,
          maxTokens,
          overrides.temperature ?? config.settings?.temperature, config.settings?.topP)
      })
    })

    if (!response.ok) {
      const detail = typeof response.text === 'function' ? await response.text().catch(() => '') : ''
      const code = providerFailure(response.status, detail)
      const retryAt = code === 'TS-CLOUD-004' ? retryTime(response.headers?.get('Retry-After')) : undefined
      throw appError(code, { modelName: config.modelName, operation: 'generation', retryAt })
    }

    const payload = (await response.json()) as OpenAiCompatibleChatResponse
    overrides.onComplete?.(payload)
    if (overrides.requireComplete && payload.choices?.[0]?.finish_reason === 'length') {
      throw appError('TS-MODEL-007', { modelName: config.modelName })
    }
    const text = payload.choices?.[0]?.message?.content ?? payload.choices?.[0]?.text ?? ''

    if (!text.trim()) {
      throw appError('TS-MODEL-006', { modelName: config.modelName })
    }

    return text.trim()
  } catch (reason) {
    if (!overrides.signal?.aborted && timeout.aborted) throw appError('TS-MODEL-003', { modelName: config.modelName, operation: 'generation' })
    if (!overrides.signal?.aborted && reason instanceof SyntaxError) throw appError('TS-MODEL-006', { modelName: config.modelName })
    if (!overrides.signal?.aborted && reason instanceof TypeError) throw appError('TS-CLOUD-005', { modelName: config.modelName })
    throw reason
  }
}

export async function resolveRemoteChatQuestion(request: EngineQuestionRewriteRequest, signal?: AbortSignal): Promise<QuestionRewrite> {
  assertRemoteModel(request.model)
  if (request.modelSettings?.contextLengthMode === 'auto') request = { ...request, model: await withModelContextMetadata(request.model) }
  assertRemoteModel(request.model)
  const started = performance.now()
  const settings = modelAwareRuntimeSettings(request) ?? request.modelSettings
  const messages = questionRewriteMessages({ ...request, modelSettings: settings })
  const modelName = normalizeListedModelId(request.model.remoteModelName, request.model.baseUrl)
  const text = await runRemoteChatCompletion({
    endpoint: `${normalizeBaseUrl(request.model.baseUrl)}/chat/completions`,
    modelName, apiKey: request.model.apiKey, settings, maxOutputTokens: request.model.maxOutputTokens
  }, messages, { maxTokens: 512, temperature: 0, requireComplete: true, signal })
  const resolution = parseQuestionRewrite(text, request.prompt, Boolean(request.selectedPassage))
  writeTokenSmithLog('chat_question_rewrite', {
    modelName, prompt: request.prompt, modelMessages: messages,
    rawResponse: text, resolution, query: resolution.query, conversationContextMode: resolution.mode,
    durationMs: performance.now() - started
  })
  return resolution
}

export async function reviewRemoteAnswer(request: EngineAnswerReviewRequest, signal?: AbortSignal,
  onProgress?: (label: string) => void): Promise<EngineAnswerReviewResponse> {
  assertRemoteModel(request.model)
  if (request.modelSettings?.contextLengthMode === 'auto') request = { ...request, model: await withModelContextMetadata(request.model) }
  assertRemoteModel(request.model)
  const started = performance.now()
  const settings = modelAwareRuntimeSettings(request) ?? request.modelSettings
  const runtime = { ...request, modelSettings: settings }
  const messages = answerReviewMessages(runtime)
  const count = answerSentences(request.answer).length
  onProgress?.(`Verifying ${count} ${count === 1 ? 'statement' : 'statements'}`)
  const modelName = normalizeListedModelId(request.model.remoteModelName, request.model.baseUrl)
  const text = await runRemoteChatCompletion({
    endpoint: `${normalizeBaseUrl(request.model.baseUrl)}/chat/completions`,
    modelName, apiKey: request.model.apiKey, settings, maxOutputTokens: request.model.maxOutputTokens
  }, messages, { maxTokens: reviewOutputTokens(runtime), temperature: 0, requireComplete: true, signal })
  const durationMs = Math.round(performance.now() - started)
  const review = parseAnswerReview(text, request.answer, request.sources)
  writeTokenSmithLog('answer_review', { modelName, question: request.question, rawResponse: text, review, durationMs })
  return { ...review, modelName, durationMs }
}

async function generateRemoteFollowUpSuggestions(
  request: EngineChatRequest,
  answer: string,
  config: RemoteCompletionConfig,
  signal?: AbortSignal,
  onComplete?: (payload: OpenAiCompatibleChatResponse) => void
): Promise<string[]> {
  if (!shouldGenerateFollowUps(request)) {
    return []
  }

  const count = followUpSuggestionCount(request)
  if (count === 0) {
    return []
  }
  const maxTokens = suggestionMaxTokens
  const temperature = Math.min(Math.max(config.settings?.temperature ?? 0.2, 0.2), 0.8)

  const text = await runRemoteChatCompletion(
    config,
    followUpSuggestionMessages(request, answer),
    { maxTokens, temperature, requireComplete: true, signal, onComplete }
  )
  const referenceQuestions = [
    ...request.messages.filter((message) => message.role === 'user').map((message) => message.text),
    request.prompt
  ].filter((question) => question.trim().length > 0)
  const suggestions = filterSuggestedQuestions(
    parseFollowUpSuggestions(text, count * 2),
    referenceQuestions,
    count
  )
  writeTokenSmithLog('follow_up_suggestions', {
    provider: 'remote', modelName: config.modelName, prompt: request.prompt,
    rawResponse: text, suggestions, requestedCount: count
  })
  return suggestions
}

export async function runRemoteStudyEngine(request: EngineChatRequest, options: EngineRunOptions = {}): Promise<EngineChatResponse> {
  if (request.modelSettings?.contextLengthMode === 'auto') request = { ...request, model: await withModelContextMetadata(request.model) }
  assertRemoteModel(request.model)

  const settings = modelAwareRuntimeSettings(request) ?? request.modelSettings
  const runtimeRequest = settings ? { ...request, modelSettings: settings } : request
  const endpoint = `${normalizeBaseUrl(request.model.baseUrl)}/chat/completions`
  const modelName = normalizeListedModelId(request.model.remoteModelName, request.model.baseUrl)
  const config = {
    endpoint,
    modelName,
    apiKey: request.model.apiKey,
    settings,
    maxOutputTokens: request.model.maxOutputTokens
  }
  if (request.practiceTask) {
    const prepared = prepareStudyChatMessages(runtimeRequest)
    const text = await runRemoteChatCompletion(config, prepared.messages, {
      temperature: 0.3, requireComplete: true, signal: options.signal
    })
    return { engineId: 'tokensmith', modelName: request.model.name, text, sources: prepared.sources }
  }
  let answerRequest = runtimeRequest
  let calculatorResults: CalculatorPrompt | undefined
  const calculatorSpans: LatencySpan[] = []
  if (runtimeRequest.calculator && !runtimeRequest.answerToSimplify) {
    const timer = startLatencySpan('Calculator')
    const plan = prepareStudyChatMessages(runtimeRequest, calculatorPrompt)
    const calculation = await calculateForAnswer(plan.messages, messages =>
      runRemoteChatCompletion(config, messages, { maxTokens: Math.min(plan.budget.answerReserveTokens, 2048),
        temperature: 0, requireComplete: true, signal: options.signal }))
    calculatorSpans.push(timer.finish())
    if (calculation.clarification) return { engineId: 'tokensmith', modelName: request.model.name,
      text: calculation.clarification, sources: [], followUpSuggestions: [],
      latencyTrace: createLatencyTrace(calculatorSpans, request.requestId) }
    calculatorResults = calculation
    answerRequest = { ...runtimeRequest, retrievedSources: plan.sources }
  }
  const preparationStartedAt = Date.now()
  const preparationStarted = performance.now()
  const prepared = prepareStudyChatMessages(answerRequest, calculatorResults)
  const preparationSpan = promptPreparationSpan(
    preparationStartedAt,
    performance.now() - preparationStarted,
    runtimeRequest.retrievedSources?.length ?? 0,
    prepared.budget
  )
  let generationPayload: OpenAiCompatibleChatResponse | undefined
  const generationTimer = startLatencySpan('Answer generation')
  const text = await runRemoteChatCompletion(config, prepared.messages, {
    signal: options.signal,
    onComplete: (payload) => { generationPayload = payload }
  })
  const generationSpan = generationTimer.finish({
    details: remoteCompletionDetails(generationPayload)
  })
  const answerTrace = createLatencyTrace([...calculatorSpans, preparationSpan, generationSpan], request.requestId)
  const answer = answerWithOrderedSources(text, prepared.sources)
  options.signal?.throwIfAborted()
  const hasFollowUps = shouldGenerateFollowUps(runtimeRequest) && followUpSuggestionCount(runtimeRequest) > 0
  options.onAnswer?.({
    engineId: 'tokensmith',
    modelName: request.model.name,
    text: answer.text,
    sources: answer.sources,
    latencyTrace: answerTrace
  }, hasFollowUps)
  let followUpSuggestions: string[] | undefined
  let followUpError: string | undefined
  let suggestionPayload: OpenAiCompatibleChatResponse | undefined
  const suggestionTimer = startLatencySpan('Follow-up suggestions')
  let suggestionSpan: LatencySpan
  try {
    followUpSuggestions = hasFollowUps
      ? await generateRemoteFollowUpSuggestions(
        runtimeRequest,
        answer.text,
        config,
        options.signal,
        (payload) => { suggestionPayload = payload }
      )
      : []
    suggestionSpan = suggestionTimer.finish({
      status: hasFollowUps ? 'ok' : 'skipped',
      outCount: followUpSuggestions.length,
      details: remoteCompletionDetails(suggestionPayload)
    })
  } catch (error) {
    options.signal?.throwIfAborted()
    followUpError = `Suggested follow-ups failed: ${errorMessage(error, 'The remote provider could not generate suggestions.')}`
    suggestionSpan = suggestionTimer.finish({
      status: 'error',
      details: { reason: 'follow_up_generation_failed' }
    })
  }

  return {
    engineId: 'tokensmith',
    modelName: request.model.name,
    text: answer.text,
    sources: answer.sources,
    latencyTrace: createLatencyTrace(
      [...calculatorSpans, preparationSpan, generationSpan, suggestionSpan],
      request.requestId
    ),
    followUpSuggestions,
    followUpError
  }
}

export async function generateRemoteStudyQuestionSuggestions(
  request: EngineQuestionSuggestionRequest,
  signal?: AbortSignal
): Promise<EngineQuestionSuggestionResponse> {
  assertRemoteModel(request.model)

  const count = questionSuggestionCount(request.applicationSettings)
  if (count === 0) {
    return { suggestions: [] }
  }

  if (request.modelSettings?.contextLengthMode === 'auto') request = { ...request, model: await withModelContextMetadata(request.model) }
  const settings = modelAwareRuntimeSettings(request) ?? request.modelSettings
  const runtimeRequest = settings ? { ...request, modelSettings: settings } : request
  assertRemoteModel(request.model)
  const config = {
    endpoint: `${normalizeBaseUrl(request.model.baseUrl)}/chat/completions`,
    modelName: normalizeListedModelId(request.model.remoteModelName, request.model.baseUrl),
    apiKey: request.model.apiKey,
    settings,
    maxOutputTokens: request.model.maxOutputTokens
  }
  const maxTokens = suggestionMaxTokens
  const temperature = Math.min(Math.max(config.settings?.temperature ?? 0.2, 0.2), 0.8)

  const text = await runRemoteChatCompletion(config, questionSuggestionMessages(runtimeRequest), {
    maxTokens, temperature, requireComplete: true, signal
  })
  const referenceQuestions = runtimeRequest.messages
    .filter((message) => message.role === 'user')
    .map((message) => message.text)
  const suggestions = filterSuggestedQuestions(
    parseFollowUpSuggestions(text, count * 2),
    referenceQuestions,
    count
  )
  writeTokenSmithLog('initial_question_suggestions', {
    provider: 'remote', modelName: config.modelName, rawResponse: text, suggestions, requestedCount: count
  })
  return { suggestions }
}
