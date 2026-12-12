import { appError, classifyFailure, errorMessage as displayError } from '../../shared/app-errors'
import { isMacAppStore, assertOllamaManagementAllowed } from '../distribution'
import { observeModelLoading } from './model-loading'
import { app, BrowserWindow, shell } from 'electron'
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { join } from 'node:path'
import type { LocalModel, ModelRuntimeSettings } from '../../shared/app-state'
import type {
  EngineRunOptions,
  EngineChatRequest,
  EngineChatResponse,
  EngineQuestionSuggestionRequest,
  EngineQuestionSuggestionResponse
} from '../../shared/engine'
import type { EngineAnswerReviewRequest, EngineAnswerReviewResponse, EngineQuestionRewriteRequest, QuestionRewrite } from '../../shared/engine'
import { answerConfidenceMessages, answerConfidenceSchema, answerReviewMessages, answerReviewSchema, answerSentences, claimCheckMessages,
  claimSplitMessages, claimSplitOutputTokens, claimSplitSchema, closestExcerpts, combinedSupportScore, confidenceOutputTokens,
  firstTokenNoProbability, notSupportedProbabilities, parseAnswerReview, parseClaimSplit, passageWindows, reviewOutputTokens,
  sentenceMaxProbabilities, unfamiliarShare, windowCheckMessages, withConfidence, type TokenLogprob } from './answer-review'
import { answerReasoningSettings, reasoningMode } from '../../shared/reasoning'
import { effectiveContextLength, localContextForTokens, usesAutomaticContext } from '../../shared/model-context'
import { withModelContextMetadata } from './model-context-metadata'
import { practiceResponseSchema } from '../../shared/quiz'
import { createLatencyTrace, startLatencySpan, type LatencySpan } from '../../shared/latency-trace'
import { parseQuestionRewrite, questionRewriteMessages, questionResolutionSchema } from './question-rewrite'
import {
  defaultOllamaBaseUrl,
  recommendedOllamaChatModel,
  recommendedOllamaEmbeddingModel,
  type OllamaDeleteResult,
  type OllamaModelInfo,
  type OllamaOpenResult,
  type OllamaPullProgress,
  type OllamaPullResult,
  type OllamaStatus
} from '../../shared/ollama'
import {
  answerWithOrderedSources,
  followUpSuggestionMessages,
  followUpSuggestionCount,
  modelAwareRuntimeSettings,
  parseFollowUpSuggestions,
  questionSuggestionCount,
  questionSuggestionMessages,
  questionSuggestionSchema,
  suggestionMaxTokens,
  shouldGenerateFollowUps,
  sourceContextBudgetForRequest,
  prepareStudyChatMessages,
  type StudyChatMessage,
  filterSuggestedQuestions
} from './study-chat-format'
import {
  ollamaCompletionDetails,
  ollamaTimingChildren,
  promptPreparationSpan
} from './study-engine-latency'
import { writeTokenSmithLog } from '../python/python-engine-service'
import { executeIsolatedJavascript } from './javascript-executor'
import { javascriptContextReserveTokens, runJavascriptInterpret, type JavascriptInterpretTrace } from './javascript-interpret'

interface OllamaTagsResponse {
  models?: Array<{
    name?: string
    model?: string
    modified_at?: string
    size?: number
    digest?: string
    details?: {
      family?: string
      parameter_size?: string
      quantization_level?: string
      context_length?: number | string
    }
  }>
}

interface OllamaShowResponse {
  capabilities?: string[]
  thinking?: { values?: Array<boolean | string> }
  details?: {
    context_length?: number | string
  }
  model_info?: Record<string, unknown>
  parameters?: string
}

interface OllamaChatResponse {
  done?: boolean
  error?: string
  done_reason?: string
  prompt_eval_count?: number
  eval_count?: number
  load_duration?: number
  prompt_eval_duration?: number
  eval_duration?: number
  total_duration?: number
  message?: {
    content?: string
    thinking?: string
  }
  logprobs?: TokenLogprob[]
}

interface OllamaPullResponse {
  status?: string
}

interface OllamaPullStreamMessage {
  status?: string
  digest?: string
  total?: number
  completed?: number
  error?: string
}

interface ActiveOllamaPull {
  baseUrl: string
  controller: AbortController
  latestProgress?: OllamaPullProgress
  model: string
  reader?: ReadableStreamDefaultReader<Uint8Array>
}

const activeOllamaPulls = new Map<string, ActiveOllamaPull>()

function normalizeOllamaBaseUrl(baseUrl = defaultOllamaBaseUrl): string {
  let normalized = baseUrl.trim().replace(/\/+$/, '')
  if (normalized.endsWith('/api')) {
    normalized = normalized.slice(0, -4).replace(/\/+$/, '')
  }
  if (!normalized || normalized === 'http://localhost:11434') {
    return defaultOllamaBaseUrl
  }
  return normalized
}

function ollamaApiBaseUrl(baseUrl = defaultOllamaBaseUrl): string {
  const normalized = normalizeOllamaBaseUrl(baseUrl)
  return normalized.endsWith('/api') ? normalized : `${normalized}/api`
}

function ollamaAppCandidates(): string[] {
  if (process.platform !== 'darwin') {
    return []
  }

  return [
    '/Applications/Ollama.app',
    join(app.getPath('home'), 'Applications', 'Ollama.app')
  ]
}

function installedOllamaAppPath(): string | undefined {
  return ollamaAppCandidates().find((candidate) => existsSync(candidate))
}

function ollamaCliCandidates(): string[] {
  const candidates = [
    join('/Applications', 'Ollama.app', 'Contents', 'Resources', 'ollama'),
    join(app.getPath('home'), 'Applications', 'Ollama.app', 'Contents', 'Resources', 'ollama'),
    '/opt/homebrew/bin/ollama',
    '/usr/local/bin/ollama'
  ]

  const installedCandidates = candidates.filter((candidate) => existsSync(candidate))
  installedCandidates.push(process.platform === 'win32' ? 'ollama.exe' : 'ollama')
  return Array.from(new Set(installedCandidates))
}

function wait(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

function pullProgressPercent(completed?: number, total?: number): number {
  if (!total || total <= 0 || !completed) {
    return 0
  }

  return Math.max(0, Math.min(100, Math.round((completed / total) * 100)))
}

function emitPullProgress(progress: OllamaPullProgress): void {
  for (const window of BrowserWindow.getAllWindows()) {
    window.webContents.send('ollama:pull-progress', progress)
  }
}

async function fetchWithTimeout(url: string, init: RequestInit = {}, timeoutMs = 10_000): Promise<Response> {
  const controller = new AbortController()
  const inputSignal = init.signal
  const timeout = setTimeout(() => controller.abort(), timeoutMs)
  const abortFromInput = () => controller.abort(inputSignal?.reason)

  if (inputSignal?.aborted) {
    controller.abort(inputSignal.reason)
  } else {
    inputSignal?.addEventListener('abort', abortFromInput, { once: true })
  }

  try {
    const { signal: _signal, ...fetchInit } = init
    return await fetch(url, {
      ...fetchInit,
      signal: controller.signal
    })
  } finally {
    inputSignal?.removeEventListener('abort', abortFromInput)
    clearTimeout(timeout)
  }
}

async function responseErrorDetail(response: Response): Promise<string> {
  try {
    const text = await response.text()
    const trimmed = text.trim()
    return trimmed ? `: ${trimmed.slice(0, 500)}` : ''
  } catch {
    return ''
  }
}

function errorMessage(error: unknown, fallback: string): string {
  return error instanceof Error ? displayError(error) : fallback
}

function isMissingOllamaModelError(status: number, detail: string): boolean {
  return status === 404 || /file does not exist|model.*not found|not found|does not exist/i.test(detail)
}

function normalizeModelInfo(model: NonNullable<OllamaTagsResponse['models']>[number]): OllamaModelInfo | undefined {
  const name = model.model || model.name
  if (!name) {
    return undefined
  }

  return {
    name,
    model: model.model,
    size: model.size,
    digest: model.digest,
    modifiedAt: model.modified_at,
    details: {
      family: model.details?.family,
      parameterSize: model.details?.parameter_size,
      quantizationLevel: model.details?.quantization_level,
      contextLength: normalizeContextLength(model.details?.context_length)
    }
  }
}

function normalizeContextLength(value: unknown): number | undefined {
  const numericValue = typeof value === 'number' ? value : Number(value)
  if (!Number.isFinite(numericValue) || numericValue <= 0) {
    return undefined
  }

  return Math.round(numericValue)
}

function contextLengthFromParameters(parameters?: string): number | undefined {
  const match = parameters?.match(/(?:^|\n)\s*num_ctx\s+(\d+)\b/i)
  return match ? normalizeContextLength(match[1]) : undefined
}

function contextLengthFromModelInfo(modelInfo?: Record<string, unknown>): number | undefined {
  if (!modelInfo) {
    return undefined
  }

  for (const [key, value] of Object.entries(modelInfo)) {
    if (/(?:^|\.)context_length$/i.test(key)) {
      const contextLength = normalizeContextLength(value)
      if (contextLength) {
        return contextLength
      }
    }
  }

  return undefined
}

function contextLengthFromShowResponse(payload: OllamaShowResponse): number | undefined {
  return normalizeContextLength(payload.details?.context_length) ??
    contextLengthFromModelInfo(payload.model_info) ??
    contextLengthFromParameters(payload.parameters)
}

function normalizedModelName(name: string): string {
  return name.trim().toLowerCase().replace(/:latest$/, '')
}

function ollamaPullKey(model: string, baseUrl = defaultOllamaBaseUrl): string {
  return `${normalizeOllamaBaseUrl(baseUrl)}::${normalizedModelName(model)}`
}

function activeOllamaPullFor(model: string, baseUrl = defaultOllamaBaseUrl): ActiveOllamaPull | undefined {
  const exactPull = activeOllamaPulls.get(ollamaPullKey(model, baseUrl))
  if (exactPull) {
    return exactPull
  }

  const requestedModel = normalizedModelName(model)
  return Array.from(activeOllamaPulls.values()).find((pull) => normalizedModelName(pull.model) === requestedModel)
}

function runOllamaCli(args: string[], timeoutMs = 120_000): Promise<string> {
  const candidates = ollamaCliCandidates()

  return new Promise((resolve, reject) => {
    let candidateIndex = 0
    const errors: string[] = []

    const tryNextCandidate = () => {
      const cliPath = candidates[candidateIndex]
      candidateIndex += 1

      if (!cliPath) {
        reject(new Error(errors.join('\n') || 'The Ollama command was not found.'))
        return
      }

      const child = spawn(cliPath, args, {
        stdio: ['ignore', 'pipe', 'pipe']
      })
      let stdout = ''
      let stderr = ''
      const timeout = setTimeout(() => {
        child.kill('SIGTERM')
      }, timeoutMs)

      child.stdout?.on('data', (chunk) => {
        stdout += chunk.toString()
      })
      child.stderr?.on('data', (chunk) => {
        stderr += chunk.toString()
      })
      child.once('error', (error) => {
        clearTimeout(timeout)
        errors.push(`${cliPath}: ${error.message}`)
        tryNextCandidate()
      })
      child.once('close', (code, signal) => {
        clearTimeout(timeout)
        if (code === 0) {
          resolve(stdout.trim())
          return
        }

        const detail = [stderr.trim(), stdout.trim()].filter(Boolean).join('\n')
        errors.push(`${cliPath}: ${detail || `exited with ${signal ?? code}`}`)
        tryNextCandidate()
      })
    }

    tryNextCandidate()
  })
}

async function deleteOllamaModelWithCli(model: string): Promise<'removed' | 'missing'> {
  try {
    await runOllamaCli(['rm', model])
    return 'removed'
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    if (isMissingOllamaModelError(404, message)) {
      return 'missing'
    }
    throw error
  }
}

export function ollamaModelMatches(installedModel: OllamaModelInfo, requestedModel: string): boolean {
  const requested = normalizedModelName(requestedModel)
  return [installedModel.name, installedModel.model]
    .filter((name): name is string => Boolean(name))
    .some((name) => {
      const normalized = normalizedModelName(name)
      return normalized === requested || normalized.startsWith(`${requested}:`)
    })
}

export async function getOllamaStatus(baseUrl = defaultOllamaBaseUrl): Promise<OllamaStatus> {
  const normalizedBaseUrl = normalizeOllamaBaseUrl(baseUrl)

  try {
    const response = await fetchWithTimeout(`${ollamaApiBaseUrl(normalizedBaseUrl)}/tags`, {
      headers: { Accept: 'application/json' }
    }, 2_500)

    if (!response.ok) {
      throw new Error(`Ollama returned HTTP ${response.status}${await responseErrorDetail(response)}.`)
    }

    const payload = (await response.json()) as OllamaTagsResponse
    const models = (payload.models ?? [])
      .map(normalizeModelInfo)
      .filter((model): model is OllamaModelInfo => Boolean(model))
    const hasRecommendedChatModel = models.some((model) => ollamaModelMatches(model, recommendedOllamaChatModel))
    const hasRecommendedEmbeddingModel = models.some((model) => ollamaModelMatches(model, recommendedOllamaEmbeddingModel))

    return {
      baseUrl: normalizedBaseUrl,
      running: true,
      installedApp: !isMacAppStore() && Boolean(installedOllamaAppPath()),
      models,
      recommendedChatModel: recommendedOllamaChatModel,
      recommendedEmbeddingModel: recommendedOllamaEmbeddingModel,
      hasRecommendedChatModel,
      hasRecommendedEmbeddingModel
    }
  } catch (error) {
    return {
      baseUrl: normalizedBaseUrl,
      running: false,
      installedApp: !isMacAppStore() && Boolean(installedOllamaAppPath()),
      models: [],
      recommendedChatModel: recommendedOllamaChatModel,
      recommendedEmbeddingModel: recommendedOllamaEmbeddingModel,
      hasRecommendedChatModel: false,
      hasRecommendedEmbeddingModel: false,
      error: error instanceof Error ? error.message : 'Ollama is not running.'
    }
  }
}

async function fetchOllamaModelContextLength(baseUrl: string, modelName: string): Promise<number | undefined> {
  const status = await getOllamaStatus(baseUrl)
  const taggedModel = status.models.find((model) => ollamaModelMatches(model, modelName))
  const taggedContextLength = taggedModel?.details?.contextLength
  if (taggedContextLength) {
    return taggedContextLength
  }

  try {
    const response = await fetchWithTimeout(`${ollamaApiBaseUrl(baseUrl)}/show`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json'
      },
      body: JSON.stringify({ model: modelName })
    }, 2_500)

    if (!response.ok) {
      return undefined
    }

    return contextLengthFromShowResponse((await response.json()) as OllamaShowResponse)
  } catch {
    return undefined
  }
}

async function requestWithOllamaRuntimeContext<T extends Pick<EngineChatRequest, 'model' | 'modelSettings'>>(
  request: T,
  baseUrl: string,
  modelName: string
): Promise<T> {
  const automatic = usesAutomaticContext(request.modelSettings)
  const discovered = automatic ? await withModelContextMetadata(request.model) : request.model
  const contextLength = discovered.contextLength ?? (automatic ? undefined : await fetchOllamaModelContextLength(baseUrl, modelName))
  const model = contextLength ? { ...discovered, contextLength } : discovered
  const modelSettings = modelAwareRuntimeSettings({ ...request, model }) ?? request.modelSettings

  if (model === request.model && modelSettings === request.modelSettings) {
    return request
  }

  return {
    ...request,
    model,
    modelSettings
  } as T
}

function logRuntimeContextBudget(
  event: 'chat_runtime_context_budget' | 'question_suggestion_runtime_context_budget',
  request: EngineChatRequest | EngineQuestionSuggestionRequest
): void {
  writeTokenSmithLog(event, {
    provider: 'ollama',
    model: {
      id: request.model.id,
      name: request.model.name,
      engine: request.model.engine,
      source: request.model.source,
      role: request.model.role,
      status: request.model.status,
      ollamaModelName: request.model.ollamaModelName,
      contextLength: request.model.contextLength
    },
    contextBudget: sourceContextBudgetForRequest(request),
    sourceCount: request.retrievedSources?.length ?? 0
  })
}

export async function openOllamaDownloadPage(): Promise<void> {
  assertOllamaManagementAllowed()
  await shell.openExternal('https://ollama.com/download')
}

export async function openOllamaApp(): Promise<OllamaOpenResult> {
  assertOllamaManagementAllowed()
  const appPath = installedOllamaAppPath()
  if (!appPath) {
    return {
      opened: false,
      message: 'Ollama was not found in Applications.'
    }
  }

  const message = await shell.openPath(appPath)
  return {
    opened: !message,
    message: message || undefined
  }
}

export async function startOllamaService(): Promise<OllamaOpenResult> {
  assertOllamaManagementAllowed()
  const currentStatus = await getOllamaStatus()
  if (currentStatus.running) {
    return { opened: true }
  }

  const cliPath = ollamaCliCandidates()[0]
  if (!cliPath) {
    return {
      opened: false,
      message: 'The Ollama command was not found. Install Ollama, then try again.'
    }
  }

  let spawnError: Error | undefined

  try {
    const child = spawn(cliPath, ['serve'], {
      detached: true,
      stdio: 'ignore'
    })
    child.once('error', (error) => {
      spawnError = error
    })
    child.unref()
  } catch (error) {
    return {
      opened: false,
      message: error instanceof Error ? error.message : 'Could not start the Ollama service.'
    }
  }

  for (let attempt = 0; attempt < 20; attempt += 1) {
    await wait(500)
    if (spawnError) {
      return {
        opened: false,
        message: spawnError.message || 'Could not start the Ollama service.'
      }
    }

    const status = await getOllamaStatus()
    if (status.running) {
      return { opened: true }
    }
  }

  return {
    opened: false,
    message: 'Ollama started, but its local API did not respond on 127.0.0.1:11434.'
  }
}

export async function pullOllamaModel(
  model = recommendedOllamaChatModel,
  baseUrl = defaultOllamaBaseUrl
): Promise<OllamaPullResult> {
  assertOllamaManagementAllowed()
  const normalizedBaseUrl = normalizeOllamaBaseUrl(baseUrl)
  const key = ollamaPullKey(model, normalizedBaseUrl)
  if (activeOllamaPulls.has(key)) {
    throw new Error('This Ollama model is already downloading.')
  }

  const controller = new AbortController()
  const activePull: ActiveOllamaPull = {
    baseUrl: normalizedBaseUrl,
    controller,
    model
  }
  let latestStatus = 'starting'
  let latestProgress: OllamaPullProgress = {
    model,
    status: 'starting',
    percent: 0,
    message: 'Starting download'
  }

  const emit = (progress: OllamaPullProgress) => {
    latestProgress = progress
    activePull.latestProgress = progress
    emitPullProgress(progress)
  }

  emit(latestProgress)
  activeOllamaPulls.set(key, activePull)

  try {
    const response = await fetchWithTimeout(`${ollamaApiBaseUrl(normalizedBaseUrl)}/pull`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/x-ndjson, application/json'
      },
      body: JSON.stringify({ model, stream: true }),
      signal: controller.signal
    }, 60 * 60_000)

    if (!response.ok) {
      throw new Error(`Ollama model download failed with HTTP ${response.status}${await responseErrorDetail(response)}.`)
    }

    if (!response.body) {
      const payload = (await response.json()) as OllamaPullResponse
      latestStatus = payload.status || 'success'
      emit({
        model,
        status: 'complete',
        percent: 100,
        message: latestStatus
      })
      return { model, status: latestStatus }
    }

    const reader = response.body.getReader()
    activePull.reader = reader
    const decoder = new TextDecoder()
    let buffer = ''
    const layerProgress = new Map<string, { completed: number; total: number }>()

    const processLine = (line: string) => {
      const trimmed = line.trim()
      if (!trimmed) {
        return
      }

      const payload = JSON.parse(trimmed) as OllamaPullStreamMessage
      if (payload.error) {
        throw new Error(payload.error)
      }

      latestStatus = payload.status || latestStatus
      let completed = latestProgress.completed
      let total = latestProgress.total

      if (typeof payload.completed === 'number' && typeof payload.total === 'number' && Number.isFinite(payload.completed) && Number.isFinite(payload.total)) {
        layerProgress.set(payload.digest || latestStatus, {
          completed: payload.completed,
          total: payload.total
        })

        completed = 0
        total = 0
        for (const progress of layerProgress.values()) {
          completed += progress.completed
          total += progress.total
        }
      }

      const percent = total ? pullProgressPercent(completed, total) : latestProgress.percent
      const isComplete = latestStatus.toLowerCase() === 'success'

      emit({
        model,
        status: isComplete ? 'complete' : 'downloading',
        percent: isComplete ? 100 : percent,
        completed,
        total,
        digest: payload.digest || latestProgress.digest,
        message: latestStatus
      })
    }

    while (true) {
      const { value, done } = await reader.read()
      if (done) {
        break
      }

      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split(/\r?\n/)
      buffer = lines.pop() ?? ''
      for (const line of lines) {
        processLine(line)
      }
    }

    buffer += decoder.decode()
    processLine(buffer)

    if (controller.signal.aborted) {
      throw new Error('Download paused.')
    }

    if (latestStatus.toLowerCase() !== 'success') {
      emit({
        ...latestProgress,
        model,
        status: 'incomplete',
        message: latestStatus === 'starting' ? 'Download did not complete' : latestStatus
      })
      throw new Error('Ollama model download did not complete.')
    }

    emit({
      ...latestProgress,
      model,
      status: 'complete',
      percent: 100,
      message: latestStatus === 'starting' ? 'Downloaded' : latestStatus
    })

    return {
      model,
      status: latestStatus
    }
  } catch (error) {
    if (controller.signal.aborted) {
      emit({
        ...latestProgress,
        model,
        status: 'incomplete',
        message: 'Download paused'
      })
      throw new Error('Download paused.')
    }

    const message = error instanceof Error ? error.message : 'Ollama model download failed.'
    emit({
      ...latestProgress,
      model,
      status: 'error',
      error: message,
      message
    })
    throw error
  } finally {
    activeOllamaPulls.delete(key)
  }
}

export async function cancelOllamaPullModel(model: string, baseUrl = defaultOllamaBaseUrl): Promise<void> {
  assertOllamaManagementAllowed()
  const activePull = activeOllamaPullFor(model, baseUrl)

  if (activePull) {
    const latestProgress = activePull.latestProgress ?? {
      model,
      status: 'starting' as const,
      percent: 0,
      message: 'Starting download'
    }
    activePull.controller.abort()
    await activePull.reader?.cancel().catch(() => undefined)
    emitPullProgress({
      ...latestProgress,
      model: latestProgress.model || model,
      status: 'incomplete',
      message: 'Download paused'
    })
    return
  }

  emitPullProgress({
    model,
    status: 'incomplete',
    percent: 0,
    message: 'Download paused'
  })
}

export async function deleteOllamaModel(
  model: string,
  baseUrl = defaultOllamaBaseUrl
): Promise<OllamaDeleteResult> {
  assertOllamaManagementAllowed()
  const normalizedModel = model.trim()
  if (!normalizedModel) {
    throw new Error('Ollama model name is required.')
  }

  await cancelOllamaPullModel(normalizedModel, baseUrl)

  const normalizedBaseUrl = normalizeOllamaBaseUrl(baseUrl)
  let response = await fetchWithTimeout(`${ollamaApiBaseUrl(normalizedBaseUrl)}/delete`, {
    method: 'DELETE',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json'
    },
    body: JSON.stringify({ model: normalizedModel })
  }, 30_000)

  let deleteStatus: 'removed' | 'missing' = response.status === 404 ? 'missing' : 'removed'

  if (!response.ok && (response.status === 404 || response.status === 405)) {
    response = await fetchWithTimeout(`${ollamaApiBaseUrl(normalizedBaseUrl)}/delete`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json'
      },
      body: JSON.stringify({ model: normalizedModel })
    }, 30_000)
    deleteStatus = response.status === 404 ? 'missing' : 'removed'
  }

  if (!response.ok) {
    const detail = await responseErrorDetail(response)
    if (isMissingOllamaModelError(response.status, detail)) {
      deleteStatus = 'missing'
    } else {
      try {
        deleteStatus = await deleteOllamaModelWithCli(normalizedModel)
      } catch {
        throw new Error(`Ollama model removal failed with HTTP ${response.status}${detail}.`)
      }
    }
  }

  emitPullProgress({
    model: normalizedModel,
    status: 'removed',
    percent: 0,
    message: 'Removed'
  })

  return {
    model: normalizedModel,
    status: deleteStatus
  }
}

function assertOllamaModel(model: LocalModel): asserts model is LocalModel & { ollamaModelName: string } {
  if (model.engine !== 'ollama' || !model.ollamaModelName) {
    throw new Error('Ollama model configuration is incomplete.')
  }
}

function ollamaOptions(settings?: ModelRuntimeSettings): Record<string, number> {
  if (!settings) {
    return {}
  }

  return {
    num_ctx: settings.contextLength,
    num_predict: settings.maxLength,
    temperature: settings.temperature,
    top_p: settings.topP,
    top_k: settings.topK,
    min_p: settings.minP,
    repeat_penalty: settings.repeatPenalty
  }
}

interface OllamaCompletionOverrides {
  timeoutMs?: number
  maxTokens?: number
  temperature?: number
  format?: Record<string, unknown>
  thinking?: boolean
  signal?: AbortSignal
  allowEmpty?: boolean
  onComplete?: (payload: OllamaChatResponse) => void
  topLogprobs?: number
  onAnswerDelta?: (text: string) => void
}

async function readOllamaAnswerStream(
  response: Response, modelName: string, signal: AbortSignal, emit: (text: string) => void
): Promise<OllamaChatResponse> {
  const reader = response.body?.getReader()
  if (!reader) throw appError('TS-MODEL-006', { modelName })
  const decoder = new TextDecoder()
  let buffer = ''
  let content = ''

  try {
    for (;;) {
      signal.throwIfAborted()
      const { value, done } = await reader.read()
      signal.throwIfAborted()
      buffer += done ? decoder.decode() : decoder.decode(value, { stream: true })
      const lines = buffer.split(/\r?\n/)
      buffer = done ? '' : lines.pop() ?? ''
      for (const line of lines) {
        if (!line.trim()) continue
        const payload = JSON.parse(line) as OllamaChatResponse | null
        if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
          throw appError('TS-MODEL-006', { modelName })
        }
        if (typeof payload.error === 'string' && payload.error) {
          const { code } = classifyFailure(payload.error, 'local-chat')
          throw appError(code === 'TS-APP-999' ? 'TS-MODEL-006' : code, { modelName, operation: 'generation' })
        }
        // Only final-answer text belongs in the chat preview.
        const text = payload.message?.content
        if (text !== undefined && typeof text !== 'string') throw appError('TS-MODEL-006', { modelName })
        if (text) {
          content += text
          emit(text)
        }
        if (payload.done === true) return { ...payload, message: { content } }
      }
      if (done) throw appError('TS-MODEL-006', { modelName })
    }
  } finally {
    void reader.cancel().catch(() => {})
    reader.releaseLock()
  }
}

async function requestOllamaChatCompletion(
  baseUrl: string,
  modelName: string,
  messages: StudyChatMessage[],
  settings?: ModelRuntimeSettings,
  overrides: OllamaCompletionOverrides = {}
): Promise<OllamaChatResponse> {
  if (settings && usesAutomaticContext(settings)) {
    const promptEstimate = Math.ceil(messages.reduce((sum, message) => sum + message.content.length, 0) / 2.5) + 64
    settings = { ...settings, contextLength: localContextForTokens(promptEstimate + (overrides.maxTokens ?? settings.maxLength) + 512,
      settings.contextLength) }
  }
  // Keep cancellation and timeout active until the response body is consumed.
  const timeout = AbortSignal.timeout(overrides.timeoutMs ?? (overrides.thinking ? 300_000 : 180_000))
  const signal = overrides.signal ? AbortSignal.any([overrides.signal, timeout]) : timeout
  return observeModelLoading({ baseUrl, modelName, contextLength: settings?.contextLength, role: 'generator' }, async () => {
    const response = await fetch(`${ollamaApiBaseUrl(baseUrl)}/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: overrides.onAnswerDelta ? 'application/x-ndjson' : 'application/json'
      },
      body: JSON.stringify({
        model: modelName,
        messages,
        options: {
          ...ollamaOptions(settings),
          ...(overrides.maxTokens ? { num_predict: overrides.maxTokens } : {}),
          ...(overrides.temperature !== undefined ? { temperature: overrides.temperature } : {})
        },
        ...(overrides.format ? { format: overrides.format } : {}),
        stream: Boolean(overrides.onAnswerDelta),
        think: overrides.thinking ?? false,
        ...(overrides.topLogprobs ? { logprobs: true, top_logprobs: overrides.topLogprobs } : {})
      }),
      signal
    })

    if (!response.ok) {
      const detail = await responseErrorDetail(response)
      const failure = classifyFailure(detail, 'local-chat')
      const code = failure.code !== 'TS-APP-999' ? failure.code : isMissingOllamaModelError(response.status, detail)
        ? 'TS-MODEL-002' : response.status === 400 ? 'TS-MODEL-008' : 'TS-MODEL-001'
      throw appError(code, { modelName, operation: 'generation' })
    }

    return overrides.onAnswerDelta
      ? await readOllamaAnswerStream(response, modelName, signal, overrides.onAnswerDelta)
      : (await response.json()) as OllamaChatResponse
  }).catch(reason => {
    if (!overrides.signal?.aborted && timeout.aborted) throw appError('TS-MODEL-003', { modelName, operation: 'generation' })
    if (!overrides.signal?.aborted && reason instanceof TypeError) throw appError('TS-MODEL-001', { modelName })
    if (!overrides.signal?.aborted && reason instanceof SyntaxError) throw appError('TS-MODEL-006', { modelName })
    throw reason
  })
}

async function runOllamaChatCompletion(
  baseUrl: string,
  modelName: string,
  messages: StudyChatMessage[],
  settings?: ModelRuntimeSettings,
  overrides: OllamaCompletionOverrides = {}
): Promise<string> {
  const payload = await requestOllamaChatCompletion(baseUrl, modelName, messages, settings, overrides)
  writeTokenSmithLog('ollama_completion_usage', {
    modelName, thinking: overrides.thinking ?? false, doneReason: payload.done_reason,
    promptTokens: payload.prompt_eval_count, generatedTokens: payload.eval_count,
    hasFinalAnswer: Boolean(payload.message?.content?.trim()),
    loadMs: payload.load_duration === undefined ? undefined : payload.load_duration / 1e6,
    promptEvalMs: payload.prompt_eval_duration === undefined ? undefined : payload.prompt_eval_duration / 1e6,
    generationMs: payload.eval_duration === undefined ? undefined : payload.eval_duration / 1e6,
    totalMs: payload.total_duration === undefined ? undefined : payload.total_duration / 1e6
  })
  overrides.onComplete?.(payload)
  if (payload.done_reason === 'length') {
    throw new Error(overrides.format
      ? 'The structured model response exceeded its output limit.'
      : 'The answer reached its length limit before finishing. Increase Max Length and ensure Context Length has room for the sources and response.')
  }
  const text = payload.message?.content ?? ''
  if (!text.trim() && overrides.allowEmpty) {
    writeTokenSmithLog('javascript_interpret_empty_response', {
      modelName,
      doneReason: payload.done_reason,
      evalCount: payload.eval_count,
      promptEvalCount: payload.prompt_eval_count
    })
  }
  if (!text.trim() && !overrides.allowEmpty) {
    throw new Error('Ollama returned an empty response.')
  }

  return text.trim()
}

async function verifiedOllamaChat(request: EngineChatRequest, baseUrl: string, modelName: string, signal?: AbortSignal) {
  let candidate = request
  const preparationStartedAt = Date.now()
  let preparationDurationMs = 0
  const preflightSpans: LatencySpan[] = []
  const automatic = usesAutomaticContext(request.modelSettings)
  const ceiling = effectiveContextLength(request.model, request.modelSettings)
  if (automatic && request.modelSettings) {
    const preparationStarted = performance.now()
    const full = prepareStudyChatMessages(request)
    preparationDurationMs += performance.now() - preparationStarted
    const needed = full.budget.estimatedPromptTokens + full.budget.answerReserveTokens + full.budget.safetyMarginTokens
    candidate = { ...request, modelSettings: { ...request.modelSettings, contextLengthMode: 'manual',
      contextLength: localContextForTokens(needed, ceiling) } }
  }
  for (;;) {
    signal?.throwIfAborted()
    const preparationStarted = performance.now()
    const prepared = prepareStudyChatMessages(candidate)
    preparationDurationMs += performance.now() - preparationStarted
    // Practice questions use the bounded, estimated source budget: one completion,
    // without a token-generation probe, rewrite, or verification model call.
    if (candidate.practiceTask === 'true_false_question') {
      return { ...prepared, request: { ...candidate, retrievedSources: prepared.sources },
        promptPreparationSpan: promptPreparationSpan(preparationStartedAt, preparationDurationMs,
          request.retrievedSources?.length ?? 0, prepared.budget), preflightSpans }
    }
    // Ollama has no public tokenizer endpoint. A one-token probe measures the
    // actual rendered prompt, including chat-template and thinking markers.
    // Its generated token is discarded; it is never reused as answer/history.
    const preflightTimer = startLatencySpan('Context check')
    const measured = await requestOllamaChatCompletion(baseUrl, modelName, prepared.messages, candidate.modelSettings, {
      maxTokens: 1, temperature: 0, thinking: candidate.modelSettings?.thinking === true, signal,
      timeoutMs: request.practiceTask === 'chapter_topics' ? 600_000 : undefined
    })
    const promptTokens = measured.prompt_eval_count
    if (!Number.isInteger(promptTokens) || Number(promptTokens) <= 0) {
      throw new Error('Ollama did not return a prompt token count, so answer space could not be verified.')
    }
    const fits = Number(promptTokens) + prepared.budget.answerReserveTokens + prepared.budget.safetyMarginTokens <= prepared.budget.modelContextTokens
    writeTokenSmithLog('ollama_prompt_preflight', {
      modelName, promptTokens, fits, budget: prepared.budget, sourceCount: prepared.sources.length
    })
    preflightSpans.push(preflightTimer.finish({
      inCount: candidate.retrievedSources?.length ?? 0,
      outCount: prepared.sources.length,
      details: { fits, prompt_tokens: Number(promptTokens) }
    }))
    if (fits) {
      return {
        ...prepared,
        request: { ...candidate, retrievedSources: prepared.sources },
        promptPreparationSpan: promptPreparationSpan(
          preparationStartedAt,
          preparationDurationMs,
          request.retrievedSources?.length ?? 0,
          prepared.budget
        ),
        preflightSpans
      }
    }
    if (automatic && candidate.modelSettings && prepared.budget.modelContextTokens < ceiling) {
      candidate = { ...candidate, modelSettings: { ...candidate.modelSettings,
        contextLength: localContextForTokens(Math.max(prepared.budget.modelContextTokens + 1,
          Number(promptTokens) + prepared.budget.answerReserveTokens + prepared.budget.safetyMarginTokens), ceiling) } }
      continue
    }
    if (candidate.practiceTask === 'chapter_topics' || prepared.sources.length <= 1) {
      throw new Error('The complete question and source cannot fit with the answer allowance. Increase Context Length or reduce Max Length.')
    }
    candidate = { ...candidate, retrievedSources: prepared.sources.slice(0, -1) }
  }
}

async function supportsSwitchableThinking(baseUrl: string, modelName: string, signal?: AbortSignal): Promise<boolean> {
  const response = await fetchWithTimeout(`${ollamaApiBaseUrl(baseUrl)}/show`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: modelName }), signal
  })
  if (!response.ok) throw new Error(`Could not check model reasoning support: HTTP ${response.status}.`)
  const metadata = await response.json() as OllamaShowResponse
  const supported = metadata.thinking?.values
    ? metadata.thinking.values.includes(true) && metadata.thinking.values.includes(false)
    : metadata.capabilities?.includes('thinking') === true
  writeTokenSmithLog('ollama_reasoning_support', { modelName, supported })
  return supported
}

export async function resolveOllamaChatQuestion(request: EngineQuestionRewriteRequest, signal?: AbortSignal): Promise<QuestionRewrite> {
  assertOllamaModel(request.model)
  const started = performance.now()
  const baseUrl = request.model.ollamaBaseUrl || defaultOllamaBaseUrl
  const automatic = reasoningMode(request.modelSettings) === 'auto'
  const canReason = automatic && await supportsSwitchableThinking(baseUrl, request.model.ollamaModelName, signal)
  const runtime = await requestWithOllamaRuntimeContext(
    request, baseUrl, request.model.ollamaModelName
  )
  const messages = questionRewriteMessages(runtime)
  const text = await runOllamaChatCompletion(baseUrl, request.model.ollamaModelName, messages, runtime.modelSettings, {
    maxTokens: 512, temperature: 0, format: questionResolutionSchema(request.classifyAdvancedMath), signal
  })
  try {
    const parsed = parseQuestionRewrite(text, request.prompt, Boolean(request.selectedPassage), request.classifyAdvancedMath)
    const resolution: QuestionRewrite = automatic && !canReason ? { ...parsed, reasoning: false } : parsed
    writeTokenSmithLog('chat_question_rewrite', {
      modelName: request.model.ollamaModelName, prompt: request.prompt, modelMessages: messages,
      rawResponse: text, resolution, query: resolution.query, conversationContextMode: resolution.mode,
      durationMs: performance.now() - started
    })
    return resolution
  } catch (error) {
    writeTokenSmithLog('chat_question_rewrite_error', {
      modelName: request.model.ollamaModelName, prompt: request.prompt, rawResponse: text,
      error: errorMessage(error, 'Question rewrite failed.')
    })
    throw error
  }
}

export async function reviewOllamaAnswer(request: EngineAnswerReviewRequest, signal?: AbortSignal): Promise<EngineAnswerReviewResponse> {
  assertOllamaModel(request.model)
  const started = performance.now()
  const baseUrl = request.model.ollamaBaseUrl || defaultOllamaBaseUrl
  const runtime = await requestWithOllamaRuntimeContext(request, baseUrl, request.model.ollamaModelName)
  const messages = answerReviewMessages(runtime)
  const text = await runOllamaChatCompletion(baseUrl, request.model.ollamaModelName, messages, runtime.modelSettings, {
    maxTokens: reviewOutputTokens(runtime), temperature: 0, signal,
    format: answerReviewSchema(answerSentences(request.answer).length, request.sources.length)
  })
  try {
    const parsed = parseAnswerReview(text, request.answer, request.sources)
    const probabilities = await ollamaNotSupportedProbabilities(runtime, baseUrl, request.model.ollamaModelName, signal)
    const combined = probabilities && combinedConfidenceModel(request.model.ollamaModelName)
      ? await ollamaCombinedSupportScores(runtime, baseUrl, request.model.ollamaModelName, probabilities, signal) : undefined
    // withConfidence stores 1 - p; the combined score is already a support score.
    const review = withConfidence(parsed, combined ? combined.map((score) => 1 - score) : probabilities)
    const totalMs = Math.round(performance.now() - started)
    writeTokenSmithLog('answer_review', {
      modelName: request.model.ollamaModelName, question: request.question, rawResponse: text, review, durationMs: totalMs
    })
    return { ...review, modelName: request.model.ollamaModelName, durationMs: totalMs }
  } catch (error) {
    writeTokenSmithLog('answer_review_error', {
      modelName: request.model.ollamaModelName, rawResponse: text, error: errorMessage(error, 'Answer review failed.')
    })
    throw error
  }
}

// The confidence pass. A failure here keeps the review and drops the scores, so a
// student still sees the verdicts; the log records why.
async function ollamaNotSupportedProbabilities(
  request: EngineAnswerReviewRequest, baseUrl: string, modelName: string, signal?: AbortSignal
): Promise<number[] | undefined> {
  const count = answerSentences(request.answer).length
  try {
    const payload = await requestOllamaChatCompletion(baseUrl, modelName, answerConfidenceMessages(request), request.modelSettings, {
      maxTokens: confidenceOutputTokens(count), temperature: 0, format: answerConfidenceSchema(count), topLogprobs: 5, signal
    })
    const probabilities = notSupportedProbabilities(payload.logprobs, count)
    if (!probabilities) writeTokenSmithLog('answer_confidence_unreadable', { modelName, sentences: count, rawResponse: payload.message?.content })
    return probabilities
  } catch (error) {
    if (signal?.aborted) throw error
    writeTokenSmithLog('answer_confidence_error', { modelName, error: errorMessage(error, 'Confidence pass failed.') })
    return undefined
  }
}

// The combiner was fitted on gemma4:e4b only. Other models keep the one-call score.
function combinedConfidenceModel(modelName: string): boolean {
  return modelName.trim().toLowerCase().replace(/:latest$/, '') === 'gemma4:e4b'
}

async function ollamaEmbed(baseUrl: string, input: string[], signal?: AbortSignal): Promise<number[][]> {
  const response = await fetchWithTimeout(`${ollamaApiBaseUrl(baseUrl)}/embed`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: recommendedOllamaEmbeddingModel, input }), signal
  }, 180_000)
  if (!response.ok) throw new Error(`Could not embed with ${recommendedOllamaEmbeddingModel} (HTTP ${response.status}).`)
  const payload = await response.json() as { embeddings?: number[][] }
  if (!Array.isArray(payload.embeddings) || payload.embeddings.length !== input.length) throw new Error('The embedding response was incomplete.')
  return payload.embeddings
}

// The combined confidence (answer-review.ts): a claim-split check (2 calls), one
// short call per sentence against its closest passage windows, and the word
// familiarity share, combined with the one-call P(no). Any failure falls back to
// the one-call score, and the log records why.
async function ollamaCombinedSupportScores(
  request: EngineAnswerReviewRequest, baseUrl: string, modelName: string, lpBatch: number[], signal?: AbortSignal
): Promise<number[] | undefined> {
  const sentences = answerSentences(request.answer)
  try {
    const split = await runOllamaChatCompletion(baseUrl, modelName, claimSplitMessages(request), request.modelSettings, {
      maxTokens: claimSplitOutputTokens(sentences.length), temperature: 0, format: claimSplitSchema(sentences.length), signal
    })
    const claims = parseClaimSplit(split, sentences)
    const checked = await requestOllamaChatCompletion(baseUrl, modelName, claimCheckMessages(request, claims), request.modelSettings, {
      maxTokens: confidenceOutputTokens(claims.length), temperature: 0, format: answerConfidenceSchema(claims.length), topLogprobs: 5, signal
    })
    const claimProbabilities = notSupportedProbabilities(checked.logprobs, claims.length)
    if (!claimProbabilities) throw new Error('The claim check could not be lined up with the claims.')
    const atomic = sentenceMaxProbabilities(claims, claimProbabilities, sentences.length)

    const windows = passageWindows(request.sources)
    if (windows.length === 0) throw new Error('The passages have no sentences to compare against.')
    const windowVectors = await ollamaEmbed(baseUrl, windows.map((text) => `search_document: ${text}`), signal)
    const sentenceVectors = await ollamaEmbed(baseUrl, sentences.map((sentence) => `search_query: ${sentence.text}`), signal)
    const excerpts = closestExcerpts(windows, windowVectors, sentenceVectors, 3)
    const windowScores: number[] = []
    for (const [index, sentence] of sentences.entries()) {
      const payload = await requestOllamaChatCompletion(baseUrl, modelName, windowCheckMessages(excerpts[index], sentence.text), request.modelSettings, {
        maxTokens: 1, temperature: 0, topLogprobs: 10, signal
      })
      windowScores.push(firstTokenNoProbability(payload.logprobs))
    }
    return sentences.map((sentence, index) => combinedSupportScore({
      lpBatch: lpBatch[index], atomic: atomic[index], window: windowScores[index],
      unfamiliar: unfamiliarShare(sentence.text, request.question, request.sources)
    }))
  } catch (error) {
    if (signal?.aborted) throw error
    writeTokenSmithLog('answer_combined_confidence_error', { modelName, error: errorMessage(error, 'Combined confidence failed.') })
    return undefined
  }
}

async function generateOllamaFollowUpSuggestions(
  request: EngineChatRequest,
  answer: string,
  baseUrl: string,
  modelName: string,
  signal?: AbortSignal,
  onComplete?: (payload: OllamaChatResponse) => void
): Promise<string[]> {
  if (!shouldGenerateFollowUps(request)) {
    return []
  }

  const count = followUpSuggestionCount(request)
  if (count === 0) {
    return []
  }

  const maxTokens = suggestionMaxTokens
  const temperature = Math.min(Math.max(request.modelSettings?.temperature ?? 0.2, 0.2), 0.8)

  const text = await runOllamaChatCompletion(
    baseUrl,
    modelName,
    followUpSuggestionMessages(request, answer),
    request.modelSettings,
    { maxTokens, temperature, format: questionSuggestionSchema(count), signal, onComplete }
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
    provider: 'ollama', modelName, prompt: request.prompt,
    rawResponse: text, suggestions, requestedCount: count
  })
  return suggestions
}

export interface OllamaStudyEngineOptions extends EngineRunOptions {
  onJavascriptInterpretTrace?: (trace: JavascriptInterpretTrace) => void
}

const advancedMathContexts = new Map<string, { until: number; contextLength: number }>()

export async function runOllamaStudyEngine(
  request: EngineChatRequest,
  options: OllamaStudyEngineOptions = {}
): Promise<EngineChatResponse> {
  assertOllamaModel(request.model)

  const baseUrl = request.model.ollamaBaseUrl || defaultOllamaBaseUrl
  const modelName = request.model.ollamaModelName
  const mathRequested = request.advancedMathPlan?.route === 'math' &&
    (request.advancedMathEnabled ?? request.applicationSettings?.advancedMathEnabled) === true && !request.answerToSimplify && !request.practiceTask
  const contextKey = mathRequested ? `${baseUrl}|${modelName}|${request.model.addedAt}` : undefined
  const cachedContext = contextKey ? advancedMathContexts.get(contextKey) : undefined
  const contextRequest = cachedContext && cachedContext.until > Date.now() && !request.model.contextLength
    ? { ...request, model: { ...request.model, contextLength: cachedContext.contextLength } } : request
  let runtimeRequest = await requestWithOllamaRuntimeContext(contextRequest, baseUrl, modelName)
  if (contextKey && runtimeRequest.model.contextLength) {
    for (const [key, value] of advancedMathContexts) if (value.until <= Date.now()) advancedMathContexts.delete(key)
    if (advancedMathContexts.size >= 8) advancedMathContexts.delete(advancedMathContexts.keys().next().value!)
    advancedMathContexts.set(contextKey, { until: Date.now() + 300_000, contextLength: runtimeRequest.model.contextLength })
  }
  if (request.practiceTask) {
    const verified = await verifiedOllamaChat(runtimeRequest, baseUrl, modelName, options.signal)
    const text = await runOllamaChatCompletion(baseUrl, modelName, verified.messages, verified.request.modelSettings, {
      format: practiceResponseSchema(request.practiceTask, request.practiceAllowedIds), temperature: request.practiceTask === 'chapter_topics' ? 0 : 0.3,
      thinking: false, signal: options.signal,
      timeoutMs: request.practiceTask === 'chapter_topics' ? 600_000 : undefined
    })
    return { engineId: 'tokensmith', modelName: request.model.name, text, sources: verified.sources }
  }
  if (mathRequested) {
    options.signal?.throwIfAborted()
    const runtimeSettings = runtimeRequest.modelSettings
    logRuntimeContextBudget('chat_runtime_context_budget', runtimeRequest)
    const prepStartedAt = Date.now()
    const prepStarted = performance.now()
    const packed = prepareStudyChatMessages(runtimeRequest, javascriptContextReserveTokens)
    const prepSpan = promptPreparationSpan(prepStartedAt, performance.now() - prepStarted,
      runtimeRequest.retrievedSources?.length ?? 0, packed.budget)
    const generationTimer = startLatencySpan('Answer generation')
    const javascriptMessages = packed.messages
    const text = await runJavascriptInterpret(
      javascriptMessages,
      (conversation, maxTokens) => {
        const contextLength = runtimeSettings?.contextLength ?? runtimeRequest.model.contextLength ?? 4096
        const estimatedPrompt = Math.ceil((conversation.reduce((size, message) => size + message.content.length, 0) + 2) / 4)
        const available = contextLength - estimatedPrompt - 256
        if (available < 1024) throw new Error('JavaScript reasoning needs more context for its execution feedback and explanation. Increase Context Length or use a shorter passage.')
        return runOllamaChatCompletion(baseUrl, modelName, conversation, runtimeSettings,
          { maxTokens: Math.min(maxTokens, available), temperature: 0, signal: options.signal, allowEmpty: true })
      },
      executeIsolatedJavascript,
      (trace) => {
        options.onJavascriptInterpretTrace?.(trace)
        writeTokenSmithLog('javascript_interpret', {
          modelName, prompt: request.prompt, modelMessages: javascriptMessages,
          ...trace
        })
      },
      request.prompt
    )
    const answer = answerWithOrderedSources(text, packed.sources)
    options.signal?.throwIfAborted()
    const response: EngineChatResponse = {
      engineId: 'tokensmith', modelName: request.model.name, advancedMathUsed: true,
      text: answer.text, sources: answer.sources, reasoning: { modelId: request.model.id, used: false },
      latencyTrace: createLatencyTrace([prepSpan, generationTimer.finish()], request.requestId)
    }
    options.onAnswer?.(response, false)
    return response
  }
  const mode = reasoningMode(runtimeRequest.modelSettings)
  let selected = request.reasoning === true
  if (mode === 'auto' && request.reasoning === undefined) {
    const resolution = await resolveOllamaChatQuestion(runtimeRequest, options.signal)
    if (resolution.mode === 'clarify') {
      return { engineId: 'tokensmith', modelName: request.model.name, text: resolution.clarification, sources: [], followUpSuggestions: [] }
    }
    selected = resolution.reasoning
  }
  const modelSettings = answerReasoningSettings(runtimeRequest.modelSettings, selected)
  let reasoningSupported: boolean | undefined
  try {
    reasoningSupported = await supportsSwitchableThinking(baseUrl, modelName, options.signal)
  } catch (error) {
    options.signal?.throwIfAborted()
    if (modelSettings?.thinking) throw error
    writeTokenSmithLog('ollama_reasoning_support_unavailable', { modelName, error: errorMessage(error, 'Unavailable') })
  }
  if (modelSettings?.thinking && !reasoningSupported) {
    throw new Error('This model does not advertise switchable reasoning. Choose Auto Reasoning or No Reasoning, or select a model that supports it.')
  }
  runtimeRequest = { ...runtimeRequest, modelSettings }
  writeTokenSmithLog('chat_reasoning_selection', {
    modelName, mode, selected, thinking: modelSettings?.thinking === true, maxLength: modelSettings?.maxLength
  })
  const verified = await verifiedOllamaChat(runtimeRequest, baseUrl, modelName, options.signal)
  runtimeRequest = verified.request
  const messages = verified.messages
  const runtimeSettings = runtimeRequest.modelSettings
  logRuntimeContextBudget('chat_runtime_context_budget', runtimeRequest)
  let generationPayload: OllamaChatResponse | undefined
  let firstAnswerTextMs: number | undefined
  const generationStartedAt = Date.now()
  const generationStarted = performance.now()
  const generationTimer = startLatencySpan('Answer generation')
  const sendDelta = options.onAnswerDelta
  const text = await runOllamaChatCompletion(baseUrl, modelName, messages, runtimeSettings, {
    maxTokens: runtimeSettings?.maxLength ?? sourceContextBudgetForRequest(runtimeRequest).answerReserveTokens,
    thinking: runtimeSettings?.thinking === true,
    signal: options.signal,
    onAnswerDelta: sendDelta ? (delta) => {
      if (firstAnswerTextMs === undefined && delta.trim()) firstAnswerTextMs = performance.now() - generationStarted
      sendDelta(delta)
    } : undefined,
    onComplete: (payload) => { generationPayload = payload }
  })
  const answerCompletionSpan = generationTimer.finish({
    details: { ...ollamaCompletionDetails(generationPayload),
      ...(firstAnswerTextMs === undefined ? {} : { first_answer_text_ms: firstAnswerTextMs }) },
    children: ollamaTimingChildren(generationPayload, generationStartedAt)
  })
  const generationSpan: LatencySpan = {
    ...answerCompletionSpan,
    startedAt: verified.preflightSpans[0]?.startedAt ?? answerCompletionSpan.startedAt,
    durationMs: answerCompletionSpan.durationMs +
      verified.preflightSpans.reduce((total, span) => total + span.durationMs, 0),
    children: [...verified.preflightSpans, ...(answerCompletionSpan.children ?? [])]
  }
  const answerTrace = createLatencyTrace(
    [verified.promptPreparationSpan, generationSpan],
    request.requestId
  )
  const answer = answerWithOrderedSources(text, runtimeRequest.retrievedSources ?? [])
  const reasoning = { modelId: request.model.id, supported: reasoningSupported, used: runtimeSettings?.thinking === true }
  options.signal?.throwIfAborted()
  const hasFollowUps = shouldGenerateFollowUps(runtimeRequest) && followUpSuggestionCount(runtimeRequest) > 0
  options.onAnswer?.({
    engineId: 'tokensmith',
    modelName: request.model.name,
    text: answer.text,
    sources: answer.sources,
    reasoning,
    latencyTrace: answerTrace
  }, hasFollowUps)
  let followUpSuggestions: string[] | undefined
  let followUpError: string | undefined
  let suggestionPayload: OllamaChatResponse | undefined
  const suggestionTimer = startLatencySpan('Follow-up suggestions')
  let suggestionSpan: LatencySpan
  try {
    followUpSuggestions = hasFollowUps
      ? await generateOllamaFollowUpSuggestions(
        runtimeRequest,
        answer.text,
        baseUrl,
        modelName,
        options.signal,
        (payload) => { suggestionPayload = payload }
      )
      : []
    suggestionSpan = suggestionTimer.finish({
      status: hasFollowUps ? 'ok' : 'skipped',
      outCount: followUpSuggestions.length,
      details: ollamaCompletionDetails(suggestionPayload)
    })
  } catch (error) {
    options.signal?.throwIfAborted()
    followUpError = `Suggested follow-ups failed: ${errorMessage(error, 'Ollama could not generate suggestions.')}`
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
    reasoning,
    latencyTrace: createLatencyTrace(
      [verified.promptPreparationSpan, generationSpan, suggestionSpan],
      request.requestId
    ),
    followUpSuggestions,
    followUpError
  }
}

export async function generateOllamaStudyQuestionSuggestions(
  request: EngineQuestionSuggestionRequest,
  signal?: AbortSignal
): Promise<EngineQuestionSuggestionResponse> {
  assertOllamaModel(request.model)

  const count = questionSuggestionCount(request.applicationSettings)
  if (count === 0) {
    return { suggestions: [] }
  }

  const baseUrl = request.model.ollamaBaseUrl || defaultOllamaBaseUrl
  const modelName = request.model.ollamaModelName
  const runtimeRequest = await requestWithOllamaRuntimeContext(request, baseUrl, modelName)
  const runtimeSettings = runtimeRequest.modelSettings
  logRuntimeContextBudget('question_suggestion_runtime_context_budget', runtimeRequest)
  const maxTokens = suggestionMaxTokens
  const temperature = Math.min(Math.max(runtimeSettings?.temperature ?? 0.2, 0.2), 0.8)

  const text = await runOllamaChatCompletion(
    baseUrl,
    modelName,
    questionSuggestionMessages(runtimeRequest),
    runtimeSettings,
    { maxTokens, temperature, format: questionSuggestionSchema(count), signal }
  )
  const referenceQuestions = runtimeRequest.messages
    .filter((message) => message.role === 'user')
    .map((message) => message.text)
  const suggestions = filterSuggestedQuestions(
    parseFollowUpSuggestions(text, count * 2),
    referenceQuestions,
    count
  )
  writeTokenSmithLog('initial_question_suggestions', {
    provider: 'ollama', modelName, rawResponse: text, suggestions, requestedCount: count
  })
  return { suggestions }
}
