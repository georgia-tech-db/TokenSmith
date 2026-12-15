// Cloud evaluation for the checked-in public cross-domain benchmark (PR #182).
import { AsyncLocalStorage } from 'node:async_hooks'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { setTimeout as wait } from 'node:timers/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { runReasoningTurns } from '../benchmarks/buzzdb_reasoning.mjs'
import { reviewLiveAnswer } from '../benchmarks/buzzdb-answer-grading.mjs'
import { requireTranspiledTs } from '../unit/typescript/ts-module-loader.mjs'
import { judgeRequest, geminiDecision } from './gemini-judge.mjs'
import { startEvaluationWorker } from './eval-worker.mjs'

const { questionRewriteSchema } = requireTranspiledTs('src/main/engine/question-rewrite.ts')
const { prepareRewrittenStudyChat } = requireTranspiledTs('src/shared/study-chat-pipeline.ts')
const { remoteGeneratorFetch, setRemoteGeneratorTransport } = requireTranspiledTs('src/main/engine/remote-generator-network.ts')
const { resolveRemoteChatQuestion, runRemoteStudyEngine } = requireTranspiledTs('src/main/engine/remote-chat-service.ts')

export const documents = new Map([
  ['2', ['algorithms-reductions.pdf', 'algorithms-subset-sum.pdf']],
  ['3', ['compiler.pdf']],
  ['4', ['nist-recovery.pdf', 'nist-encryption.pdf']]
])
const readJson = path => JSON.parse(readFileSync(path, 'utf8'))
const cases = readJson('tests/benchmarks/cross_domain_cases.json')
const controls = readJson('tests/fixtures/buzzdb/regression/judge-controls.json')
const geminiUrl = 'https://generativelanguage.googleapis.com/v1beta/openai'

function model(role, name, apiKey) {
  return { id: 'remote:' + name, name, engine: 'remote', role, status: 'ready',
    providerId: 'gemini', baseUrl: geminiUrl, remoteModelName: name, apiKey }
}

// Scope structured output to the production question resolver. Answers are
// free text, and the judge supplies its own separate rubric schema.
const rewriting = new AsyncLocalStorage()

export function geminiChatRequest(body, isRewrite) {
  if (!isRewrite) return body
  return {
    ...body, max_tokens: 1024,
    response_format: { type: 'json_schema', json_schema: {
      name: 'question_rewrite', strict: true, schema: questionRewriteSchema
    } }
  }
}

// This runner issues requests sequentially. Keep separate clocks for the
// generator and judge so that one model's quota never delays the other.
function installGeminiTransport() {
  const next = new Map()
  setRemoteGeneratorTransport(async (url, init) => {
    if (url !== geminiUrl + '/chat/completions') throw new Error('Unexpected cloud evaluation endpoint')
    const body = geminiChatRequest(JSON.parse(init.body), rewriting.getStore())
    const { model } = body
    const delay = (next.get(model) ?? 0) - performance.now()
    if (delay > 0) await wait(delay, undefined, { signal: init.signal })
    next.set(model, performance.now() + 12_100)
    return fetch(url, { ...init, body: JSON.stringify(body), redirect: 'error' })
  })
}

async function grade(input, settings) {
  const { request, criteria } = judgeRequest(input, settings.judge)
  const response = await remoteGeneratorFetch(geminiUrl + '/chat/completions', {
    method: 'POST', signal: AbortSignal.timeout(120_000),
    headers: { Authorization: 'Bearer ' + settings.geminiKey, 'Content-Type': 'application/json' },
    body: JSON.stringify(request)
  })
  if (!response.ok) throw new Error('Gemini judge HTTP ' + response.status)
  const result = await response.json().catch(() => { throw new Error('Invalid Gemini response JSON') })
  return geminiDecision(result, criteria)
}

async function indexCorpus(worker, userDataPath, embedder) {
  const collections = new Map()
  for (const [id, files] of documents) {
    const materials = []
    for (const file of files) {
      const { material } = await worker.request('index_material', {
        userDataPath, path: resolve('tests/fixtures/cross-domain', file), model: embedder
      })
      if (material?.status !== 'ready' || !material.id || !material.chunkCount) throw new Error('Failed to index ' + file)
      materials.push(material)
    }
    collections.set(id, materials)
  }
  return collections
}

export function checkedSearch(result, materials) {
  if (result.reason || !result.sources?.length) throw new Error('No evidence retrieved')
  if (result.sources.some(source => !materials.some(m => m.id === source.materialId))) {
    throw new Error('Retrieved evidence outside the selected collection')
  }
  // The app can fall back to keywords when a provider is unavailable. Such a run
  // cannot measure cloud retrieval, even if the keywords happened to match.
  if (!result.latencySpans?.some(span => span.stage === 'Semantic search' && span.outCount > 0)) {
    throw new Error('No semantic hits from the embedding model')
  }
  return result
}

async function answerCase(input, { worker, userDataPath, collections, embedder, generator, topK }) {
  const materials = collections.get(input.collectionId)
  const prepared = await prepareRewrittenStudyChat({
    prompt: input.prompt, messages: input.messages, materials, settings: {}, model: generator,
    modelSettings: { contextLength: 8192, maxLength: 1536, temperature: 0, topP: 1 },
    applicationSettings: { suggestionMode: 'off', followUpSuggestionCount: 0, searchMode: 'hybrid' }
  }, {
    resolve: request => rewriting.run(true, () => resolveRemoteChatQuestion(request)),
    search: async query => checkedSearch(await worker.request('search', {
      userDataPath, query, materials, limit: topK, searchMode: 'hybrid', embeddingModels: [embedder]
    }), materials)
  })
  if (!prepared.request) throw new Error('Question requires clarification')
  const answer = await runRemoteStudyEngine(prepared.request)
  const generation = answer.latencyTrace?.spans.find(span => span.stage === 'Answer generation')
  const finishReason = generation?.details?.finish_reason
  if (finishReason !== 'stop') throw new Error('Provider did not finish the answer')
  if (!answer.sources?.length) throw new Error('No evidence included in the answer request')
  return {
    retrievalQuery: prepared.request.retrievalQuery,
    rewriteMs: prepared.rewriteMs, searchMs: prepared.searchMs, generationMs: generation?.durationMs,
    retrievedSourcesCount: prepared.request.retrievedSources.length,
    answer: { text: answer.text, sources: answer.sources.map(({ documentTitle, locator }) => ({ documentTitle, locator })) }
  }
}

function validate(settings) {
  if (![settings.generator, settings.judge, settings.embedder].every(name => name?.trim())) throw new Error('Model names must be nonempty')
  if (!Number.isFinite(settings.passRate) || !(settings.passRate > 0 && settings.passRate <= 1)) throw new Error('Pass rate must be above 0 and at most 1')
  if (settings.generator.trim().replace(/^models\//, '') === settings.judge.trim().replace(/^models\//, '')) throw new Error('Use a different model for grading')
  if (cases.length !== 6 || new Set(cases.map(c => c.id)).size !== cases.length ||
      cases.some(c => !c.id || !c.question?.trim() || !c.referenceAnswer?.trim() ||
        !Array.isArray(c.criteria) || !c.criteria.length || c.criteria.some(text => !text?.trim()) ||
        !documents.has(c.collectionId) || !Number.isInteger(c.topK) || c.topK < 1)) {
    throw new Error('Invalid cross-domain cases')
  }
  if (controls.some(c => !c.id || !c.question?.trim() || !c.generatedAnswer?.trim() || !c.idealAnswer?.trim() ||
      !c.keyEvidenceQuote?.trim() || !['correct', 'incorrect'].includes(c.expected)) ||
      controls.length !== 5 || !['correct', 'incorrect'].every(label => controls.some(c => c.expected === label)) ||
      new Set(controls.map(c => c.id)).size !== controls.length) throw new Error('Invalid judge controls')
}

export function cloudGate(rows, total, requiredPassRate) {
  const correct = rows.filter(row => row.status === 'completed' && row.decision?.verdict === 'correct' && row.decision.passed).length
  const complete = total > 0 && rows.length === total && rows.every(row => row.status === 'completed' &&
    ['correct', 'incorrect'].includes(row.decision?.verdict))
  const passRate = complete ? correct / total : null
  return { correct, passRate, passed: complete && passRate >= requiredPassRate }
}

export async function evaluateCloud(settings) {
  validate(settings)
  if (!settings.geminiKey?.trim()) throw new Error('GEMINI_API_KEY is required for cloud evaluation')
  installGeminiTransport()
  const { embedder, generator, judge, passRate } = settings
  const report = {
    mode: 'live', createdAt: new Date().toISOString(),
    models: { embedder, generator, judge }, requiredPassRate: passRate,
    total: cases.length, controls: [], cases: [], passed: false
  }
  console.log('Checking five Gemini judge controls')
  for (const control of controls) {
    const { judgment, decision } = await grade(control, settings)
    report.controls.push({ id: control.id, expected: control.expected, ...judgment, verdict: decision.verdict })
  }
  if (report.controls.some(c => c.expected !== c.verdict)) {
    report.error = 'Judge failed calibration. No benchmark answers were generated.'
    return report
  }

  const userDataPath = mkdtempSync(join(tmpdir(), 'tokensmith-cloud-eval-'))
  let worker
  try {
    worker = await startEvaluationWorker('tests/experiments/gemini-worker.py')
    const embeddingModel = model('embedder', embedder, settings.geminiKey)
    console.log('Indexing public PDFs')
    const collections = await indexCorpus(worker, userDataPath, embeddingModel)
    const context = { worker, userDataPath, collections, embedder: embeddingModel,
      generator: model('generator', generator, settings.geminiKey) }
    // Only the prompt and selected collection enter the generator. Reference
    // answers, grading criteria and calibration labels stay on the judge side.
    for (const c of cases) {
      console.log('Evaluating', c.id)
      const family = { id: c.id, collectionId: c.collectionId, turns: [{ ...c, phase: 'initial' }] }
      const [row] = await runReasoningTurns([family], input => answerCase(input, { ...context, topK: c.topK }))
      await reviewLiveAnswer(row, input => grade({ ...input, criteria: row.criteria }, settings))
      report.cases.push(row)
    }
  } finally {
    try { await worker?.close() } finally { rmSync(userDataPath, { recursive: true, force: true }) }
  }
  return { ...report, ...cloudGate(report.cases, report.total, passRate) }
}
