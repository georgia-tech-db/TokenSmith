import { createHash } from 'node:crypto'
import { spawn } from 'node:child_process'
import { cpSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { createInterface } from 'node:readline'
import { requireTranspiledTs } from '../unit/typescript/ts-module-loader.mjs'

import { loadGradedProfile, judgeAnswer, reviewLiveAnswer, liveRegressionGate } from './buzzdb-answer-grading.mjs'
import { corruptRecency } from '../experiments/buzzdb-regression-policy.mjs'

const casesPath = 'tests/benchmarks/buzzdb_reasoning_cases.json'

// Flat regression cases reuse the live runner without manufacturing follow-ups.
export function loadLiveCases(path) {
  return JSON.parse(readFileSync(path, 'utf8')).map(definition => definition.turns ? definition : {
    id: definition.id,
    collectionId: definition.collectionId,
    evidenceGroups: definition.evidenceGroups,
    turns: [{ phase: 'initial', question: definition.question,
      referenceAnswer: definition.referenceAnswer, criteria: definition.criteria }]
  })
}

export function liveBenchmarkOptions(env = process.env) {
  const modelName = (env.TOKENSMITH_BENCHMARK_MODEL ?? 'gemma4:e4b').trim()
  if (!modelName) throw new Error('TOKENSMITH_BENCHMARK_MODEL must name an installed Ollama model.')
  const rawSeed = env.TOKENSMITH_BENCHMARK_SEED
  const reasoningMode = env.TOKENSMITH_BENCHMARK_REASONING ?? 'off'
  if (!['auto', 'off', 'on'].includes(reasoningMode)) throw new Error('TOKENSMITH_BENCHMARK_REASONING must be auto, off, or on.')
  const seed = rawSeed === undefined ? undefined : Number(rawSeed)
  if (seed !== undefined && (!rawSeed.trim() || !Number.isSafeInteger(seed) || seed < 0 || seed > 2147483647)) {
    throw new Error('TOKENSMITH_BENCHMARK_SEED must be an integer between 0 and 2147483647.')
  }
  return { modelName, seed, reasoningMode, casesFile: env.TOKENSMITH_BENCHMARK_CASES_PATH || casesPath,
    sourceRoot: resolve(env.TOKENSMITH_BENCHMARK_APP_SOURCE_ROOT || '.') }
}

export function seededBenchmarkFetch(args, seed) {
  if (seed === undefined || !String(args[0]).endsWith('/api/chat') || !args[1]?.body) return args
  const body = JSON.parse(args[1].body)
  return [args[0], { ...args[1], body: JSON.stringify({ ...body, options: { ...body.options, seed } }) }]
}

// Only questions and actual preceding answers cross this boundary. Rubrics are
// attached to results afterwards, never to the generator request.
export async function runReasoningTurns(families, run, onResult = async () => {}) {
  const results = []
  for (const family of families) {
    const history = []
    let blockedBy
    for (const turn of family.turns) {
      const row = {
        id: `${family.id}.${turn.phase}`, question: turn.question,
        referenceAnswer: turn.referenceAnswer, criteria: turn.criteria,
        evidenceGroups: family.evidenceGroups, condition: family.condition, phase: turn.phase,
        requiredFacts: turn.requiredFacts, keyEvidenceQuote: turn.keyEvidenceQuote,
        priorUserQuestions: history.filter(m => m.role === 'user').map(m => m.text),
        referenceExchange: history.length ? { question: history.at(-2).text, answer: history.at(-1).text } : undefined
      }
      if (blockedBy) {
        row.error = `Not run: preceding turn ${blockedBy} failed. No reference answer was substituted.`
        row.status = 'blocked'
      } else {
        try {
          Object.assign(row, await run({ prompt: turn.question, messages: structuredClone(history),
            ...(family.collectionId ? { collectionId: family.collectionId } : {}) }, { condition: family.condition }))
          if (row.error || !row.answer?.text?.trim()) throw new Error(row.error || 'No complete answer was returned.')
          row.status = 'completed'
          history.push({ role: 'user', text: turn.question }, { role: 'assistant', text: row.answer.text })
        } catch (error) {
          row.error = error.message
          row.status = 'error'
          blockedBy = row.id
        }
      }
      row.passed = row.status === 'completed'
      row.failures = row.error ? [row.error] : []
      row.reviewStatus = 'ungraded'
      results.push(row)
      await onResult(row, results)
    }
  }
  return results
}

export function startRetrievalWorker() {
  const child = spawn(process.env.TOKENSMITH_BENCHMARK_PYTHON ?? 'python3',
    ['-m', 'tests.benchmarks.buzzdb_live_worker'], {
      cwd: process.cwd(), stdio: ['pipe', 'pipe', 'inherit'],
      env: { ...process.env, TOKENSMITH_RUN_EMBEDDING_BENCHMARK: '1' }
    })
  const pending = new Map()
  let sequence = 0
  let dead = false
  let readyResolve, readyReject
  const ready = new Promise((resolve, reject) => { readyResolve = resolve; readyReject = reject })
  const fail = error => {
    dead = true
    readyReject(error)
    for (const item of pending.values()) { clearTimeout(item.timer); item.reject(error) }
    pending.clear()
  }
  const startupTimer = setTimeout(() => { fail(new Error('Hybrid worker startup timed out.')); child.kill() }, 120_000)
  const lines = createInterface({ input: child.stdout })
  lines.on('line', line => {
    let message
    try { message = JSON.parse(line) } catch { fail(new Error(`Invalid hybrid worker output: ${line}`)); child.kill(); return }
    if (message.ready) { clearTimeout(startupTimer); readyResolve(message); return }
    const item = pending.get(message.id)
    if (!item) return
    pending.delete(message.id)
    clearTimeout(item.timer)
    message.ok ? item.resolve(message.result) : item.reject(new Error(message.error))
  })
  child.on('error', fail)
  child.stdin.on('error', fail)
  const closed = new Promise(resolve => child.on('close', code => {
    clearTimeout(startupTimer)
    lines.close()
    fail(new Error(`Hybrid worker exited (${code}).`))
    resolve()
  }))
  return {
    ready,
    call(payload) {
      if (dead) return Promise.reject(new Error('Hybrid worker is not running.'))
      const id = ++sequence
      return new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          pending.delete(id)
          reject(new Error('Hybrid worker request timed out.'))
          child.kill()
        }, 120_000)
        pending.set(id, { resolve, reject, timer })
        child.stdin.write(`${JSON.stringify({ ...payload, id })}\n`)
      })
    },
    async close() {
      clearTimeout(startupTimer)
      child.stdin.end()
      const timer = setTimeout(() => child.kill(), 5000)
      await closed
      clearTimeout(timer)
    }
  }
}

export function packedEvidenceFromCalls(calls, sources) {
  const final = calls.findLast(call => call.request?.messages && !call.request.format && call.request.options?.num_predict !== 1)
  if (!final) return []
  const prompt = final.request.messages.filter(message => message.role === 'user').map(message => message.content).join('\n')
  // Count complete source units in the actual final request. Clipped legacy
  // passages remain in the raw request, but do not count as fully preserved.
  const sourceRegion = prompt.split('### Context:')[1]?.split('\n\nQuestion:')[0] ?? ''
  return sources.filter(source => sourceRegion.includes(`Text: ${(source.context || source.excerpt).trim()}\n### End source unit`))
}

export function formatReasoningAnswers(suite) {
  const lines = [
    '# BuzzDB Live Reasoning Answers', '',
    suite.reviewStatus === 'graded'
      ? `Model: ${suite.model}. ${suite.passed}/${suite.total} answers accepted by the local judge. Regression gate: ${suite.gate ? (suite.gate.passed ? 'PASS' : 'FAIL') : 'pending'}. Calibration controls: ${suite.controls?.filter(c => c.decision.verdict === c.expected).length ?? 0}/${suite.controls?.length ?? 0}.`
      : `Model: ${suite.model}. Seed: ${suite.seed ?? 'runtime default'}. ${suite.passed}/${suite.total} completed answers. **Not an answer-accuracy score.**`,
    'Real Nomic hybrid retrieval, production rewriting/packing/generation, and each chain\'s own new answers.',
    'Fixed diagnostic follow-ups, not adaptive student questions. Reference answers and criteria were withheld from the model.',
    'Suggestions disabled to measure the answer path. Timings include preflight; no retries replace failed answers.', '',
    ...suite.cases.flatMap(item => [
      `## ${item.id}`, '', `**Question:** ${item.question}`, '',
      `**Status:** ${item.status}. **Time:** ${((item.totalMs ?? 0) / 1000).toFixed(1)}s. **Review:** ${item.reviewStatus}.`, '',
      '**Actual answer:**', '', item.answer?.text || item.error || '(no answer)', '',
      '**Reference answer (not generated):**', '', item.referenceAnswer, '',
      ...(item.decision ? [`**Judge:** ${item.decision.verdict}. ${item.judgment?.rationale ?? item.failures.join(' ')}`, ''] : []),
      '**Review criteria:**', ...(item.criteria ?? []).map(criterion => `- ${criterion}`), '',
      `**Retrieved evidence:** ${item.retrievalEvidenceFailures?.length ? item.retrievalEvidenceFailures.join('; ') : item.retrievalEvidenceFailures ? 'All required groups found.' : 'Not evaluated.'}`, '',
      `**Packed evidence:** ${item.packedEvidenceFailures?.length ? item.packedEvidenceFailures.join('; ') : item.packedEvidenceFailures ? 'All required groups preserved.' : 'Not evaluated.'}`, '',
      '**Complete source units identified in the final model request:**',
      ...(item.packedEvidence ?? []).map(source => `- ${source.chunkIds.join(', ')}: ${source.section}`), ''
    ])
  ]
  return lines.join('\n')
}

export async function runBuzzdbReasoningBenchmark({ graded = false } = {}) {
  let { modelName, seed, reasoningMode, casesFile, sourceRoot } = liveBenchmarkOptions(graded ? {} : process.env)
  let grading
  let families
  const baseUrl = (process.env.TOKENSMITH_BENCHMARK_OLLAMA_URL || 'http://127.0.0.1:11434').replace(/\/$/, '')
  if (!['localhost', '127.0.0.1', '[::1]'].includes(new URL(baseUrl).hostname)) throw new Error('Live answer evaluation requires local Ollama.')
  if (graded && baseUrl !== 'http://127.0.0.1:11434') throw new Error('The pinned graded profile uses http://127.0.0.1:11434.')
  const tags = await fetch(`${baseUrl}/api/tags`, { signal: AbortSignal.timeout(15_000) }).then(response => {
    if (!response.ok) throw new Error(`Ollama model listing: HTTP ${response.status}`)
    return response.json()
  })
  if (graded) {
    const version = await fetch(`${baseUrl}/api/version`, { signal: AbortSignal.timeout(15_000), redirect: 'error' }).then(r => { if (!r.ok) throw new Error('Cannot read local runtime version.'); return r.json() })
    grading = loadGradedProfile(tags.models, version.version)
    families = grading.families
    modelName = grading.profile.models.generator.name
    casesFile = 'tests/fixtures/buzzdb/regression/suite.json'
  } else families = loadLiveCases(casesFile)
  const installed = tags.models.find(model => model.name === modelName)
  if (!installed) throw new Error(`Install ${modelName} before running --live. No downloads are performed by this benchmark.`)
  const directory = resolve(process.env.TOKENSMITH_BENCHMARK_LIVE_DIR ?? `tmp/buzzdb-reasoning-${new Date().toISOString().replaceAll(':', '-')}`)
  mkdirSync(dirname(directory), { recursive: true })
  mkdirSync(directory, { recursive: false })
  const snapshot = resolve(directory, 'app')
  cpSync(resolve(sourceRoot, 'src'), resolve(snapshot, 'src'), { recursive: true })
  const { prepareRewrittenStudyChat } = requireTranspiledTs(resolve(snapshot, 'src/shared/study-chat-pipeline.ts'))
  const { resolveOllamaChatQuestion, runOllamaStudyEngine } = requireTranspiledTs(resolve(snapshot, 'src/main/engine/ollama-service.ts'))
  const { modelAwareRetrievalLimit } = requireTranspiledTs(resolve(snapshot, 'src/shared/retrieval-budget.ts'))
  const model = { id: 'benchmark-generator', name: modelName, ollamaModelName: modelName,
    engine: 'ollama', source: 'ollama', role: 'generator', status: 'ready', ollamaBaseUrl: baseUrl, contextLength: 8192 }
  const modelSettings = { contextLength: 8192, maxLength: 1536, temperature: 0.7, topP: 0.4,
    topK: 40, minP: 0, repeatPenalty: 1.18, reasoningMode, systemMessage: '' }
  if (graded) Object.assign(modelSettings, { contextLength: grading.profile.settings.contextLength, maxLength: grading.profile.settings.answerTokens, temperature: 0, topP: 1, topK: undefined, minP: undefined, repeatPenalty: undefined, thinking: false })
  const applicationSettings = { suggestionMode: 'off', searchMode: 'hybrid', explanationDepthEnabled: false, embeddingGpuEnabled: true }
  const base = { model, modelSettings, applicationSettings, materials: [{ id: '1', status: 'ready', isActive: true }],
    settings: { maxSources: 4, application: applicationSettings, modelDefaults: modelSettings, modelSettingsById: {} } }
  const limit = graded ? grading.profile.settings.searchLimit : modelAwareRetrievalLimit(base.settings.maxSources, model, modelSettings)
  const files = [casesFile, 'tests/fixtures/buzzdb/buzzdb-book.tokensmith.md',
    'tests/benchmarks/buzzdb_reasoning.mjs', 'tests/benchmarks/buzzdb_live_worker.py',
    'tests/benchmarks/buzzdb-answer-grading.mjs', 'tests/experiments/local-eval-judge.mjs',
    'tests/experiments/buzzdb-regression-policy.mjs', 'tests/fixtures/buzzdb/regression/judge-controls.json',
    'src/main/engine/ollama-service.ts', 'src/main/engine/study-chat-format.ts',
    'src/main/engine/question-rewrite.ts', 'src/shared/reasoning.ts',
    'src/shared/study-chat-pipeline.ts', 'src/shared/retrieval-budget.ts',
    'python_engine/tokensmith_engine.py', 'python_engine/tokensmith_store.py']
  const suite = { name: 'reasoning_answers', label: graded ? 'live graded answers and calibration' : 'live reasoning answers (execution only; ungraded)',
    unit: graded ? 'accepted answers' : 'completed answers', model: modelName, modelDigest: installed.digest, modelMetadata: installed,
    settings: modelSettings, seed, retrievalLimit: limit, reviewStatus: graded ? 'graded' : 'ungraded', controls: [], completed: false, judgeProfile: grading?.profile, sourceSnapshot: snapshot,
    sourceHashes: Object.fromEntries(files.map(path => [path, createHash('sha256')
      .update(readFileSync(path.startsWith('src/') ? resolve(snapshot, path) : path)).digest('hex')])),
    createdAt: new Date().toISOString(), outputDirectory: directory, passed: 0,
    total: families.reduce((count, family) => count + family.turns.length, 0), cases: [] }
  const save = () => {
    writeFileSync(`${directory}/results.json`, `${JSON.stringify(suite, null, 2)}\n`)
    writeFileSync(`${directory}/answers.md`, formatReasoningAnswers(suite))
    if (graded) writeFileSync(`${directory}/summary.txt`, [
      suite.gate ? (suite.gate.passed ? 'PASS: no new regression' : 'FAIL: regression or calibration problem') : 'RUNNING',
      ...(suite.gate?.failures ?? []),
      `Known baseline failures: ${suite.gate?.knownFailures.join(', ') || 'none'}`,
      `Improvements: ${suite.gate?.improvements.join(', ') || 'none'}`,
      ...suite.controls.map(c => `Control ${c.id}: ${c.decision.verdict} (expected ${c.expected})`),
      ...suite.cases.map(c => `${c.id}: ${c.decision?.verdict ?? c.status} — ${c.judgment?.rationale ?? c.failures.join(' ')}`),
      'The regression gate allows documented baseline failures. It is not an all-answers-correct score.',
      'Full answers, grading traces, model/settings/source identities: results.json'
    ].join('\n') + '\n')
  }
  save()
  try {
    if (graded) for (const control of grading.controls) {
      console.log(`Calibration: ${control.id}`)
      suite.controls.push({ ...control, ...await judgeAnswer(control, grading.profile) }); save()
    }
  } catch (error) {
    suite.error = error.message
    suite.gate = liveRegressionGate(grading, suite)
    save()
    throw error
  }
  const worker = startRetrievalWorker()
  const originalFetch = globalThis.fetch
  let calls = []
  let stage
  globalThis.fetch = async (...args) => {
    const started = performance.now()
    args = seededBenchmarkFetch(args, seed)
    const request = args[1]?.body ? JSON.parse(args[1].body) : undefined
    const call = { stage, url: String(args[0]), request }
    calls.push(call)
    try {
      const response = await originalFetch(...args)
      call.response = await response.clone().json()
      call.httpStatus = response.status
      return response
    } catch (error) { call.error = error.message; throw error }
    finally { call.ms = performance.now() - started }
  }
  const evidence = sources => sources.map(source => ({
    chunkIds: source.sourceChunkIds ?? [source.tokensmithChunkId ?? source.chunkId],
    section: source.sectionHeader ?? '', context: source.context || source.excerpt
  }))
  try {
    suite.embeddingCache = (await worker.ready).cache
    await runReasoningTurns(families, async (input, metadata) => {
      calls = []
      const started = performance.now()
      const detail = {}
      try {
        stage = 'rewrite'
        const collectionId = input.collectionId ?? '1'
        const prepared = await prepareRewrittenStudyChat({ ...base, ...input,
          materials: [{ id: collectionId, status: 'ready', isActive: true,
            collectionTitle: collectionId === '1' ? 'BuzzDBBook' : undefined }] }, {
          resolve: resolveOllamaChatQuestion,
          search: async query => {
            stage = 'retrieval'
            const result = await worker.call({ command: 'search', query, limit, collectionId })
            detail.changedSources = 0
            if (metadata.condition === 'retrieval-front-back-swapped') {
              detail.originalRetrieval = structuredClone(result)
              result.sources = result.sources.map(source => {
                const modified = { ...source, context: corruptRecency(source.context), excerpt: corruptRecency(source.excerpt) }
                if (modified.context !== source.context || modified.excerpt !== source.excerpt) detail.changedSources++
                return modified
              })
            }
            detail.retrieval = result
            return { sources: result.sources, retrievalChildren: result.latencySpans }
          }
        })
        Object.assign(detail, prepared)
        if (!prepared.request) throw new Error(`Clarification instead of answer: ${prepared.resolution.clarification}`)
        stage = 'generation'
        const generationStart = performance.now()
        try { detail.answer = await runOllamaStudyEngine(prepared.request) }
        finally { detail.generationMs = performance.now() - generationStart }
      } catch (error) { detail.error = error.message }
      return { ...detail, calls, totalMs: performance.now() - started }
    }, async (row, results) => {
      const sources = row.retrieval?.sources ?? []
      row.evidenceLabel = 'Retrieved evidence (real hybrid search)'
      row.evidence = evidence(sources)
      row.packedEvidence = evidence(packedEvidenceFromCalls(row.calls ?? [], sources))
      if (row.retrieval && row.evidenceGroups?.length) {
        const check = items => worker.call({ command: 'validate', case: { evidenceGroups: row.evidenceGroups },
          chunkIds: items.flatMap(source => source.chunkIds), context: items.map(source => source.context).join('\n') })
        row.retrievalEvidenceFailures = await check(row.evidence)
        row.packedEvidenceFailures = await check(row.packedEvidence)
      }
      if (graded) await reviewLiveAnswer(row, input => judgeAnswer(input, grading.profile, originalFetch))
      suite.cases = results
      suite.passed = results.filter(item => item.passed).length
      save()
      console.log(`${row.id}: ${row.status}, ${((row.totalMs ?? 0) / 1000).toFixed(1)}s; ${row.decision?.verdict ?? 'answer ungraded'}`)
    })
    suite.completed = true
    if (graded) suite.gate = liveRegressionGate(grading, suite)
    return suite
  } catch (error) {
    suite.error = error.message
    if (graded) suite.gate = liveRegressionGate(grading, suite)
    throw error
  } finally {
    globalThis.fetch = originalFetch
    await worker.close()
    save()
    console.log(`Live answer report: ${directory}/answers.md`)
  }
}
