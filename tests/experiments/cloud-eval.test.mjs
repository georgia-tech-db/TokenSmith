import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { test } from 'node:test'
import { checkedSearch, cloudGate, documents, evaluateCloud, geminiChatRequest } from './cloud-eval.mjs'
import { startEvaluationWorker } from './eval-worker.mjs'
import { judgeRequest, scoreRubric } from './gemini-judge.mjs'

const readJson = path => JSON.parse(readFileSync(path, 'utf8'))
const cases = readJson('tests/benchmarks/cross_domain_cases.json')
const controls = readJson('tests/fixtures/buzzdb/regression/judge-controls.json')
const settings = {
  embedder: 'gemini-embedding-2', generator: 'gemini-3.1-flash-lite',
  judge: 'gemini-3.5-flash-lite', passRate: 0.85
}

test('cloud evaluation requires a credential, distinct models and a valid pass rate', async () => {
  await assert.rejects(evaluateCloud(settings), /GEMINI_API_KEY/)
  await assert.rejects(evaluateCloud({ ...settings, geminiKey: '  ' }), /GEMINI_API_KEY/)
  for (const passRate of [NaN, 0, 1.01]) {
    await assert.rejects(evaluateCloud({ ...settings, passRate }), /Pass rate/)
  }
  await assert.rejects(evaluateCloud({ ...settings, judge: ' ' }), /Model names/)
  for (const judge of [settings.generator, 'models/' + settings.generator]) {
    await assert.rejects(evaluateCloud({ ...settings, judge }), /different model/)
  }
})

test('only question rewrites request the app schema and a larger output budget', () => {
  const body = { model: settings.generator, max_tokens: 512 }
  const rewrite = geminiChatRequest(body, true)
  assert.equal(rewrite.max_tokens, 1024)
  assert.equal(rewrite.response_format.type, 'json_schema')
  const { schema, strict } = rewrite.response_format.json_schema
  assert.equal(strict, true)
  assert.deepEqual(schema.required, Object.keys(schema.properties))
  assert.ok(schema.required.includes('query'))
  assert.deepEqual(schema.properties.mode.enum, ['standalone', 'contextual', 'clarify'])
  assert.equal(schema.additionalProperties, false)
  assert.equal(geminiChatRequest(body, false), body)
  const { request } = judgeRequest(controls[0], settings.judge)
  assert.equal(geminiChatRequest(request, false), request)
})

test('all five calibration requests withhold labels and require an explicit decision on every fact', () => {
  assert.equal(controls.length, 5)
  for (const control of controls) {
    const { request, criteria } = judgeRequest(control, settings.judge)
    const data = JSON.parse(request.messages.at(-1).content)
    assert.deepEqual(data, { question: control.question, referenceAnswer: control.idealAnswer,
      candidate: control.generatedAnswer, evidence: control.keyEvidenceQuote, criteria })
    assert.deepEqual(Object.values(criteria), control.requiredFacts.map(f => f.requirement))
    assert.equal(request.model, settings.judge)
    assert.equal(request.response_format.type, 'json_schema')
    const { strict, schema } = request.response_format.json_schema
    assert.equal(strict, true)
    assert.equal(schema.additionalProperties, false)
    assert.deepEqual(schema.required, [...Object.keys(criteria), 'additionalClaims', 'rationale'])
  }
})

test('only complete coverage with no incorrect extra claims passes the rubric', () => {
  const { criteria } = judgeRequest(controls[0], settings.judge)
  for (const [criterion, extra, verdict] of [
    ['satisfied', 'clear', 'correct'], ['missing', 'clear', 'incorrect'],
    ['contradicted', 'clear', 'incorrect'], ['satisfied', 'incorrect', 'incorrect'],
    ['uncertain', 'clear', 'manual_review'], ['satisfied', 'uncertain', 'manual_review']
  ]) {
    const result = { criterion_1: criterion, additionalClaims: extra, rationale: controls[0].keyEvidenceQuote }
    const { decision } = scoreRubric(criteria, result, settings.judge)
    assert.equal(decision.verdict, verdict)
    assert.equal(decision.passed, verdict === 'correct')
  }
  for (const result of [null, {}, { criterion_1: 'satisfied' }]) {
    assert.throws(() => scoreRubric(criteria, result, settings.judge), /invalid Gemini rubric/)
  }
})

test('the 85% gate requires six correct answers and never accepts unresolved or missing cases', () => {
  assert.equal(cases.length, 6)
  const rows = cases.map(() => ({ status: 'completed', decision: { passed: true, verdict: 'correct' } }))
  assert.equal(cloudGate(rows, cases.length, settings.passRate).passed, true)
  const rest = rows.slice(1)
  assert.equal(cloudGate(rest, cases.length, 0.1).passed, false)
  assert.equal(cloudGate(rest, cases.length, 0.1).passRate, null)
  assert.equal(cloudGate([...rest, { status: 'error' }], cases.length, 0.1).passRate, null)
  for (const verdict of ['incorrect', 'manual_review']) {
    const result = [...rest, { status: 'completed', decision: { passed: false, verdict } }]
    assert.equal(cloudGate(result, cases.length, settings.passRate).passed, false)
    assert.equal(cloudGate(result, cases.length, 0.1).passed, verdict === 'incorrect')
  }
})

test('the Gemini worker extracts all public PDFs and an empty index cannot supply evidence', async () => {
  const worker = await startEvaluationWorker('tests/experiments/gemini-worker.py')
  const userDataPath = mkdtempSync(join(tmpdir(), 'tokensmith-cloud-test-'))
  try {
    const files = [...documents.values()].flat()
    assert.equal(files.length, 5)
    for (const file of files) {
      const preview = await worker.request('preview_cleaning', { path: resolve('tests/fixtures/cross-domain', file) })
      assert.ok(preview.document.pageCount > 0, file)
      assert.ok(preview.chunks.length > 0, file)
    }
    const empty = await worker.request('search', {
      userDataPath, query: cases[0].question, materials: [], searchMode: 'hybrid', limit: cases[0].topK
    })
    assert.throws(() => checkedSearch(empty, []), /No evidence/)
  } finally {
    try { await worker.close() } finally { rmSync(userDataPath, { recursive: true, force: true }) }
  }
})
