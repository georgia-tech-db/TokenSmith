import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { loadVerifyCases, runVerifyBenchmark, runVerifySuite, verifyRequest } from '../../benchmarks/verify_answer_benchmark.mjs'
import { benchmarkPassed, formatBenchmarkSummary } from '../../benchmarks/test_buzzdb_retrieval.mjs'
import { loadReal } from '../../benchmarks/verify_experiments/lib.mjs'
import { requireTranspiledTs } from './ts-module-loader.mjs'

const { answerReviewMessages } = requireTranspiledTs('src/main/engine/answer-review.ts')

test('Verify has complete, unique examples that fit the production review prompt', () => {
  const cases = loadVerifyCases()
  assert.equal(new Set(cases.map(item => item.caseId)).size, 35)
  assert.equal(loadVerifyCases('dev').length, 23)
  assert.equal(loadVerifyCases('heldout').length, 12)
  const counts = {}
  for (const item of cases) {
    assert.equal(new Set(item.answers.map(answer => answer.kind)).size, item.answers.length)
    for (const answer of item.answers) {
      counts[answer.kind] = (counts[answer.kind] ?? 0) + 1
      assert.ok(['answer', 'abstain', 'not-supported'].includes(answer.expect))
      assert.equal(answer.expect === 'answer', ['reference', 'paraphrase'].includes(answer.kind))
      const request = verifyRequest(item, answer, 'gemma4:e4b')
      if (answer.kind === 'unanswerable') {
        assert.ok(answer.question)
        assert.equal(request.question, answer.question)
      }
      assert.ok(request.sources.every(p => p.excerpt && p.locator))
      assert.doesNotThrow(() => answerReviewMessages(request))
    }
  }
  assert.deepEqual(counts, { reference: 35, paraphrase: 35, negation: 35, numeric: 8,
    fabricated: 35, mixed: 35, role_swap: 12, unanswerable: 35 })
})

test('Verify experiment labels resolve to the original passages and sentences', () => {
  const cases = new Map(loadVerifyCases().map(item => [item.caseId, item]))
  const rows = loadReal('all')
  assert.equal(rows.length, 105)
  assert.equal(new Set(rows.map(row => row.id)).size, 105)
  for (const row of rows) {
    assert.equal(row.split, cases.get(row.caseId).split)
    assert.ok(row.passages.length && row.passages.every(p => p?.text))
    assert.ok(['correct', 'partly_wrong', 'wrong'].includes(row.label))
    for (const label of row.wrongSentences) {
      assert.ok(row.sentences.some(sentence => sentence.id === label.id), row.id)
    }
  }
})

function options(t) {
  const dir = mkdtempSync(join(tmpdir(), 'verify-benchmark-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  return { modelName: 'test', outPath: join(dir, 'report.json'), limit: 1, split: 'dev', log() {} }
}

test('Verify scores each answer once using the warnings visible in the app', async t => {
  const claims = [
    [{ verdict: 'supported', supportedConfidence: 0.5 }],
    [{ verdict: 'supported', supportedConfidence: 0.1 }],
    [{ verdict: 'contradicted' }, { verdict: 'unsupported' }],
    [{ verdict: 'unsupported' }],
    [{ verdict: 'supported' }, { verdict: 'supported', supportedConfidence: 0.2 }],
    [{ verdict: 'background', supportedConfidence: 0.1 }]
  ]
  const report = await runVerifyBenchmark({ ...options(t), reviewAnswer: async () => {
    const next = claims.shift()
    return { claims: next, totalSentences: next.length }
  } })
  assert.equal(report.summary.correct, 2)
  assert.equal(report.summary.wronglyFlagged, 1)
  assert.equal(report.summary.wrong, 4)
  assert.equal(report.summary.caught, 3)
  assert.deepEqual(report.results[1].groups, ['mixed'])
  assert.equal(report.summary.errors, 0)
})

test('Verify excludes failed or partial reviews, retries them and rejects incompatible reports', async t => {
  const config = options(t)
  const ok = { claims: [{ verdict: 'supported' }], totalSentences: 1 }
  let calls = 0
  const first = await runVerifyBenchmark({ ...config, reviewAnswer: async () => {
    calls++
    if (calls === 1) throw new Error('model offline')
    if (calls === 2) return { claims: [{ verdict: 'unchecked' }], totalSentences: 1 }
    if (calls === 3) return { ...ok, totalSentences: 2 }
    return ok
  } })
  assert.equal(first.summary.errors, 3)
  assert.equal(first.summary.correct, 0)
  assert.equal(first.summary.wrong, 3)
  calls = 0
  const resumed = await runVerifyBenchmark({ ...config, reviewAnswer: async () => { calls++; return ok } })
  assert.equal(calls, 3)
  assert.equal(resumed.summary.scored, 6)
  assert.equal(resumed.summary.errors, 0)
  assert.deepEqual(JSON.parse(readFileSync(config.outPath, 'utf8')), resumed)
  await assert.rejects(runVerifyBenchmark({ ...config, modelName: 'other' }), /Incompatible/)
  await assert.rejects(runVerifyBenchmark({ ...config, split: 'heldout' }), /Incompatible/)
  await assert.rejects(runVerifyBenchmark({ ...config, limit: 2 }), /Incompatible/)
  assert.throws(() => loadVerifyCases('typo'), /VERIFY_SPLIT/)
  for (const n of ['0', '-1', '1.5', 'abc']) assert.throws(() => loadVerifyCases('dev', n), /VERIFY_CASES/)
})

test('combined Verify reports preserve original evidence and separate authored and AI labels', async () => {
  const rows = loadReal('all')
  const requests = []
  const config = { env: {}, log() {}, reviewAnswer: async request => {
    requests.push(request)
    return { claims: [{ verdict: 'unsupported' }], totalSentences: 1 }
  } }
  const generated = await runVerifySuite('generated', config)
  assert.equal(generated.total, 105)
  assert.equal(generated.summary.caught, 36)
  assert.equal(generated.summary.wronglyFlagged, 69)
  for (const request of requests) {
    const row = rows.find(r => r.answer === request.answer && r.question === request.question)
    assert.deepEqual(request.sources.map(p => p.locator), row.passageIds)
    assert.ok(!('label' in request))
    assert.doesNotThrow(() => answerReviewMessages(request))
  }
  const authored = await runVerifySuite('authored', config)
  assert.equal(authored.total, 230)
  assert.equal(authored.summary.caught, 160)
  assert.equal(authored.summary.wronglyFlagged, 70)
  const suites = [generated, authored]
  assert.ok(benchmarkPassed(suites))
  const summary = formatBenchmarkSummary(suites)
  assert.match(summary, /AI-labeled.*caught 36\/36, correct wrongly flagged 69\/69/)
  assert.match(summary, /authored.*caught 160\/160, correct wrongly flagged 70\/70/)
  assert.match(summary, /105\/105 reviews completed/)
  assert.doesNotMatch(summary, /Embedder:|100\.0%/)
})

test('Verify fails the combined run if the reviewer cannot score a selected answer', async () => {
  const suite = await runVerifySuite('generated', {
    env: { VERIFY_SPLIT: 'heldout', VERIFY_CASES: '1' }, log() {},
    reviewAnswer: async () => { throw new Error('model unavailable') }
  })
  assert.equal(suite.total, 3)
  assert.equal(suite.summary.scored, 0)
  assert.equal(benchmarkPassed([suite]), false)
  assert.match(formatBenchmarkSummary([suite]), /caught n\/a, correct wrongly flagged n\/a, errors 3/)
})
