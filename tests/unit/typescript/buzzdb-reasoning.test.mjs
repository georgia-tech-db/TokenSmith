import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { formatReasoningAnswers, liveBenchmarkOptions, loadLiveCases, packedEvidenceFromCalls, runReasoningTurns, seededBenchmarkFetch } from '../../benchmarks/buzzdb_reasoning.mjs'
import { formatBenchmarkSummary } from '../../benchmarks/test_buzzdb_retrieval.mjs'
import { buzzdbChunk } from '../../helpers/buzzdb-fixture.mjs'

const families = JSON.parse(readFileSync('tests/benchmarks/buzzdb_reasoning_cases.json', 'utf8'))

test('student language benchmark covers ten distinct first questions against the original book', async () => {
  const cases = loadLiveCases('tests/benchmarks/buzzdb_student_language_cases.json')
  assert.equal(cases.length, 10)
  assert.equal(new Set(cases.map(item => item.id.split('.')[0])).size, 10)
  assert.ok(cases.some(item => item.id === 'page_capacity.casual_f'))
  for (const item of cases) {
    assert.equal(item.turns.length, 1)
    assert.ok(item.evidenceGroups.length)
    for (const group of item.evidenceGroups) {
      assert.ok(group.chunkIds.length)
      group.chunkIds.forEach(id => buzzdbChunk(id))
    }
  }
  const rows = await runReasoningTurns(cases, async request => {
    assert.deepEqual(Object.keys(request).sort(), ['messages', 'prompt'])
    assert.deepEqual(request.messages, [])
    return { answer: { text: request.prompt } }
  })
  assert.deepEqual(rows.map(row => row.answer?.text), cases.map(item => item.turns[0].question))
})

test('cross-domain live questions retain collection scope without leaking reference answers', async () => {
  const cases = loadLiveCases('tests/benchmarks/cross_domain_cases.json')
  const inputs = []
  await runReasoningTurns(cases, async request => {
    inputs.push(request)
    assert.deepEqual(Object.keys(request).sort(), ['collectionId', 'messages', 'prompt'])
    assert.deepEqual(request.messages, [])
    return { answer: { text: 'Generated response' } }
  })
  assert.deepEqual(inputs.map(input => input.collectionId), ['2', '2', '3', '3', '4', '4'])
  assert.deepEqual(inputs.map(input => input.prompt), cases.map(item => item.turns[0].question))
})

test('five regression cases reuse the live runner without reference cleanup or manufactured history', async () => {
  const definitions = JSON.parse(readFileSync('tests/benchmarks/buzzdb_regression_cases.json', 'utf8'))
  const cases = loadLiveCases('tests/benchmarks/buzzdb_regression_cases.json')
  assert.equal(cases.length, 5)
  const inputs = []
  const results = await runReasoningTurns(cases, async request => {
    inputs.push(request)
    assert.deepEqual(Object.keys(request).sort(), ['messages', 'prompt'])
    assert.deepEqual(request.messages, [])
    return { answer: { text: 'Actual test response' } }
  })
  assert.deepEqual(inputs.map(input => input.prompt), definitions.map(item => item.question))
  assert.ok(results.every(row => row.reviewStatus === 'ungraded'))
  assert.deepEqual(loadLiveCases('tests/benchmarks/buzzdb_reasoning_cases.json'), families)
  for (const family of cases) {
    assert.equal(family.turns.length, 1)
    assert.ok(family.turns[0].criteria.length)
    for (const group of family.evidenceGroups) for (const id of group.chunkIds) buzzdbChunk(id)
  }
})

test('live model and seed are explicit without changing the default or accepting invalid seeds', () => {
  assert.equal(liveBenchmarkOptions({}).modelName, 'gemma4:e4b')
  assert.equal(liveBenchmarkOptions({}).seed, undefined)
  assert.equal(liveBenchmarkOptions({}).reasoningMode, 'off')
  assert.equal(liveBenchmarkOptions({ TOKENSMITH_BENCHMARK_REASONING: 'auto' }).reasoningMode, 'auto')
  assert.throws(() => liveBenchmarkOptions({ TOKENSMITH_BENCHMARK_REASONING: 'sometimes' }), /REASONING/)
  assert.equal(liveBenchmarkOptions({ TOKENSMITH_BENCHMARK_MODEL: 'gemma4:26b', TOKENSMITH_BENCHMARK_SEED: '19' }).modelName, 'gemma4:26b')
  assert.equal(liveBenchmarkOptions({ TOKENSMITH_BENCHMARK_SEED: '0' }).seed, 0)
  for (const seed of ['', ' ', 'abc', '-1', '1.5', '2147483648']) {
    assert.throws(() => liveBenchmarkOptions({ TOKENSMITH_BENCHMARK_SEED: seed }), /SEED/)
  }
  assert.throws(() => liveBenchmarkOptions({ TOKENSMITH_BENCHMARK_MODEL: ' ' }), /MODEL/)
})

test('paired seeds apply to actual chat requests, not embedding requests or production settings', () => {
  const args = ['http://localhost:11434/api/chat', { body: JSON.stringify({ options: { temperature: 0.7 }, messages: [] }) }]
  const seeded = seededBenchmarkFetch(args, 19)
  assert.deepEqual(JSON.parse(seeded[1].body).options, { temperature: 0.7, seed: 19 })
  assert.equal(JSON.parse(args[1].body).options.seed, undefined)
  assert.equal(seededBenchmarkFetch(args, undefined), args)
  const embed = ['http://localhost:11434/api/embed', args[1]]
  assert.equal(seededBenchmarkFetch(embed, 19), embed)
})

test('six reasoning families have source-backed rubrics for all eighteen turns', () => {
  assert.equal(families.length, 6)
  assert.equal(new Set(families.map(family => family.id)).size, 6)
  for (const family of families) {
    assert.deepEqual(family.turns.map(turn => turn.phase), ['initial', 'followup', 'transfer'])
    assert.ok(family.evidenceGroups.length)
    for (const group of family.evidenceGroups) {
      assert.ok(group.chunkIds.length)
      for (const id of group.chunkIds) buzzdbChunk(id)
    }
    for (const turn of family.turns) {
      assert.ok(turn.question.trim())
      assert.ok(turn.referenceAnswer.trim())
      assert.equal(turn.criteria.length, 4)
    }
  }
})

test('new diagnostic chains have distinct questions, valid passages, and evaluator-only criteria', () => {
  const variants = JSON.parse(readFileSync('tests/benchmarks/buzzdb_reasoning_variants.json', 'utf8'))
  assert.equal(variants.length, 3)
  const originalQuestions = new Set(families.flatMap(family => family.turns.map(turn => turn.question)))
  for (const family of variants) {
    assert.deepEqual(family.turns.map(turn => turn.phase), ['initial', 'followup'])
    for (const group of family.evidenceGroups) for (const id of group.chunkIds) buzzdbChunk(id)
    for (const turn of family.turns) {
      assert.ok(!originalQuestions.has(turn.question))
      assert.ok(turn.referenceAnswer.trim())
      assert.equal(turn.criteria.length, 4)
    }
  }
})

test('live conversations carry their own answers and never expose evaluator fields', async () => {
  const inputs = []
  const results = await runReasoningTurns(families.slice(0, 2), async request => {
    inputs.push(request)
    assert.deepEqual(Object.keys(request).sort(), ['messages', 'prompt'])
    assert.ok(!JSON.stringify(request).includes('referenceAnswer'))
    return { answer: { text: `Actual response ${inputs.length}` } }
  })
  assert.equal(results.length, 6)
  assert.deepEqual(inputs[0].messages, [])
  assert.equal(inputs[1].messages.at(-1).text, 'Actual response 1')
  assert.equal(inputs[2].messages.at(-1).text, 'Actual response 2')
  assert.deepEqual(inputs[3].messages, [], 'New family starts with no old conversation')
  assert.equal(results[1].referenceExchange.answer, 'Actual response 1')
  assert.ok(results.every(row => row.passed && row.reviewStatus === 'ungraded'))
})

test('a failed turn is not retried or replaced by a reference answer', async () => {
  let calls = 0
  const results = await runReasoningTurns(families.slice(0, 2), async () => {
    calls += 1
    if (calls === 1) return { error: 'Output limit', calls: [{ response: { message: { content: 'Incomplete' } } }] }
    return { answer: { text: 'Actual answer' } }
  })
  assert.equal(calls, 4)
  assert.deepEqual(results.map(row => row.status), ['error', 'blocked', 'blocked', 'completed', 'completed', 'completed'])
  assert.equal(results[0].calls[0].response.message.content, 'Incomplete')
  assert.equal(results[1].answer, undefined)
})

test('packed evidence is taken from the final API request, not candidate or history text', () => {
  const sources = [{ context: 'included code' }, { context: 'removed code' }]
  const messages = [{ role: 'user', content: '### Previous exchange\nremoved code\n### Context:\n### Source unit\nText: included code\n### End source unit\n\nQuestion: Q?' }]
  const calls = [
    { request: { messages: [{ role: 'user', content: 'Text: removed code\n### End source unit' }], options: { num_predict: 1 } } },
    { request: { messages, options: { num_predict: 1536 } } }
  ]
  assert.deepEqual(packedEvidenceFromCalls(calls, sources), [sources[0]])
  assert.deepEqual(packedEvidenceFromCalls(calls.slice(0, 1), sources), [])
})

test('reports distinguish completion and retrieved evidence from answer correctness', async () => {
  const rows = await runReasoningTurns(families.slice(0, 1), async () => ({ answer: { text: 'An actual response.' } }))
  const suite = { name: 'reasoning_answers', label: 'Live reasoning execution', model: 'gemma4:e4b',
    passed: 3, total: 3, cases: rows }
  const report = formatReasoningAnswers(suite)
  assert.match(report, /Not an answer-accuracy score/)
  assert.match(report, /Actual answer/)
  assert.match(report, /Reference answer \(not generated\)/)
  assert.match(report, /ungraded/)
  const summary = formatBenchmarkSummary([suite])
  assert.match(summary, /Actual model answer \(ungraded\)/)
  assert.match(summary, /Prior answer \(live conversation\)/)
  assert.doesNotMatch(summary, /Prior answer \(fixture\)/)
  assert.match(summary, /COMPLETED \(ungraded\)/)
  assert.doesNotMatch(summary, /\| PASS \|/)
})

test('grading a live turn does not replace its answer or leak the rubric into follow-ups', async () => {
  const { reviewLiveAnswer } = await import('../../benchmarks/buzzdb-answer-grading.mjs')
  const seen = [], judged = []
  const fixture = [{ id: 'synthetic', turns: [
    { phase: 'first', question: 'How many cells?', referenceAnswer: 'Two cells.', requiredFacts: [{ requirement: 'Count', referenceQuote: 'Two cells.' }], keyEvidenceQuote: 'Two cells.', criteria: ['Count'] },
    { phase: 'next', question: 'Why?', referenceAnswer: 'Required voltage.', criteria: ['Voltage'] }
  ] }]
  const rows = await runReasoningTurns(fixture, async input => {
    seen.push(input)
    assert.deepEqual(Object.keys(input).sort(), ['messages', 'prompt'])
    return { answer: { text: 'Actual generated reply' } }
  }, async row => reviewLiveAnswer(row, async input => {
    judged.push(input)
    return { judgment: { rationale: 'Synthetic rejection' }, decision: { verdict: 'incorrect', passed: false, score: 0 } }
  }))
  assert.equal(seen[1].messages[1].text, 'Actual generated reply')
  assert.equal(judged[0].idealAnswer, 'Two cells.')
  assert.deepEqual(judged[1].priorUserQuestions, ['How many cells?'])
  assert.ok(rows.every(r => r.status === 'completed' && !r.passed && r.reviewStatus === 'graded'))
})

test('unresolved grading cannot count a completed answer as correct', async () => {
  const { reviewLiveAnswer } = await import('../../benchmarks/buzzdb-answer-grading.mjs')
  const row = { status: 'completed', answer: { text: 'Actual answer' }, passed: true }
  await reviewLiveAnswer(row, async () => { throw new Error('Judge unavailable') })
  assert.equal(row.passed, false)
  assert.equal(row.decision.verdict, 'manual_review')
  assert.match(row.failures[0], /Judge unavailable/)
})

test('the benchmark exit gate includes calibration and allows documented baseline failures', async () => {
  const { benchmarkPassed } = await import('../../benchmarks/test_buzzdb_retrieval.mjs')
  assert.equal(benchmarkPassed([{ passed: 6, total: 6, gate: { passed: false } }]), false)
  assert.equal(benchmarkPassed([{ passed: 2, total: 6, gate: { passed: true } }]), true)
  assert.equal(benchmarkPassed([{ passed: 2, total: 2 }, { passed: 0, total: 1 }]), false)
})

test('graded reports show verdicts and calibration rather than execution-only success', async () => {
  const suite = { name: 'reasoning_answers', label: 'graded answers', model: 'local', passed: 0, total: 1,
    reviewStatus: 'graded', gate: { passed: false, failures: ['Calibration failure'], knownFailures: [] },
    controls: [{ expected: 'incorrect', decision: { verdict: 'correct' } }],
    cases: [{ id: 'sample', question: 'Q', status: 'completed', reviewStatus: 'graded', passed: false,
      answer: { text: 'A' }, referenceAnswer: 'B', criteria: [], failures: ['Wrong'],
      decision: { verdict: 'incorrect' }, judgment: { rationale: 'Wrong' } }] }
  assert.match(formatReasoningAnswers(suite), /Regression gate: FAIL/)
  assert.match(formatReasoningAnswers(suite), /Calibration controls: 0\/1/)
  const summary = formatBenchmarkSummary([suite])
  assert.match(summary, /Actual model answer \(graded\)/)
  assert.match(summary, /INCORRECT/)
  assert.doesNotMatch(summary, /COMPLETED \(ungraded\)/)
})

test('the graded profile pins the runtime as well as models and resets fault history', async () => {
  const { loadGradedProfile } = await import('../../benchmarks/buzzdb-answer-grading.mjs')
  const profile = JSON.parse(readFileSync('tests/fixtures/buzzdb/regression/suite.json'))
  assert.throws(() => loadGradedProfile(Object.values(profile.models), 'wrong-version'), /requires Ollama/)
  const grading = loadGradedProfile(Object.values(profile.models), profile.ollamaVersion)
  const inputs = []
  await runReasoningTurns(grading.families, async input => { inputs.push(input); return { answer: { text: 'Synthetic answer' } } })
  assert.equal(inputs.length, 6)
  assert.deepEqual(inputs[0].messages, [])
  assert.deepEqual(inputs[3].messages, [])
  assert.equal(inputs[4].messages[1].text, 'Synthetic answer')
})
