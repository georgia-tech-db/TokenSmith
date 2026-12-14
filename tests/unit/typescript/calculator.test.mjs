import assert from 'node:assert/strict'
import test from 'node:test'
import { requireTranspiledTs } from './ts-module-loader.mjs'

const { evaluateCalculatorPlan, calculateForAnswer } = requireTranspiledTs('src/main/engine/calculator.ts')
const { parseQuestionRewrite } = requireTranspiledTs('src/main/engine/question-rewrite.ts')
const { prepareRewrittenStudyChat } = requireTranspiledTs('src/shared/study-chat-pipeline.ts')
const step = (op, ...args) => ({ label: op, op, args })
const plan = (...steps) => JSON.stringify({ decision: 'calculate', steps })
const values = (...steps) => evaluateCalculatorPlan(plan(...steps)).data
  .split('\n').slice(1).map(line => JSON.parse(line).result)

test('decimal calculations can chain results and keep whole records on a page', () => {
  assert.deepEqual(values(step('add', '37473223', '88035523', '27607897'), step('multiply', 'r1', '37')), ['153116643', '5665315791'])
  assert.deepEqual(values(step('add', '0.1', '0.2'), step('multiply', 'r1', '10')), ['0.3', '3'])
  assert.deepEqual(values(step('subtract', '8192', '96'), step('divide', 'r1', '183'),
    step('floor', 'r2'), step('divide', '98765', 'r3'), step('ceil', 'r4')).filter((_, i) => i % 2 === 0),
  ['8096', '44', '2245'])
  assert.deepEqual(values(step('multiply', '12,613', '2,971'), step('add', 'R1', '1')), ['37473223', '37473224'])
  assert.deepEqual(values(step('power', '2', '10'), step('log', 'r1', '2'), step('sqrt', '81'),
    step('mod', '17', '5'), step('abs', '-3.4'), step('round', 'r5')), ['1024', '10', '9', '2', '3.4', '3'])
})

test('calculator validates operations, arity, dependency order, numeric bounds and missing inputs', () => {
  for (const invalid of [step('toString'), step('add', '1'), step('floor', 'r1'), step('ceil', '1 + 2'),
    step('divide', '1', '0'), step('sqrt', '-1'), step('power', '9', '1001'), step('floor', 3), step('abs', '12,34'),
    step('multiply', '1e999', '1e999'), step('add', '2'.repeat(51), '1')]) {
    assert.throws(() => evaluateCalculatorPlan(plan(invalid)))
  }
  for (const value of [null, {}, { steps: Array(25).fill(step('abs', '1')), clarification: '' },
    { steps: [], clarification: '' }, { steps: [step('abs', '1')], missingInputQuestion: 'Which page?' }]) {
    assert.throws(() => evaluateCalculatorPlan(JSON.stringify(value)))
  }
  const ask = JSON.stringify({ decision: 'missing_input', steps: [], missingInputQuestion: 'What is the page size?' })
  assert.equal(evaluateCalculatorPlan(ask).clarification, 'What is the page size?')
})

test('one correction is allowed for an invalid plan and provider failures propagate', async () => {
  const messages = [{ role: 'system', content: 'Plan the numeric work.' }, { role: 'user', content: 'Calculate 42/2' }]
  const calls = []
  const fixed = await calculateForAnswer(messages, async input => {
    calls.push(input)
    return calls.length === 1 ? 'invalid JSON' : plan(step('divide', '42', '2'))
  })
  assert.match(fixed.data, /"result":"21"/)
  assert.match(calls[1][0].content, /Return valid JSON/)
  let attempts = 0
  await assert.rejects(calculateForAnswer(messages, async () => { attempts++; return plan(step('add', 'bad', '1')) }), /decimal number/)
  assert.equal(attempts, 2)
  await assert.rejects(calculateForAnswer(messages, async () => { throw Error('Canceled') }), /Canceled/)
})

test('standalone and contextual calculator routing are independent of reasoning and library selection', async () => {
  const messages = [{ role: 'user', text: 'There are 40 records.' }, { role: 'assistant', text: 'Understood.' }]
  for (const mode of ['standalone', 'contextual']) {
    for (const calculator of [true, false]) {
      const resolution = { mode, query: 'records', clarification: '', reasoning: !calculator, calculator }
      const route = await prepareRewrittenStudyChat({ messages, prompt: 'How many if doubled?' },
        { resolve: async () => parseQuestionRewrite(JSON.stringify(resolution), '') })
      assert.equal(route.request.calculator, calculator)
      assert.equal(route.request.reasoning, !calculator)
      assert.equal(Boolean(route.request.referenceExchange), mode === 'contextual')
      assert.deepEqual(route.latencySpans.map(s => s.stage), ['Question understanding'])
    }
  }
  assert.throws(() => parseQuestionRewrite(JSON.stringify({ mode: 'clarify', query: '', clarification: 'Which?',
    reasoning: false, calculator: true }), ''))
})
