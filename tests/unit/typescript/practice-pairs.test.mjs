import assert from 'node:assert/strict'
import test from 'node:test'
import { requireTranspiledTs } from './ts-module-loader.mjs'

const { createPracticeClient } = requireTranspiledTs('src/renderer/src/practice-client.ts')
const { practiceQuestionPlan } = requireTranspiledTs('src/shared/practice-question-plan.ts')
const { practiceSourceKey } = requireTranspiledTs('src/shared/practice.ts')
const { gradeTrueFalse, practiceSystemPrompt } = requireTranspiledTs('src/shared/quiz.ts')

const leaf = { materialId: 'buzzdb/1', documentId: 1, chunkId: 'ch09.062',
  excerpt: 'A copy of the midpoint key is sent to the parent. Leaf nodes form a linked list.' }
const internal = { ...leaf, chunkId: 'ch09.070',
  excerpt: 'The middle key is removed from the lower level and pushed exclusively into the parent.' }
const copy = 'The parent receives a copy of the midpoint key.'
const linked = 'Leaf nodes are linked.'
const promoted = 'The middle key is pushed up to the parent and removed from the children.'

function statement(source, question, correctAnswer = true) {
  return { objective: 'B+ tree splits', question, correctAnswer, assumptions: [], explanation: source.excerpt,
    criteria: [{ id: 'c1', description: 'Split behavior', evidence: [{ sourceKey: practiceSourceKey(source), quote: source.excerpt }] }] }
}

function fixture(sources, ...batches) {
  const requests = [], pairs = new Map()
  const session = { id: 's1', title: 'Splits', topic: { title: 'Splits', sources }, modelId: 'gemma',
    documents: [{ materialId: 'buzzdb/1', documentId: 1 }], modelSettings: { maxLength: 2048 }, questions: [] }
  const bridge = { sendChatMessage: async request => {
    requests.push(JSON.parse(request.prompt))
    assert.ok(batches.length, 'unexpected generation')
    return { sources: request.retrievedSources, text: JSON.stringify({ questions: batches.shift() }) }
  } }
  async function next(signal = new AbortController().signal) {
    // PracticeScreen makes a new client per foreground or background request.
    const draws = [.2, .8]
    const client = createPracticeClient(bridge, { id: session.modelId, status: 'ready' }, { application: {} },
      undefined, [], () => draws.shift(), [], pairs)
    const q = await client.question(session, crypto.randomUUID(), signal, cursor => { session.questionSourceCursor = cursor })
    if (q) session.questions.push(q)
    return q
  }
  return { next, session, requests, pairs }
}

test('the first call requests distinct facts and reserves a second key without exposing it', async () => {
  const f = fixture([leaf], [statement(leaf, copy), statement(leaf, 'Leaf nodes are disconnected.', false)])
  const first = await f.next()
  assert.deepEqual(f.requests[0].targetAnswers, [true, false])
  assert.match(practiceSystemPrompt('true_false_question'), /two different facts/)
  assert.equal(first.text, copy)
  assert.equal(JSON.stringify(f.session).includes('Leaf nodes are disconnected.'), false)
  await assert.rejects(f.next(AbortSignal.abort()), { name: 'AbortError' })
  const second = await f.next()
  assert.notEqual(second.id, first.id)
  assert.equal(second.text, 'Leaf nodes are disconnected.')
  assert.equal(second.requestedAnswer, false)
  assert.equal(gradeTrueFalse(second, 'False').correct, true)
  assert.equal(await f.next(), null)
  assert.equal(f.requests.length, 1)
})

test('one fact, a repeated item, a direct negation or an invalid sibling ends the passage without a refill', async () => {
  for (const sibling of [undefined, statement(leaf, 'TRUE/FALSE: leaf nodes are LINKED!'),
    statement(leaf, 'Leaf nodes are not linked.', false), { question: 'Missing key' }]) {
    const f = fixture([leaf], [statement(leaf, linked), ...(sibling ? [sibling] : [])])
    assert.equal((await f.next()).text, linked)
    assert.equal(practiceQuestionPlan(JSON.parse(JSON.stringify(f.session))).totalQuestions, 1)
    assert.equal(await f.next(), null)
    assert.equal(f.requests.length, 1)
  }
})

test('BuzzDB leaf split batch cannot borrow an internal split fact and later ask its inverse', async () => {
  // Gemma cited only ch09.070 in the second item generated for ch09.062.
  const moved = 'When an internal node splits, the middle key is pushed up to the parent and is subsequently removed from the lower-level child nodes.'
  const stays = 'When an internal node splits, the key at the `mid` index remains in the original node after the split.'
  const f = fixture([leaf, internal], [statement(leaf, copy), statement(internal, moved)],
    [statement(internal, stays, false)])
  assert.equal((await f.next()).text, copy)
  assert.equal((await f.next()).text, stays)
  assert.equal(await f.next(), null)
  assert.equal(f.requests.length, 2)
  assert.equal(practiceQuestionPlan(f.session).totalQuestions, 2)
})

test('an earlier reservation blocks a duplicate across passages without discarding the distinct sibling', async () => {
  const f = fixture([leaf, internal], [statement(leaf, copy), statement(leaf, linked)],
    [statement(internal, linked), statement(internal, promoted)])
  await f.next()
  const retained = await f.next()
  assert.deepEqual(f.requests[1].reservedQuestions, ['True/False: ' + linked])
  assert.deepEqual(f.requests[1].previousQuestions, ['True/False: ' + copy])
  assert.equal(retained.text, promoted)
  assert.equal(retained.requestedAnswer, false)
  assert.equal(retained.correctAnswer, true, 'the target never overrides the returned key')
  assert.equal((await f.next()).text, linked)
  assert.equal(await f.next(), null)
  assert.equal(f.requests.length, 2)
})

test('a completely redundant batch reports a repeat without saving or reserving a question', async () => {
  const f = fixture([leaf, internal], [statement(leaf, copy), statement(leaf, linked)],
    [statement(internal, copy), statement(internal, linked)])
  await f.next()
  await assert.rejects(f.next(), /TS-PRACTICE-006/)
  assert.equal(f.session.questions.length, 1)
  assert.equal(f.pairs.size, 1)
})

test('invalid batches cannot consume slots and a valid second item keeps its own requested key', async () => {
  const valid = statement(leaf, linked)
  const f = fixture([leaf], [], [valid, valid, valid], [statement(internal, promoted)], [{}, valid])
  for (let i = 0; i < 3; i++) await assert.rejects(f.next(), /Could not read/)
  assert.equal(f.session.questions.length, 0)
  assert.equal((await f.next()).requestedAnswer, false)
  assert.equal(await f.next(), null)
})

test('resuming another session, model, scope or revision never uses the old pair', async () => {
  for (const change of [
    s => { s.id = 's2' },
    s => { s.modelId = 'other' },
    s => { s.documents.push({ materialId: 'buzzdb/1', documentId: 2 }) },
    s => { s.topic.sources = [{ ...leaf, excerpt: 'Updated book text.' }] }
  ]) {
    const f = fixture([leaf], [statement(leaf, copy), statement(leaf, linked)], [statement(leaf, 'A fresh question.')])
    await f.next()
    change(f.session)
    assert.equal((await f.next()).text, 'A fresh question.')
    assert.deepEqual(f.requests[1].reservedQuestions, [])
    assert.equal(f.requests.length, 2)
  }
})

test('Gemma leaf traversal paraphrases with distinct quotes still repeat the same answer', async () => {
  const a = statement(leaf, 'Traversing a B+ tree by starting at the leftmost leaf and following the `next` pointers guarantees that every leaf node is visited exactly once, and the keys are processed in sorted order.')
  a.explanation = 'The passage explicitly states that navigating to the leftmost leaf and walking the `next` pointers visits every single leaf node and demonstrates the power of this method for processing keys in sorted order. This confirms the claim.'
  const b = statement(leaf, 'If a B+ tree structure is implemented, the only mechanism required to process all keys in sorted order is following the `next` pointers between leaf nodes.')
  b.explanation = 'The passage highlights that walking the `next` pointers from the leftmost leaf is the mechanism that allows processing keys in sorted order. While the structure itself is necessary, the traversal mechanism described relies solely on these pointers to achieve the sorted order.'
  b.criteria[0].evidence[0].quote = 'The sequence set supports sorted traversal.'
  const f = fixture([leaf], [a, b])
  assert.equal((await f.next()).text, a.question)
  assert.equal(await f.next(), null)
  assert.equal(f.requests.length, 1)

  for (const distinct of [{ ...b, explanation: 'The number of page reads depends on the height of the tree.' },
    { ...b, question: b.question.replace('all keys', 'the first 10 keys') }]) {
    const g = fixture([leaf], [a, distinct])
    await g.next()
    assert.equal((await g.next()).text, distinct.question)
  }
})

test('related questions about Clock and LRU can share evidence without being redundant', async () => {
  const clock = { ...leaf, chunkId: 'ch06.049', excerpt: 'Clock avoids list reordering. BuzzDB updates both a list and a map on each touch.' }
  const a = 'The Clock algorithm avoids the overhead of reordering a list on every access.'
  const b = 'In BuzzDB, true LRU modifies both the list and the map for each page access.'
  const f = fixture([clock], [statement(clock, a), statement(clock, b)])
  assert.equal((await f.next()).text, a)
  assert.equal((await f.next()).text, b)
  assert.equal(f.requests.length, 1)
})

test('a speculative pair stays invisible until its parent is committed, even after a late reply', async () => {
  const pairs = new Map()
  const session = { id: 'cancelled', modelId: 'm', documents: [leaf], topic: { title: 'Tree', sources: [leaf] },
    questions: [], modelSettings: { maxLength: 2048 } }
  const controller = new AbortController()
  const client = createPracticeClient({ sendChatMessage: async () => {
    controller.abort()
    return { sources: [leaf], text: JSON.stringify({ questions: [statement(leaf, copy), statement(leaf, linked)] }) }
  } }, { id: 'm', status: 'ready' }, { application: {} }, undefined, [], Math.random, [], pairs)
  await assert.rejects(client.question(session, 'late', controller.signal), { name: 'AbortError' })
  assert.equal(pairs.size, 0)
  assert.equal(session.questions.length, 0)
})
