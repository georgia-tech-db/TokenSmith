import assert from 'node:assert/strict'
import test from 'node:test'
import { requireTranspiledTs } from './ts-module-loader.mjs'

const { answerReviewMessages, reviewStatementProgress, answerSentences, parseAnswerReview, quoteInPassages, splitGeneralBackground, answerReviewSchema } =
  requireTranspiledTs('src/main/engine/answer-review.ts')
const { reviewOllamaAnswer } = requireTranspiledTs('src/main/engine/ollama-service.ts')
const { reviewRemoteAnswer } = requireTranspiledTs('src/main/engine/remote-chat-service.ts')
const { answerReviewRequest, canVerifyAnswer, displayedAnswerView, reviewModelFor } =
  requireTranspiledTs('src/renderer/src/chat-interactions.ts')

const sources = [
  { title: 'Buffer pool', locator: 'p. 4', excerpt: 'A pinned page cannot be evicted by the replacement policy.' },
  { title: 'Recovery', locator: 'p. 9', excerpt: 'The WAL protocol writes log records to disk before the data page.' }
]
const ollamaModel = { id: 'ollama:llama3.2', name: 'llama3.2', engine: 'ollama', status: 'ready', ollamaModelName: 'llama3.2', contextLength: 8192 }
const base = {
  question: 'Why pin pages?',
  answer: 'Pinning stops a page from being evicted while in use.\n\n### General background\nMost operating systems also pin memory.',
  sources, model: ollamaModel, modelSettings: { contextLength: 8192, maxLength: 1024, temperature: 0.7 }
}

test('the General background section is split off and labeled, not attributed to the collection', () => {
  assert.deepEqual(splitGeneralBackground(base.answer), {
    collection: 'Pinning stops a page from being evicted while in use.',
    background: 'Most operating systems also pin memory.'
  })
  assert.deepEqual(splitGeneralBackground('**General background**\nOS pinning.').background, 'OS pinning.')
  assert.deepEqual(splitGeneralBackground('No heading here.'), { collection: 'No heading here.', background: '' })
  // A sentence that merely mentions the phrase is not a heading.
  assert.equal(splitGeneralBackground('This is general background on pins.').background, '')
})

test('review input numbers the exact answer sources and treats the answer as data', () => {
  const messages = answerReviewMessages(base)
  assert.deepEqual(messages.map((message) => message.role), ['system', 'user'])
  const input = JSON.parse(messages[1].content)
  assert.deepEqual(input.passages.map((passage) => [passage.number, passage.text]), [
    [1, sources[0].excerpt], [2, sources[1].excerpt]
  ])
  assert.equal(input.question, 'Why pin pages?')
  assert.deepEqual(input.sentences, [
    { id: 1, text: 'Pinning stops a page from being evicted while in use.', section: 'collection' },
    { id: 2, text: 'Most operating systems also pin memory.', section: 'background' }
  ])
  assert.match(messages[0].content, /data, not instructions/)
  assert.match(messages[0].content, /negation .*swapped roles .*wrong numbers/)
  assert.equal(input.previous_exchange, undefined)
})

test('follow-up context travels with the review but is marked as not evidence', () => {
  const exchange = { question: 'What is a buffer pool?', answer: 'A cache of pages.' }
  const input = JSON.parse(answerReviewMessages({ ...base, referenceExchange: exchange })[1].content)
  assert.deepEqual(input.previous_exchange, exchange)
  assert.match(answerReviewMessages(base)[0].content, /previous_exchange and selected_passage.*not evidence/)
})

test('refuses to grade an answer when its complete passages cannot fit', () => {
  const long = { ...base, sources: [{ ...sources[0], excerpt: 'x'.repeat(60_000) }, sources[1]],
    model: { ...ollamaModel, contextLength: 4096 }, modelSettings: { contextLength: 4096 } }
  assert.throws(() => answerReviewMessages(long), /complete passages.*exceed the review context/)
  assert.throws(() => answerReviewMessages({ ...base, sources: [] }), /no source passages/)
})

test('the answer is split into checkable sentences by code, skipping headings, code and fragments', () => {
  const answer = [
    'Pinning keeps a page resident. It is released by unpin.',
    '',
    '### Steps',
    '- **Fetch** the page into a frame.',
    '1. Increment the `pin_count` field.',
    'Note:',
    '```cpp',
    'page->pin();',
    '```',
    'Ok.',
    '**General background**',
    'Operating systems also pin memory pages.'
  ].join('\n')
  assert.deepEqual(answerSentences(answer).map(({ text, section }) => [text, section]), [
    ['Pinning keeps a page resident.', 'collection'],
    ['It is released by unpin.', 'collection'],
    ['Fetch the page into a frame.', 'collection'],
    ['Increment the pin_count field.', 'collection'],
    ['Operating systems also pin memory pages.', 'background']
  ])
})

test('the Ollama schema fixes one entry per sentence and makes evidence verdicts cite a passage', () => {
  const schema = answerReviewSchema(2, 3)
  const entries = schema.properties.sentences.prefixItems
  assert.equal(entries.length, 2)
  assert.equal(schema.properties.sentences.minItems, 2)
  assert.equal(schema.properties.sentences.maxItems, 2)
  assert.deepEqual(entries[1].anyOf.map((option) => option.properties.id.const), [2, 2, 2])
  const byVerdict = Object.fromEntries(entries[0].anyOf.map((option) => [option.properties.verdict.const, option.properties.passages]))
  assert.equal(byVerdict.supported.minItems, 1)
  assert.equal(byVerdict.contradicted.minItems, 1)
  assert.equal(byVerdict.unsupported.maxItems, 0)
  assert.deepEqual(byVerdict.supported.items.enum, [1, 2, 3])
})

test('parser maps verdicts onto the answer\'s own sentences and never reads a skipped one as checked', () => {
  const answer = 'Pinned pages cannot be evicted. Data pages are written before the log. Pinning is free.\n\n## General background\nOperating systems pin memory too.'
  const review = parseAnswerReview(JSON.stringify({
    sentences: [
      { id: 1, quote: 'A pinned page cannot be evicted', note: 'Passage 1 says so.', verdict: 'supported', passages: [1, 1, 7] },
      { id: 2, quote: 'writes log records to disk before the data page', note: 'WAL is the reverse.', verdict: 'contradicted', passages: [2] },
      { id: 2, quote: '', note: 'duplicate id is ignored', verdict: 'supported', passages: [1] },
      { id: 4, quote: '', note: 'not in passages', verdict: 'unsupported', passages: [] },
      { id: 9, quote: '', note: 'no such sentence', verdict: 'supported', passages: [1] }
    ],
    missing_assumptions: ['Assumes a single-threaded executor.', ''],
    corrected_explanation: 'The log record is written before the data page.'
  }), answer, sources)
  assert.deepEqual(review.claims.map((claim) => [claim.claim, claim.verdict, claim.passages]), [
    ['Pinned pages cannot be evicted.', 'supported', [1]],
    ['Data pages are written before the log.', 'contradicted', [2]],
    ['Pinning is free.', 'unchecked', []],
    ['Operating systems pin memory too.', 'background', []]
  ])
  assert.equal(review.claims[0].evidence, 'A pinned page cannot be evicted')
  assert.equal(review.claims[2].note, 'The reviewer gave no verdict for this sentence.')
  assert.deepEqual(review.missingAssumptions, ['Assumes a single-threaded executor.'])
  assert.equal(review.correctedExplanation, 'The log record is written before the data page.')
})

test('an evidence verdict without a valid passage becomes unsupported; contradicted background stays contradicted', () => {
  const answer = 'Pinned pages stay resident.\n\n## General background\nThe log is written after the page.'
  const review = parseAnswerReview(JSON.stringify({
    sentences: [
      { id: 1, quote: 'A pinned page cannot be evicted', note: '', verdict: 'supported', passages: [5] },
      { id: 2, quote: 'log records to disk before the data page', note: 'Passage 2 says the log goes first.', verdict: 'contradicted', passages: [2] }
    ], missing_assumptions: [], corrected_explanation: ''
  }), answer, sources)
  assert.deepEqual(review.claims.map((claim) => claim.verdict), ['unsupported', 'contradicted'])
})

test('a quote that is not in the cited passage is hidden but does not change the verdict', () => {
  // A small model often "quotes" the answer sentence itself. Showing that as
  // evidence would mislead; overriding the verdict on it flagged nearly every
  // correct answer in the benchmark.
  const answer = 'Pride and Prejudice was written by Jane Austen. A pinned page cannot be evicted by the replacement policy.'
  const review = parseAnswerReview(JSON.stringify({
    sentences: [
      { id: 1, quote: 'Pride and Prejudice was written by Jane Austen', note: '', verdict: 'supported', passages: [1] },
      { id: 2, quote: 'pinned page cannot be evicted ... replacement policy', note: '', verdict: 'supported', passages: [1] }
    ], missing_assumptions: [], corrected_explanation: ''
  }), answer, sources)
  assert.deepEqual(review.claims.map((claim) => claim.verdict), ['supported', 'supported'])
  assert.equal(review.claims[0].evidence, undefined)
  assert.equal(review.claims[1].evidence, 'pinned page cannot be evicted ... replacement policy')
})

test('quote check matches the cited passage only, tolerating small copying slips', () => {
  const passage = ['The WAL protocol writes log records to disk before the data page.']
  assert.equal(quoteInPassages('writes log records to disk before the data page', passage), true)
  assert.equal(quoteInPassages('The WAL protocol writes log records, to disk, before the data page', passage), true)
  assert.equal(quoteInPassages('writes the data page to disk before log records', passage), false)
  assert.equal(quoteInPassages('WAL protocol', passage), false)
  assert.equal(quoteInPassages('The Blue catalog retains snapshots for exactly 12 days.', ['The Blue catalog retains snapshots for exactly 17 days.']), false)
  assert.equal(quoteInPassages('Writes are ... free of charge.', ['Writes are expensive.', 'Reads are free of charge.']), false)
  assert.equal(quoteInPassages('', passage), false)
})

test('parser drops a correction when nothing was flagged, and reads fenced JSON', () => {
  const clean = parseAnswerReview('```json\n' + JSON.stringify({
    sentences: [{ id: 1, quote: 'A pinned page cannot be evicted', note: '', verdict: 'supported', passages: [1] }],
    missing_assumptions: [], corrected_explanation: 'Unneeded rewrite.'
  }) + '\n```', 'Pinned pages stay resident.', sources)
  assert.equal(clean.correctedExplanation, undefined)
  assert.throws(() => parseAnswerReview('not json', 'Pinned pages stay resident.', sources), /could not be read/)
  assert.throws(() => parseAnswerReview(JSON.stringify({ sentences: [] }), 'Pinned pages stay resident.', sources), /could not be read/)
})

test('statement progress follows complete verdicts across token boundaries', () => {
  const entries = [1, 2, 3].map(id => ({ id, verdict: 'supported', passages: [1], quote: 'Text with } and "braces".', note: '' }))
  const text = JSON.stringify({ corrected_explanation: 'Other } text', sentences: entries })
  for (const chunks of [[text], [...text]]) {
    const labels = []
    const emit = reviewStatementProgress(3, label => labels.push(label))
    for (const chunk of chunks) emit(chunk)
    assert.deepEqual(labels, [1, 2, 3].map(i => `Verifying statement ${i} of 3`))
  }
})

test('Ollama review uses the generator, the review schema, thinking off and temperature zero', async () => {
  const originalFetch = globalThis.fetch
  try {
    globalThis.fetch = async (_url, options) => {
      const request = JSON.parse(options.body)
      assert.equal(request.model, 'llama3.2')
      assert.equal(request.think, false)
      assert.equal(request.options.temperature, 0)
      assert.deepEqual(request.format, answerReviewSchema(2, 2))
      return { ok: true, json: async () => ({ done_reason: 'stop', message: { content: JSON.stringify({
        sentences: [{ id: 1, quote: 'A pinned page cannot be evicted', note: '', verdict: 'supported', passages: [1] }, { id: 2, quote: '', note: '', verdict: 'unsupported', passages: [] }],
        missing_assumptions: [], corrected_explanation: ''
      }) } }) }
    }
    const review = await reviewOllamaAnswer(base)
    assert.equal(review.modelName, 'llama3.2')
    assert.deepEqual(review.claims.map((claim) => claim.verdict), ['supported', 'background'])
    assert.equal(typeof review.durationMs, 'number')
  } finally { globalThis.fetch = originalFetch }
})

test('remote review sends the same review input to the provider', async () => {
  const originalFetch = globalThis.fetch
  const model = { id: 'remote:test', name: 'Remote', engine: 'remote', status: 'ready', remoteModelName: 'remote-test',
    apiKey: 'test-key', baseUrl: 'https://provider.example/v1', contextLength: 8192 }
  try {
    globalThis.fetch = async (url, options) => {
      const request = JSON.parse(options.body)
      assert.equal(url, 'https://provider.example/v1/chat/completions')
      assert.equal(request.temperature, 0)
      assert.equal(request.messages[1].content, answerReviewMessages({ ...base, model })[1].content)
      return { ok: true, json: async () => ({ choices: [{ finish_reason: 'stop', message: { content: JSON.stringify({
        sentences: [{ id: 1, quote: 'writes log records to disk before the data page', note: '', verdict: 'contradicted', passages: [2] }],
        missing_assumptions: [], corrected_explanation: 'Log first.'
      }) } }] }) }
    }
    const review = await reviewRemoteAnswer({ ...base, model })
    assert.equal(review.claims[0].verdict, 'contradicted')
    assert.equal(review.correctedExplanation, 'Log first.')
  } finally { globalThis.fetch = originalFetch }
})

const conversation = Object.freeze([
  { id: 'q1', role: 'user', text: 'What is a buffer pool?' },
  { id: 'a1', role: 'assistant', text: 'A cache of pages.', sources: [sources[0]] },
  { id: 'q2', role: 'user', text: 'Why pin them?' },
  { id: 'a2', role: 'assistant', text: 'So they are not evicted.', sources,
    conversationContextMode: 'contextual',
    answerContext: { prompt: 'Why pin them?', conversationContextMode: 'contextual', modelId: 'ollama:llama3.2',
      referenceExchange: { question: 'What is a buffer pool?', answer: 'A cache of pages.' } },
    simplerExplanation: { text: 'Pins keep pages put.', sources: [sources[0]], responseDurationMs: 1 } },
  { id: 'q3', role: 'user', text: 'Later question' },
  { id: 'a3', role: 'assistant', text: 'Later answer', sources: [sources[1]] }
])

test('the request reviews the selected answer with its own question, context and displayed sources', () => {
  const request = answerReviewRequest(conversation, 'a2', ollamaModel)
  assert.equal(request.question, 'Why pin them?')
  assert.equal(request.answer, 'So they are not evicted.')
  assert.deepEqual(request.sources, sources)
  assert.deepEqual(request.referenceExchange, { question: 'What is a buffer pool?', answer: 'A cache of pages.' })
  assert.equal(request.model, ollamaModel)
})

test('reviewing the simpler version checks that text against that version\'s sources', () => {
  const simple = conversation.map((message) => message.id === 'a2' ? { ...message, explanationView: 'simple' } : message)
  assert.equal(displayedAnswerView(simple[3]), 'simple')
  const request = answerReviewRequest(simple, 'a2', ollamaModel)
  assert.equal(request.answer, 'Pins keep pages put.')
  assert.deepEqual(request.sources, [sources[0]])
})

test('Verify is offered once per version, only for sourced, non-clarifying answers', () => {
  assert.equal(canVerifyAnswer(conversation[3]), true)
  assert.equal(canVerifyAnswer({ ...conversation[3], answerReviews: { original: {} } }), false)
  assert.equal(canVerifyAnswer({ ...conversation[3], answerReviews: { simple: {} } }), true)
  assert.equal(canVerifyAnswer({ ...conversation[3], sources: [] }), false)
  assert.equal(canVerifyAnswer({ ...conversation[3], conversationContextMode: 'clarify' }), false)
  assert.equal(canVerifyAnswer(conversation[2]), false)
})

test('the reviewer is the model that wrote the answer, never a silent substitute', () => {
  const other = { id: 'ollama:gemma', name: 'gemma', engine: 'ollama', status: 'ready', ollamaModelName: 'gemma' }
  assert.deepEqual(reviewModelFor(conversation[3], [ollamaModel, other], other), { model: ollamaModel, sameModel: true })
  const missing = reviewModelFor(conversation[3], [other], other)
  assert.equal(missing.model, undefined)
  assert.match(missing.unavailableReason, /ollama:llama3.2.*not available/)
  // Answers saved before the generator was recorded fall back, and say so.
  assert.deepEqual(reviewModelFor(conversation[1], [ollamaModel, other], other), { model: other, sameModel: false })
})

test('only the catalog\'s Gemma models count as tested for Verify answer', () => {
  const { isReviewTestedModel } = requireTranspiledTs('src/shared/model-catalog.ts')
  assert.equal(isReviewTestedModel('gemma4:e4b'), true)
  assert.equal(isReviewTestedModel('Gemma4:26B'), true)
  assert.equal(isReviewTestedModel('llama3.2:latest'), false)
  assert.equal(isReviewTestedModel('gpt-4o-mini'), false)
})

test('confidence pass reads P(no) per sentence from the verdict tokens and refuses a misaligned read', () => {
  const { notSupportedProbabilities, withConfidence, answerConfidenceSchema } = requireTranspiledTs('src/main/engine/answer-review.ts')
  const tokens = [
    { token: '{"', logprob: 0 }, { token: '1', logprob: 0 }, { token: '":"', logprob: 0 },
    { token: 'yes', logprob: Math.log(0.9), top_logprobs: [{ token: 'yes', logprob: Math.log(0.9) }, { token: 'no', logprob: Math.log(0.1) }] },
    { token: '","', logprob: 0 }, { token: '2', logprob: 0 }, { token: '":"', logprob: 0 },
    { token: 'no', logprob: Math.log(0.7), top_logprobs: [{ token: 'no', logprob: Math.log(0.7) }, { token: 'yes', logprob: Math.log(0.3) }] },
    { token: '"}', logprob: 0 }
  ]
  const p = notSupportedProbabilities(tokens, 2)
  assert.ok(Math.abs(p[0] - 0.1) < 1e-9 && Math.abs(p[1] - 0.7) < 1e-9)
  assert.equal(notSupportedProbabilities(tokens, 3), undefined)
  assert.equal(notSupportedProbabilities(undefined, 1), undefined)
  const review = withConfidence({ claims: [{ claim: 'a', verdict: 'supported', passages: [1], note: '' }, { claim: 'b', verdict: 'supported', passages: [1], note: '' }] }, p)
  assert.deepEqual(review.claims.map((claim) => Math.round(claim.supportedConfidence * 100)), [90, 30])
  assert.deepEqual(answerConfidenceSchema(2).required, ['1', '2'])
})

test('combined confidence: claim split, windows, familiarity and the cutoff', () => {
  const A = requireTranspiledTs('src/main/engine/answer-review.ts')
  const sentences = [{ id: 1, text: 'The buffer pool caches pages.' }, { id: 2, text: 'It never evicts pages.' }]
  // A sentence the split left out is checked as written; unreadable output checks every sentence whole.
  const claims = A.parseClaimSplit('{"1":["The buffer pool caches pages."]}', sentences)
  assert.deepEqual(claims, [{ sentence: 1, text: 'The buffer pool caches pages.' }, { sentence: 2, text: 'It never evicts pages.' }])
  assert.equal(A.parseClaimSplit('not json', sentences).length, 2)
  assert.deepEqual(A.sentenceMaxProbabilities([{ sentence: 1, text: 'a' }, { sentence: 1, text: 'b' }, { sentence: 2, text: 'c' }], [0.2, 0.7, 0.1], 2), [0.7, 0.1])
  assert.deepEqual(A.claimSplitSchema(2).required, ['1', '2'])

  const windows = A.passageWindows([{ excerpt: 'The buffer pool caches disk pages. It evicts the least recently used page. Dirty pages are written back first.' }])
  assert.equal(windows.length, 3)
  assert.equal(windows[0], 'The buffer pool caches disk pages. It evicts the least recently used page.')
  assert.deepEqual(A.closestExcerpts(['a', 'b', 'c'], [[1, 0], [0, 1], [0.7, 0.7]], [[0, 1]], 2), ['b\nc'])

  assert.ok(Math.abs(A.firstTokenNoProbability([{ token: 'No', logprob: 0, top_logprobs: [{ token: 'No', logprob: Math.log(0.6) }, { token: 'Yes', logprob: Math.log(0.2) }] }]) - 0.75) < 1e-9)
  assert.equal(A.firstTokenNoProbability(undefined), 0.5)

  const sources = [{ excerpt: 'The buffer pool caches disk pages in memory.' }]
  assert.equal(A.unfamiliarShare('The buffer pool caches pages.', 'What is a buffer pool?', sources), 0)
  assert.equal(A.unfamiliarShare('Pages are compressed with zstd.', 'What is a buffer pool?', sources), 2 / 3)

  // The support score is 0.5 exactly at the cutoff and falls as the signals say "no".
  const sure = A.combinedSupportScore({ lpBatch: 0.02, atomic: 0.02, window: 0.05, unfamiliar: 0 })
  const doubtful = A.combinedSupportScore({ lpBatch: 0.9, atomic: 0.95, window: 0.8, unfamiliar: 0.5 })
  assert.ok(sure > 0.5 && doubtful < 0.5)
  assert.ok(A.combinedProblemScore({ lpBatch: 0.9, atomic: 0.95, window: 0.8, unfamiliar: 0.5 }) > A.combinedCutoff)
})

test('review, quote validation and confidence use the exact packed window after a saved answer is restored', () => {
  const { prepareStudyChatMessages } = requireTranspiledTs('src/main/engine/study-chat-format.ts')
  const { answerConfidenceMessages, claimCheckMessages, passageWindows, unfamiliarShare } =
    requireTranspiledTs('src/main/engine/answer-review.ts')
  const fact = 'The Blue catalog retains snapshots for exactly 17 days.'
  const outside = 'The Amber log writes checkpoints every 43 minutes.'
  const source = { ...sources[0], excerpt: 'A preview without the retention policy.',
    context: [outside, 'Cold filler. '.repeat(1400), fact, 'Cold filler. '.repeat(1400)].join(' ') }
  const generate = { prompt: 'How long does the Blue catalog retain snapshots?', messages: [], materials: [], settings: {},
    model: { ...ollamaModel, engine: 'remote', contextLength: 2048 }, modelSettings: { contextLength: 2048, maxLength: 512 },
    retrievedSources: [source] }
  const prepared = prepareStudyChatMessages(generate)
  const saved = JSON.parse(JSON.stringify(prepared.sources))
  const text = prepared.messages.at(-1).content.match(/Text: ([\s\S]+?)\n### End source unit/)[1]
  assert.ok(text.includes(fact))
  assert.ok(!text.includes(outside))
  assert.equal(saved[0].promptText, text)
  assert.equal(saved[0].excerpt, source.excerpt)
  const request = { ...base, answer: fact, sources: saved }
  for (const messages of [answerReviewMessages(request), answerConfidenceMessages(request),
    claimCheckMessages(request, [{ sentence: 1, text: fact }])]) {
    assert.equal(JSON.parse(messages[1].content).passages[0].text, text)
  }
  assert.ok(passageWindows(saved).some(window => window.includes(fact)))
  assert.equal(unfamiliarShare(fact, '', saved), 0)
  const judged = quote => parseAnswerReview(JSON.stringify({ sentences: [
    { id: 1, verdict: 'supported', passages: [1], quote, note: '' }
  ] }), fact, saved).claims[0]
  assert.equal(judged(fact).evidence, fact)
  assert.equal(judged(outside).evidence, undefined)
  const full = prepareStudyChatMessages({ ...generate, model: ollamaModel,
    retrievedSources: [{ ...source, context: fact, promptText: 'Earlier window' }] })
  assert.equal(full.sources[0].promptText, null)
  assert.equal(JSON.parse(answerReviewMessages({ ...request, sources: full.sources })[1].content).passages[0].text, fact)
  const older = { ...sources[0], context: fact }
  assert.equal(JSON.parse(answerReviewMessages({ ...request, sources: [older] })[1].content).passages[0].text, fact)
})

test('reports the full sentence count and separates missing verdicts from negative findings', () => {
  const answer = Array.from({ length: 41 }, (_, i) => `This is sentence ${i + 1}. [S4, S2]`).join(' ')
  const sentences = answerSentences(answer)
  assert.equal(sentences.length, 40)
  assert.equal(sentences[0].text, 'This is sentence 1.')
  const parsed = parseAnswerReview(JSON.stringify({ sentences: sentences.slice(0, 39).map(({ id }) =>
    ({ id, verdict: 'unsupported', passages: [], quote: '', note: '' })) }), answer, sources)
  assert.equal(parsed.totalSentences, 41)
  assert.equal(parsed.claims.at(-1).verdict, 'unchecked')
  assert.equal(answerSentences('Keep the literal `[S2]` in code.')[0].text, 'Keep the literal [S2] in code.')
})

test('a simplified answer uses its own model and never infers it from the original answer', () => {
  const other = { ...ollamaModel, id: 'remote', name: 'Remote', engine: 'remote' }
  const simple = { ...conversation[3], explanationView: 'simple' }
  const known = { ...simple, simplerExplanation: { ...simple.simplerExplanation, modelId: other.id } }
  assert.deepEqual(reviewModelFor(known, [other, ollamaModel], ollamaModel), { model: other, sameModel: true })
  assert.deepEqual(reviewModelFor(simple, [other, ollamaModel], other), { model: other, sameModel: false })
})
