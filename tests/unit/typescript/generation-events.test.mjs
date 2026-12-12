import assert from 'node:assert/strict'
import test from 'node:test'
import { requireTranspiledTs } from './ts-module-loader.mjs'
const { runOllamaStudyEngine } = requireTranspiledTs('src/main/engine/ollama-service.ts')
const { runRemoteStudyEngine } = requireTranspiledTs('src/main/engine/remote-chat-service.ts')
const sources = [{ title: 'Book', locator: 'Page 1', excerpt: 'Atomicity is all or nothing.' }]
const request = engine => ({ requestId:'generation-test', prompt:'Explain atomicity', messages:[], materials:[], settings:{}, retrievedSources:sources,
  model: engine === 'ollama' ? { name:'Test', engine, ollamaModelName:'test:12b', contextLength:8192 }
    : { name:'Test', engine, remoteModelName:'test', baseUrl:'https://example.test/v1', apiKey:'test' },
  modelSettings:{contextLength:8192,maxLength:512}, applicationSettings:{suggestionMode:'on',followUpSuggestionCount:2} })
const deferred = () => { let resolve; const promise = new Promise(r => resolve=r); return {promise,resolve} }
for (const [engine, run] of [['ollama', runOllamaStudyEngine], ['remote', runRemoteStudyEngine]]) {
  test(`${engine}: delivers the answer before suggestions finish after any budget preflight`, async () => {
    const saved = globalThis.fetch
    const followUps = deferred(), started = deferred()
    const payload = text => engine === 'ollama'
      ? {message:{content:text},done_reason:'stop',prompt_eval_count:120,eval_count:30,
          load_duration:20_000_000,prompt_eval_duration:40_000_000,eval_duration:80_000_000}
      : {choices:[{message:{content:text},finish_reason:'stop'}],usage:{prompt_tokens:120,completion_tokens:30}}
    let calls = 0, probes = 0, observed, done = false
    globalThis.fetch = async (_url, options) => {
      if (engine === 'ollama' && JSON.parse(options.body).options.num_predict === 1) {
        probes++
        return {ok:true,json:async()=>({prompt_eval_count:1500})}
      }
      calls++
      if (calls === 1) return {ok:true,json:async()=>payload('An atomic transaction happens entirely or not at all.')}
      started.resolve()
      return followUps.promise
    }
    try {
      const pending = run(request(engine), {onAnswer:(answer, hasFollowUps)=>{observed={answer,hasFollowUps}}}).then(result=>{done=true;return result})
      await started.promise
      assert.equal(done, false)
      assert.match(observed.answer.text, /atomic transaction/)
      const completePassage = { ...sources[0], promptText: null }
      const expectedSources = [engine === 'ollama' ? { ...completePassage, citationId: 1 } : completePassage]
      assert.deepEqual(observed.answer.sources, expectedSources)
      assert.equal(observed.hasFollowUps, true)
      assert.deepEqual(observed.answer.latencyTrace.spans.map(({stage})=>stage), ['Context packing','Answer generation'])
      assert.equal(observed.answer.latencyTrace.requestId, 'generation-test')
      assert.equal(observed.answer.latencyTrace.spans[1].details.prompt_tokens, 120)
      if (engine === 'ollama') {
        assert.deepEqual(observed.answer.latencyTrace.spans[1].children.map(({stage})=>stage),
          ['Context check','Model loading','Reading context','Writing answer'])
        assert.equal(observed.answer.latencyTrace.spans[1].children[1].durationMs, 20)
      }
      followUps.resolve({ok:true,json:async()=>payload(JSON.stringify({questions:['What happens during a rollback?','How does durability differ?']}))})
      const result = await pending
      assert.equal(result.text, observed.answer.text)
      assert.equal(calls, 2)
      assert.equal(probes, engine === 'ollama' ? 1 : 0)
      assert.deepEqual(result.latencyTrace.spans.map(({stage})=>stage),
        ['Context packing','Answer generation','Follow-up suggestions'])
      assert.equal(result.latencyTrace.spans[2].outCount, 2)
    } finally {globalThis.fetch=saved}
  })
  test(`${engine}: stopping during a response body aborts inference and keeps the already delivered answer`, async () => {
    const saved = globalThis.fetch
    const controller = new AbortController(), started = deferred()
    let calls = 0, probes = 0, observed
    globalThis.fetch = async (_url, options) => {
      if (engine === 'ollama' && JSON.parse(options.body).options.num_predict === 1) {
        probes++
        return {ok:true,json:async()=>({prompt_eval_count:1500})}
      }
      calls++
      if (calls === 1) return {ok:true,json:async()=> engine === 'ollama' ? {message:{content:'The answer is ready.'}} : {choices:[{message:{content:'The answer is ready.'}}]}}
      return {ok:true,json:()=>new Promise((_resolve,reject)=>{
        options.signal.addEventListener('abort', ()=>reject(options.signal.reason), {once:true})
        started.resolve()
      })}
    }
    try {
      const pending = run(request(engine), {signal:controller.signal,onAnswer:answer=>{observed=answer}})
      const assertion = assert.rejects(pending, /abort/i)
      await started.promise
      controller.abort()
      await assertion
      assert.equal(observed.text, 'The answer is ready.')
      assert.equal(calls, 2)
      assert.equal(probes, engine === 'ollama' ? 1 : 0)
    } finally {globalThis.fetch=saved}
  })
}

test('Ollama streams only answer text and publishes the combined answer after the final event', async () => {
  const saved = globalThis.fetch
  const firstDelta = deferred()
  const encoder = new TextEncoder()
  const deltas = []
  const streamFlags = []
  let body
  let answer
  globalThis.fetch = async (url, options) => {
    if (url.endsWith('/show')) return Response.json({})
    const input = JSON.parse(options.body)
    streamFlags.push(input.stream)
    if (input.options.num_predict === 1) return Response.json({ prompt_eval_count: 1500 })
    assert.match(input.messages.at(-1).content, /Citation: \[S1\][\s\S]*Atomicity is all or nothing/)
    return new Response(new ReadableStream({ start: controller => {
      body = controller
      const first = encoder.encode('{"message":{"thinking":"Hidden reasoning."}}\n{"message":{"content":"한글"}}\n')
      const split = first.length - 6
      body.enqueue(first.slice(0, split))
      body.enqueue(first.slice(split))
    } }))
  }
  try {
    const input = { ...request('ollama'), applicationSettings: { suggestionMode: 'off' } }
    const result = runOllamaStudyEngine(input, {
      onAnswer: value => { answer = value },
      onAnswerDelta: text => { deltas.push(text); firstDelta.resolve() }
    })
    await firstDelta.promise
    assert.deepEqual(deltas, ['한글'])
    assert.equal(answer, undefined)
    body.enqueue(encoder.encode('{"message":{"content":" answer. [S1]"}}\n{"done":true,"done_reason":"stop","eval_count":4}'))
    body.close()
    const final = await result
    assert.equal(final.text, '한글 answer. [S1]')
    assert.deepEqual(final.sources, [{ ...sources[0], promptText: null, citationId: 1 }])
    assert.deepEqual(answer.sources, final.sources)
    assert.deepEqual(streamFlags, [false, true])
    assert.equal(final.latencyTrace.spans[1].details.generated_tokens, 4)
    assert.ok(final.latencyTrace.spans[1].details.first_answer_text_ms >= 0)
  } finally { globalThis.fetch = saved }
})

test('Ollama aborts a partial stream without publishing an answer', async () => {
  const saved = globalThis.fetch
  const firstDelta = deferred()
  const controller = new AbortController()
  let answer
  globalThis.fetch = async (url, options) => {
    if (url.endsWith('/show')) return Response.json({})
    if (!JSON.parse(options.body).stream) return Response.json({ prompt_eval_count: 1500 })
    return new Response(new ReadableStream({ start: body => {
      body.enqueue(new TextEncoder().encode('{"message":{"content":"Partial answer"}}\n'))
      options.signal.addEventListener('abort', () => body.error(options.signal.reason), { once: true })
    } }))
  }
  try {
    const result = runOllamaStudyEngine(request('ollama'), {
      signal: controller.signal,
      onAnswer: value => { answer = value },
      onAnswerDelta: () => firstDelta.resolve()
    })
    const rejected = assert.rejects(result, /abort/i)
    await firstDelta.promise
    controller.abort()
    await rejected
    assert.equal(answer, undefined)
  } finally { globalThis.fetch = saved }
})

for (const [failure, tail, code] of [
  ['a closed stream with no final event', '', 'TS-MODEL-006'],
  ['an invalid response event', 'null\n', 'TS-MODEL-006'],
  ['an in-stream model error', '{"error":"model requires more system memory"}\n', 'TS-MODEL-004']
]) {
  test(`Ollama discards the partial answer after ${failure}`, async () => {
    const saved = globalThis.fetch
    const deltas = []
    let published = false
    globalThis.fetch = async (url, options) => {
      if (url.endsWith('/show')) return Response.json({})
      if (!JSON.parse(options.body).stream) return Response.json({ prompt_eval_count: 1500 })
      return new Response('{"message":{"content":"Partial answer"}}\n' + tail)
    }
    try {
      await assert.rejects(runOllamaStudyEngine(request('ollama'), {
        onAnswer: () => { published = true },
        onAnswerDelta: text => deltas.push(text)
      }), new RegExp(code))
      assert.deepEqual(deltas, ['Partial answer'])
      assert.equal(published, false)
    } finally { globalThis.fetch = saved }
  })
}
