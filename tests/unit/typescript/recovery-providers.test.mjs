import assert from 'node:assert/strict'
import test from 'node:test'
import { requireTranspiledTs } from './ts-module-loader.mjs'
const { runOllamaStudyEngine } = requireTranspiledTs('src/main/engine/ollama-service.ts')
const { runRemoteStudyEngine } = requireTranspiledTs('src/main/engine/remote-chat-service.ts')
const { readAppFailure } = requireTranspiledTs('src/shared/app-errors.ts')
function request(engine) { return { practiceTask:'true_false_question',prompt:'Prepare a question.',messages:[],materials:[],settings:{},
 model: engine === 'ollama' ? {id:'local',engine,name:'Local model',ollamaModelName:'test',contextLength:8192} : {id:'cloud',engine,name:'Cloud model',baseUrl:'https://fixture.example/v1',remoteModelName:'test',apiKey:'secret',contextLength:8192},
 modelSettings:{contextLengthMode:'manual',contextLength:8192,maxLength:1024,reasoningMode:'off'},applicationSettings:{suggestionMode:'off'},
 retrievedSources:[{title:'Notes',locator:'Page 1',excerpt:'Plants use sunlight to make sugars.',context:'Plants use sunlight to make sugars.'}] } }
for(const engine of ['ollama','remote']) for (const phase of ['request','body']) test(`${engine} ${phase} timeout preserves a structured code`, async()=>{
 const fetch=globalThis.fetch, timeout=AbortSignal.timeout
 const controller=new AbortController()
 AbortSignal.timeout=()=>controller.signal
 globalThis.fetch=async(url,init)=>{
  if(!url.endsWith('/chat')&&!url.endsWith('/chat/completions'))return {ok:true,json:async()=>({})}
  const fail=()=>{controller.abort(new DOMException('Expired','TimeoutError'));throw controller.signal.reason}
  if(phase==='request')return fail()
  return {ok:true,status:200,json:async()=>fail()}
 }
 try {await assert.rejects((engine==='ollama'?runOllamaStudyEngine:runRemoteStudyEngine)(request(engine)),e=>readAppFailure(e)?.code==='TS-MODEL-003')}
 finally{globalThis.fetch=fetch;AbortSignal.timeout=timeout}
})
test('cloud 401 is actionable and excludes the provider body and key', async()=>{
 const fetch=globalThis.fetch
 globalThis.fetch=async()=>({ok:false,status:401,text:async()=> 'secret echoed by upstream'})
 try{await assert.rejects(runRemoteStudyEngine(request('remote')),e=>{assert.equal(readAppFailure(e)?.code,'TS-CLOUD-001');assert.doesNotMatch(e.message,/secret/);return true})}
 finally{globalThis.fetch=fetch}
})
test('user cancellation is not classified as a model timeout',async()=>{
 const fetch=globalThis.fetch;const controller=new AbortController()
 globalThis.fetch=async()=>{controller.abort();throw controller.signal.reason}
 try{await assert.rejects(runOllamaStudyEngine(request('ollama'),{signal:controller.signal}),e=>{assert.equal(readAppFailure(e),undefined);return true})}
 finally{globalThis.fetch=fetch}
})

for (const [status, detail, code] of [
  [403, 'forbidden', 'TS-CLOUD-002'], [429, 'insufficient_quota', 'TS-CLOUD-003'],
  [429, 'busy', 'TS-CLOUD-004'], [502, 'offline', 'TS-CLOUD-005'],
  [404, 'unavailable', 'TS-MODEL-002'], [400, 'context_length_exceeded', 'TS-MODEL-005'],
  [422, 'cannot use images', 'TS-MODEL-008']
]) test(`cloud response ${status} (${detail}) selects the right recovery without leaking provider data`, async () => {
  const fetch = globalThis.fetch
  const before = Date.now()
  globalThis.fetch = async () => new Response(`Private document text; secret; ${detail}`, { status, headers: { 'Retry-After': '30' } })
  try {
    await assert.rejects(runRemoteStudyEngine(request('remote')), error => {
      const failure = readAppFailure(error)
      assert.equal(failure.code, code)
      if (code === 'TS-CLOUD-004') assert.ok(failure.retryAt >= before + 30000)
      else assert.equal(failure.retryAt, undefined)
      assert.doesNotMatch(error.message, /Private document text|secret/)
      return true
    })
  } finally { globalThis.fetch = fetch }
})
