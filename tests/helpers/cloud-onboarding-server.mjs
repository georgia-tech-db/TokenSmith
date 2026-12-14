import { createServer } from 'node:http'
import { once } from 'node:events'

export const documentText = 'B+ trees keep their leaf pages linked. Linked leaves let range scans read consecutive keys without searching from the root for every key. Internal nodes guide point lookups to the correct leaf. Students can use a range scan to find all keys between two bounds.'
export const answerText = 'Linked leaf pages let a range scan read consecutive keys without restarting at the root [1].'

// Both transports return the same deterministic study content so routing can be tested independently.
export async function onboardingModelServer(protocol = 'openai') {
  const local = protocol === 'ollama'
  const chatPath = local ? '/api/chat' : '/v1/chat/completions'
  const embedPath = local ? '/api/embed' : '/v1/embeddings'
  const discoveryPath = local ? '/api/tags' : '/v1/models'
  const installedModels = new Set(['study-chat:latest', 'study-embedding:latest'])
  const requests = []
  const failures = { embeddings: 0, topics: 0, answer: 0, discovery: 0 }
  const server = createServer(async (request, response) => {
    try {
      let raw = ''; for await (const chunk of request) raw += chunk
      const body = raw ? JSON.parse(raw) : {}
      const text = (body.messages || []).map(m => typeof m.content === 'string' ? m.content : m.content?.map(part => part.text || '').join('\n')).join('\n')
      const image = (body.messages || []).some(m => Array.isArray(m.content) && m.content.some(part => part.type === 'image_url'))
      const kind = ![discoveryPath, embedPath, chatPath].includes(request.url) ? 'other' : request.url === discoveryPath ? 'discovery' : request.url === embedPath ? 'embeddings'
        : local && !text ? 'warmup'
        : text.includes('Reply with the word OK.') ? 'verify'
        : image ? 'ocr'
        : text.includes('Return JSON {"starts"') ? 'chunking'
        : text.includes('sourceKeys') ? 'topics'
        : text.includes('You prepare a document-search query') ? 'rewrite'
        : text.includes('follow-up') || text.includes('suggestions') ? 'suggestions' : 'answer'
      requests.push({ kind, url: request.url, body })
      const send = (status, data) => { response.writeHead(status, { 'Content-Type': 'application/json' }); response.end(JSON.stringify(data)) }
      if (local ? Boolean(request.headers.authorization) : request.headers.authorization !== 'Bearer fixture-only') return send(401, { error: { message: 'Invalid test key' } })
      if (failures[kind] > 0) {
        failures[kind]--
        if (kind === 'discovery') return send(503, { error: { message: 'Model list temporarily unavailable.' } })
        return send(429, { error: { message: 'Test quota exceeded; retry after reconnecting.' } })
      }
      if (local && request.url === '/api/ps') return send(200, { models: [] })
      if (local && request.url === '/api/show') return send(200, { model_info: { 'llama.context_length': 8192 } })
      if (local && kind === 'embeddings') return send(200, { embeddings: [[1, 0.5, 0.2, 0.1]] })
      if (local && request.url === '/api/pull') { installedModels.add(body.model); return send(200, { status: 'success' }) }
      if (local && kind === 'discovery') return send(200, { models: [...installedModels].map(name => ({ name })) })
      if (kind === 'discovery') return send(200, { data: [{ id: 'study-chat' }, { id: 'study-embedding' }] })
      if (kind === 'embeddings') return send(200, { data: (Array.isArray(body.input) ? body.input : [body.input]).map((_, index) => ({ index, embedding: [1, 0.5, 0.2, 0.1] })) })
      if (request.url !== chatPath) return send(404, { error: { message: 'Unexpected endpoint' } })
      const keys = [...new Set(text.match(/chapter:0:term-\d+/g) || [])]
      const content = kind === 'verify' ? 'OK' : kind === 'ocr' ? JSON.stringify(text.includes('Return JSON {"text"') ? { text: documentText } : { passages: [{ text: documentText, continues: null }] }) : kind === 'chunking' ? JSON.stringify({ starts: [1] })
        : kind === 'topics' ? JSON.stringify({ topics: [{ title: 'B+ tree range scans', aliases: ['Linked leaves'], objectives: ['Explain linked leaves', 'Describe range scans'], sourceKeys: keys.slice(0, 1) }] })
        : kind === 'rewrite' ? JSON.stringify({ mode: 'standalone', query: 'Why do linked leaves help B+ tree range scans?', clarification: '', reasoning: false })
        : kind === 'suggestions' ? JSON.stringify({ suggestions: ['How do linked leaves help range scans?'] }) : answerText
      if (local) return send(200, { model: body.model, done: true, done_reason: 'stop', prompt_eval_count: 200, eval_count: 30, message: { role: 'assistant', content } })
      send(200, { choices: [{ message: { content }, finish_reason: 'stop' }], usage: { prompt_tokens: 200, completion_tokens: 30 } })
    } catch (error) { response.writeHead(500); response.end(String(error)) }
  })
  server.listen(0, '127.0.0.1'); await once(server, 'listening')
  return { baseUrl: `http://127.0.0.1:${server.address().port}${local ? '' : '/v1'}`, requests, failures, installedModels,
    close: () => new Promise(resolve => { server.close(resolve); server.closeAllConnections() }) }
}
