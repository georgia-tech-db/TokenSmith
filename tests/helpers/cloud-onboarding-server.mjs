import { createServer } from 'node:http'
import { once } from 'node:events'

export const documentText = 'B+ trees keep their leaf pages linked. Linked leaves let range scans read consecutive keys without searching from the root for every key. Internal nodes guide point lookups to the correct leaf. Students can use a range scan to find all keys between two bounds.'
export const answerText = 'Linked leaf pages let a range scan read consecutive keys without restarting at the root [1].'

// Real OpenAI-compatible HTTP boundary; model replies are deterministic, not an accuracy benchmark.
export async function cloudOnboardingServer() {
  const requests = []
  const failures = { embeddings: 0, topics: 0, answer: 0, discovery: 0 }
  const server = createServer(async (request, response) => {
    try {
      let raw = ''; for await (const chunk of request) raw += chunk
      const body = raw ? JSON.parse(raw) : {}
      const text = (body.messages || []).map(m => typeof m.content === 'string' ? m.content : m.content?.map(part => part.text || '').join('\n')).join('\n')
      const image = (body.messages || []).some(m => Array.isArray(m.content) && m.content.some(part => part.type === 'image_url'))
      const kind = !['/v1/models', '/v1/embeddings', '/v1/chat/completions'].includes(request.url) ? 'other' : request.url === '/v1/models' ? 'discovery' : request.url === '/v1/embeddings' ? 'embeddings'
        : text.includes('Reply with the word OK.') ? 'verify'
        : image ? 'ocr'
        : text.includes('Return JSON {"starts"') ? 'chunking'
        : text.includes('sourceKeys') ? 'topics'
        : text.includes('You prepare a document-search query') ? 'rewrite'
        : text.includes('follow-up') || text.includes('suggestions') ? 'suggestions' : 'answer'
      requests.push({ kind, url: request.url, body })
      const send = (status, data) => { response.writeHead(status, { 'Content-Type': 'application/json' }); response.end(JSON.stringify(data)) }
      if (request.headers.authorization !== 'Bearer fixture-only') return send(401, { error: { message: 'Invalid test key' } })
      if (failures[kind] > 0) { failures[kind]--; return send(429, { error: { message: 'Test quota exceeded; retry after reconnecting.' } }) }
      if (kind === 'discovery') return send(200, { data: [{ id: 'study-chat' }, { id: 'study-embedding' }] })
      if (kind === 'embeddings') return send(200, { data: (Array.isArray(body.input) ? body.input : [body.input]).map((_, index) => ({ index, embedding: [1, 0.5, 0.2, 0.1] })) })
      if (request.url !== '/v1/chat/completions') return send(404, { error: { message: 'Unexpected endpoint' } })
      const keys = [...new Set(text.match(/chapter:0:term-\d+/g) || [])]
      const content = kind === 'verify' ? 'OK' : kind === 'ocr' ? JSON.stringify(text.includes('Return JSON {"text"') ? { text: documentText } : { passages: [{ text: documentText, continues: null }] }) : kind === 'chunking' ? JSON.stringify({ starts: [1] })
        : kind === 'topics' ? JSON.stringify({ topics: [{ title: 'B+ tree range scans', aliases: ['Linked leaves'], objectives: ['Explain linked leaves', 'Describe range scans'], sourceKeys: keys.slice(0, 1) }] })
        : kind === 'rewrite' ? JSON.stringify({ mode: 'standalone', query: 'Why do linked leaves help B+ tree range scans?', clarification: '', reasoning: false })
        : kind === 'suggestions' ? JSON.stringify({ suggestions: ['How do linked leaves help range scans?'] }) : answerText
      send(200, { choices: [{ message: { content }, finish_reason: 'stop' }], usage: { prompt_tokens: 200, completion_tokens: 30 } })
    } catch (error) { response.writeHead(500); response.end(String(error)) }
  })
  server.listen(0, '127.0.0.1'); await once(server, 'listening')
  return { baseUrl: `http://127.0.0.1:${server.address().port}/v1`, requests, failures,
    close: () => new Promise(resolve => { server.close(resolve); server.closeAllConnections() }) }
}
