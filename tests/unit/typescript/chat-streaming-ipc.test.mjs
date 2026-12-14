import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import { mkdtemp, rm } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { setImmediate } from 'node:timers/promises'
import { requireTranspiledTs } from './ts-module-loader.mjs'

// Run the real preload, main-process handlers and engine with in-memory Electron transport.
async function chatBridge(t) {
  const profile = await mkdtemp(join(tmpdir(), 'tokensmith-streaming-'))
  t.after(() => rm(profile, { recursive: true, force: true }))
  const handlers = new Map()
  const ipcMain = Object.assign(new EventEmitter(), {
    handle: (channel, handler) => handlers.set(channel, handler)
  })
  const sender = {
    id: 1,
    isDestroyed: () => false,
    send: (channel, ...args) => ipcRenderer.emit(channel, {}, ...args)
  }
  const ipcRenderer = Object.assign(new EventEmitter(), {
    sendSync(channel) {
      const event = { sender }
      ipcMain.emit(channel, event)
      return event.returnValue
    },
    invoke: (channel, ...args) => handlers.get(channel)({ sender }, ...args)
  })
  let ready, bridge
  const electron = {
    ipcMain, ipcRenderer,
    contextBridge: { exposeInMainWorld: (_name, api) => { bridge = api } },
    app: Object.assign(new EventEmitter(), {
      setName() {},
      getPath: () => profile,
      getAppPath: () => process.cwd(),
      whenReady: () => ({ then: start => { ready = start() } })
    }),
    nativeImage: { createFromPath: () => ({ isEmpty: () => true }) },
    BrowserWindow: class {
      webContents = { setWindowOpenHandler() {} }
      maximize() {}
      loadFile() {}
      loadURL() {}
    }
  }
  const require = createRequire(import.meta.url)
  const path = require.resolve('electron')
  const previous = require.cache[path]
  require.cache[path] = { loaded: true, exports: electron }
  try {
    requireTranspiledTs('src/main/index.ts')
    await ready
    requireTranspiledTs('src/preload/index.ts')
  } finally {
    if (previous) require.cache[path] = previous
    else delete require.cache[path]
  }
  return bridge
}

test('Ollama answer updates cross the desktop chat bridge before the response completes', async t => {
  const chunks = ['Store the first value', ' and then the gaps.']
  const events = []
  const snapshots = []
  const encoder = new TextEncoder()
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    if (url.endsWith('/show') || url.endsWith('/ps')) return Response.json({})
    assert.ok(url.endsWith('/chat'))
    const input = JSON.parse(options.body)
    if (input.options.num_predict === 1) return Response.json({ prompt_eval_count: 1500 })
    assert.equal(input.stream, true, 'The chat request must opt in to Ollama streaming')
    return new Response(new ReadableStream({
      async start(body) {
        for (const content of chunks) {
          body.enqueue(encoder.encode(JSON.stringify({ message: { content } }) + '\n'))
          // Let the consumer drain this chunk while the next event is still withheld.
          await setImmediate()
          snapshots.push([...events])
        }
        body.enqueue(encoder.encode('{"done":true,"done_reason":"stop"}\n'))
        body.close()
      }
    }))
  })

  const bridge = await chatBridge(t)
  const reply = await bridge.sendChatMessage({
    requestId: 'stream-chat', prompt: 'Explain delta encoding.', messages: [], materials: [],
    retrievedSources: [{ title: 'Notes', locator: 'Page 1', excerpt: 'Delta encoding stores gaps.' }],
    model: { id: 'local', name: 'Gemma', engine: 'ollama', ollamaModelName: 'gemma4:26b', contextLength: 8192 },
    settings: {}, modelSettings: { contextLength: 8192, maxLength: 512 },
    reasoning: false, applicationSettings: { suggestionMode: 'off' }
  }, answer => events.push(['final', answer.text]), text => events.push(['delta', text]))

  const [first, second] = chunks.map(text => ['delta', text])
  assert.deepEqual(snapshots, [[first], [first, second]], 'Each update must arrive before the next model event')
  assert.equal(reply.text, 'Store the first value and then the gaps.')
  assert.deepEqual(events, [first, second, ['final', reply.text]])
})
