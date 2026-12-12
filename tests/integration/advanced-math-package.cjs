const assert = require('node:assert/strict')
const { EventEmitter } = require('node:events')
const { cpSync, existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync } = require('node:fs')
const Module = require('node:module')
const { tmpdir } = require('node:os')
const { basename, join, resolve } = require('node:path')
const test = require('node:test')

test('a clean build starts without the optional math runtime and uses the shipped WASM when enabled', async t => {
  const build = resolve('out')
  const root = realpathSync(mkdtempSync(join(tmpdir(), 'tokensmith-math-package-')))
  t.after(() => rmSync(root, { recursive: true, force: true }))
  const out = join(root, 'out')
  cpSync(build, out, { recursive: true, filter: path => basename(path) !== 'node_modules' })
  const profile = join(root, 'user-data')
  mkdirSync(profile)

  // Exercise the built main process and its real IPC handler without a display or model download.
  const handlers = new Map()
  let ready
  let renderer
  const app = Object.assign(new EventEmitter(), {
    isPackaged: true, getPath: () => profile, getAppPath: () => root, setName() {},
    whenReady: () => ({ then: initialize => { ready = Promise.resolve().then(initialize) } })
  })
  class BrowserWindow {
    static getAllWindows() { return [] }
    webContents = { setWindowOpenHandler() {} }
    maximize() {}
    loadFile(path) { renderer = path }
  }
  const electron = {
    app, BrowserWindow, nativeImage: { createFromPath: () => ({ isEmpty: () => true }) },
    ipcMain: { handle: (channel, handler) => handlers.set(channel, handler), on() {} },
    safeStorage: { isEncryptionAvailable: () => false }
  }
  // A packaged main process normally receives Electron's built-in module.
  const load = Module._load
  t.after(() => { Module._load = load })
  Module._load = function (id, ...args) {
    return id === 'electron' ? electron : load.call(this, id, ...args)
  }

  process.resourcesPath = root
  require(join(out, 'main', 'index.js'))
  await ready
  assert.equal(renderer, join(out, 'renderer', 'index.html'))
  assert.ok(existsSync(renderer))
  assert.equal(await handlers.get('state:load')(), null)

  // Restore exactly what the build shipped. No dependencies are resolved from the checkout.
  cpSync(join(build, 'main', 'node_modules'), join(out, 'main', 'node_modules'), { recursive: true })
  const model = 'qwen2.5-coder:7b'
  let calls = 0
  t.mock.method(globalThis, 'fetch', async (input, init) => {
    const url = new URL(input)
    assert.equal(url.origin, 'http://127.0.0.1:11434')
    if (url.pathname === '/api/tags') return Response.json({ models: [{ name: model }] })
    if (url.pathname === '/api/show') return Response.json({ model_info: { 'qwen2.context_length': 8192 } })
    if (url.pathname === '/api/ps') return Response.json({ models: [] })
    assert.equal(url.pathname, '/api/chat')
    const request = JSON.parse(init.body)
    assert.equal(request.model, model)
    calls++
    if (calls === 2) assert.match(request.messages.at(-1).content, /^javascript_interpret result:\n20\n/)
    const content = calls === 1
      ? '<javascript_interpret>\nconsole.log((12 + 18 + 30) / 3)\n</javascript_interpret>'
      : 'The mean is 20.'
    return Response.json({ message: { content }, done: true })
  })
  const result = await handlers.get('engine:chat')({ sender: { id: 1 } }, {
    prompt: 'Calculate the mean of 12, 18, and 30.', messages: [], materials: [],
    model: { engine: 'ollama', id: 'default', name: 'Default chat', ollamaModelName: 'default', status: 'ready' },
    settings: { application: { advancedMathEnabled: true } }, advancedMathEnabled: true,
    applicationSettings: { suggestionMode: 'off', advancedMathEnabled: true }
  })
  assert.equal(calls, 2)
  assert.equal(result.advancedMathUsed, true)
  assert.match(result.text, /\b20\b/)
})
