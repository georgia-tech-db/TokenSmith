import { spawn } from 'node:child_process'
import { existsSync, readdirSync } from 'node:fs'
import { delimiter, dirname, join, resolve } from 'node:path'
import { createInterface } from 'node:readline'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../..', import.meta.url))
const pythonBin = process.platform === 'win32'
  ? join(root, 'app_runtime', 'python', 'python.exe')
  : join(root, 'app_runtime', 'python', 'bin', 'python')

function appPythonEnv() {
  if (process.platform === 'win32') return { PYTHONIOENCODING: 'utf-8' }
  const runtimeRoot = dirname(dirname(resolve(pythonBin)))
  const libRoot = join(runtimeRoot, 'lib')
  const pyLibName = existsSync(libRoot)
    ? readdirSync(libRoot).find((name) => /^python3\.\d+$/.test(name))
    : undefined
  const pyLib = pyLibName ? join(libRoot, pyLibName) : join(libRoot, 'python3.10')
  const sitePackages = join(pyLib, 'site-packages')
  const hasStdlib = existsSync(join(pyLib, 'encodings', '__init__.py'))
  const parts = []
  if (hasStdlib) parts.push(pyLib)
  if (existsSync(sitePackages)) parts.push(sitePackages)
  return {
    ...(hasStdlib ? { PYTHONHOME: runtimeRoot } : {}),
    ...(parts.length ? { PYTHONPATH: parts.join(delimiter) } : {}),
    DYLD_FALLBACK_LIBRARY_PATH: libRoot,
    LD_LIBRARY_PATH: libRoot,
    PYTHONIOENCODING: 'utf-8'
  }
}

// Both evaluators use the same bundled Python and the app's JSON-lines protocol.
export async function startEvaluationWorker(entrypoint = 'python_engine/tokensmith_engine.py') {
  if (!existsSync(pythonBin)) throw new Error('Run npm run setup:python-runtime before evaluating PDFs.')
  // Pass the embedding credential only in worker requests that require it.
  const env = { ...process.env, ...appPythonEnv() }
  for (const key of Object.keys(env)) if (/_API_(KEY|TOKEN)$/i.test(key)) delete env[key]
  const worker = spawn(pythonBin, [join(root, entrypoint)], {
    cwd: root, env, stdio: ['pipe', 'pipe', 'inherit']
  })
  let sequence = 0
  let failure
  const pending = new Map()
  function fail(error) {
    failure ??= error
    for (const request of pending.values()) {
      clearTimeout(request.timer)
      request.reject(failure)
    }
    pending.clear()
  }
  worker.on('error', fail)
  worker.stdin.on('error', fail)
  const closed = new Promise(resolveClose => worker.once('close', code => {
    fail(new Error(`Python worker exited (${code})`))
    resolveClose()
  }))
  createInterface({ input: worker.stdout }).on('line', line => {
    if (!line.trim()) return
    let event
    try { event = JSON.parse(line) } catch { return fail(new Error('Invalid Python worker response')) }
    const request = pending.get(event?.id)
    if (!request || event.progress || event.ok === undefined) return
    clearTimeout(request.timer)
    pending.delete(event.id)
    if (event.ok) request.resolve(event.result)
    else request.reject(new Error(event.error))
  })

  async function request(command, payload, timeoutMs = 600_000) {
    if (failure) throw failure
    const id = String(++sequence)
    const line = JSON.stringify({ id, command, payload })
    return new Promise((resolveRequest, reject) => {
      const timer = setTimeout(() => {
        fail(new Error(`${command} timed out`))
        worker.kill()
      }, timeoutMs)
      pending.set(id, { resolve: resolveRequest, reject, timer })
      worker.stdin.write(line + '\n')
    })
  }

  async function close() {
    worker.stdin.end()
    const timer = setTimeout(() => worker.kill(), 5000)
    await closed
    clearTimeout(timer)
  }

  try {
    const health = await request('health', {}, 60_000)
    if (!health?.ok) throw new Error('Python engine health check failed.')
    return { request, close }
  } catch (error) {
    await close()
    throw error
  }
}
