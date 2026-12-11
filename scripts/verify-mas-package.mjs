import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, rmSync, writeFileSync, existsSync, readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
const app = join(process.cwd(), 'release', 'mas-unsigned', 'TokenSmith.app')
const resources = join(app, 'Contents', 'Resources', 'app')
const binaryArch = process.arch === 'x64' ? 'x86_64' : 'arm64'
for (const binary of [join(app, 'Contents', 'MacOS', 'TokenSmith'), join(resources, 'app_runtime', 'python', 'bin', 'python'), join(resources, 'native', 'mas-bookmarks.node')]) {
  execFileSync('/usr/bin/lipo', [binary, '-verify_arch', binaryArch])
}
assert.equal(existsSync(join(app, 'Contents', 'Frameworks', 'Squirrel.framework')), false, 'Must use MAS Electron, not the direct-download runtime')
assert.ok(existsSync(join(resources, 'out', 'preload', 'index.js')))
assert.ok(readFileSync(join(resources, 'out', 'main', 'index.js'), 'utf8').includes('process.mas'))
const runtime = join(resources, 'app_runtime', 'python')
execFileSync(join(runtime, 'bin', 'python'), ['-c', 'import faiss, numpy, pypdfium2, PIL, onnxruntime, cv2; from rapidocr import RapidOCR; print("Packaged Python imports passed")'], {
  env: { ...process.env, PYTHONHOME: runtime, PYTHONDONTWRITEBYTECODE: '1', DYLD_FALLBACK_LIBRARY_PATH: join(runtime, 'lib') }, stdio: 'inherit'
})
console.log('MAS structure verified. This unsigned check does not validate sandbox execution or App Store eligibility.')

// Exercise the packaged native bridge and worker in one process lifetime.
// Unsigned execution covers the protocol; a signed build must verify OS authorization.
const bridge = createRequire(import.meta.url)(join(resources, 'native', 'mas-bookmarks.node'))
const folder = mkdtempSync(join(tmpdir(), 'tokensmith-bookmarks-'))
try {
  const path = join(folder, 'course notes.md')
  writeFileSync(path, 'Course material from the newly selected folder.')
  const requests = [
    { id: 'stale', command: 'preview_cleaning', payload: { path }, fileAccessBookmarks: ['bm90IGEgYm9va21hcms='] },
    ...[folder, path].map((selected, i) => ({
      id: String(i), command: 'preview_cleaning', payload: { path },
      fileAccessBookmarks: [bridge.createBookmark(selected).toString('base64')]
    }))
  ]
  const output = execFileSync(join(runtime, 'bin', 'python'), [join(resources, 'python_engine', 'tokensmith_engine.py')], {
    input: requests.map(request => JSON.stringify(request)).join('\n') + '\n', encoding: 'utf8', timeout: 60_000,
    env: { ...process.env, PYTHONHOME: runtime, PYTHONDONTWRITEBYTECODE: '1', DYLD_FALLBACK_LIBRARY_PATH: join(runtime, 'lib') }
  })
  const responses = output.trim().split('\n').map(line => JSON.parse(line))
  assert.deepEqual(responses.map(r => [r.id, r.ok]), [['stale', false], ['0', true], ['1', true]])
  for (const r of responses.slice(1)) assert.match(r.result.rawPages[0].text, /newly selected folder/)
} finally {
  rmSync(folder, { recursive: true, force: true })
}
console.log('Packaged worker read a selected folder and file after a failed bookmark request.')
