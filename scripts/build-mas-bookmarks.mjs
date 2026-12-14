import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, realpathSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
const root = dirname(dirname(fileURLToPath(import.meta.url)))
export function buildMasBookmarks(output = join(root, 'build', 'mas-bookmarks.node')) {
  if (process.platform !== 'darwin') throw Error('The MAS bookmark bridge requires macOS.')
  const include = process.env.NODE_INCLUDE_DIR || resolve(dirname(realpathSync(process.execPath)), '../include/node')
  if (!existsSync(join(include, 'node_api.h'))) throw Error('Node headers are missing. Set NODE_INCLUDE_DIR to the Node include/node directory.')
  mkdirSync(dirname(output), { recursive: true })
  execFileSync('/usr/bin/xcrun', ['clang', '-bundle', '-undefined', 'dynamic_lookup', '-O2',
    '-arch', process.arch === 'arm64' ? 'arm64' : 'x86_64', '-mmacosx-version-min=12.0',
    '-DNAPI_VERSION=8', '-I', include, '-framework', 'CoreFoundation',
    join(root, 'native/mas-bookmarks/bookmarks.c'), '-o', output], { stdio: 'inherit' })
  return output
}
if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) buildMasBookmarks()
