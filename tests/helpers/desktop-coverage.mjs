import { writeFile, mkdir } from 'node:fs/promises'
import { join } from 'node:path'
import { randomUUID } from 'node:crypto'

// Playwright collects Chromium execution; NODE_V8_COVERAGE collects Electron's Node process.
// resetOnNavigation:false preserves execution across reload/reconnection checks.
export async function startDesktopCoverage(application, page) {
  if (process.env.TOKENSMITH_DESKTOP_COVERAGE !== '1') return async () => {}
  const directory = process.env.NODE_V8_COVERAGE
  if (!directory) throw Error('Desktop coverage requires NODE_V8_COVERAGE')
  await page.coverage.startJSCoverage({ resetOnNavigation: false })
  let stopped = false
  return async () => {
    if (stopped) return
    stopped = true
    const entries = await page.coverage.stopJSCoverage()
    const result = entries.filter(entry => entry.url.startsWith('file:')).map((entry, index) => ({
      scriptId: String(index), url: entry.url, functions: entry.functions
    }))
    if (!result.length) throw Error('Desktop renderer coverage was empty')
    await mkdir(directory, { recursive: true })
    await writeFile(join(directory, `coverage-renderer-${randomUUID()}.json`), JSON.stringify({ result }))
    await application.evaluate(() => process.getBuiltinModule('node:v8').takeCoverage())
  }
}
