import { realpathSync } from 'node:fs'
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises'
import { dirname, isAbsolute, relative, sep } from 'node:path'

/** Retain user-selected file grants across launches of the sandboxed app. */
export class SecurityScopedFiles {
  private bookmarks = new Map<string, string>()
  private access = new Map<string, () => void>()
  private shared = new Map<string, { canonical: string; bookmark: string }>()
  private pending: Promise<void> = Promise.resolve()

  constructor(private file: string, private startAccess: (bookmark: string) => () => void,
    private report: (path: string, error: unknown) => void = () => {},
    private share: (path: string) => string = () => '') {}

  private sharePath(path: string): void {
    // CollectionRegistry uses realpath for mounted libraries (e.g. /var vs /private/var).
    let canonical = path
    try { canonical = realpathSync.native(path) } catch { /* The native bridge reports unavailable files. */ }
    const bookmark = this.share(path)
    this.shared.set(path, { canonical, bookmark })
  }

  async restore(): Promise<void> {
    let records: unknown
    try { records = JSON.parse(await readFile(this.file, 'utf8')) }
    catch (error) { if ((error as NodeJS.ErrnoException).code !== 'ENOENT') this.report(this.file, error); return }
    if (!Array.isArray(records)) return
    for (const record of records) {
      if (!Array.isArray(record) || record.length !== 2 || !record.every(value => typeof value === 'string')) continue
      const [path, bookmark] = record
      try {
        const stop = this.startAccess(bookmark)
        try { this.sharePath(path) } catch (error) { stop(); throw error }
        this.access.set(path, stop); this.bookmarks.set(path, bookmark)
      }
      catch (error) { this.report(path, error) } // A stale grant must not prevent other libraries from opening.
    }
  }

  remember(paths: string[], bookmarks: string[]): Promise<void> {
    const operation = this.pending.then(async () => {
      for (let i = 0; i < paths.length; i++) {
        const bookmark = bookmarks[i]
        if (!bookmark) throw new Error('File access was not granted. Please select the file or folder again.')
        if (this.bookmarks.get(paths[i]) === bookmark) {
          // Re-selection can repair a stale transferable bookmark even when the
          // persistent app-scoped bytes have not changed.
          this.sharePath(paths[i])
          continue
        }
        const stop = this.startAccess(bookmark)
        try { this.sharePath(paths[i]) } catch (error) { stop(); throw error }
        this.access.get(paths[i])?.()
        this.access.set(paths[i], stop)
        this.bookmarks.set(paths[i], bookmark)
      }
      await mkdir(dirname(this.file), { recursive: true })
      await writeFile(`${this.file}.tmp`, JSON.stringify([...this.bookmarks]), { mode: 0o600 })
      await rename(`${this.file}.tmp`, this.file)
    })
    this.pending = operation.catch(() => {})
    return operation
  }

  workerBookmarks(paths: string[]): string[] {
    const result = new Set<string>()
    for (const path of paths) {
      if (!isAbsolute(path)) continue
      let best = '', token = ''
      for (const [selected, grant] of this.shared) {
        for (const root of [selected, grant.canonical]) {
          const delta = relative(root, path)
          if (delta === '..' || delta.startsWith('..' + sep) || isAbsolute(delta)) continue
          if (root.length > best.length) { best = root; token = grant.bookmark }
        }
      }
      if (token) result.add(token)
    }
    return [...result]
  }

  close(): void {
    for (const stop of this.access.values()) stop()
    this.access.clear()
    this.shared.clear()
  }
}
