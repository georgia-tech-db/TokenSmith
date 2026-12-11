// Main-process-only provider. Re-read for every request, including existing workers.
let bookmarks: (() => string[]) | undefined
export function setPythonFileAccess(provider: () => string[]): void { bookmarks = provider }
export function pythonFileAccess(): { fileAccessBookmarks?: string[] } {
  return bookmarks ? { fileAccessBookmarks: bookmarks() } : {}
}
