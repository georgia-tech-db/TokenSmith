// Only the main process registers this provider. Renderer input never supplies bookmarks.
type Provider = (paths: string[]) => string[]
let bookmarks: Provider | undefined
export function setPythonFileAccess(provider: Provider): void { bookmarks = provider }
export function pythonFileAccess(payload: Record<string, unknown>): { fileAccessBookmarks?: string[] } {
  if (!bookmarks) return {}
  const paths = [payload.userDataPath, payload.path, payload.documentPath, payload.archive, payload.destination]
  // Library export can read originals that the user selected in different locations.
  if (payload.sources && typeof payload.sources === 'object') {
    for (const path of Object.values(payload.sources)) paths.push(path)
  }
  return { fileAccessBookmarks: bookmarks(paths.filter((p): p is string => typeof p === 'string')) }
}
