import type { LocalModel } from './app-state'

/** Electron serializes provider exceptions into the IPC error message. */
export function practiceGenerationTimeoutMessage(reason: unknown, model: Pick<LocalModel, 'name' | 'engine'>): string | undefined {
  const message = (reason instanceof Error ? reason.message : String(reason))
    .replace(/^Error invoking remote method '[^']+':\s*/, '')
    .replace(/^Error:\s*/, '')
  const timedOut = reason instanceof Error && reason.name === 'TimeoutError' ||
    /^(?:TimeoutError\b|The operation (?:was aborted due to timeout|timed out)\b)/i.test(message)
  if (!timedOut) return undefined
  const recovery = model.engine === 'ollama'
    ? 'Choose Retry question. If it happens again, restart Ollama or start a new practice session with a smaller local model or a cloud model.'
    : 'Check your connection and try Retry question. If it happens again, start a new practice session with another model.'
  return `${model.name} took too long to generate a question. Your documents and saved practice are still available; you do not need to upload them again. ${recovery}`
}
