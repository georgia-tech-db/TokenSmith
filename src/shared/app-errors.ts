export const errorCatalog = {
  'TS-FILE-001': { title: 'Choose a PDF, Markdown or text file, or a folder containing one.', actions: ['locate'] },
  'TS-FILE-002': { title: 'The original file could not be found.', actions: ['locate'] },
  'TS-FILE-003': { title: 'TokenSmith cannot read this location. Choose a copy you can open.', actions: ['locate'] },
  'TS-FILE-004': { title: 'This PDF is password-protected. Save an unlocked copy, then choose it to continue.', actions: ['locate', 'retry'] },
  'TS-FILE-005': { title: 'This PDF could not be read. Download or save a new copy, then choose it to continue.', actions: ['locate', 'retry'] },
  'TS-FILE-006': { title: 'This PDF needs OCR to read its text.', actions: ['ocr', 'retry'] },
  'TS-FILE-007': { title: 'No readable text was found. Choose a copy with legible text.', actions: ['locate', 'ocr', 'retry'] },
  'TS-MODEL-001': { title: 'TokenSmith could not reach Ollama.', actions: ['connect', 'choose-model', 'retry'] },
  'TS-MODEL-002': { title: 'The selected model is unavailable.', actions: ['choose-model', 'connect', 'retry'] },
  'TS-MODEL-003': { title: 'The model took too long to respond.', actions: ['retry', 'connect', 'choose-model'] },
  'TS-MODEL-004': { title: 'The model needs more memory. Choose a smaller or cloud model.', actions: ['choose-model', 'retry'] },
  'TS-MODEL-005': { title: 'The input is too long for this model. Shorten the question or choose a model with a larger context.', actions: ['edit', 'choose-model', 'retry'] },
  'TS-MODEL-006': { title: 'The model did not return a usable answer.', actions: ['retry', 'choose-model'] },
  'TS-MODEL-007': { title: 'The model reached its output limit. Choose a model that can give a longer answer.', actions: ['choose-model', 'edit', 'retry'] },
  'TS-MODEL-008': { title: 'This model does not support the selected task.', actions: ['choose-model', 'retry'] },
  'TS-CLOUD-001': { title: 'Reconnect your cloud model to continue.', actions: ['connect', 'retry'] },
  'TS-CLOUD-002': { title: 'Your account does not have access to this model.', actions: ['choose-model', 'connect', 'retry'] },
  'TS-CLOUD-003': { title: 'Your cloud account has no API credit available. Check your provider account or switch models.', actions: ['choose-model', 'connect', 'retry'] },
  'TS-CLOUD-004': { title: 'The cloud service is receiving too many requests. Wait a moment before retrying.', actions: ['retry', 'choose-model'] },
  'TS-CLOUD-005': { title: 'The cloud service could not be reached. Check your internet connection and retry.', actions: ['retry', 'choose-model'] },
  'TS-CLOUD-006': { title: 'Your secure key storage is unavailable.', actions: ['connect'] },
  'TS-CLOUD-007': { title: 'Check the API address and connection settings.', actions: ['connect', 'choose-model'] },
  'TS-PREP-001': { title: 'OCR could not finish reading this PDF.', actions: ['retry', 'ocr'] },
  'TS-PREP-002': { title: 'The preparation model could not split this document into passages.', actions: ['basic', 'retry', 'choose-model'] },
  'TS-PREP-003': { title: 'A passage still exceeds the search model’s input limit. Choose a search model with a larger input limit.', actions: ['choose-model', 'retry'] },
  'TS-PREP-004': { title: 'The search model does not match this index. Prepare the documents again with your chosen search model.', actions: ['rebuild', 'library', 'import', 'create'] },
  'TS-PREP-005': { title: 'Some documents need attention. Review the failed documents before retrying.', actions: ['review', 'retry'] },
  'TS-PREP-006': { title: 'Finish or resume book preparation to generate chapter topics.', actions: ['retry', 'library'] },
  'TS-LIB-001': { title: 'Open the library to continue.', actions: ['library'] },
  'TS-LIB-002': { title: 'A selected document is no longer available.', actions: ['documents', 'library'] },
  'TS-LIB-003': { title: 'The library changed while it was being read.', actions: ['retry', 'library'] },
  'TS-LIB-004': { title: 'The library index is damaged or incomplete. Import a backup or create a library from the original documents.', actions: ['import', 'create', 'library'] },
  'TS-LIB-005': { title: 'This library version is unsupported. Update TokenSmith or import a compatible backup.', actions: ['import', 'update'] },
  'TS-LIB-006': { title: 'This archive cannot be imported. Choose another TokenSmith library file.', actions: ['import', 'create'] },
  'TS-LIB-007': { title: 'Add and prepare documents before exporting this library.', actions: ['review'] },
  'TS-LIB-008': { title: 'Complete the required library fields.', actions: ['edit'] },
  'TS-PRACTICE-001': { title: 'No supporting passages were found for this topic in the selected documents.', actions: ['topics', 'documents'] },
  'TS-PRACTICE-002': { title: 'No chapter topics are available yet. Extract topics or enter your own topic.', actions: ['extract', 'topic', 'topics', 'documents'] },
  'TS-PRACTICE-003': { title: 'This saved topic is unavailable in the current library.', actions: ['topics', 'documents'] },
  'TS-PRACTICE-004': { title: 'This practice file could not be imported.', actions: ['quiz'] },
  'TS-PRACTICE-005': { title: 'This file has an invalid Practice format.', actions: ['quiz'] },
  'TS-PRACTICE-006': { title: 'The model repeated an earlier question. Try again or choose another topic.', actions: ['retry', 'topics'] },
  'TS-APP-001': { title: 'The document worker stopped. Retry to restart it.', actions: ['retry'] },
  'TS-APP-002': { title: 'Your installation is missing a required component. Install the current TokenSmith release.', actions: ['update'] },
  'TS-APP-003': { title: 'There is not enough disk space to save your changes.', actions: ['save'] },
  'TS-APP-004': { title: 'Your latest changes could not be saved.', actions: ['save'] },
  'TS-APP-999': { title: 'The operation could not be completed.', actions: ['retry', 'diagnostics'] }
} as const
export type AppErrorCode = keyof typeof errorCatalog
export type RecoveryAction = (typeof errorCatalog)[AppErrorCode]['actions'][number]
export interface AppFailure {
  code: AppErrorCode
  operation?: string
  modelId?: string
  modelName?: string
  materialId?: string
  retryAt?: number
}
const marker = 'TOKENSMITH_ERROR:'

// Electron drops custom Error properties. Preserve only this small, safe payload
// in its message; UI rendering always goes through readAppFailure/errorMessage.
export class AppOperationError extends Error {
  constructor(readonly failure: AppFailure) { super(errorCatalog[failure.code].title + '\n' + marker + JSON.stringify(failure)) }
}
export function appError(code: AppErrorCode, context: Omit<AppFailure, 'code'> = {}): AppOperationError {
  return new AppOperationError({ ...context, code })
}
export function readAppFailure(reason: unknown): AppFailure | undefined {
  const message = reason instanceof Error ? reason.message : typeof reason === 'string' ? reason : ''
  const start = message.indexOf(marker)
  if (start < 0) return undefined
  try {
    const value = JSON.parse(message.slice(start + marker.length))
    if (!value || !Object.hasOwn(errorCatalog, value.code)) return undefined
    const result: AppFailure = { code: value.code }
    for (const key of ['operation', 'modelId', 'modelName', 'materialId'] as const) {
      if (typeof value[key] === 'string') result[key] = value[key].slice(0, 200)
    }
    if (value.code === 'TS-CLOUD-004' && Number.isSafeInteger(value.retryAt) && value.retryAt > 0) result.retryAt = value.retryAt
    return result
  } catch { return undefined }
}
export function errorMessage(reason: unknown): string {
  const failure = readAppFailure(reason)
  if (failure) return failure.modelName && failure.code === 'TS-MODEL-003'
    ? `${failure.modelName} took too long to respond.` : errorCatalog[failure.code].title
  if ((reason instanceof Error ? reason.message : String(reason)).includes(marker)) return errorCatalog['TS-APP-999'].title
  return (reason instanceof Error ? reason.message : String(reason)).replace(/^Error invoking remote method '[^']+':\s*(?:Error:\s*)?/, '')
}
export function saveFailure(reason: unknown): AppFailure {
  return readAppFailure(reason) ?? { code: (reason as { code?: string })?.code === 'ENOSPC' ? 'TS-APP-003' : 'TS-APP-004', operation: 'save' }
}
export type FailureContext = 'preparation' | 'practice' | 'cloud-chat' | 'local-chat' | 'library' | 'import' | 'file'
type Rule = readonly [RegExp, AppErrorCode]
const fileRules: Rule[] = [
  [/password.protected|incorrect password/i, 'TS-FILE-004'],
  [/Failed to load document .PDFium|damaged PDF/i, 'TS-FILE-005'],
  [/needs OCR|Set OCR to Yes/i, 'TS-FILE-006'],
  [/No (?:readable|searchable) (?:study )?text/i, 'TS-FILE-007'],
  [/permission denied|EACCES|EPERM|operation not permitted/i, 'TS-FILE-003'],
  [/No such file|ENOENT|original .*missing|file.*(?:not found|unavailable)/i, 'TS-FILE-002'],
  [/Only PDF, Markdown|No PDF, Markdown|choose a document folder, PDF/i, 'TS-FILE-001']
]
const libraryRules: Rule[] = [
  [/documents are already in this library|library with this name already exists/i, 'TS-LIB-008'],
  [/add and prepare documents before exporting/i, 'TS-LIB-007'],
  [/finish or resume book preparation|finish document indexing before preparing chapter topics/i, 'TS-PREP-006'],
  [/unsupported index version|library format is not supported/i, 'TS-LIB-005'],
  [/choose a saved TokenSmith library|index (?:is damaged|is incomplete|database)|library information is incomplete|database disk image is malformed|broken document references|not a database/i, 'TS-LIB-004'],
  [/library (?:is|was) closed|open (?:the|a) library/i, 'TS-LIB-001'],
  [/library is updating|collection changed|different library/i, 'TS-LIB-003'],
  [/document is no longer in the library|passage is missing its folder reference/i, 'TS-LIB-002'],
  [/inconsistent embedding dimensions|embedding (?:model|dimensions?).*(?:mismatch|does not match)|different embedding model/i, 'TS-PREP-004']
]
const modelRules: Rule[] = [
  [/out of memory|requires more system memory|insufficient memory/i, 'TS-MODEL-004'],
  [/exceeded its output limit|output limit|cut short|length limit before|token limit before/i, 'TS-MODEL-007'],
  [/context length|context window|input (?:is )?too long|cannot fit with the answer/i, 'TS-MODEL-005'],
  [/could not read the question response|no usable True.False answer key|empty response|invalid (?:JSON|question)|no embedding vector|did not return a valid|unreadable response/i, 'TS-MODEL-006'],
  [/does not (?:advertise|support)|not support this/i, 'TS-MODEL-008'],
  [/model.*(?:not (?:found|installed|available)|is unavailable)|choose an available (?:local or cloud |chat )?(?:preparation )?model/i, 'TS-MODEL-002'],
  [/timed out|took too long|timeout/i, 'TS-MODEL-003']
]
/** Decode typed IPC errors first. Older saved jobs and engine adapters return text. */
export function classifyFailure(reason: unknown, context: FailureContext): AppFailure {
  const typed = readAppFailure(reason)
  if (typed) return typed
  const message = errorMessage(reason)
  const match = (rules: Rule[]) => rules.find(([pattern]) => pattern.test(message))?.[1]
  let code: AppErrorCode | undefined
  if (/ENOSPC|no space left on device|disk (?:is )?full/i.test(message)) code = 'TS-APP-003'
  else if (/private Python runtime is missing|Python (?:engine worker script|runtime) was not found/i.test(message)) code = 'TS-APP-002'
  else if (/(?:engine|worker).*(?:exited|stopped|terminated)/i.test(message)) code = 'TS-APP-001'
  else if (context === 'import' && /unsupported library data|import requires a new|archive|\.tokensmith|library (?:file|format|contains|is (?:missing|too large)|has (?:an? )?invalid)/i.test(message)) code = match(libraryRules) ?? 'TS-LIB-006'
  else if (context === 'practice' && /no (?:chapter|saved) topics (?:are )?available/i.test(message)) code = 'TS-PRACTICE-002'
  else if (context === 'practice' && /(?:selected|saved) topic is unavailable/i.test(message)) code = 'TS-PRACTICE-003'
  else if (context === 'practice' && /No supporting passages|Select documents to practice/i.test(message)) code = 'TS-PRACTICE-001'
  if (!code && /cloud quota exceeded|insufficient_quota/i.test(message) && ['preparation', 'practice', 'cloud-chat'].includes(context)) code = 'TS-CLOUD-003'
  if (!code && context === 'preparation') {
    if (/documents need attention/i.test(message)) code = 'TS-PREP-005'
    else if (/could not produce valid boundaries|chunks did not exactly cover/i.test(message)) code = 'TS-PREP-002'
    else if (/search model input limit|embedding.*(?:input limit|too long)/i.test(message)) code = 'TS-PREP-003'
  }
  if (!code && ['file', 'preparation', 'library'].includes(context)) code = match(fileRules)
  code ??= match(libraryRules)
  if (!code && ['practice', 'preparation', 'cloud-chat', 'local-chat'].includes(context)) {
    code = match(modelRules)
    if (!code && /cloud connection unavailable|fetch failed|failed to fetch|ECONNREFUSED|connection refused|could not be reached/i.test(message)) {
      if (context === 'cloud-chat') code = 'TS-CLOUD-005'
      if (context === 'local-chat') code = 'TS-MODEL-001'
    }
  }
  return code ? { code } : { code: 'TS-APP-999', operation: context }
}
export function legacyPreparationFailure(reason: string): AppFailure {
  return classifyFailure(reason, 'preparation')
}

export function retryTime(header: string | null | undefined, now = Date.now()): number | undefined {
  if (!header?.trim()) return undefined
  const until = /^\d+$/.test(header) ? now + Number(header) * 1000 : Date.parse(header)
  return Number.isSafeInteger(until) && until > now ? until : undefined
}
export function providerFailure(status: number, detail: string): AppErrorCode {
  if (status === 401 || /invalid_api_key|api_key_invalid/i.test(detail)) return 'TS-CLOUD-001'
  if (status === 402 || /insufficient_quota|credit balance|billing|quota.*(?:exceed|exhaust)/i.test(detail)) return 'TS-CLOUD-003'
  if (status === 429) return 'TS-CLOUD-004'
  if (status === 403) return 'TS-CLOUD-002'
  if (status === 404) return 'TS-MODEL-002'
  if (status === 413 || /context_length_exceeded|maximum context length|input too long/i.test(detail)) return 'TS-MODEL-005'
  if (status === 400 || status === 422) return 'TS-MODEL-008'
  if (status === 408 || status === 504) return 'TS-MODEL-003'
  return 'TS-CLOUD-005'
}
