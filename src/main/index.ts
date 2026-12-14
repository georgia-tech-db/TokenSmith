import { exportViaContainer } from './selected-file-export'
import { createRequire } from 'node:module'
import { setPythonFileAccess } from './python/file-access'
import { practiceRecordFilename } from '../shared/practice-file'
import { appError, saveFailure } from '../shared/app-errors'
import { randomUUID } from 'node:crypto'
import { withModelLoadingProgress } from './engine/model-loading'
import { createBookPreparation } from './collections/book-preparation'
import { SecurityScopedFiles } from './security-scoped-files'
import type { OpenDialogOptions, SaveDialogOptions, SaveDialogReturnValue } from 'electron'
import { isMacAppStore } from './distribution'
import { createStateWriter } from './atomic-state'
import { materialCollectionId } from '../shared/collections'
import type { IndexMaterialOptions } from '../shared/preparation'
import { preparationReportWithPython } from './python/python-engine-service'
import { app, BrowserWindow, dialog, ipcMain, nativeImage, net, safeStorage, shell } from 'electron'
import { createHash } from 'node:crypto'
import { existsSync, readFileSync, statSync } from 'node:fs'
import { mkdir, readFile, stat, writeFile, rm } from 'node:fs/promises'
import { dirname, extname, isAbsolute, join, parse, relative, resolve } from 'node:path'
import { listEngines, resolveChatQuestion, reviewAnswer, sendChatMessage, suggestChatQuestions } from './engine/engine-service'
import {
  collections,
  exportLibraryWithPython,
  importLibraryWithPython,
  libraryEmbeddingModels,
  cancelCollectionIndexing,
  locateCollectionFolder,
  cancelMaterialIndexingWithPython,
  indexMaterialWithPython,
  listIndexedMaterialsWithPython,
  previewCleaningWithPython,
  studyDocumentsWithPython,
  practiceSourcesWithPython,
  removeMaterialWithPython,
  readTokenSmithLogFile,
  resolveSourceDocumentWithPython,
  searchLibraryWithPython,
  setMaterialEnabledWithPython,
  starterSourcesWithPython,
  topicSourcesWithPython
} from './python/python-engine-service'
import { getModelContextMetadata } from './engine/model-context-metadata'
import { CloudGeneratorService, cloudResult } from './engine/cloud-generator-service'
import { remoteGeneratorFetch, setRemoteGeneratorTransport } from './engine/remote-generator-network'
import type { CloudConnectionInput, CloudGeneratorInput } from '../shared/cloud-generators'
import {
  cancelOllamaPullModel,
  deleteOllamaModel,
  getOllamaStatus,
  openOllamaApp,
  openOllamaDownloadPage,
  pullOllamaModel,
  startOllamaService
} from './engine/ollama-service'
import { searchOllamaLibrary } from './engine/ollama-library-search'
import { detectDeviceCapabilities } from './system/detect-device-capabilities'
import {
  rememberRemoteModelApiKeys,
  setCloudCredentialResolver,
  modelWithRememberedRemoteApiKey,
  sanitizeAppStateSecrets
} from './engine/remote-model-secrets'
import type { AppStateSnapshot, ChatSource, CourseMaterial, LocalModel, LocalModelRole, SearchMode } from '../shared/app-state'
import type { StudyDocumentRef, LibrarySearchOptions } from '../shared/study-scope'
import { removeRetiredModelState } from '../shared/retired-model-state'
import type { CleaningProfileId, CleaningRuleId } from '../shared/cleaning'
import type {
  EngineChatRequest,
  EngineQuestionSuggestionRequest,
  EngineAnswerReviewRequest,
  EngineQuestionRewriteRequest,
  MarkdownSourceDocument,
  PdfSourceDocument,
  PdfSourceThumbnail,
  PickMaterialFolderResult,
  PickMaterialsResult
} from '../shared/engine'

const bookPreparation = createBookPreparation({
  state: () => loadAppState(),
  materials: listIndexedMaterialsWithPython,
  index: (id, path, model, options, progress) => indexMaterialWithPython(path, model, id, options, progress),
  cancelIndex: cancelMaterialIndexingWithPython,
  progress: progress => { for (const window of BrowserWindow.getAllWindows()) window.webContents.send('library:index-progress', progress) },
  topics: signal => ({
    studyDocuments: studyDocumentsWithPython, topicSources: topicSourcesWithPython,
    loadTopicInventory: id => collections().topicInventory(id),
    saveTopicInventory: (inventory, revision) => collections().saveTopicInventory(inventory, revision),
    sendChatMessage: request => sendChatMessage(request, { signal })
  })
})
app.on('before-quit', () => bookPreparation.cancelAll())

let selectedFiles: SecurityScopedFiles | undefined
async function openFileDialog(options: OpenDialogOptions) {
  const result = await dialog.showOpenDialog({ ...options, securityScopedBookmarks: isMacAppStore() })
  if (!result.canceled && selectedFiles) await selectedFiles.remember(result.filePaths, result.bookmarks ?? [])
  return result
}
async function saveFileDialog(options: SaveDialogOptions) {
  const result = await dialog.showSaveDialog({ ...options, securityScopedBookmarks: isMacAppStore() })
  return result
}
async function withSaveAccess(result: SaveDialogReturnValue, write: () => Promise<void>): Promise<void> {
  // A new save destination does not exist yet, so it cannot be bookmarked for a worker.
  const stop = isMacAppStore() && result.bookmark ? app.startAccessingSecurityScopedResource(result.bookmark) : undefined
  try { await write() } finally { stop?.() }
}
app.on('will-quit', () => selectedFiles?.close())

const stateFileName = 'tokensmith-state.json'
const appName = 'TokenSmith'
const appIconFileName = 'tokensmith-icon.png'
let cloudGenerators: CloudGeneratorService
const chatRequests = new Map<string, AbortController>()
const questionSuggestionRequests = new Map<string, AbortController>()
const collectionRequests = new Set<{ ids: Set<string>; controller: AbortController }>()
function trackCollectionRequest(request: EngineChatRequest | EngineQuestionSuggestionRequest, controller: AbortController) {
  const ids = new Set([...request.materials.map(m => materialCollectionId(m.id)),
    ...(request.retrievedSources ?? []).map(s => materialCollectionId(s.materialId))].filter((id): id is string => Boolean(id)))
  const mounted = [...ids].map(id => { const item = collections().get(id); return { item, revision: item.indexRevision } })
  for (const source of request.retrievedSources ?? []) {
    const id = materialCollectionId(source.materialId)
    if (id && source.collectionRevision && collections().get(id).indexRevision !== source.collectionRevision) {
      throw new Error('This collection has changed. Start a new question or practice topic to use its current passages.')
    }
  }
  const tracked = { ids, controller }; collectionRequests.add(tracked)
  return { finish: () => {
    if (controller.signal.aborted) throw new DOMException('Request cancelled', 'AbortError')
    for (const { item, revision } of mounted) {
      collections().current(item)
      if (item.indexRevision !== revision) throw new Error('The collection changed during this request. Please try again.')
    }
  }, close: () => collectionRequests.delete(tracked) }
}

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError'
}

function withCloudStatus(state: AppStateSnapshot): AppStateSnapshot {
  return { ...state, models: state.models.map(model => {
    if (model.connectionId) return cloudGenerators.describeModel(model)
    if (model.engine === 'remote' && (model.role === 'generator' || !model.role)) {
      return { ...model, cloudCredentialStatus: modelWithRememberedRemoteApiKey(model).apiKey ? 'connected' : 'reconnect' }
    }
    return model
  }) }
}

function getAppIconPath(): string {
  const candidates = app.isPackaged
    ? [join(process.resourcesPath, appIconFileName)]
    : [join(app.getAppPath(), 'build-resources', appIconFileName), join(__dirname, '../../build-resources', appIconFileName)]

  return candidates.find((candidate) => existsSync(candidate)) ?? candidates[0]
}

function applyDockIcon(): void {
  if (process.platform !== 'darwin') {
    return
  }

  const icon = nativeImage.createFromPath(getAppIconPath())

  if (!icon.isEmpty()) {
    app.dock?.setIcon(icon)
  }
}

function getStatePath(): string {
  return join(app.getPath('userData'), stateFileName)
}

async function loadAppState(): Promise<AppStateSnapshot | null> {
  try {
    const stateJson = await readFile(getStatePath(), 'utf8')
    let state = JSON.parse(stateJson) as AppStateSnapshot
    if (state.collectionFormatVersion !== 1) state = { ...state, collectionFormatVersion: 1,
      materials: [], conversations: [], activeConversationId: '', practice: undefined, studyScope: [] }
    rememberRemoteModelApiKeys(state.models)

    const safeState = sanitizeAppStateSecrets(removeRetiredModelState({ ...state, collectionFormatVersion: 1 }))
    const safeStateJson = JSON.stringify(safeState, null, 2)
    if (safeStateJson !== stateJson) {
      await writeFile(getStatePath(), safeStateJson, 'utf8')
    }

    return withCloudStatus(safeState)
  } catch (error) {
    if (error instanceof Error && 'code' in error && error.code === 'ENOENT') {
      return null
    }

    throw error
  }
}

const writeStateSnapshot = createStateWriter()

async function saveAppState(state: AppStateSnapshot): Promise<AppStateSnapshot> {
  const statePath = getStatePath()
  rememberRemoteModelApiKeys(state.models)
  const safeState = sanitizeAppStateSecrets(removeRetiredModelState({ ...state, collectionFormatVersion: 1 }))

  try { await writeStateSnapshot(statePath, JSON.stringify(safeState, null, 2)) }
  catch (reason) { const failure = saveFailure(reason); throw appError(failure.code, failure) }

  return safeState
}

function createId(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
}

async function pickMaterials(): Promise<PickMaterialsResult> {
  const result = await openFileDialog({
    title: 'Add documents',
    buttonLabel: 'Add documents',
    properties: ['openFile', 'multiSelections'],
    filters: [{ name: 'Documents', extensions: ['pdf', 'md', 'markdown', 'txt'] }]
  })

  if (result.canceled) {
    return {
      canceled: true,
      materials: []
    }
  }

  const materials = await Promise.all(result.filePaths.map((filePath) => createIndexingMaterial(filePath)))

  return {
    canceled: false,
    materials
  }
}

async function pickMaterialFolder(library = false): Promise<PickMaterialFolderResult> {
  const result = await openFileDialog({
    title: library ? 'Open library' : 'Choose Document Folder',
    buttonLabel: library ? 'Open library' : 'Choose',
    properties: ['openDirectory']
  })

  if (result.canceled || result.filePaths.length === 0) {
    return {
      canceled: true
    }
  }

  const folderPath = result.filePaths[0]

  return {
    canceled: false,
    path: folderPath,
    title: parse(folderPath).name
  }
}

async function pickDocumentSource(): Promise<PickMaterialFolderResult> {
  const result = await openFileDialog({ title: 'Choose folder or file', buttonLabel: 'Choose',
    properties: ['openFile', 'openDirectory'],
    filters: [{ name: 'Documents', extensions: ['pdf', 'md', 'markdown', 'txt'] }] })
  if (result.canceled || !result.filePaths[0]) return { canceled: true }
  const path = result.filePaths[0]
  const info = await stat(path)
  if (!info.isDirectory() && (!info.isFile() || !['.pdf', '.md', '.markdown', '.txt'].includes(extname(path).toLowerCase())))
    throw new Error('Choose a document folder, PDF, Markdown, or text file.')
  return { canceled: false, path, kind: info.isDirectory() ? 'folder' : 'document',
    title: info.isDirectory() ? parse(path).base : parse(path).name }
}

async function createIndexingMaterial(materialPath: string): Promise<CourseMaterial> {
  const materialStat = await stat(materialPath)
  const title = parse(materialPath).name
  const materialId = createId('material')

  return {
    id: materialId,
    title,
    detail: materialStat.isDirectory() ? 'Parsing folder' : 'Parsing file',
    status: 'indexing',
    kind: materialStat.isDirectory() ? 'folder' : 'document',
    path: materialPath,
    addedAt: new Date().toISOString(),
    fileCount: materialStat.isDirectory() ? 0 : 1,
    wordCount: 0,
    chunkCount: 0,
    isActive: false,
    indexing: {
      materialId,
      phase: 'parsing',
      percent: 1,
      processedFiles: 0,
      totalFiles: materialStat.isDirectory() ? 0 : 1,
      processedEmbeddings: 0,
      totalEmbeddings: 0,
      message: 'Parsing'
    }
  }
}

function normalizeSourcePath(path?: string): string | null {
  if (!path) {
    return null
  }

  try {
    if (path.startsWith('file://')) {
      return resolve(decodeURIComponent(new URL(path).pathname))
    }
  } catch {
    return null
  }

  return resolve(path)
}

function isSameOrChildPath(parentPath: string, childPath: string): boolean {
  const relativePath = relative(parentPath, childPath)
  return relativePath === '' || (!!relativePath && !relativePath.startsWith('..') && !isAbsolute(relativePath))
}

function isMarkdownSourcePath(path: string): boolean {
  const extension = extname(path).toLowerCase()
  return extension === '.md' || extension === '.markdown' || extension === '.txt'
}

interface IndexedPdfSourceResolution {
  path: string
  title: string
  page?: number
  thumbnailPath?: string
}

function normalizedPageNumber(page: unknown): number | undefined {
  const numericPage = Number(page)
  return Number.isFinite(numericPage) && numericPage > 0 ? Math.round(numericPage) : undefined
}

async function resolveIndexedPdfSource(source: ChatSource): Promise<IndexedPdfSourceResolution> {
  const { collection } = collections().forMaterial(source.materialId ?? '')
  const resolvedSource = await resolveSourceDocumentWithPython(source)
  collections().current(collection)

  if (resolvedSource?.path) {
    const pdfPath = normalizeSourcePath(resolvedSource.path)
    if (!pdfPath || extname(pdfPath).toLowerCase() !== '.pdf') {
      throw new Error('This source is not backed by a PDF file.')
    }

    const pdfStat = existsSync(pdfPath) ? statSync(pdfPath) : undefined
    if (!pdfStat?.isFile()) {
      throw appError('TS-FILE-002', { materialId: source.materialId, operation: 'read' })
    }

    return {
      path: pdfPath,
      title: resolvedSource.title || source.documentTitle || source.title || parse(pdfPath).name,
      page: sourcePageNumber(source) ?? normalizedPageNumber(resolvedSource.page),
      thumbnailPath: resolvedSource.thumbnailPath || source.thumbnailPath
    }
  }

  throw new Error('This passage is no longer available in the loaded collection.')
}

function pdfThumbnailRootPath(source: ChatSource): string {
  return join(collections().forMaterial(source.materialId ?? '').collection.path, 'tokensmith-pdf-thumbnails')
}

function sourcePageNumber(source: ChatSource): number | undefined {
  return normalizedPageNumber(source.pageStart)
}

function cachedThumbnailPathForPdfPage(source: ChatSource, pdfPath: string, page: number): string {
  const digest = createHash('sha256').update(pdfPath).digest('hex').slice(0, 20)
  return join(pdfThumbnailRootPath(source), digest, `page-${String(page).padStart(4, '0')}.png`)
}

function resolveCachedThumbnailPath(
  source: ChatSource,
  pdfPath: string,
  page: number | undefined,
  resolvedThumbnailPath?: string
): string {
  const candidates = [
    normalizeSourcePath(resolvedThumbnailPath),
    normalizeSourcePath(source.thumbnailPath),
    page ? cachedThumbnailPathForPdfPage(source, pdfPath, page) : undefined
  ].filter((candidate): candidate is string => Boolean(candidate && extname(candidate).toLowerCase() === '.png'))

  for (const thumbnailPath of candidates) {
    if (!isSameOrChildPath(pdfThumbnailRootPath(source), thumbnailPath)) {
      continue
    }

    if (!existsSync(thumbnailPath)) {
      continue
    }

    const thumbnailStat = statSync(thumbnailPath)
    if (thumbnailStat.isFile()) {
      return thumbnailPath
    }
  }

  throw new Error('This source does not have a cached thumbnail yet.')
}

async function getPdfForSource(source: ChatSource): Promise<PdfSourceDocument> {
  const resolvedSource = await resolveIndexedPdfSource(source)
  const dataUrl = `data:application/pdf;base64,${readFileSync(resolvedSource.path).toString('base64')}`

  return {
    title: resolvedSource.title,
    dataUrl,
    path: resolvedSource.path,
    page: resolvedSource.page
  }
}

async function getPdfThumbnailForSource(source: ChatSource): Promise<PdfSourceThumbnail> {
  collections().forMaterial(source.materialId ?? '')
  const resolvedSource = await resolveIndexedPdfSource(source)
  const thumbnailPath = resolveCachedThumbnailPath(
    source,
    resolvedSource.path,
    resolvedSource.page,
    resolvedSource.thumbnailPath
  )
  const dataUrl = `data:image/png;base64,${readFileSync(thumbnailPath).toString('base64')}`

  return {
    title: resolvedSource.title,
    dataUrl,
    path: thumbnailPath,
    page: resolvedSource.page
  }
}

async function getMarkdownForSource(source: ChatSource): Promise<MarkdownSourceDocument> {
  const { collection } = collections().forMaterial(source.materialId ?? '')
  const resolvedSource = await resolveSourceDocumentWithPython(source)
  collections().current(collection)
  const markdownPath = normalizeSourcePath(resolvedSource?.path)
  if (!markdownPath || !isMarkdownSourcePath(markdownPath)) {
    throw new Error('This source is not backed by a Markdown file.')
  }

  const markdownStat = existsSync(markdownPath) ? statSync(markdownPath) : undefined
  if (!markdownStat?.isFile()) {
    throw appError('TS-FILE-002', { materialId: source.materialId, operation: 'read' })
  }

  return {
    title: resolvedSource?.title || source.documentTitle || source.title || parse(markdownPath).name,
    path: markdownPath,
    text: readFileSync(markdownPath, 'utf8'),
    chunkText: source.context || source.excerpt,
    locator: source.locator,
    sectionHeader: source.sectionHeader,
    lineFrom: source.lineFrom ?? resolvedSource?.lineFrom,
    lineTo: source.lineTo ?? resolvedSource?.lineTo
  }
}

function createMainWindow(): void {
  const mainWindow = new BrowserWindow({
    width: 1200,
    height: 780,
    minWidth: 960,
    minHeight: 640,
    title: 'TokenSmith',
    backgroundColor: '#f7f4ef',
    icon: getAppIconPath(),
    titleBarStyle: process.platform === 'darwin' ? 'hiddenInset' : 'default',
    trafficLightPosition: { x: 16, y: 16 },
    webPreferences: {
      preload: join(__dirname, '../preload/index.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false
    }
  })

  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    void shell.openExternal(url)
    return { action: 'deny' }
  })

  mainWindow.maximize()

  if (process.env.ELECTRON_RENDERER_URL) {
    void mainWindow.loadURL(process.env.ELECTRON_RENDERER_URL)
  } else {
    void mainWindow.loadFile(join(__dirname, '../renderer/index.html'))
  }
}

app.setName(appName)

app.whenReady().then(async () => {
  if (isMacAppStore()) {
    const nativeRequire = createRequire(join(app.getAppPath(), 'package.json'))
    const bridge = nativeRequire(join(app.getAppPath(), 'native', 'mas-bookmarks.node')) as { createBookmark(path: string): Buffer }
    selectedFiles = new SecurityScopedFiles(join(app.getPath('userData'), 'selected-files.json'),
      bookmark => { const stop = app.startAccessingSecurityScopedResource(bookmark); return () => stop() },
      path => console.warn(`Select this file or folder again to restore access: ${path}`),
      path => bridge.createBookmark(path).toString('base64'))
    await selectedFiles.restore()
    setPythonFileAccess(paths => selectedFiles!.workerBookmarks(paths))
  }
  setRemoteGeneratorTransport((input, init) => net.fetch(input instanceof URL ? input.toString() : input, { ...init, credentials: 'omit' }))
  cloudGenerators = new CloudGeneratorService(join(app.getPath('userData'), 'cloud-connections.json'), safeStorage, remoteGeneratorFetch)
  await cloudGenerators.initialize()
  await collections().initialize()
  setCloudCredentialResolver(model => cloudGenerators.credentialFor(model))
  applyDockIcon()

  ipcMain.on('app:distribution', event => { event.returnValue = isMacAppStore() ? 'mas' : 'direct' })
  ipcMain.handle('app:get-version', () => app.getVersion())
  ipcMain.handle('app:get-log-file', () => readTokenSmithLogFile())
  ipcMain.handle('device:capabilities', () =>
    detectDeviceCapabilities(
      process.env.OLLAMA_MODELS?.trim() || app.getPath('home'),
      () => app.getGPUInfo('complete')
    )
  )
  ipcMain.handle('state:load', () => loadAppState())
  ipcMain.handle('practice:export-record', async (_event, record: string) => {
    const value = JSON.parse(record)
    const content = JSON.stringify(value, null, 2)
    const result = await saveFileDialog({ title: 'Save practice record',
      defaultPath: practiceRecordFilename, filters: [{ name: 'JSON', extensions: ['json'] }] })
    if (result.canceled || !result.filePath) return false
    await withSaveAccess(result, () => writeFile(result.filePath!, content, 'utf8'))
    return true
  })
  ipcMain.handle('state:save', (_event, state: AppStateSnapshot) => saveAppState(state))
  ipcMain.handle('cloud:connections', () => cloudGenerators.status())
  ipcMain.handle('cloud:discover', (_event, input: CloudConnectionInput) => cloudResult(() => cloudGenerators.discover(input)))
  ipcMain.handle('cloud:connect-generator', (_event, input: CloudGeneratorInput) => cloudResult(() => cloudGenerators.connect(input)))
  ipcMain.handle('cloud:forget', (_event, connectionId: string) => cloudResult(() => cloudGenerators.forget(connectionId)))
  ipcMain.handle('cloud:cancel', (_event, requestId: string) => cloudGenerators.cancel(requestId))
  ipcMain.handle('engine:list', () => listEngines())
  ipcMain.handle('engine:chat', async (event, request: EngineChatRequest, streamAnswer?: boolean) => {
    const key = `${event.sender.id}:${request.requestId}`
    const controller = new AbortController()
    const tracked = trackCollectionRequest(request, controller)
    if (request.requestId) chatRequests.set(key, controller)
    try {
      const result = await withModelLoadingProgress(request.requestId, progress => {
        if (!event.sender.isDestroyed()) event.sender.send('engine:model-loading', progress)
      }, controller.signal, () => sendChatMessage(request, {
        signal: controller.signal,
        onAnswerDelta: streamAnswer && request.requestId ? (text) => {
          if (!controller.signal.aborted && !event.sender.isDestroyed()) {
            event.sender.send('engine:answer-delta', request.requestId, text)
          }
        } : undefined,
        onAnswer: (answer, hasFollowUps) => {
          tracked.finish()
          if (request.requestId && !controller.signal.aborted && !event.sender.isDestroyed()) {
            event.sender.send('engine:answer-ready', request.requestId, answer, hasFollowUps)
          }
        }
      }))
      tracked.finish()
      return result
    } finally {
      tracked.close()
      if (chatRequests.get(key) === controller) chatRequests.delete(key)
    }
  })
  ipcMain.handle('engine:resolve-question', async (event, request: EngineQuestionRewriteRequest) => {
    const key = `${event.sender.id}:${request.requestId}`
    const controller = new AbortController()
    if (request.requestId) chatRequests.set(key, controller)
    try { return await withModelLoadingProgress(request.requestId, progress => {
      if (!event.sender.isDestroyed()) event.sender.send('engine:model-loading', progress)
    }, controller.signal, () => resolveChatQuestion(request, controller.signal)) }
    finally { if (chatRequests.get(key) === controller) chatRequests.delete(key) }
  })
  ipcMain.handle('engine:review-answer', async (event, request: EngineAnswerReviewRequest, listen?: boolean) => {
    const key = `${event.sender.id}:${request.requestId}`
    const controller = new AbortController()
    if (request.requestId) chatRequests.set(key, controller)
    try { return await withModelLoadingProgress(request.requestId, progress => {
      if (!event.sender.isDestroyed()) event.sender.send('engine:model-loading', progress)
    }, controller.signal, () => reviewAnswer(request, controller.signal, listen && request.requestId ? label => {
      if (!controller.signal.aborted && !event.sender.isDestroyed()) event.sender.send('engine:review-progress', request.requestId, label)
    } : undefined)) }
    finally { if (chatRequests.get(key) === controller) chatRequests.delete(key) }
  })
  ipcMain.handle('engine:cancel-chat', (event, requestId: string) => {
    chatRequests.get(`${event.sender.id}:${requestId}`)?.abort()
  })
  ipcMain.handle('engine:suggest-questions', async (event, requestId: string, request: EngineQuestionSuggestionRequest) => {
    const controller = new AbortController()
    const tracked = trackCollectionRequest(request, controller)
    questionSuggestionRequests.set(requestId, controller)
    try {
      const result = await withModelLoadingProgress(requestId, progress => {
        if (!event.sender.isDestroyed()) event.sender.send('engine:model-loading', progress)
      }, controller.signal, () => suggestChatQuestions(request, controller.signal))
      tracked.finish()
      return result
    } catch (error) {
      if (isAbortError(error)) return { suggestions: [] }
      throw error
    } finally {
      tracked.close()
      questionSuggestionRequests.delete(requestId)
    }
  })
  ipcMain.handle('engine:cancel-suggest-questions', (_event, requestId: string) => {
    questionSuggestionRequests.get(requestId)?.abort()
  })
  ipcMain.handle('collections:list', () => collections().list())
  ipcMain.handle('collections:create', (_event, path: string, name: string) => collections().create(path, name))
  ipcMain.handle('libraries:create', (_event, name: string) => collections().createManaged(name))
  ipcMain.handle('libraries:pick', () => pickMaterialFolder(true))
  ipcMain.handle('collections:load', (_event, path: string) => collections().load(path))
  ipcMain.handle('collections:unload', (_event, id: string) => collections().unload(id, async () => {
    for (const request of collectionRequests) if (request.ids.has(id)) request.controller.abort()
    await bookPreparation.cancelCollection(id)
    await cancelCollectionIndexing(id)
  }))
  ipcMain.handle('libraries:export', async (_event, id: string) => {
    const library = collections().get(id)
    if (bookPreparation.isCollectionIndexing(id)) throw new Error('Finish or pause document indexing before exporting. Topic extraction can continue during export.')
    const result = await saveFileDialog({ title: 'Export Library',
      defaultPath: `${library.name.replace(/[\\/:*?"<>|]/g, '_')}.tokensmith`,
      filters: [{ name: 'TokenSmith Library', extensions: ['tokensmith'] }] })
    if (result.canceled || !result.filePath) return false
    if (bookPreparation.isCollectionIndexing(id)) throw new Error('Finish or pause document indexing before exporting. Topic extraction can continue during export.')
    const destination = isMacAppStore() || result.filePath.toLowerCase().endsWith('.tokensmith') ? result.filePath : `${result.filePath}.tokensmith`
    await withSaveAccess(result, async () => {
      if (isMacAppStore()) await exportViaContainer(app.getPath('userData'), destination, path => exportLibraryWithPython(id, path))
      else await exportLibraryWithPython(id, destination)
    })
    return true
  })
  ipcMain.handle('libraries:import', async () => {
    const result = await openFileDialog({ title: 'Import Library', buttonLabel: 'Import Library',
      properties: ['openFile'], filters: [{ name: 'TokenSmith Library', extensions: ['tokensmith'] }] })
    if (result.canceled || !result.filePaths[0]) return null
    const id = randomUUID(), path = join(app.getPath('userData'), 'libraries', id)
    await mkdir(path, { recursive: true })
    try {
      await importLibraryWithPython(result.filePaths[0], path, id)
      return await collections().load(path)
    } catch (error) {
      await rm(path, { recursive: true, force: true })
      throw error
    }
  })
  ipcMain.handle('libraries:delete', async (_event, id: string) => {
    const library = collections().list().find(item => item.id === id)
    if (!library) return collections().list()
    const { response } = await dialog.showMessageBox({
      type: 'warning', message: `Delete “${library.name}” from TokenSmith?`,
      detail: 'This removes the library from your library list and stops its active preparation. Original documents and saved library files remain on disk.',
      buttons: ['Cancel', 'Delete Library'], defaultId: 0, cancelId: 0, noLink: true
    })
    if (response !== 1) return null
    return collections().remove(id, async () => {
      for (const request of collectionRequests) if (request.ids.has(id)) request.controller.abort()
      await bookPreparation.cancelCollection(id)
      await cancelCollectionIndexing(id)
    })
  })
  ipcMain.handle('collections:locate-folder', (_event, materialId: string, path: string, sourcePath?: string) => locateCollectionFolder(materialId, path, sourcePath))
  ipcMain.handle('collections:topic-inventory', (_event, id: string) => collections().topicInventory(id))
  ipcMain.handle('library:pick-materials', () => pickMaterials())
  ipcMain.handle('library:pick-document-folder', () => pickDocumentSource())
  ipcMain.handle('library:pick-material-folder', () => pickMaterialFolder())
  ipcMain.handle('library:starter-sources', (_event, materials: CourseMaterial[], limit?: number, documents?: StudyDocumentRef[]) =>
    starterSourcesWithPython(materials, limit, documents)
  )
  ipcMain.handle('library:study-documents', () => studyDocumentsWithPython())
  ipcMain.handle('library:practice-sources', (_event, documents: StudyDocumentRef[], usedSourceKeys: string[], questionIndex: number) =>
    practiceSourcesWithPython(documents, usedSourceKeys, questionIndex)
  )
  ipcMain.handle('library:search', (event, query: string, materials: CourseMaterial[], limit: number, embeddingModels?: LocalModel[], searchMode?: SearchMode, options?: LibrarySearchOptions) =>
    withModelLoadingProgress(options?.requestId, progress => {
      if (!event.sender.isDestroyed()) event.sender.send('engine:model-loading', progress)
    }, undefined, () => searchLibraryWithPython(query, materials, limit, embeddingModels, searchMode, options))
  )
  ipcMain.handle('library:get-pdf-for-source', (_event, source: ChatSource) => getPdfForSource(source))
  ipcMain.handle('library:get-pdf-thumbnail-for-source', (_event, source: ChatSource) =>
    getPdfThumbnailForSource(source)
  )
  ipcMain.handle('library:get-markdown-for-source', (_event, source: ChatSource) => getMarkdownForSource(source))
  ipcMain.handle('library:cancel-index-material', (_event, materialId: string) =>
    bookPreparation.cancel(materialId)
  )
  ipcMain.handle(
    'library:preview-cleaning',
    (
      _event,
      materialPath: string,
      options?: {
        cleaningProfileId?: CleaningProfileId
        cleaningRuleIds?: CleaningRuleId[]
      }
    ) => previewCleaningWithPython(materialPath, options)
  )
  ipcMain.handle(
    'library:index-material',
    (
      _event,
      materialId: string,
      materialPath: string,
      embeddingModel?: LocalModel,
      options?: IndexMaterialOptions
    ) => bookPreparation.run(materialId, materialPath, embeddingModel, options)
  )
  ipcMain.handle('library:preparation-report', (_event, path: string, documentPath?: string, materialId?: string) => preparationReportWithPython(path, documentPath, materialId))
  ipcMain.handle('library:extract-topics', (_event, materialId: string, model?: LocalModel) =>
    bookPreparation.run(materialId, '', undefined, { preparationModel: model }, true))
  ipcMain.handle('library:list-materials', () => listIndexedMaterialsWithPython())
  ipcMain.handle('library:set-material-enabled', (_event, materialId: string, isActive: boolean) =>
    setMaterialEnabledWithPython(materialId, isActive)
  )
  ipcMain.handle('library:remove-material', (_event, materialId: string, materialPath?: string) =>
    removeMaterialWithPython(materialId, materialPath)
  )
  ipcMain.handle('libraries:embedding-models', (_event, models: LocalModel[]) => libraryEmbeddingModels(models))
  ipcMain.handle('ollama:status', (_event, baseUrl?: string) => getOllamaStatus(baseUrl))
  ipcMain.handle('models:context-metadata', (_event, model: LocalModel) =>
    getModelContextMetadata(model.engine === 'remote' ? modelWithRememberedRemoteApiKey(model) : model)
  )
  ipcMain.handle('ollama:open-download-page', () => openOllamaDownloadPage())
  ipcMain.handle('ollama:open-app', () => openOllamaApp())
  ipcMain.handle('ollama:start-service', () => startOllamaService())
  ipcMain.handle('ollama:search-models', (_event, query: string, role?: LocalModelRole, limit?: number) =>
    searchOllamaLibrary(query, role, limit)
  )
  ipcMain.handle('ollama:pull-model', (_event, modelName: string, baseUrl?: string) => pullOllamaModel(modelName, baseUrl))
  ipcMain.handle('ollama:cancel-pull', (_event, modelName: string, baseUrl?: string) => cancelOllamaPullModel(modelName, baseUrl))
  ipcMain.handle('ollama:delete-model', (_event, modelName: string, baseUrl?: string) => deleteOllamaModel(modelName, baseUrl))
  ipcMain.handle('models:remove-model', (_event, model: LocalModel) => {
    if (!isMacAppStore() && (model.engine === 'ollama' || model.source === 'ollama')) {
      return deleteOllamaModel(model.ollamaModelName ?? model.name, model.ollamaBaseUrl)
    }
  })

  createMainWindow()

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createMainWindow()
    }
  })
})

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit()
  }
})
