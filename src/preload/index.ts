import { contextBridge, ipcRenderer, type IpcRendererEvent } from 'electron'
import type { TokenSmithBridge } from '../shared/bridge'

const tokenSmithBridge: TokenSmithBridge = {
  exportPracticeRecord: record => ipcRenderer.invoke('practice:export-record', record),
  onModelLoading: callback => {
    const listener = (_event: IpcRendererEvent, progress: Parameters<typeof callback>[0]) => callback(progress)
    ipcRenderer.on('engine:model-loading', listener)
    return () => { ipcRenderer.off('engine:model-loading', listener) }
  },
  getModelContextMetadata: (model) => ipcRenderer.invoke('models:context-metadata', model),
  platform: process.platform,
  // Sandboxed preloads expose a limited process object; ask the main process.
  distribution: ipcRenderer.sendSync('app:distribution'),
  getAppVersion: () => ipcRenderer.invoke('app:get-version') as Promise<string>,
  getDeviceCapabilities: () =>
    ipcRenderer.invoke('device:capabilities') as Promise<
      Awaited<ReturnType<TokenSmithBridge['getDeviceCapabilities']>>
    >,
  getLogFile: () => ipcRenderer.invoke('app:get-log-file') as Promise<Awaited<ReturnType<TokenSmithBridge['getLogFile']>>>,
  loadAppState: () => ipcRenderer.invoke('state:load') as Promise<Awaited<ReturnType<TokenSmithBridge['loadAppState']>>>,
  saveAppState: (state) =>
    ipcRenderer.invoke('state:save', state) as Promise<Awaited<ReturnType<TokenSmithBridge['saveAppState']>>>,
  listEngines: () => ipcRenderer.invoke('engine:list') as Promise<Awaited<ReturnType<TokenSmithBridge['listEngines']>>>,
  resolveChatQuestion: (request) =>
    ipcRenderer.invoke('engine:resolve-question', request) as Promise<
      Awaited<ReturnType<TokenSmithBridge['resolveChatQuestion']>>
    >,
  reviewAnswer: async (request, onProgress) => {
    const listen = Boolean(request.requestId && onProgress)
    const listener = (_event: IpcRendererEvent, id: string, label: string) => {
      if (id === request.requestId) onProgress?.(label)
    }
    if (listen) ipcRenderer.on('engine:review-progress', listener)
    try {
      return await ipcRenderer.invoke('engine:review-answer', request, listen)
    } finally {
      if (listen) ipcRenderer.off('engine:review-progress', listener)
    }
  },
  sendChatMessage: async (request, onAnswer, onAnswerDelta) => {
    const listener = (_event: IpcRendererEvent, requestId: string, answer: Parameters<NonNullable<typeof onAnswer>>[0], hasFollowUps: boolean) => {
      if (requestId === request.requestId) onAnswer?.(answer, hasFollowUps)
    }
    const deltaListener = (_event: IpcRendererEvent, requestId: string, text: string) => {
      if (requestId === request.requestId) onAnswerDelta?.(text)
    }
    const streamAnswer = Boolean(request.requestId && onAnswerDelta)
    const hasAnswerListener = Boolean(request.requestId && onAnswer)
    if (hasAnswerListener) ipcRenderer.on('engine:answer-ready', listener)
    if (streamAnswer) ipcRenderer.on('engine:answer-delta', deltaListener)
    try {
      return await ipcRenderer.invoke('engine:chat', request, streamAnswer)
    } finally {
      if (hasAnswerListener) ipcRenderer.off('engine:answer-ready', listener)
      if (streamAnswer) ipcRenderer.off('engine:answer-delta', deltaListener)
    }
  },
  cancelChatRequest: requestId => ipcRenderer.invoke('engine:cancel-chat', requestId),
  suggestChatQuestions: (requestId, request) =>
    ipcRenderer.invoke('engine:suggest-questions', requestId, request) as Promise<
      Awaited<ReturnType<TokenSmithBridge['suggestChatQuestions']>>
    >,
  cancelChatQuestionSuggestions: (requestId) =>
    ipcRenderer.invoke('engine:cancel-suggest-questions', requestId) as Promise<void>,
  starterSources: (materials, limit, documents) =>
    ipcRenderer.invoke('library:starter-sources', materials, limit, documents) as Promise<
      Awaited<ReturnType<TokenSmithBridge['starterSources']>>
    >,
  searchLibrary: (query, materials, limit, embeddingModels, searchMode, options) =>
    ipcRenderer.invoke('library:search', query, materials, limit, embeddingModels, searchMode, options) as Promise<
      Awaited<ReturnType<TokenSmithBridge['searchLibrary']>>
    >,
  studyDocuments: () => ipcRenderer.invoke('library:study-documents'),
  practiceSources: (documents, usedSourceKeys, questionIndex) =>
    ipcRenderer.invoke('library:practice-sources', documents, usedSourceKeys, questionIndex),
  getPdfForSource: (source) =>
    ipcRenderer.invoke('library:get-pdf-for-source', source) as Promise<
      Awaited<ReturnType<TokenSmithBridge['getPdfForSource']>>
    >,
  getPdfThumbnailForSource: (source) =>
    ipcRenderer.invoke('library:get-pdf-thumbnail-for-source', source) as Promise<
      Awaited<ReturnType<TokenSmithBridge['getPdfThumbnailForSource']>>
    >,
  getMarkdownForSource: (source) =>
    ipcRenderer.invoke('library:get-markdown-for-source', source) as Promise<
      Awaited<ReturnType<TokenSmithBridge['getMarkdownForSource']>>
    >,
  pickMaterials: () =>
    ipcRenderer.invoke('library:pick-materials') as Promise<
      Awaited<ReturnType<TokenSmithBridge['pickMaterials']>>
    >,
  pickDocumentFolder: () => ipcRenderer.invoke('library:pick-document-folder'),
  pickMaterialFolder: () =>
    ipcRenderer.invoke('library:pick-material-folder') as Promise<
      Awaited<ReturnType<TokenSmithBridge['pickMaterialFolder']>>
    >,
  cancelMaterialIndexing: (materialId) =>
    ipcRenderer.invoke('library:cancel-index-material', materialId) as Promise<
      Awaited<ReturnType<TokenSmithBridge['cancelMaterialIndexing']>>
    >,
  previewCleaning: (materialPath, options) =>
    ipcRenderer.invoke('library:preview-cleaning', materialPath, options) as Promise<
      Awaited<ReturnType<TokenSmithBridge['previewCleaning']>>
    >,
  listCollections: () => ipcRenderer.invoke('collections:list'),
  createCollection: (path, name) => ipcRenderer.invoke('collections:create', path, name),
  createLibrary: name => ipcRenderer.invoke('libraries:create', name),
  pickLibrary: () => ipcRenderer.invoke('libraries:pick'),
  loadCollection: path => ipcRenderer.invoke('collections:load', path),
  exportLibrary: id => ipcRenderer.invoke('libraries:export', id),
  libraryEmbeddingModels: models => ipcRenderer.invoke('libraries:embedding-models', models),
  importLibrary: () => ipcRenderer.invoke('libraries:import'),
  deleteLibrary: id => ipcRenderer.invoke('libraries:delete', id),
  unloadCollection: id => ipcRenderer.invoke('collections:unload', id),
  locateCollectionFolder: (materialId, path, sourcePath) => ipcRenderer.invoke('collections:locate-folder', materialId, path, sourcePath),
  extractLibraryTopics: (id, model) => ipcRenderer.invoke('library:extract-topics', id, model),
  loadTopicInventory: id => ipcRenderer.invoke('collections:topic-inventory', id),
  preparationReport: (path, documentPath, materialId) => ipcRenderer.invoke('library:preparation-report', path, documentPath, materialId),
  indexMaterial: (materialId, materialPath, embeddingModel, options) =>
    ipcRenderer.invoke('library:index-material', materialId, materialPath, embeddingModel, options) as Promise<
      Awaited<ReturnType<TokenSmithBridge['indexMaterial']>>
    >,
  onMaterialIndexProgress: (callback) => {
    const listener = (_event: IpcRendererEvent, progress: Parameters<typeof callback>[0]) => {
      callback(progress)
    }

    ipcRenderer.on('library:index-progress', listener)
    return () => {
      ipcRenderer.off('library:index-progress', listener)
    }
  },
  listMaterials: () =>
    ipcRenderer.invoke('library:list-materials') as Promise<
      Awaited<ReturnType<TokenSmithBridge['listMaterials']>>
    >,
  setMaterialEnabled: (materialId, isActive) =>
    ipcRenderer.invoke('library:set-material-enabled', materialId, isActive) as Promise<
      Awaited<ReturnType<TokenSmithBridge['setMaterialEnabled']>>
    >,
  removeMaterial: (materialId, materialPath) =>
    ipcRenderer.invoke('library:remove-material', materialId, materialPath) as Promise<
      Awaited<ReturnType<TokenSmithBridge['removeMaterial']>>
    >,
  getOllamaStatus: baseUrl =>
    ipcRenderer.invoke('ollama:status', baseUrl) as Promise<Awaited<ReturnType<TokenSmithBridge['getOllamaStatus']>>>,
  openOllamaDownloadPage: () =>
    ipcRenderer.invoke('ollama:open-download-page') as Promise<
      Awaited<ReturnType<TokenSmithBridge['openOllamaDownloadPage']>>
    >,
  openOllamaApp: () =>
    ipcRenderer.invoke('ollama:open-app') as Promise<Awaited<ReturnType<TokenSmithBridge['openOllamaApp']>>>,
  startOllamaService: () =>
    ipcRenderer.invoke('ollama:start-service') as Promise<
      Awaited<ReturnType<TokenSmithBridge['startOllamaService']>>
    >,
  searchOllamaModels: (query, role, limit) =>
    ipcRenderer.invoke('ollama:search-models', query, role, limit) as Promise<
      Awaited<ReturnType<TokenSmithBridge['searchOllamaModels']>>
    >,
  pullOllamaModel: (modelName, baseUrl) =>
    ipcRenderer.invoke('ollama:pull-model', modelName, baseUrl) as Promise<
      Awaited<ReturnType<TokenSmithBridge['pullOllamaModel']>>
    >,
  cancelOllamaPull: (modelName, baseUrl) =>
    ipcRenderer.invoke('ollama:cancel-pull', modelName, baseUrl) as Promise<
      Awaited<ReturnType<TokenSmithBridge['cancelOllamaPull']>>
    >,
  deleteOllamaModel: (modelName, baseUrl) =>
    ipcRenderer.invoke('ollama:delete-model', modelName, baseUrl) as Promise<
      Awaited<ReturnType<TokenSmithBridge['deleteOllamaModel']>>
    >,
  onOllamaPullProgress: (callback) => {
    const listener = (_event: IpcRendererEvent, progress: Parameters<typeof callback>[0]) => {
      callback(progress)
    }

    ipcRenderer.on('ollama:pull-progress', listener)
    return () => {
      ipcRenderer.off('ollama:pull-progress', listener)
    }
  },
  getCloudConnections: () => ipcRenderer.invoke('cloud:connections'),
  discoverCloudModels: (input) => ipcRenderer.invoke('cloud:discover', input),
  connectCloudGenerator: (input) => ipcRenderer.invoke('cloud:connect-generator', input),
  forgetCloudConnection: (connectionId) => ipcRenderer.invoke('cloud:forget', connectionId),
  cancelCloudSetup: (requestId) => ipcRenderer.invoke('cloud:cancel', requestId),
  removeModel: (model) =>
    ipcRenderer.invoke('models:remove-model', model) as Promise<Awaited<ReturnType<TokenSmithBridge['removeModel']>>>,
}

contextBridge.exposeInMainWorld('tokensmith', tokenSmithBridge)
