import { PracticeExportPreview } from './PracticePacks'
import { answered, deferredMessage, fileFeedback, parsePracticeFile, practiceFileSession, type PracticeFile } from '@shared/practice-file'
import { savePracticeFile } from './save-practice-file'
import { useRetryDelay } from './useRetryDelay'
import { appError, classifyFailure, readAppFailure, errorMessage, saveFailure } from '@shared/app-errors'
import { RecoveryNotice } from './RecoveryNotice'
import { SourceRecovery } from './SourceRecovery'
import { assessmentLocked, assessmentDisplayQuestion, exportPractice, practiceConceptKey } from '@shared/practice-study'
import { practiceMastery, removePracticeHistory } from '@shared/practice-mastery'
import { practiceQuestionPlan, practiceTopics, practiceTopicKey } from '@shared/practice-question-plan'
import { MasteryMeter, TopicMasteryDetails } from './MasteryMeter'
import { usePracticeClock } from './hooks/usePracticeClock'
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ComponentType } from 'react'
import { ArrowLeft, ArrowRight, ChartColumn, Plus, RefreshCw } from 'lucide-react'
import type { ChatSelectedPassage, ChatSource, CourseMaterial, LocalModel, ModelRuntimeSettings, TokenSmithSettings } from '@shared/app-state'
import { practiceMessages, practiceQuestionText, practiceReviewLabel,
  type PracticeTopic, type PracticeQuestion, type PracticeSession, type PracticeState } from '@shared/practice'
import { gradeTrueFalse } from '@shared/quiz'
import { ChatModelPicker } from './ChatModelPicker'
import { MessageText } from './MessageText'
import { StudyHeader, type StudyPanels } from './StudyHeader'
import { StudySidebar } from './StudySidebar'
import { StudyMaterialsPane } from './StudyMaterialsPane'
import { SourceTray, maxSourceTrayCards } from './SourceTray'
import type { StudyCatalog } from './hooks/useStudyDocuments'
import { singleLibraryScope, studyDocumentKey, studyScopeKey, studyLibraryId, scopeRefs, type StudyDocumentRef } from '@shared/study-scope'
import { PracticeQuestionView, PracticeTopicView } from './PracticeQuestionView'
import { PracticeTopicPicker } from './PracticeTopicPicker'
import { PracticeActions, PracticeComposer } from './PracticeComposer'
import { ConversationViewport } from './ConversationViewport'
import { PracticeFeedbackView } from './PracticeFeedbackView'
import { createPracticeClient, type PracticePairs } from './practice-client'
import type { GenerationProgressApi } from './hooks/useGenerationProgress'
import { useSourceReader, type SourceReaderProps } from './hooks/useSourceReader'
import type { AnswerSourceDocument } from './answer-source-preview'
import { useSourcePane } from './hooks/useSourcePane'
import { SourcePane } from './SourcePane'
import { navigableSource } from './source-navigation'
import './practice.css'

interface Props extends StudyPanels {
  isActive: boolean
  state: PracticeState
  onChange: (update: (state: PracticeState) => PracticeState) => void
  onSaveRecoveryChange: (visible: boolean) => void
  onCommit?: (update: (state: PracticeState) => PracticeState) => Promise<PracticeState>
  onChat: (session: PracticeSession, question: PracticeQuestion, passage?: ChatSelectedPassage) => void
  onViewLog: () => void
  catalog: StudyCatalog
  scope: StudyDocumentRef[]
  onScopeChange: (scope: StudyDocumentRef[]) => void
  materials: CourseMaterial[]
  embeddingModels: LocalModel[]
  models: LocalModel[]
  selectedModel?: LocalModel
  settings: TokenSmithSettings
  modelSettingsFor: (id: string) => ModelRuntimeSettings
  onSelectModel: (id: string) => void
  onConnectCloud: (model?: LocalModel) => void
  onManageModels: () => void
  onOpenLibrary: () => void
  readSource: (source: ChatSource) => Promise<AnswerSourceDocument>
  SourceReader: ComponentType<SourceReaderProps>
  progress: GenerationProgressApi
}

// Preparing a question the student might never open must not issue a paid cloud request.
function canPrefetch(model: LocalModel | undefined) {
  if (!model || model.status !== 'ready' || model.engine !== 'ollama') return false
  if (/[:-]cloud(?:$|:)/i.test(model.ollamaModelName ?? '')) return false
  if (!model.ollamaBaseUrl) return true
  try { return ['localhost', '127.0.0.1', '[::1]'].includes(new URL(model.ollamaBaseUrl).hostname) }
  catch { return false }
}

type SaveAction = { sessionId: string; kind: 'import' | 'response' | 'completion' | 'navigation' }
export function PracticeScreen(props: Props) {
  const { state, onChange, isActive, models, catalog, settings, progress } = props
  const documents = catalog.documents
  const { historyOpen: sidebarOpen, onHistoryOpenChange: setSidebarOpen, materialsOpen, onMaterialsOpenChange: setMaterialsOpen } = props
  const [autoNext, setAutoNext] = useState<{ sessionId: string; questionId: string }>()
  const [exportPreview, setExportPreview] = useState(false)
  const [importReason, setImportReason] = useState('')
  const [modelPickerRequest, openModelPicker] = useState(0)
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  const practiceFileInput = useRef<HTMLInputElement>(null)
  const [unsaved, setUnsaved] = useState<SaveAction>()
  useLayoutEffect(() => {
    props.onSaveRecoveryChange(Boolean(unsaved))
    return () => props.onSaveRecoveryChange(false)
  }, [unsaved, props.onSaveRecoveryChange])
  const submitting = useRef(false)
  const [pending, setPending] = useState<{ id: string } | null>(null)
  const [pendingSources, setPendingSources] = useState<ChatSource[]>([])
  const reader = useSourceReader(props.readSource)
  const { state: passage, controller: sourcePreview } = useSourcePane()
  const [reviewOpen, setReviewOpen] = useState(false)
  const operation = useRef<{ id: string; controller: AbortController; sessionId: string; scopeKey: string } | null>(null)
  // The next question is generated while the current one is on screen and saved when the student asks for it.
  type Generated = { prepared: PracticeSession; generated: PracticeQuestion | null; generationMs: number; cursor: (current: PracticeSession) => PracticeSession }
  // Foreground requests and local prefetch share only unshown partners.
  // Keep them out of persisted history, exports and mastery calculations.
  const pairs = useRef<PracticePairs>(new Map())
  const prefetchFor = useRef<string | null>(null)
  const prefetch = useRef<{ id: string; controller: AbortController; sessionId: string; modelId: string; scopeKey: string
    sources: ChatSource[]; settled: boolean; result: Promise<Generated | { retry: Generated['cursor'] } | undefined> } | null>(null)
  const session = state.sessions.find(item => item.id === state.activeSessionId)
  useLayoutEffect(() => {
    if (!session) pairs.current.clear()
  }, [session?.id])
  const mastery = useMemo(() => practiceMastery(state.sessions, [], state.masteryRecords), [state.sessions, state.masteryRecords])
  const sessionTopics = session ? practiceTopics(session) : []
  const practicedTopics = new Set(session?.questions.filter(q => q.attempts.length && q.concept).map(q => practiceConceptKey(q.concept!)))
  const currentConcept = session?.questions[session.currentIndex]?.concept ?? session?.topic?.concept
  const topicMastery = currentConcept ? mastery.get(practiceConceptKey(currentConcept)) : undefined
  const activeSession = useRef({ id: session?.id, active: isActive })
  activeSession.current = { id: session?.id, active: isActive }
  const question = session?.questions[session.currentIndex]
  const fixedQuestions = Boolean(session?.assessment)
  const questionCount = session?.questions.length ?? 0
  const needsExportPreview = Boolean(session?.questions.some(q => q.requireReasoning))
  const questionPlan = useMemo(() => session && !session.assessment ? practiceQuestionPlan(session) : undefined, [session])
  const topicComplete = Boolean(questionPlan?.totalQuestions && !questionPlan.source && session?.questions.every(answered))
  const completed = topicComplete || Boolean(session?.sourcesExhausted && !session.assessment)
  const unfinishedFile = Boolean(session && assessmentLocked(session))
  const locked = unfinishedFile && question?.feedback !== 'immediate'
  const displayQuestion = locked && question ? assessmentDisplayQuestion(question) : question
  const awaitingCompletionSave = Boolean(session?.assessment?.completedAt && (saving || (unsaved?.sessionId === session.id && unsaved.kind === 'completion')))
  const resultsOpen = !unfinishedFile && !awaitingCompletionSave && (reviewOpen || Boolean(session?.assessment?.completedAt && !question))
  const canShowSources = (item: PracticeQuestion) => !locked && settings.application.showSources && item.sources.length > 0
  const sources = pending && !locked && settings.application.showSources ? pendingSources
    : question && canShowSources(question) ? question.sources : undefined
  const selectedSources = useMemo(() => sources?.slice(0, maxSourceTrayCards) ?? [], [sources])
  const model = session ? models.find(item => item.id === session.modelId) : props.selectedModel
  const available = model?.status === 'ready'
  const scope = props.scope
  const scopeKey = studyScopeKey(scope)
  const selected = scope.map(studyDocumentKey)
  const selectedLibrary = scope.length ? props.materials.find(m => m.id === scope[0].materialId)?.collectionId ?? studyLibraryId(scope[0]) : undefined
  const mixedSession = session && !session.assessment && singleLibraryScope(session.documents, props.materials).length !== session.documents.length
  useEffect(() => {
    // A successful catalog load is authoritative for a new practice selection.
    // Saved sessions keep their original evidence, including closed libraries.
    if (!isActive || session || catalog.status !== 'ready') return
    const available = new Set(documents.map(studyDocumentKey))
    const remaining = scope.filter(document => available.has(studyDocumentKey(document)))
    if (remaining.length !== scope.length) props.onScopeChange(remaining)
  }, [isActive, session, catalog.status, documents, scope, props.onScopeChange])
  function setScope(scope: StudyDocumentRef[]) {
    stop(); setError(''); setReviewOpen(false)
    props.onScopeChange(scope)
  }
  function cancelPrefetch() {
    prefetchFor.current = null
    const job = prefetch.current
    prefetch.current = null
    if (job && !job.settled) { job.controller.abort(); void window.tokensmith?.cancelChatRequest(job.id).catch(() => {}) }
  }
  function stop() {
    setAutoNext(undefined)
    cancelPrefetch()
    const job = operation.current
    operation.current = null
    if (job) {
      sourcePreview.finish(job.id)
      job.controller.abort()
      progress.cancel(job.id)
      void window.tokensmith?.cancelChatRequest(job.id).catch(() => {})
    }
    setPending(null)
    setPendingSources([])
  }
  useEffect(() => () => {
    const job = operation.current
    if (job) { job.controller.abort(); progress.cancel(job.id); void window.tokensmith?.cancelChatRequest(job.id).catch(() => {}) }
    operation.current = null
    cancelPrefetch()
    sourcePreview.dismiss()
  }, [progress])
  // Scope can also change in Chat while this screen is hidden.
  useLayoutEffect(() => {
    const job = operation.current
    if (job && (job.scopeKey !== scopeKey || job.sessionId !== session?.id)) stop()
  }, [scopeKey, session?.id])
  useEffect(() => { setError(''); setReviewOpen(false); setExportPreview(false) }, [scopeKey, session?.id])
  useLayoutEffect(() => {
    reader.close()
    // Starting a session begins generation before React commits its new ID.
    // Keep that request's preview; switching away invalidates it.
    if (!isActive || operation.current?.sessionId !== session?.id || operation.current?.scopeKey !== scopeKey) sourcePreview.dismiss()
  }, [isActive, scopeKey, session?.id, reader.close, sourcePreview])
  useEffect(() => {
    if (!settings.application.showSources) { sourcePreview.dismiss(); reader.close() }
    else if (!settings.application.readWhileWaiting) sourcePreview.dismissAutomatic()
  }, [settings.application.showSources, settings.application.readWhileWaiting, sourcePreview])
  useEffect(() => {
    if (isActive && question && !fixedQuestions && settings.application.showSources && window.innerWidth > 1200) setMaterialsOpen(true)
  }, [isActive, question?.id, locked, settings.application.showSources, setMaterialsOpen])

  function openSource(source: ChatSource) {
    reader.close()
    sourcePreview.select(source, sources ?? [], question ? practiceQuestionText(question) : undefined)
    setMaterialsOpen(true)
  }
  useEffect(() => { if (locked) { sourcePreview.dismiss(); reader.close() } }, [locked, sourcePreview, reader.close])

  function updateSession(id: string, update: (value: PracticeSession) => PracticeSession) {
    onChange(current => ({ ...current, sessions: current.sessions.map(item => item.id === id ? update(item) : item) }))
  }
  useEffect(() => {
    const attempt = question?.attempts.at(-1)
    if (!session || !question || !attempt || !isActive || locked || reviewOpen) return
    const id = `feedback:${attempt.id}`
    const record = () => {
      if (document.visibilityState !== 'visible' || !document.hasFocus()) return
      updateSession(session.id, s => s.observations?.some(e => e.id === id) ? s : ({ ...s, observations: [...(s.observations ?? []),
        { id, questionId: question.id, kind: 'feedback_shown', at: new Date().toISOString(), referenceId: attempt.id }] }))
    }
    record()
    window.addEventListener('focus', record); document.addEventListener('visibilitychange', record)
    return () => { window.removeEventListener('focus', record); document.removeEventListener('visibilitychange', record) }
  }, [session?.id, question?.id, question?.attempts.length, isActive, locked, reviewOpen])
  const timing = usePracticeClock(session, question, isActive && !reviewOpen && !pending && !saving && !unsaved, updateSession)
  async function commit(update: (value: PracticeState) => PracticeState) {
    if (props.onCommit) return props.onCommit(update)
    const next = update(state); onChange(() => next); return next
  }
  async function persist(action: SaveAction, update: (value: PracticeState) => PracticeState) {
    if (submitting.current) return
    submitting.current = true; setSaving(true); setError('')
    try {
      const saved = await commit(update)
      setUnsaved(undefined)
      if (activeSession.current.id !== action.sessionId || !activeSession.current.active) return
      const updated = saved.sessions.find(s => s.id === action.sessionId)
      if (!updated) return
      if (action.kind === 'completion') setReviewOpen(true)
      if (action.kind !== 'response') return
      // Only a newly saved answer may start the countdown; reviewing saved answers never does.
      if (!updated.assessment && !practiceQuestionPlan(updated).source) {
        updateSession(updated.id, s => ({ ...s, sourcesExhausted: true }))
      } else if (!updated.assessment && !mixedSession && settings.application.practiceAutoAdvance && updated.currentIndex === updated.questions.length - 1) {
        setAutoNext({ sessionId: updated.id, questionId: updated.questions[updated.currentIndex].id })
      }
    } catch (reason) {
      setUnsaved(action); const failure = saveFailure(reason); setError(appError(failure.code, failure).message)
    } finally { submitting.current = false; setSaving(false) }
  }
  useEffect(() => {
    if (!autoNext) return
    if (!isActive || reviewOpen || !settings.application.practiceAutoAdvance || session?.id !== autoNext.sessionId ||
        question?.id !== autoNext.questionId || pending || unsaved || document.hidden) {
      setAutoNext(undefined)
      return
    }
    if (saving) return
    const timer = window.setTimeout(() => {
      setAutoNext(undefined)
      if (session && !document.hidden) generate(session)
    }, 5000)
    const cancelWhenHidden = () => { if (document.hidden) setAutoNext(undefined) }
    document.addEventListener('visibilitychange', cancelWhenHidden)
    return () => { window.clearTimeout(timer); document.removeEventListener('visibilitychange', cancelWhenHidden) }
  }, [autoNext, isActive, reviewOpen, settings.application.practiceAutoAdvance, session?.id, question?.id, pending, saving, unsaved, scopeKey, session?.modelId])

  function saveNewSession(created: PracticeSession) {
    return persist({ sessionId: created.id, kind: 'import' }, current => ({ ...current, draftTopic: undefined,
      activeSessionId: created.id, sessions: [created, ...current.sessions] }))
  }
  function startFile(file: PracticeFile) {
    return saveNewSession(practiceFileSession(file, crypto.randomUUID(), settings.modelDefaults, new Date().toISOString()))
  }
  async function openPracticeFile(file?: File) {
    if (!file || submitting.current || unsaved) return
    let content: string
    try {
      if (file.size > 2_000_000) throw Error('size')
      content = await file.text()
    } catch {
      setImportReason(file.size > 2_000_000 ? 'Choose a file no larger than 2 MB.' : 'Choose a local copy that you can open.')
      setError(appError('TS-PRACTICE-004').message)
      return
    }
    let questions: PracticeFile
    try {
      questions = parsePracticeFile(JSON.parse(content))
    } catch (e) {
      setImportReason(e instanceof SyntaxError ? 'The file must contain valid JSON.' : e instanceof Error ? e.message : 'Choose a TokenSmith practice file.')
      setError(appError('TS-PRACTICE-005').message)
      return
    }
    await startFile(questions)
  }
  async function exportSession() {
    if (!session || unsaved) return
    try {
      await savePracticeFile(exportPractice([session]))
    } catch (reason) {
      setError(appError('TS-APP-004', { operation: 'export' }).message)
    }
  }
  async function finishPractice() {
    if (!session || !unfinishedFile || submitting.current || unsaved || !session.questions.every(answered)) return
    const completedAt = new Date().toISOString()
    await persist({ sessionId: session.id, kind: 'completion' }, current => ({ ...current, sessions: current.sessions.map(s => s.id !== session.id ? s : {
      ...s, currentIndex: s.questions.length, assessment: { ...s.assessment!, completedAt },
      questions: s.questions.map(q => q.feedback === 'immediate' ? q : { ...q, attempts: q.attempts.map(a => ({
        ...a, ...fileFeedback(q, a.answer, a.choice) })) }) }) }))
  }
  async function perform<T>(target: PracticeSession, label: string,
    run: (client: ReturnType<typeof createPracticeClient>, id: string, signal: AbortSignal) => Promise<T>,
    complete: (result: T, durationMs: number) => void) {
    if (operation.current) return
    const selectedModel = models.find(item => item.id === target.modelId)
    if (!window.tokensmith || !selectedModel || selectedModel.status !== 'ready') {
      setError(appError('TS-MODEL-002').message)
      return
    }
    const id = crypto.randomUUID()
    const controller = new AbortController()
    operation.current = { id, controller, sessionId: target.id, scopeKey: studyScopeKey(target.documents) }
    reader.close()
    sourcePreview.begin(id)
    setPendingSources([])
    setError('')
    setPending({ id })
    const started = performance.now()
    progress.begin({ id, materialIds: target.documents.map(d => d.materialId), kind: 'quiz', label, conversationId: target.id, model: selectedModel,
      settings: target.modelSettings, onStop: stop })
    try {
      const result = await run(createPracticeClient(window.tokensmith, selectedModel, settings, { materials: props.materials, embeddingModels: props.embeddingModels }, state.sessions, Math.random, state.masteryRecords, pairs.current), id, controller.signal)
      if (operation.current?.id !== id || controller.signal.aborted) return
      sourcePreview.finish(id)
      complete(result, performance.now() - started)
      progress.finish(id, 'Practice ready')
    } catch (reason) {
      if (operation.current?.id !== id || controller.signal.aborted) return
      let failure = classifyFailure(reason, 'practice')
      if (failure.code === 'TS-APP-999') failure = classifyFailure(reason, selectedModel.engine === 'remote' ? 'cloud-chat' : 'local-chat')
      setError(appError(failure.code, { modelName: selectedModel.name, ...failure }).message)
      progress.cancel(id)
    } finally {
      sourcePreview.finish(id)
      if (operation.current?.id === id) { operation.current = null; setPending(null); setPendingSources([]) }
    }
  }
  function generate(target: PracticeSession) {
    setAutoNext(undefined)
    if (target.assessment || mixedSession || retryDelay > 0 || studyScopeKey(target.documents) !== scopeKey) return
    if (!practiceTopics(target).length) { chooseSession(); return }
    if (practiceTopics(target).every(t => t.prepared) && !practiceQuestionPlan(target).source) {
      updateSession(target.id, current => ({ ...current, sourcesExhausted: true }))
      return
    }
    if (!target.documents.every(doc => documents.some(available => studyDocumentKey(available) === studyDocumentKey(doc)))) {
      setError(appError('TS-LIB-001').message); return
    }
    sourcePreview.dismiss()
    const ready = prefetch.current?.sessionId === target.id && prefetch.current.modelId === target.modelId &&
      prefetch.current.scopeKey === scopeKey ? prefetch.current : undefined
    void perform(target, 'Preparing question', async (client, id, signal) => {
      let next = target
      if (ready) {
        if (!ready.settled) readWhileWaiting(id, ready.sources)
        const result = await ready.result
        if (prefetch.current === ready) prefetch.current = null
        signal.throwIfAborted()
        if (result && 'retry' in result) next = result.retry(target)
        else if (result) return result
      }
      return ask(client, next, id, signal, (cursor, candidates) => {
        if (operation.current?.id !== id || signal.aborted) return
        updateSession(target.id, cursor)
        progress.stage(id, 'Preparing question')
        readWhileWaiting(id, candidates)
      })
    }, ({ prepared, generated, generationMs, cursor }) => {
      // Only a newly generated question can start another request. Give a recovering model a break after a retry.
      prefetchFor.current = generated && !error ? generated.id : null
      updateSession(target.id, current => generated
        ? { ...cursor(current), topic: prepared.topic, topics: prepared.topics, questionTargetAnswer: undefined,
          questions: [...current.questions, { ...generated, generationMs, item: { id: generated.id, version: '1', keyVersion: '1', origin: 'generated' as const } }], currentIndex: current.questions.length }
        : { ...cursor(current), topic: prepared.topic, topics: prepared.topics, sourcesExhausted: true })
    })
  }
  function readWhileWaiting(id: string, candidates: ChatSource[]) {
    setPendingSources(candidates)
    const source = candidates[0]
    if (activeSession.current.active && settings.application.showSources && settings.application.readWhileWaiting && source && navigableSource(source)) {
      if (sourcePreview.open(id, candidates)) setMaterialsOpen(true)
    }
  }
  async function ask(client: ReturnType<typeof createPracticeClient>, target: PracticeSession, id: string, signal: AbortSignal,
    onSelection: (cursor: (current: PracticeSession) => PracticeSession, candidates: ChatSource[]) => void): Promise<Generated> {
    const prepared = await client.prepareTopic(target, signal, id)
    const started = performance.now()
    let cursor = (current: PracticeSession) => current
    const generated = await client.question(prepared, id, signal, (questionSourceCursor, candidates, questionTargetAnswer, selectedTopic) => {
      // Retry advances the passage but retains the same randomly chosen key.
      cursor = current => ({ ...current, topic: prepared.topic, topics: prepared.topics, questionTargetAnswer,
        ...(prepared.topics ? { topicSourceCursors: { ...current.topicSourceCursors, [practiceTopicKey(selectedTopic)]: questionSourceCursor } } : { questionSourceCursor }) })
      onSelection(cursor, candidates)
    })
    return { prepared, generated, generationMs: performance.now() - started, cursor }
  }
  function prefetchNext(target: PracticeSession) {
    if (prefetch.current || operation.current || target.assessment || !window.tokensmith) return
    if (!practiceTopics(target).every(t => t.prepared) || !practiceQuestionPlan(target).source) return
    const selectedModel = models.find(item => item.id === target.modelId)
    if (!selectedModel || !canPrefetch(selectedModel)) return
    if (!target.documents.every(doc => documents.some(available => studyDocumentKey(available) === studyDocumentKey(doc)))) return
    const id = crypto.randomUUID()
    const controller = new AbortController()
    const client = createPracticeClient(window.tokensmith, selectedModel, settings, { materials: props.materials, embeddingModels: props.embeddingModels }, state.sessions, Math.random, state.masteryRecords, pairs.current)
    let retry: Generated['cursor'] | undefined
    const job = { id, controller, sessionId: target.id, modelId: target.modelId, scopeKey: studyScopeKey(target.documents), sources: [] as ChatSource[], settled: false,
      // Nothing is saved until the student asks for the question. A failed prefetch leaves the session as it was.
      result: ask(client, target, id, controller.signal, (cursor, candidates) => { retry = cursor; job.sources = candidates }).catch(reason => {
        // Keep the target and advance the passage only when Next is requested.
        if (retry && readAppFailure(reason)?.code === 'TS-PRACTICE-006') return { retry }
        // Next question then generates in view and reports any failure as it does today.
        if (prefetch.current === job) prefetch.current = null
        return undefined
      }).finally(() => { job.settled = true }) }
    prefetch.current = job
  }
  useEffect(() => {
    const job = prefetch.current
    if (job && (!isActive || !session || mixedSession || job.sessionId !== session.id ||
      job.modelId !== session.modelId || job.scopeKey !== scopeKey || !canPrefetch(model))) cancelPrefetch()
    if (pending || !question || prefetchFor.current !== question.id) return
    prefetchFor.current = null
    if (!isActive || document.hidden || !session || fixedQuestions || mixedSession || reviewOpen || answered(question) ||
      session.currentIndex !== session.questions.length - 1 || studyScopeKey(session.documents) !== scopeKey) return
    prefetchNext(session)
  }, [isActive, session?.id, session?.modelId, scopeKey, mixedSession, model, question?.id, pending, reviewOpen])
  function start(topic: PracticeTopic, topics?: PracticeTopic[]) {
    if (!isActive || session || !model || !available || operation.current || submitting.current || unsaved || !scopeReady || !topic.title.trim()) return
    const scope = documents.filter(item => selected.includes(studyDocumentKey(item)))
    if (!scope.length) return
    const concept = topic.concept ?? { courseId: studyScopeKey(scope), id: crypto.randomUUID(), title: topic.title }
    const created: PracticeSession = { observations: [], id: `practice-${crypto.randomUUID()}`, title: topic.title, ...(topics ? { topics } : { topic: { ...topic, concept } }), createdAt: new Date().toISOString(),
      documents: scope, modelId: model.id, modelSettings: props.modelSettingsFor(model.id), questions: [], currentIndex: 0 }
    onChange(current => ({ ...current, draftTopic: undefined, activeSessionId: created.id, sessions: [created, ...current.sessions] }))
    generate(created)
  }
  function chooseSession(id?: string) {
    stop(); setError(''); setReviewOpen(false)
    if (window.innerWidth <= 800) setSidebarOpen(false)
    const previous = state.sessions.find(item => item.id === id)
    if (previous && !previous.assessment) props.onScopeChange(scopeRefs(previous.documents))
    onChange(current => ({ ...current, draftTopic: undefined, activeSessionId: id,
      ...(id ? {} : { draftModelId: settings.application.defaultModelId }) }))
  }
  function deleteSession(id: string) {
    const target = state.sessions.find(item => item.id === id)
    if (!target || !window.confirm(`Delete "${target.title}" and its practice answers? Your topic mastery will be kept.`)) return
    if (session?.id === id) { stop(); setError('') }
    onChange(current => removePracticeHistory(current, id))
  }
  function clearSessions() {
    if (!window.confirm('Clear all practice conversations? Your topic mastery and Chat conversations will be kept.')) return
    stop(); setError(''); setReviewOpen(false)
    onChange(current => removePracticeHistory(current))
  }
  async function checkAnswer(answer: string, choice?: number, reasoning?: string) {
    if (!session || !question || submitting.current || unsaved || pending || operation.current || answered(question)) return
    if (!answer.trim() || (question.format === 'true_false' && !['True', 'False'].includes(answer))) return
    if (question.format === 'multiple_choice' && (choice === undefined || question.choices?.[choice]?.text !== answer ||
        (question.requireReasoning && !reasoning?.trim()))) return
    const at = timing()
    const help = (session.observations ?? []).filter(e => e.questionId === question.id && e.kind === 'help_shown')
    try {
      const verdict = locked ? { feedback: deferredMessage } : fixedQuestions ? fileFeedback(question, answer, choice)
        : { feedback: gradeTrueFalse(question, answer) }
      const id = crypto.randomUUID()
      await persist({ sessionId: session.id, kind: 'response' }, current => ({ ...current, sessions: current.sessions.map(s => s.id !== session.id ? s : {
        ...s, observations: [...(s.observations ?? []), { id, questionId: question.id, kind: 'submitted' as const, at: at.submittedAt }],
        questions: s.questions.map(q => q.id !== question.id || answered(q) ? q : { ...q, draft: answer,
          attempts: [...q.attempts, { id, answer, ...verdict, choice, reasoning: reasoning?.trim(), ...at, observationVersion: 1 as const,
            assistanceIds: help.map(e => e.id), assisted: help.length > 0 || Boolean(q.retry && q.attempts.length) }] }) }) }))
    } catch { setError(appError('TS-MODEL-006', { operation: 'grade' }).message) }
  }
  function chatAbout(item: PracticeQuestion, passage?: ChatSelectedPassage) {
    if (!session || locked) return
    stop()
    props.onChat(session, item, passage)
  }
  function quote(passage: ChatSelectedPassage) {
    const item = session?.questions.find(item => practiceMessages(item).some(message => message.id === passage.messageId))
    if (item) chatAbout(item, { ...passage, question: practiceQuestionText(item) })
  }
  function continueQuestion(index: number) {
    setAutoNext(undefined)
    if (!session || pending || saving || unsaved || index < 0 || index >= questionCount) return
    if (locked && session.questions[index].feedback === 'immediate' && index < session.currentIndex) return
    reader.close()
    if (index !== session.currentIndex) sourcePreview.dismiss()
    setReviewOpen(false)
    setError('')
    if (fixedQuestions) {
      void persist({ sessionId: session.id, kind: 'navigation' }, current => ({ ...current, sessions: current.sessions.map(s =>
        s.id === session.id ? { ...s, currentIndex: index } : s) }))
    } else updateSession(session.id, current => ({ ...current, currentIndex: index }))
  }
  const failure = error ? readAppFailure(error) : undefined
  const retryDelay = useRetryDelay(failure?.retryAt)
  const selectedCount = documents.filter(item => selected.includes(studyDocumentKey(item))).length
  const scopeReady = catalog.status === 'ready' && selectedCount > 0 && selectedCount === scope.length
  useEffect(() => {
    const topic = state.draftTopic
    if (!topic || !isActive || session || !available || !scopeReady) return
    // Let effect cleanup cancel a duplicate mount before creating the session.
    const timer = window.setTimeout(() => start(topic), 0)
    return () => window.clearTimeout(timer)
  }, [state.draftTopic, isActive, session?.id, scopeKey, scopeReady, model])
  const today = new Date().toDateString()
  const historyGroups = ['Today', 'Earlier'].map(label => ({ label, items: state.sessions
    .filter(item => (new Date(item.createdAt).toDateString() === today) === (label === 'Today'))
    .map(item => ({ id: item.id, title: item.title, detail: `${item.questions.length} question${item.questions.length === 1 ? '' : 's'}` +
      (item.assessment ? ` · revision ${item.assessment.version}` : '') })) }))
  const busy = Boolean(pending) || saving || Boolean(unsaved)
  const nextIndex = (session?.currentIndex ?? 0) + 1
  const canAdvance = (!question || answered(question)) && (fixedQuestions || (mixedSession ? nextIndex < questionCount : available && scopeReady && !retryDelay))
  return <div className={`view-frame study-frame practice-frame ${sidebarOpen ? 'has-history' : ''} ${materialsOpen && !fixedQuestions ? 'has-materials' : ''}`} hidden={!isActive} aria-busy={Boolean(pending)}>
    {sidebarOpen && <StudySidebar mode="practice" activeId={session?.id} groups={historyGroups}
      onNew={() => chooseSession()} onSelect={chooseSession} onRename={(id, title) => updateSession(id, current => ({ ...current, title }))}
      onDelete={deleteSession} onClear={clearSessions} onViewLog={props.onViewLog} />}
    <section className="practice-main">
      <StudyHeader mode="practice" historyOpen={sidebarOpen} onHistoryToggle={() => setSidebarOpen(!sidebarOpen)}
        materialsOpen={materialsOpen} onMaterialsToggle={fixedQuestions ? undefined : () => setMaterialsOpen(!materialsOpen)} count={scope.length}>
        {!fixedQuestions && <ChatModelPicker openRequest={modelPickerRequest} models={models} selectedModel={model} selectedModelId={session ? session.modelId : state.draftModelId} disabled={Boolean(pending) || saving || Boolean(unsaved)}
          onSelect={props.onSelectModel} onConnect={props.onConnectCloud} onManage={props.onManageModels} />}
        {session && !unfinishedFile && <button className="icon-button subtle" type="button" aria-label="Review progress" title="Review progress"
          aria-pressed={resultsOpen} disabled={busy} onClick={() => setReviewOpen(open => !open)}><ChartColumn size={18} aria-hidden="true" /></button>}
      </StudyHeader>
      {session && <div className="practice-topic-bar"><span title={session.title}>{session.title}{session.assessment && <small className="practice-muted"> · Revision {session.assessment.version}</small>}{sessionTopics.length > 1 && <small className="practice-muted"> · {practicedTopics.size} / {sessionTopics.length} topics covered</small>}</span>
        {!fixedQuestions && sessionTopics.length === 1 && <div className="practice-live-mastery" aria-live="polite"><MasteryMeter score={topicMastery?.score ?? null} empty={topicMastery?.withHelp ? 'Try without help' : 'Not practiced'} /></div>}
        <div className="practice-session-actions" role="group" aria-label="Practice session actions">
          {(!completed || reviewOpen) && <button className="study-action-button" type="button" onClick={() => chooseSession()}>Choose topics</button>}
          {(!needsExportPreview || !unfinishedFile) && <button className="study-action-button" type="button" disabled={busy}
            aria-expanded={needsExportPreview ? exportPreview : undefined} onClick={needsExportPreview ? () => { setReviewOpen(true); setExportPreview(open => !open) } : exportSession}>Export practice record</button>}
          {!fixedQuestions && <button className="study-action-button" type="button" disabled={Boolean(pending)} aria-expanded={reviewOpen} onClick={() => setReviewOpen(open => !open)}>{reviewOpen ? 'Close mastery' : 'View mastery'}</button>}
        </div></div>}
      {session && unfinishedFile && <div className="practice-topic-bar">
        {locked && <span>Feedback for this question is available after completion.</span>}
        <button type="button" disabled={busy || !session.questions.every(answered)} onClick={() => void finishPractice()}>Complete practice</button>
      </div>}
      {session && resultsOpen ? <div className="practice-scroll"><div className="practice-content">
          <p className="practice-topic">{session.title}</p><h1>Your practice progress</h1>
          {exportPreview && <PracticeExportPreview key={session.id} session={session} />}
          {!session.assessment && <div className="practice-review-topics">{sessionTopics.map(topic => {
            const result = mastery.get(practiceTopicKey(topic))
            return <details key={practiceTopicKey(topic)}><summary><span>{topic.title}</span><MasteryMeter compact score={result?.score ?? null} /></summary><TopicMasteryDetails result={result} /></details>
          })}</div>}
          <p>{session.questions.filter(item => item.attempts.length).length} of {session.questions.length} questions answered</p>
          {session.questions.map((item, index) => <details className="practice-recap-question" key={item.id}>
            <summary><span>{item.concept && <small className="practice-question-topic">{item.concept.title}</small>}{practiceQuestionText(item)}</span><span className="practice-muted">{practiceReviewLabel(item)}</span></summary>
            {!locked && item.rubric && <p className="practice-muted">{item.rubric.objective}</p>}
            {item.attempts.at(-1) && <><h3>Your answer</h3><MessageText text={item.attempts.at(-1)!.answer} /><h3>Feedback</h3><PracticeFeedbackView feedback={locked ? 'Response saved.' : item.attempts.at(-1)!.feedback} /></>}
            <button type="button" className="practice-link" onClick={() => continueQuestion(index)}>Review question<ArrowRight size={16} /></button>
          </details>)}
          <div className="practice-footer"><button type="button" className="practice-button" onClick={() => questionCount ? continueQuestion(Math.min(session.currentIndex, questionCount - 1)) : setReviewOpen(false)}><ArrowLeft size={16} />Return to practice</button><button type="button" className="practice-button" onClick={() => chooseSession()}><Plus size={16} />New practice</button></div>
      </div></div> : session ? <>
        <ConversationViewport singleQuestion navigationQuestions={[]} key={session.id} messages={displayQuestion ? practiceMessages(displayQuestion) : []} pending={Boolean(pending)} isActive={isActive}
          focusQuestionId={displayQuestion?.id} onNavigate={id => continueQuestion(session.questions.findIndex(item => item.id === id))}
          canQuote={!fixedQuestions && !pending && !locked} onQuote={quote}>
          {session.topic?.question && session.topic.answer && <PracticeTopicView topic={session.topic} />}
          {displayQuestion && <PracticeQuestionView question={displayQuestion}
            total={fixedQuestions ? questionCount : undefined}
            hints={session.assessment?.hints} index={session.currentIndex} active
            busy={Boolean(pending)} sourcesOpen={materialsOpen}
            onShowSources={question && canShowSources(question) ? () => { sourcePreview.dismiss(); setMaterialsOpen(true) } : undefined}
            choices={question && <PracticeComposer key={question.id} question={displayQuestion} assessment={fixedQuestions} busy={busy} isActive={isActive}
              onDraft={draft => updateSession(session.id, s => ({ ...s, questions: s.questions.map(q => q.id === question.id ? { ...q, draft } : q) }))} onCheck={checkAnswer} />}
            />}
          {autoNext && <div className="practice-auto-next" role="status"><span>Next question starts in a few seconds.</span><button type="button" className="study-action-button" onClick={() => setAutoNext(undefined)}>Stay here</button></div>}
          <nav className="practice-quiz-navigation" aria-label="Quiz navigation">
            <button type="button" className="study-action-button" disabled={session.currentIndex === 0 || (locked && session.questions[session.currentIndex - 1]?.feedback === 'immediate') || busy} onClick={() => continueQuestion(session.currentIndex - 1)}><ArrowLeft size={16} />Previous</button>
            <div className="practice-quiz-next-actions">
            {question && !fixedQuestions && <PracticeActions onChat={() => chatAbout(question)} />}
            {(nextIndex < questionCount || (!fixedQuestions && !mixedSession && !completed)) &&
              <button type="button" className="study-action-button" disabled={busy || !canAdvance}
                onClick={() => fixedQuestions || nextIndex < questionCount ? continueQuestion(nextIndex) : generate(session)}>
                {pending ? 'Preparing question…'
                  : !fixedQuestions && (error || !question) ? 'Retry question' : 'Next question'}<ArrowRight size={16} /></button>}
            </div>
          </nav>
        </ConversationViewport>
      </> : <div className="practice-scroll"><PracticeTopicPicker key={selectedLibrary} isActive={isActive && !state.draftTopic} ready={scopeReady} busy={busy}
        onOpenFile={() => practiceFileInput.current?.click()}
        disabled={!scopeReady || !available || saving || Boolean(unsaved)} scope={scope} materials={props.materials} sessions={state.sessions} masteryRecords={state.masteryRecords}
        onLibrary={props.onOpenLibrary} onDocuments={() => setMaterialsOpen(true)}
        onChoose={start} onChooseTopics={(title, topics) => start({ title }, topics)}>
        {(!scopeReady || !available) && <div className="practice-row practice-muted" role="status">
          {catalog.status === 'ready' && !scopeReady && <span>{scope.length ? 'Selected documents are unavailable.' : 'No document selected.'}</span>}
          {!available && <button type="button" className="practice-link" onClick={() => openModelPicker(value => value + 1)}>Select practice model</button>}
        </div>}
      </PracticeTopicPicker>
      <input ref={practiceFileInput} type="file" hidden accept=".json,application/json" aria-label="Open practice file" disabled={busy}
        onChange={event => { void openPracticeFile(event.target.files?.[0]); event.target.value = '' }} /></div>}
      <div className="practice-status">
        {unsaved && <RecoveryNotice failure={saveFailure(error)} actions={{ save: { label: 'Retry saving', run: () => persist(unsaved, current => current) } }}><p>Changes have not been saved. Keep this window open until saving succeeds.</p></RecoveryNotice>}
        {error && !unsaved && (failure && failure.code !== 'TS-PRACTICE-006' ? <RecoveryNotice failure={failure} actions={{
          retry: { label: 'Try question again', run: () => { if (session) generate(session) } },
          connect: { label: model?.engine === 'remote' ? 'Reconnect cloud model' : 'Open Ollama', run: async () => { if (model?.engine === 'remote') props.onConnectCloud(model); else await window.tokensmith?.openOllamaApp() } },
          'choose-model': { label: 'Choose another practice model', run: () => openModelPicker(value => value + 1) },
          topics: { label: 'Choose current topics', run: () => chooseSession() },
          documents: { label: 'Change practice documents', run: () => { chooseSession(); reader.close(); sourcePreview.dismiss(); setMaterialsOpen(true) } },
          library: { label: 'Open Libraries', run: props.onOpenLibrary },
          save: failure.operation === 'export' ? { label: 'Retry exporting practice record', run: exportSession } : undefined,
          quiz: { label: 'Choose another practice file', run: () => practiceFileInput.current?.click() }
        }}>{(failure.code === 'TS-PRACTICE-004' || failure.code === 'TS-PRACTICE-005') ? <p>{importReason}</p> : <p>Your documents and saved practice are still available. You do not need to upload them again.</p>}</RecoveryNotice> : <p className="practice-error" role="alert">{errorMessage(error)}</p>)}
        {mixedSession && <p className="practice-muted" role="status">This session used several libraries. Choose a topic in one library to start a new session.</p>}
        {session && !fixedQuestions && catalog.status === 'ready' && !scopeReady && <p className="practice-muted" role="status">Open the library to continue this practice. <button type="button" onClick={props.onOpenLibrary}>Open Libraries</button></p>}
        {session && !fixedQuestions && !available && <div className="practice-error" role="status"><p>This session's model is unavailable. Your questions and answers are saved.</p><button type="button" className="practice-button" onClick={props.onManageModels}>Manage models</button></div>}
        {completed && !reviewOpen && <section className="practice-complete-message" aria-labelledby="practice-complete-heading">
          <h2 id="practice-complete-heading">{topicComplete ? 'Practice complete' : 'No more questions for this topic'}</h2>
          <p role="status">{topicComplete ? `You’ve answered all ${session!.questions.length} questions in this session.` : 'No supporting passages remain for this selection.'}</p>
          <div className="practice-complete-actions">
            {Boolean(session?.questions.length) && <button type="button" className="study-action-button" onClick={() => setReviewOpen(true)}>View results</button>}
            <button type="button" className="study-action-button" disabled={saving || Boolean(unsaved)} onClick={() => chooseSession()}>Choose topics</button>
          </div>
        </section>}
      </div>

    </section>
    <SourceRecovery reader={reader} onLibrary={props.onOpenLibrary} />
    {!fixedQuestions && (passage ? <SourcePane state={passage} open={materialsOpen} error={reader.error}
      loading={reader.loading} onMove={direction => { reader.close(); sourcePreview.move(direction) }} onClose={() => { sourcePreview.dismiss(); reader.close(); setMaterialsOpen(false) }}
      onDocuments={() => { sourcePreview.dismiss(); reader.close() }}
      onOpenDocument={source => { void reader.open(source, passage.sources) }} /> : <StudyMaterialsPane catalog={catalog} scope={scope} open={materialsOpen}
      collectionExpansion={props.collectionExpansion} onCollectionExpansionChange={props.onCollectionExpansionChange}
      onChange={setScope} onClose={() => setMaterialsOpen(false)} onManage={props.onOpenLibrary}>
      {selectedSources.length > 0 && <SourceTray sources={selectedSources} open={materialsOpen} error={reader.error} onOpenSource={openSource} />}
    </StudyMaterialsPane>)}
    {isActive && reader.state && <props.SourceReader state={reader.state} navigation={reader.navigation} onClose={reader.close} />}
  </div>
}
