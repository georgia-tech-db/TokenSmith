import { useEffect, useId, useMemo, useRef, useState } from 'react'
import { Activity, BookOpen, GraduationCap, ShieldCheck } from 'lucide-react'
import type { AnswerView, ChatMessage, ChatSource, LocalModel } from '@shared/app-state'
import { answerForDisplay } from '../../shared/study-chat-pipeline'
import { MessageText } from './MessageText'
import { AnswerReview, AnswerReviewPending } from './AnswerReview'
import { displayedAnswerView } from './chat-interactions'
import { prepareLatencyPlan } from './latency-plan'
import { QueryPlanPanel } from './QueryPlanPanel'
import './answer-explanation.css'

export interface AnswerVerifyControls {
  onVerify?: () => void
  model?: LocalModel
  sameModel?: boolean
  disabledReason?: string
  pending: boolean
  error?: string
  onCancel?: () => void
  onOpenSource: (source: ChatSource, sources: ChatSource[]) => void
}

function modelDestination(model: LocalModel): string {
  const endpoint = model.engine === 'ollama' ? model.ollamaBaseUrl : model.baseUrl
  let host: string | undefined
  if (endpoint) {
    try { host = new URL(endpoint).host } catch { /* use the configured provider label */ }
  }
  const provider = model.engine === 'ollama' ? 'Ollama' : model.providerName ?? 'cloud provider'
  return [model.name, provider, host].filter(Boolean).join(' · ')
}

export function AnswerExplanation({ message, pending, error, errorView, disabled, onSimplify, simplifyModel, onReasoning, onPractice, practiceDisabled, onSelectView, onOpenCitation, verify }: {
  message: ChatMessage
  pending: boolean
  error?: string
  errorView?: AnswerView
  disabled: boolean
  onSimplify?: () => void
  simplifyModel?: LocalModel
  onReasoning?: () => void
  onPractice?: () => void
  practiceDisabled?: boolean
  onSelectView: (view: AnswerView) => void
  verify?: AnswerVerifyControls
  onOpenCitation?: (source: ChatSource) => void
}) {
  const [planOpen, setPlanOpen] = useState(false)
  const panelId = useId()
  const displayed = answerForDisplay(message)
  const plan = useMemo(() => prepareLatencyPlan(displayed.latencyTrace, displayed.responseDurationMs),
    [displayed.latencyTrace, displayed.responseDurationMs])
  const review = message.answerReviews?.[displayedAnswerView(message)]
  const showVerify = Boolean(verify && !review && !verify.pending && (verify.onVerify || verify.disabledReason))
  const reviewTarget = verify?.model && modelDestination(verify.model)
  const simplifyTarget = simplifyModel && modelDestination(simplifyModel)
  const simple = message.explanationView === 'simple' && Boolean(message.simplerExplanation)
  const reasoning = message.explanationView === 'reasoning' && Boolean(message.reasoningAnswer)
  const simpleButton = useRef<HTMLButtonElement>(null)
  const reasoningButton = useRef<HTMLButtonElement>(null)
  const simplifyAction = useRef<HTMLButtonElement>(null)
  const wasPending = useRef(pending)
  useEffect(() => {
    if (wasPending.current && !pending) {
      const target = error ? (errorView === 'reasoning' ? reasoningButton : simplifyAction)
        : reasoning ? reasoningButton : simple ? simpleButton : undefined
      target?.current?.focus({ preventScroll: true })
    }
    wasPending.current = pending
  }, [pending, simple, reasoning, error, errorView])
  return <div className="answer-explanation">
    {(message.simplerExplanation || message.reasoningAnswer || onReasoning) && <div className="answer-version-switch" role="group" aria-label="Answer version">
      <button type="button" disabled={pending} aria-pressed={!simple && !reasoning} onClick={() => onSelectView('original')}>
        {message.reasoning?.used ? 'Reasoning' : 'No Reasoning'}
      </button>
      {message.simplerExplanation && <button ref={simpleButton} type="button" disabled={pending} aria-pressed={simple} onClick={() => onSelectView('simple')}>Simpler explanation</button>}
      {(message.reasoningAnswer || onReasoning) && <button ref={reasoningButton} type="button"
        disabled={pending || (!message.reasoningAnswer && disabled)} aria-pressed={reasoning}
        title={message.reasoningAnswer ? 'Show the answer with reasoning' : 'Generate an answer with reasoning enabled. This may take longer.'}
        onClick={() => message.reasoningAnswer ? onSelectView('reasoning') : onReasoning?.()}>
        Reasoning
      </button>}
    </div>}
    <div data-chat-selectable data-chat-message-id={message.id}>
      <MessageText text={displayed.text} onOpenCitation={onOpenCitation}
        citationSources={displayed.sources?.some(source => source.citationId !== undefined) ? displayed.sources : undefined} />
    </div>
    {!pending && ((!message.simplerExplanation && onSimplify) || onPractice || plan || showVerify) && <div className="answer-simplify-action">
      {showVerify && <button type="button" disabled={!verify!.onVerify} onClick={verify!.onVerify}
        title={verify!.disabledReason ?? 'Check the answer against its saved source passages'}>
        <ShieldCheck size={16} aria-hidden="true" />
        <span>{reviewTarget ? `Verify with ${reviewTarget}` : 'Verify answer'}</span>
      </button>}
      {onPractice && <button type="button" disabled={disabled || practiceDisabled} onClick={onPractice}
        title={practiceDisabled ? 'Select documents in Library to practice' : 'Practice using the selected documents'}>
        <GraduationCap size={16} aria-hidden="true" /><span>Practice this topic</span>
      </button>}
      {!message.simplerExplanation && onSimplify && <button ref={simplifyAction} type="button" disabled={disabled} onClick={onSimplify}>
        <BookOpen size={16} aria-hidden="true" />
        <span>{simplifyTarget ? `Explain more simply with ${simplifyTarget}` : 'Explain more simply'}</span>
      </button>}
      {plan && <button type="button" aria-expanded={planOpen} aria-controls={panelId}
        onClick={() => setPlanOpen((open) => !open)}>
        <Activity size={16} aria-hidden="true" />
        <span>{planOpen ? 'Hide query plan' : 'Show query plan'}</span>
      </button>}
    </div>}
    {showVerify && verify?.model && !verify.sameModel && <p className="answer-review-caveat">
      The original model was not recorded. Verifying sends the saved question, answer, reference context and passages to {reviewTarget}.
    </p>}
    {!pending && plan && planOpen && <QueryPlanPanel plan={plan} panelId={panelId} answerReadyMs={displayed.responseDurationMs} />}
    {error && !pending && <div className="answer-simplify-error" role="alert"><p>{error}</p>{(errorView === 'reasoning' ? onReasoning : onSimplify) && <button type="button" className="secondary-action" disabled={disabled} onClick={errorView === 'reasoning' ? onReasoning : onSimplify}>{errorView !== 'reasoning' && simplifyTarget ? `Retry explanation with ${simplifyTarget}` : 'Retry explanation'}</button>}</div>}
    {verify?.pending && <AnswerReviewPending onCancel={verify.onCancel} />}
    {verify?.error && !verify.pending && <p className="answer-simplify-error" role="alert">{verify.error}</p>}
    {review && !pending && <AnswerReview review={review} onOpenSource={verify?.onOpenSource ?? (() => undefined)} />}
  </div>
}
