import type { ReactNode } from 'react'
import type { HintRule } from '@shared/practice-file'
import { Database, PanelRightOpen } from 'lucide-react'
import { practiceQuestionText, type PracticeTopic, type PracticeQuestion } from '@shared/practice'
import { MessageText } from './MessageText'
import { PracticeFeedbackView } from './PracticeFeedbackView'
import { MessageAvatar } from './MessageAvatar'

export function PracticeQuestionView({ question, index, total, context, hints, active, busy, onShowSources, sourcesOpen, actions, choices }: {
  question: PracticeQuestion; index: number; total?: number; context?: string; active: boolean; busy: boolean
  hints?: HintRule[]
  onShowSources?: () => void
  sourcesOpen: boolean
  actions?: ReactNode
  choices?: ReactNode
}) {
  return <section className={`practice-thread-question ${active ? 'is-active' : ''}`} data-question-id={question.id} tabIndex={-1} aria-label={`Practice question ${index + 1}`}>
    <div className="practice-question-messages">
      <div className="practice-question-heading"><span>Question {index + 1}{total && ` of ${total}`}</span>{(context || question.concept) && <small>{context ?? question.concept?.title}</small>}</div>
      <div data-chat-selectable data-chat-message-id={question.id}><MessageText text={practiceQuestionText(question)} /></div>
      {question.format === 'multiple_choice' && question.attempts.slice(-1).map(attempt => {
        const hint = hints?.find(rule => rule.id === attempt.hintShown)
        const verdict = question.correctChoice === undefined ? 'Response recorded' : attempt.choice === question.correctChoice ? 'Correct prediction'
          : hint ? attempt.level === 'scaffold' ? 'Work through this step' : 'A hint for your next attempt' : 'Incorrect prediction'
        return <section key={attempt.id} className="guided-panel" role="status"><h2>{verdict}</h2>
          {hint ? <><p>{attempt.level === 'scaffold' ? hint.scaffold : hint.prompt}</p>{attempt.level === 'scaffold' && <small>{hint.source}</small>}</>
            : <PracticeFeedbackView feedback={attempt.feedback} />}
          <details><summary>Your last response</summary><p>{attempt.answer}</p><p>{attempt.reasoning}</p></details>
        </section>
      })}
      {choices}
      {question.format !== 'multiple_choice' && question.attempts.map(attempt => <section key={attempt.id} className="practice-feedback practice-feedback-card" aria-label="Practice feedback">
        <p className="practice-submitted-answer">Your answer: <strong>{attempt.answer}</strong></p>
        {attempt.assisted && <p className="practice-muted">Answered with help · mastery unchanged</p>}
        <PracticeFeedbackView feedback={attempt.feedback} />
      </section>)}
    </div>
    <div className="practice-question-footer">
      {actions && <div className="answer-simplify-action practice-study-actions" role="group" aria-label="Practice actions">
        {actions}
      </div>}
      {onShowSources && <div className="practice-source-actions">
        <button className="source-chip" type="button" disabled={busy} aria-expanded={sourcesOpen} onClick={onShowSources}>
          <Database size={16} aria-hidden="true" /><span>{question.sources.length} {question.sources.length === 1 ? 'Source' : 'Sources'}</span><PanelRightOpen size={14} aria-hidden="true" />
        </button>
      </div>}
    </div>
  </section>
}

export function PracticeTopicView({ topic }: { topic: PracticeTopic }) {
  return <details className="practice-topic-reference" open><summary>From Chat</summary>
    {[{ role: 'user', text: topic.question }, { role: 'assistant', text: topic.answer }].map(({ role, text }) =>
      <div className="message-row" key={role}><MessageAvatar role={role === 'user' ? 'user' : 'assistant'} />
        <div><h3>{role === 'user' ? 'You' : 'TokenSmith'}</h3><MessageText text={text ?? ''} /></div></div>)}
  </details>
}
