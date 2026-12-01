import { useEffect, useRef, useState } from 'react'
import { answered } from '@shared/practice-file'
import { MessageSquare } from 'lucide-react'
import { type PracticeQuestion } from '@shared/practice'
import './answer-explanation.css'

export function PracticeComposer({ question, busy, isActive, onCheck, assessment = false, onDraft }: {
  question: PracticeQuestion; busy: boolean; isActive: boolean
  assessment?: boolean
  onDraft?: (draft: string) => void
  onCheck: (answer: string, choice?: number, reasoning?: string) => void
}) {
  const [choice, setChoice] = useState<number>()
  const [reasoning, setReasoning] = useState('')
  const done = answered(question)
  const choices = useRef<HTMLDivElement>(null)
  const attempt = question.attempts.at(-1)
  const binary = question.format === 'true_false'
  const answerReady = assessment || binary && typeof question.correctAnswer === 'boolean' && Boolean(question.referenceAnswer?.trim()) && question.sources.length > 0
  useEffect(() => {
    if (isActive && !attempt) choices.current?.querySelector<HTMLButtonElement>('button')?.focus()
  }, [question.id, isActive, attempt])
  return <div className="composer-area practice-composer" role="region" aria-label="Practice composer">
    {binary && !answerReady && <p className="practice-muted">This saved question has no usable answer guide. Prepare another question.</p>}
    {question.format === 'multiple_choice' && !done && <form className="practice-pack-response" onSubmit={event => {
      event.preventDefault()
      if (busy || choice === undefined || !question.choices || (question.requireReasoning && !reasoning.trim())) return
      onCheck(question.choices[choice].text, choice, reasoning || undefined)
      setChoice(undefined); setReasoning('')
    }}><fieldset disabled={busy}><legend>Your prediction</legend>
      {question.choices?.map((c, i) => <label className="guided-option" key={i}><input type="radio" name="prediction"
        checked={choice === i} onChange={() => setChoice(i)} />{c.text}</label>)}
      {question.requireReasoning && <label className="guided-reason">Explain your reasoning<textarea required maxLength={12000}
        value={reasoning} onChange={event => setReasoning(event.target.value)} /></label>}
      <button className="primary-action" disabled={choice === undefined || (question.requireReasoning && !reasoning.trim())}>Submit response</button>
    </fieldset></form>}
    {assessment && question.format === 'short_answer' && <form onSubmit={e => { e.preventDefault(); onCheck(question.draft) }}>
      <label>Your explanation<textarea aria-label="Your explanation" value={question.draft} disabled={busy || Boolean(attempt)} onChange={e => onDraft?.(e.target.value)} /></label>
      <button type="submit" disabled={busy || Boolean(attempt) || !question.draft.trim()}>Submit response</button>
    </form>}
    <div className="composer">
      <div className="practice-choices" role="group" aria-label="Your answer" ref={choices}>
        {binary && ['True', 'False'].map(choice => <button key={choice} type="button"
          aria-pressed={(attempt?.answer ?? question.draft) === choice} disabled={busy || !answerReady || done}
          onClick={() => onCheck(choice)}>{choice}</button>)}
      </div>
    </div>
  </div>
}

export function PracticeActions({ onChat }: { onChat: () => void }) {
  return <button type="button" className="study-action-button" onClick={onChat}>
    <MessageSquare size={16} aria-hidden="true" />Chat about this question
  </button>
}
