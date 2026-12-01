import type { ModelRuntimeSettings } from './app-state'
import type { PracticeAttempt, PracticeQuestion, PracticeQuestionFormat, PracticeSession } from './practice'
import { trueFalseStatementIssue } from './true-false-statement'

export interface HintRule { id: string; prompt: string; scaffold: string; source: string }
export interface QuestionRules {
  feedback?: 'immediate' | 'on_completion'
  retry?: boolean
  requireReasoning?: boolean
  choices?: { text: string; hint?: string }[]
  correctChoice?: number
}
export interface FileQuestion extends QuestionRules {
  id: string; text: string; format: PracticeQuestionFormat; feedback: 'immediate' | 'on_completion'
  explanation: string; correctAnswer?: boolean; revision?: string
  concept?: { id: string; title: string }; criteria?: string[]; references?: string[]
}
export interface PracticeFile {
  format: 'tokensmith-practice'; version: 1; id: string; title: string; revision: string; courseId?: string
  questions: FileQuestion[]; hints?: HintRule[]; edits?: { revision: string; hint: string; reason: string }[]
}

// Teaching files open in Practice. Student records are separate evaluation artifacts.
export function practiceFilename(value: unknown): string {
  return value && typeof value === 'object' && 'format' in value && value.format === 'tokensmith-practice'
    ? 'tokensmith-practice.json' : 'tokensmith-practice-record.json'
}

function object(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw Error('Expected an object in the practice file.')
  return value as Record<string, unknown>
}
function text(value: unknown, field: string): string {
  if (typeof value !== 'string' || !value.trim()) throw Error(`Enter text for “${field}”.`)
  if (value.length > 20000) throw Error(`Shorten “${field}” to 20,000 characters or fewer.`)
  return value.trim()
}
function list(value: unknown, field: string, min: number, max: number): unknown[] {
  if (!Array.isArray(value) || value.length < min || value.length > max) throw Error(`Use a list with ${min} to ${max} entries for “${field}”.`)
  return value
}
function unique(entries: { id: string }[]) {
  if (new Set(entries.map(entry => entry.id)).size !== entries.length) throw Error('Each question and hint needs a unique ID within its list.')
}
function parseQuestion(value: unknown, hints: HintRule[], courseId?: string): FileQuestion {
  const q = object(value)
  const format = q.format
  if (format !== 'multiple_choice' && format !== 'true_false' && format !== 'short_answer') throw Error('Unsupported question format.')
  if (q.feedback !== 'immediate' && q.feedback !== 'on_completion') throw Error('Specify when to show feedback for every question.')
  for (const field of ['retry', 'requireReasoning']) {
    if (q[field] !== undefined && typeof q[field] !== 'boolean') throw Error('Use true or false for ' + field + '.')
  }
  if (q.retry && (q.feedback !== 'immediate' || format === 'short_answer')) throw Error('Retries require an automatically scored question with immediate feedback.')
  const item: FileQuestion = { id: text(q.id, 'id'), text: text(q.text, 'text'), format, feedback: q.feedback, explanation: text(q.explanation, 'explanation') }
  if (q.retry) item.retry = true
  if (q.revision !== undefined) item.revision = text(q.revision, 'revision')
  if (q.concept !== undefined) {
    const c = object(q.concept)
    if (!courseId) throw Error('Include a course ID for questions with concepts.')
    item.concept = { id: text(c.id, 'concept.id'), title: text(c.title, 'concept.title') }
  }
  if (q.criteria !== undefined) item.criteria = list(q.criteria, 'criteria', 1, 20).map(c => text(c, 'criteria'))
  if (q.references !== undefined) item.references = list(q.references, 'references', 0, 20).map(r => text(r, 'references'))
  if (format === 'true_false') {
    if (typeof q.correctAnswer !== 'boolean' || trueFalseStatementIssue(item.text)) throw Error('True/False questions need a statement and a boolean answer key.')
    item.correctAnswer = q.correctAnswer
  } else if (q.correctAnswer !== undefined) throw Error('Only True/False questions use correctAnswer.')
  if (format === 'multiple_choice') {
    item.choices = list(q.choices, 'choices', 2, 12).map(value => {
      const c = object(value)
      if (c.hint !== undefined && (!q.retry || !hints.some(h => h.id === c.hint))) throw Error('An answer refers to an unavailable hint.')
      return { text: text(c.text, 'choice text'), ...(c.hint !== undefined ? { hint: text(c.hint, 'hint') } : {}) }
    })
    if (typeof q.correctChoice !== 'number' || !Number.isInteger(q.correctChoice) || !item.choices[q.correctChoice]) throw Error('Choose a valid answer index.')
    item.correctChoice = q.correctChoice
    if (q.requireReasoning) item.requireReasoning = true
  } else if (q.choices !== undefined || q.correctChoice !== undefined || q.requireReasoning) throw Error('Choice options and written reasoning require a multiple-choice question.')
  return item
}

export function parsePracticeFile(raw: unknown): PracticeFile {
  const file = object(raw)
  if (file.format === 'tokensmith-practice-record') throw Error('This is a student response record. Choose the original questions file.')
  if (file.format !== 'tokensmith-practice') throw Error('Choose a TokenSmith practice file with the format “tokensmith-practice”.')
  if (file.version !== 1) throw Error('This version of TokenSmith opens practice file version 1.')
  const hints = list(file.hints ?? [], 'hints', 0, 200).map(value => {
    const h = object(value)
    return { id: text(h.id, 'hint ID'), prompt: text(h.prompt, 'hint prompt'), scaffold: text(h.scaffold, 'hint scaffold'), source: text(h.source, 'hint source') }
  })
  unique(hints)
  if (!Array.isArray(file.questions) || !file.questions.length || file.questions.length > 200) throw Error('Include 1 to 200 entries in the questions list.')
  const courseId = file.courseId === undefined ? undefined : text(file.courseId, 'courseId')
  const questions = file.questions.map((value, index) => {
    try { return parseQuestion(value, hints, courseId) }
    catch (error) { throw Error(`Question ${index + 1}. ${error instanceof Error ? error.message : 'Check the question fields.'}`) }
  })
  unique(questions)
  const edits = list(file.edits ?? [], 'edits', 0, 1000).map(value => {
    const e = object(value)
    return { revision: text(e.revision, 'edit revision'), hint: text(e.hint, 'edited hint'), reason: text(e.reason, 'edit reason') }
  })
  return { format: 'tokensmith-practice', version: 1, id: text(file.id, 'id'), title: text(file.title, 'title'), revision: text(file.revision, 'revision'), questions,
    ...(courseId ? { courseId } : {}), ...(hints.length ? { hints } : {}), ...(edits.length ? { edits } : {}) }
}

export function practiceFileSession(file: PracticeFile, id: string, modelSettings: ModelRuntimeSettings, createdAt: string): PracticeSession {
  return { id, title: file.title, createdAt, modelId: '', modelSettings, documents: [], currentIndex: 0, observations: [],
    assessment: { packId: file.id, version: file.revision, title: file.title, courseId: file.courseId, hints: file.hints, edits: file.edits },
    questions: file.questions.map(({ id: itemId, explanation, revision, concept, criteria, references, ...question }) => ({
      ...question, id: id + ':' + itemId, sources: [], draft: '', attempts: [], referenceAnswer: explanation,
      item: { id: itemId, version: revision ?? file.revision, keyVersion: file.revision, origin: 'reviewed', references },
      ...(concept ? { concept: { ...concept, courseId: file.courseId! } } : {}),
      ...(criteria ? { rubric: { objective: concept?.title ?? question.text, assumptions: [], criteria: criteria.map((description, n) => ({ id: 'c' + (n + 1), description, evidence: [] })) } } : {})
    })) }
}

export function practiceFileFromSession(session: PracticeSession): PracticeFile {
  const file = session.assessment!
  return { format: 'tokensmith-practice', version: 1, id: file.packId, title: file.title ?? session.title, revision: file.version,
    courseId: file.courseId ?? session.questions.find(q => q.concept)?.concept?.courseId, hints: file.hints, edits: file.edits,
    questions: session.questions.map(q => ({ id: q.item!.id, revision: q.item!.version, text: q.text, format: q.format!,
      feedback: q.feedback ?? 'on_completion', explanation: q.referenceAnswer!, correctAnswer: q.correctAnswer, correctChoice: q.correctChoice,
      choices: q.choices, retry: q.retry, requireReasoning: q.requireReasoning, references: q.item?.references,
      criteria: q.rubric?.criteria.map(c => c.description), concept: q.concept && { id: q.concept.id, title: q.concept.title } })) }
}

export function reviseHint(file: PracticeFile, rule: HintRule, reason: string): PracticeFile {
  const original = file.hints?.find(h => h.id === rule.id)
  if (!original || (['prompt','scaffold','source'] as const).every(k => rule[k].trim() === original[k])) throw Error('Change the hint, worked step, or reference before saving.')
  const revision = /^\d+$/.test(file.revision) ? String(BigInt(file.revision) + 1n) : file.revision + '.1'
  return parsePracticeFile({ ...file, revision, hints: file.hints!.map(h => h.id === rule.id ? rule : h),
    edits: [...(file.edits ?? []), { revision, hint: rule.id, reason }] })
}

export function correctResponse(q: PracticeQuestion, attempt: Pick<PracticeAttempt, 'choice' | 'answer'>) {
  if (q.format === 'multiple_choice' && typeof attempt.choice === 'number' && typeof q.correctChoice === 'number') return attempt.choice === q.correctChoice
  if (q.format === 'true_false' && typeof q.correctAnswer === 'boolean' && ['True', 'False'].includes(attempt.answer)) return (attempt.answer === 'True') === q.correctAnswer
}
export function answered(q: PracticeQuestion) {
  const last = q.attempts.at(-1)
  return Boolean(last && (!q.retry || correctResponse(q, last)))
}
export const deferredMessage = 'Response saved. Feedback is available after completing the assessment.'
export function fileFeedback(q: PracticeQuestion, answer: string, choice?: number): Pick<PracticeAttempt, 'feedback' | 'hintShown' | 'level'> {
  const correct = correctResponse(q, { answer, choice })
  if (correct === undefined) return { feedback: 'Awaiting independent review.' }
  if (q.format === 'true_false') return { feedback: { kind: 'true_false', correct, explanation: q.referenceAnswer ?? '' } }
  const hintShown = !correct && choice !== undefined && q.choices?.[choice]?.hint
  if (hintShown) return { feedback: 'Hint shown.', hintShown, level: q.attempts.some(a => a.hintShown === hintShown) ? 'scaffold' : 'prompt' }
  return { feedback: q.referenceAnswer ?? '' }
}
