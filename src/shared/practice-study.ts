import { isTrueFalseFeedback, type PracticeConcept, type PracticeQuestion, type PracticeSession } from './practice'
import { correctResponse, deferredMessage } from './practice-file'

export const assessmentLocked = (session: PracticeSession) => Boolean(session.assessment && !session.assessment.completedAt)

export function assessmentDisplayQuestion(q: PracticeQuestion): PracticeQuestion {
  return { id: q.id, text: q.text, format: q.format, choices: q.choices?.map(({ text }) => ({ text })), requireReasoning: q.requireReasoning, sources: [], draft: q.draft,
    attempts: q.attempts.map(a => ({ ...a, feedback: deferredMessage })) }
}

export interface ScoreCorrection { sessionId: string; questionId: string; keyVersion: string; correct: boolean; reason: string }
export type PerformanceMethod = 'first_response' | 'recency' | 'assistance'
export const practiceConceptKey = (concept: PracticeConcept) => JSON.stringify([concept.courseId, concept.id])

export function scoredPracticeResponses(sessions: PracticeSession[], corrections: ScoreCorrection[] = []) {
  const seen = new Set<string>()
  const rows = sessions.flatMap(s => s.questions.map(q => ({ s, q, a: q.attempts[0] })))
    .filter(r => r.a?.submittedAt && Number.isFinite(Date.parse(r.a.submittedAt)) && r.a.observationVersion === 1
      && r.q.concept && !assessmentLocked(r.s))
    .sort((a, b) => Date.parse(a.a.submittedAt!) - Date.parse(b.a.submittedAt!) || a.a.id.localeCompare(b.a.id))
  return rows.flatMap(({ s, q, a }) => {
    const responseKey = JSON.stringify([s.id, q.id])
    if (seen.has(responseKey)) return []
    seen.add(responseKey)
    const correction = corrections.find(c => c.sessionId === s.id && c.questionId === q.id && c.keyVersion && c.reason)
    const correct = correction?.correct ?? (isTrueFalseFeedback(a.feedback) ? a.feedback.correct
      : q.format === 'multiple_choice' ? correctResponse(q, a) : undefined)
    return typeof correct === 'boolean' ? [{ session: s, question: q, attempt: a, correct }] : []
  })
}

export function practicePerformance(sessions: PracticeSession[], method: PerformanceMethod = 'first_response', corrections: ScoreCorrection[] = []) {
  const groups = new Map<string, { concept: PracticeConcept; observations: number; assisted: number; correct: number; weight: number;
    correctResponses: number; lastPracticedAt: string; recentMistake: boolean }>()
  for (const { question: q, attempt: a, correct } of scoredPracticeResponses(sessions, corrections)) {
    const key = practiceConceptKey(q.concept!)
    const g = groups.get(key) ?? { concept: q.concept!, observations: 0, assisted: 0, correct: 0, weight: 0,
      correctResponses: 0, lastPracticedAt: a.submittedAt!, recentMistake: false }
    const decay = method === 'first_response' ? 1 : 0.9
    const weight = method === 'assistance' && a.assisted ? 0.5 : 1
    g.correct = g.correct * decay + Number(correct) * weight
    g.weight = g.weight * decay + weight
    g.observations++; g.assisted += Number(a.assisted)
    g.correctResponses += Number(correct)
    g.lastPracticedAt = a.submittedAt!
    // Help-assisted answers and later revisions must not clear an independent mistake.
    if (!a.assisted) g.recentMistake = !correct
    groups.set(key, g)
  }
  return [...groups.values()].map(g => ({ concept: g.concept, observations: g.observations, assisted: g.assisted,
    correctResponses: g.correctResponses, lastPracticedAt: g.lastPracticedAt, recentMistake: g.recentMistake,
    performance: g.correct / g.weight, method, estimatorVersion: 1 }))
}

// Explicit allowlist excludes provider credentials and unrelated conversations/settings.
export function exportPractice(sessions: PracticeSession[], participantId = '', includeReasoning = false) {
  return { format: 'tokensmith-practice-record', version: 1, participantId, sessions: sessions.map(s => ({
    id: s.id, title: s.title, createdAt: s.createdAt, assessment: s.assessment && { packId: s.assessment.packId, version: s.assessment.version, completedAt: s.assessment.completedAt }, observations: s.observations ?? [],
    modelId: s.modelId, modelSettings: { contextLength: s.modelSettings.contextLength, contextLengthMode: s.modelSettings.contextLengthMode,
      maxLength: s.modelSettings.maxLength, temperature: s.modelSettings.temperature, reasoningMode: s.modelSettings.reasoningMode,
      topP: s.modelSettings.topP, topK: s.modelSettings.topK, minP: s.modelSettings.minP, repeatPenalty: s.modelSettings.repeatPenalty },
    documents: s.documents.map(d => ({ materialId: d.materialId, documentId: d.documentId, title: d.title })),
    questions: s.questions.map(q => ({ id: q.id, text: q.text, format: q.format, concept: q.concept, item: q.item, masteryCheck: q.masteryCheck,
      correctAnswer: assessmentLocked(s) ? undefined : q.correctAnswer, referenceAnswer: assessmentLocked(s) ? undefined : q.referenceAnswer,
      rubric: assessmentLocked(s) ? undefined : q.rubric, generationMs: q.generationMs,
      choices: q.choices?.map(c => c.text), correctChoice: assessmentLocked(s) ? undefined : q.correctChoice,
      sources: assessmentLocked(s) ? [] : q.sources.map(x => ({ materialId: x.materialId, documentId: x.documentId, chunkId: x.chunkId,
        sourceUnitId: x.sourceUnitId, excerpt: x.excerpt, context: x.context })), attempts: (assessmentLocked(s) ? assessmentDisplayQuestion(q).attempts : q.attempts).map(({ reasoning, ...a }) =>
        includeReasoning && reasoning ? { ...a, reasoning } : a) })) })) }
}
