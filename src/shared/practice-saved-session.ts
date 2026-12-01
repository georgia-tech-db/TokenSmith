// Earlier desktop snapshots stored guided attempts together under session.guided.
// This upgrade only reads local session state. Practice files use the public file parser.
import type { PracticeFile } from './practice-file'
import { fileFeedback, practiceFileSession } from './practice-file'
import type { PracticeSession } from './practice'

interface SavedGuidedRun {
  pack: { id: string; revision: number; title: string; hints: PracticeFile['hints']
    edits: { revision: number; hint: string; reason: string }[]
    problems: { id: string; prompt: string; explanation: string; phase: string; choices: { text: string; hint?: string }[]; correct: number }[] }
  attempts: { problem: string; choice: number; reasoning: string; at: string; helpReceived: boolean; hintShown?: string; level?: 'prompt' | 'scaffold' }[]
}

export function restorePracticeSession(saved: PracticeSession & { guided?: SavedGuidedRun }): PracticeSession {
  if (!saved.guided) return saved
  const { guided, ...session } = saved
  const { pack, attempts } = guided
  const file: PracticeFile = { format: 'tokensmith-practice', version: 1, id: pack.id, revision: String(pack.revision), title: pack.title,
    hints: pack.hints, edits: pack.edits.map(e => ({ ...e, revision: String(e.revision) })),
    questions: pack.problems.map(p => ({ id: p.id, text: p.prompt, explanation: p.explanation, format: 'multiple_choice',
      choices: p.choices, correctChoice: p.correct, feedback: p.phase === 'practice' ? 'immediate' : 'on_completion',
      retry: p.phase === 'practice', requireReasoning: true })) }
  const { assessment, questions } = practiceFileSession(file, session.id, session.modelSettings, session.createdAt)
  const finished = session.currentIndex >= questions.length
  if (finished) assessment!.completedAt = attempts.at(-1)?.at
  for (const q of questions) {
    for (const a of attempts.filter(a => a.problem === q.item!.id)) {
      const answer = q.choices![a.choice].text
      const feedback = q.feedback === 'on_completion' && !finished ? { feedback: 'Response saved.' } : fileFeedback(q, answer, a.choice)
      q.attempts.push({ ...feedback, id: q.id + ':' + q.attempts.length, answer, choice: a.choice, reasoning: a.reasoning,
        hintShown: a.hintShown, level: a.level, submittedAt: a.at, assisted: a.helpReceived, durationMs: 0, timingComplete: false })
    }
  }
  return { ...session, assessment, questions }
}
