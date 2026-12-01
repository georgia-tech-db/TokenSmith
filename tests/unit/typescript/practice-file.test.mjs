import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { requireTranspiledTs } from './ts-module-loader.mjs'
const { parsePracticeFile, practiceFileSession, fileFeedback, answered } = requireTranspiledTs('src/shared/practice-file.ts')
const { normalizePracticeState } = requireTranspiledTs('src/shared/practice.ts')
const { exportPractice, assessmentDisplayQuestion } = requireTranspiledTs('src/shared/practice-study.ts')
const load = path => JSON.parse(readFileSync(path, 'utf8'))
const sample = id => load('examples/problem-packs/' + id + '.json')
const sessionFor = file => practiceFileSession(parsePracticeFile(file), 'run', {}, '2026-01-01')

for (const id of ['btree-splits', 'cache-mapping', 'map-scales']) {
  test(id + ' shares question storage, repeat hints and imported provenance', () => {
    const file = parsePracticeFile(sample(id))
    const session = sessionFor(file), q = session.questions[0]
    const wrong = q.choices.findIndex((_, i) => i !== q.correctChoice)
    const attempt = choice => ({ choice, answer: q.choices[choice].text, ...fileFeedback(q, q.choices[choice].text, choice) })
    const first = attempt(wrong)
    assert.equal(first.level, 'prompt')
    q.attempts.push(first)
    assert.equal(answered(q), false)
    assert.equal(attempt(wrong).level, 'scaffold')
    q.attempts.push(attempt(q.correctChoice))
    assert.equal(answered(q), true)
    assert.equal(q.item.origin, 'imported')
    assert.equal(exportPractice([session]).sessions[0].questions[0].item.origin, 'imported')
    assert.throws(() => parsePracticeFile({ ...file, hints: [] }))
    assert.equal(session.assessment.hints[0].prompt, file.hints[0].prompt)
  })
}

test('opens a previously edited file with its supplied hint and drops editor metadata', () => {
  const file = sample('map-scales')
  const revision = sessionFor({ ...file, revision: '2', edits: [{ revision: '2', hint: file.hints[0].id, reason: 'Clarification' }] })
  assert.equal(revision.assessment.version, '2')
  assert.deepEqual(revision.assessment.hints, file.hints)
  assert.equal(Object.hasOwn(revision.assessment, 'edits'), false)
})

test('one file mixes guided choices, independent binary questions and short answers and round-trips', () => {
  const quiz = load('tests/fixtures/assessment-pack.json')
  const file = parsePracticeFile({ ...quiz, hints: sample('map-scales').hints,
    questions: [sample('map-scales').questions[0], ...quiz.questions] })
  const s = sessionFor(file)
  assert.deepEqual(s.questions.map(q => q.format), ['multiple_choice', 'true_false', 'short_answer'])
  const restored = normalizePracticeState(JSON.parse(JSON.stringify({ sessions: [s] })))
  assert.deepEqual(restored.sessions[0].questions, s.questions.map(q => JSON.parse(JSON.stringify(q))))
  const q = s.questions[0]
  for (const [choice, level] of [[0,'prompt'],[2,'prompt'],[0,'scaffold']]) {
    const a = fileFeedback(q, q.choices[choice].text, choice)
    assert.equal(a.level, level)
    q.attempts.push({ ...a, choice, answer: q.choices[choice].text, reasoning: 'PRIVATE' })
  }
  const record = JSON.stringify(exportPractice([s]))
  for (const secret of ['PRIVATE', file.hints[0].scaffold, quiz.questions[0].explanation]) assert.ok(!record.includes(secret))
  assert.ok(JSON.stringify(exportPractice([s], '', true)).includes('PRIVATE'))
  const blind = assessmentDisplayQuestion(q)
  assert.equal(blind.correctChoice, undefined)
  assert.ok(blind.choices.every(c => c.hint === undefined))
})

test('rejects unmarked JSON, obsolete formats, broken rules, bad questions and response exports', () => {
  const file = sample('btree-splits')
  for (const invalid of [null, [], {}, { ...file, format: 'tokensmith-problems' }, { ...file, version: 2 },
    { ...file, questions: [] }, { ...file, questions: [file.questions[0], file.questions[0]] },
    { ...file, questions: [{ ...file.questions[0], correctChoice: -1 }] },
    { ...file, questions: [{ ...file.questions[0], feedback: 'on_completion' }] },
    { ...file, questions: [{ ...file.questions[0], retry: 'yes' }] }, exportPractice([sessionFor(file)])]) {
    assert.throws(() => parsePracticeFile(invalid))
  }
})

test('restores an on-device guided answer once with its hint, original time, name and position', () => {
  const old = { id: 'old', modelId: '', modelSettings: {}, documents: [], title: 'My renamed session', currentIndex: 0, questions: [],
    createdAt: '2026-01-01', guided: { pack: { id: 'p', title: 'Original title', revision: 3, edits: [],
      hints: [{ id: 'h', prompt: 'First hint', scaffold: 'Next hint', source: 'Notes' }],
      problems: [{ id: 'q', phase: 'practice', prompt: 'Pick one.', explanation: 'Because.', choices: [{ text: 'A', hint: 'h' }, { text: 'B' }], correct: 1 }] },
      attempts: [{ problem: 'q', choice: 0, reasoning: 'My reason', at: '2026-01-02', helpReceived: false, hintShown: 'h', level: 'prompt' }] } }
  const state = normalizePracticeState({ sessions: [old], activeSessionId: 'old' })
  const s = state.sessions[0]
  assert.equal(s.guided, undefined)
  assert.equal(s.title, old.title)
  assert.equal(s.assessment.title, 'Original title')
  assert.equal(s.currentIndex, 0)
  assert.equal(s.questions[0].attempts[0].submittedAt, '2026-01-02')
  assert.equal(s.questions[0].attempts[0].reasoning, 'My reason')
  assert.equal(fileFeedback(s.questions[0], 'A', 0).level, 'scaffold')
  assert.deepEqual(normalizePracticeState(state), state)
})
