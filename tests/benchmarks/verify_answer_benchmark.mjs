// Run the app's Verify action against fixed passages, independently of retrieval.
// VERIFY_SPLIT=heldout VERIFY_CASES=1 npm run test:benchmark:verify -- gemma4:26b tmp/review.json
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'
import { pathToFileURL } from 'node:url'
import { requireTranspiledTs } from '../unit/typescript/ts-module-loader.mjs'

const { reviewOllamaAnswer } = requireTranspiledTs('src/main/engine/ollama-service.ts')
const { reviewGroup, isFlaggedReviewGroup } = requireTranspiledTs('src/shared/review-group.ts')
const modelSettings = { contextLength: 8192, maxLength: 2048, temperature: 0.2 }

export function loadVerifyCases(split = 'all', limit, dataset = 'authored') {
  if (!['all', 'dev', 'heldout'].includes(split)) throw new Error('VERIFY_SPLIT must be all, dev or heldout.')
  if (limit !== undefined && !(Number.isSafeInteger(Number(limit)) && Number(limit) > 0)) {
    throw new Error('VERIFY_CASES must be a positive integer.')
  }
  const cases = JSON.parse(readFileSync(new URL('./buzzdb_verify_cases.json', import.meta.url), 'utf8'))
    .filter(item => split === 'all' || item.split === split)
    .slice(0, limit)
  if (!cases.length) throw new Error('No Verify cases selected.')
  if (dataset === 'authored') return cases
  if (dataset !== 'generated') throw new Error('Unknown Verify dataset.')
  const { answers } = JSON.parse(readFileSync(new URL('./buzzdb_real_answers.json', import.meta.url), 'utf8'))
  return cases.map(item => {
    const rows = answers.filter(row => row.caseId === item.caseId)
    if (rows.length !== 3 || rows.some(row => row.split !== item.split)) {
      throw new Error('Missing or mismatched generated answers for ' + item.caseId)
    }
    return { ...item, answers: rows.map(row => ({
      kind: 'seed-' + row.seed, text: row.answer, question: row.question,
      expect: row.label === 'correct' ? 'answer' : 'not-supported',
      label: row.label, borderline: row.borderline,
      passages: row.passageIds.map(id => item.passages.find(p => p.id === id))
    })) }
  })
}

export function verifyRequest(item, answer, modelName) {
  return {
    question: answer.question ?? item.question,
    answer: answer.text,
    sources: (answer.passages ?? item.passages).map(p => ({ title: p.title, locator: p.id, excerpt: p.text })),
    model: { id: 'ollama:' + modelName, name: modelName, engine: 'ollama', status: 'ready',
      ollamaModelName: modelName, contextLength: modelSettings.contextLength },
    modelSettings
  }
}

function summarize(results) {
  const scored = results.filter(row => !row.error)
  const correct = scored.filter(row => row.correctAnswer)
  const wrong = scored.filter(row => !row.correctAnswer)
  const times = scored.map(row => row.durationMs).sort((a, b) => a - b)
  return {
    scored: scored.length, errors: results.length - scored.length,
    wrong: wrong.length, caught: wrong.filter(row => row.flagged).length,
    correct: correct.length, wronglyFlagged: correct.filter(row => row.flagged).length,
    p50Ms: times[Math.ceil(times.length * 0.5) - 1] ?? null,
    p95Ms: times[Math.ceil(times.length * 0.95) - 1] ?? null
  }
}

export async function runVerifyBenchmark({ modelName, outPath, split = 'all', limit, dataset = 'authored',
  reviewAnswer = reviewOllamaAnswer, log = console.log }) {
  const cases = loadVerifyCases(split, limit, dataset)
  const fingerprint = createHash('sha256').update(JSON.stringify({ cases, modelSettings })).digest('hex')
  const report = { model: modelName, dataset, split, fingerprint, expected: cases.reduce((n, c) => n + c.answers.length, 0), results: [] }
  if (outPath && existsSync(outPath)) {
    const previous = JSON.parse(readFileSync(outPath, 'utf8'))
    if (previous.model !== modelName || previous.split !== split || previous.fingerprint !== fingerprint) {
      throw new Error('Incompatible Verify report. Choose a new output path for a different model, selection or format.')
    }
    report.results = previous.results.filter(row => !row.error)
  }
  if (outPath) mkdirSync(dirname(outPath), { recursive: true })
  const finished = new Set(report.results.map(row => row.caseId + '/' + row.kind))
  for (const item of cases) {
    for (const answer of item.answers) {
      const key = item.caseId + '/' + answer.kind
      if (finished.has(key)) continue
      const row = { caseId: item.caseId, split: item.split, kind: answer.kind, correctAnswer: answer.expect === 'answer' }
      if (dataset === 'generated') Object.assign(row, { label: answer.label, borderline: answer.borderline })
      const started = performance.now()
      try {
        // Use the final app review. A single review can make several different model calls.
        row.review = await reviewAnswer(verifyRequest(item, answer, modelName))
        const { claims, totalSentences } = row.review
        row.verdicts = claims.map(claim => claim.verdict)
        row.groups = claims.map(reviewGroup)
        if (!claims.length || claims.length !== totalSentences || row.groups.includes('unchecked')) {
          throw new Error('Incomplete Verify review')
        }
        row.flagged = row.groups.some(isFlaggedReviewGroup)
        row.contradicted = row.verdicts.includes('contradicted')
      } catch (error) {
        row.error = String(error.message || error)
      }
      row.durationMs = Math.round(performance.now() - started)
      report.results.push(row)
      if (outPath) {
        report.summary = summarize(report.results)
        const temporary = outPath + '.' + process.pid + '.tmp'
        writeFileSync(temporary, JSON.stringify(report, null, 1))
        renameSync(temporary, outPath)
      }
      log(key, row.error ?? row.groups.join(','), row.durationMs + ' ms')
    }
  }
  report.summary = summarize(report.results)
  return report
}

// The combined benchmark runs fresh. Only standalone runs resume from checkpoints.
export async function runVerifySuite(dataset, { env = process.env, reviewAnswer, log } = {}) {
  const modelName = env.TOKENSMITH_BENCHMARK_MODEL ?? 'gemma4:e4b'
  const report = await runVerifyBenchmark({
    dataset, modelName, split: env.VERIFY_SPLIT, limit: env.VERIFY_CASES, reviewAnswer, log
  })
  const description = dataset === 'authored' ? 'authored' : 'llama3.2, AI-labeled'
  return {
    name: 'verify_' + dataset, label: 'Verify (' + description + ', ' + report.split + ', ' + modelName + ')',
    unit: 'reviews completed', passed: report.summary.scored, total: report.expected,
    summary: report.summary, results: report.results,
    cases: report.results.filter(row => row.error).map(row => ({
      id: row.caseId + '/' + row.kind, passed: false, failures: [row.error]
    }))
  }
}

function printReport({ model, split, results, summary }) {
  const ratio = (n, total) => total ? n + '/' + total : 'n/a'
  console.log('\nVerify on', model, split, '—', summary.scored, 'scored,', summary.errors, 'errors')
  for (const kind of new Set(results.map(row => row.kind))) {
    const rows = results.filter(row => row.kind === kind && !row.error)
    console.log(kind.padEnd(13), 'flagged', ratio(rows.filter(row => row.flagged).length, rows.length),
      'contradicted', rows.filter(row => row.contradicted).length)
  }
  console.log('Wrong or unsupported answers caught', ratio(summary.caught, summary.wrong))
  console.log('Correct answers wrongly flagged', ratio(summary.wronglyFlagged, summary.correct))
  if (summary.scored) console.log('Review latency (ms) p50', summary.p50Ms, 'p95', summary.p95Ms)
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const modelName = process.argv[2] ?? process.env.TOKENSMITH_BENCHMARK_MODEL ?? 'gemma4:e4b'
  const { VERIFY_SPLIT: split, VERIFY_CASES: limit } = process.env
  const outPath = process.argv[3] ?? 'tmp/verify-benchmark-' + modelName.replace(/[^a-z0-9.]+/gi, '_') + '-' +
    (split ?? 'all') + (limit ? '-' + limit : '') + '.json'
  const report = await runVerifyBenchmark({ modelName, outPath, split, limit })
  printReport(report)
  console.log('Report', outPath)
  if (report.summary.errors || report.summary.scored !== report.expected) process.exitCode = 1
}
