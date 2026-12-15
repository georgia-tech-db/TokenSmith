// npm run test:eval:cloud always uses the Gemini API.
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { parseArgs } from 'node:util'
import { evaluateCloud } from './cloud-eval.mjs'

function summary(report) {
  const lines = ['# Cross-domain answer evaluation', '']
  if (report.error) lines.push(report.error)
  const matched = report.controls.filter(c => c.expected === c.verdict).length
  lines.push('Gemini judge controls matched ' + matched + ' of ' + report.controls.length + '.', '')
  if (report.passRate === null) lines.push('Incomplete evaluation. No overall accuracy score is available.')
  else if (report.cases.length) lines.push('Accepted ' + report.correct + ' of ' + report.total +
    ' answers. Required rate ' + report.requiredPassRate * 100 + '%. Every rubric item must pass.')
  for (const control of report.controls) {
    if (control.expected !== control.verdict) lines.push('- Failed control ' + control.id)
  }
  lines.push(report.passed ? 'Evaluation passed.' : 'Evaluation failed.', '')
  for (const row of report.cases) lines.push('- ' + row.id + ' — ' + (row.status === 'completed' ? row.decision.verdict : row.status))
  return lines.join('\n') + '\n'
}

const dir = 'tmp/cross-domain'
const geminiKey = process.env.GEMINI_API_KEY?.trim()
const redact = text => geminiKey ? text.replaceAll(geminiKey, '[redacted]') : text

function writeReport(report, markdown) {
  writeFileSync(join(dir, 'evaluation-report.json'), redact(JSON.stringify(report, null, 2)) + '\n')
  writeFileSync(join(dir, 'evaluation-summary.md'), redact(markdown))
}

mkdirSync(dir, { recursive: true })
try {
  const { values } = parseArgs({ options: {
    'embedder-model': { type: 'string', default: 'gemini-embedding-2' },
    'generator-model': { type: 'string', default: 'gemini-3.1-flash-lite' },
    'judge-model': { type: 'string', default: 'gemini-3.5-flash-lite' },
    'pass-rate': { type: 'string', default: '0.85' }
  } })
  const settings = {
    geminiKey, embedder: values['embedder-model'].trim(), generator: values['generator-model'].trim(),
    judge: values['judge-model'].trim(), passRate: Number(values['pass-rate'])
  }
  // A cancelled job must not leave the last passing score in place.
  writeReport({ mode: 'live', passed: false, status: 'incomplete' }, '# Cloud evaluation incomplete\n')
  const report = await evaluateCloud(settings)
  const markdown = summary(report)
  writeReport(report, markdown)
  console.log(redact(markdown))
  if (!report.passed) process.exitCode = 1
} catch (error) {
  const message = redact(error.message)
  writeReport({ mode: 'live', passed: false, error: message },
    '# Cross-domain answer evaluation\n\nEvaluation stopped. See the job log.\n')
  console.error('Cloud evaluation stopped:', message)
  process.exitCode = 1
}
