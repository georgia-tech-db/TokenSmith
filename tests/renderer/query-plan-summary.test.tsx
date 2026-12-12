import { render, screen, within } from '@testing-library/react'
import { expect, it } from 'vitest'
import { QueryPlanPanel } from '../../src/renderer/src/QueryPlanPanel'
import { prepareLatencyPlan } from '../../src/renderer/src/latency-plan'
import type { LatencySpan } from '../../src/shared/latency-trace'

function summary(spans: LatencySpan[], answerReadyMs?: number) {
  const plan = prepareLatencyPlan({ totalDurationMs: 0, spans }, answerReadyMs)
  if (!plan) throw new Error('Expected a valid query plan')
  render(<QueryPlanPanel plan={plan} panelId="test-plan" answerReadyMs={answerReadyMs} />)
  return within(screen.getByLabelText('Query plan summary'))
}

it('compares top-level stages even if the longest stage has a shorter child', () => {
  const panel = summary([
    { stage: 'Library search', startedAt: 1, durationMs: 900 },
    { stage: 'Answer generation', startedAt: 901, durationMs: 1000, children: [
      { stage: 'Writing answer', startedAt: 901, durationMs: 400 }
    ] }
  ], 1900)
  expect(panel.getByText('Answer generation took the longest (1.00 s).')).toBeTruthy()
})

it('separates optional follow-ups from time spent waiting for the answer', () => {
  const panel = summary([
    { stage: 'Answer generation', startedAt: 1, durationMs: 100 },
    { stage: 'Suggestions', startedAt: 101, durationMs: 4000 }
  ], 100)
  expect(panel.getByText('Answer ready in 100 ms.')).toBeTruthy()
  expect(panel.getByText('Follow-up suggestions took 4.00 s after the answer.')).toBeTruthy()
})

it('does not report a skipped stage as the longest in a saved trace without answer timing', () => {
  const panel = summary([
    { stage: 'Library search', startedAt: 1, durationMs: 25 },
    { stage: 'Suggestions', startedAt: 26, durationMs: 4000, status: 'skipped' }
  ])
  expect(panel.getByText('Measured stages took 25.0 ms.')).toBeTruthy()
  expect(panel.getByText('Library search took the longest (25.0 ms).')).toBeTruthy()
})
