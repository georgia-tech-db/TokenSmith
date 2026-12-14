import React from 'react'
import { act, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, it, vi } from 'vitest'
import { App } from '../../src/renderer/src/App'
import type { TokenSmithBridge } from '../../src/shared/bridge'

import { AnswerReview } from '../../src/renderer/src/AnswerReview'
import type { ChatMessage, ChatSource, LocalModel } from '../../src/shared/app-state'

vi.mock('pdfjs-dist', () => ({ GlobalWorkerOptions: {}, getDocument: vi.fn() }))

const source: ChatSource = { title: 'Catalog', locator: 'Page 3', excerpt: 'The catalog keeps records.', path: '/fixture/catalog.pdf' }

it('keeps the legacy destination notice and runs verification through the status pane', async () => {
  const message: ChatMessage = { id: 'saved', role: 'assistant', text: 'The catalog keeps records.', sources: [source] }
  const model: LocalModel = { id: 'cloud', name: 'Study model', engine: 'remote', status: 'ready',
    providerName: 'Custom', remoteModelName: 'study', baseUrl: 'https://course.example/v1', cloudCredentialStatus: 'connected', addedAt: '' }
  const state = {
    activeScreen: 'chat', activeConversationId: 'chat', selectedModelId: model.id,
    conversations: [{ id: 'chat', modelId: model.id, title: 'Saved catalog discussion', period: 'Today', messages: [
      { id: 'question', role: 'user', text: 'What does the catalog keep?' }, message
    ] }], models: [model], materials: [], settings: { application: { suggestionMode: 'off' } }
  }
  let finishReview!: (value: Awaited<ReturnType<TokenSmithBridge['reviewAnswer']>>) => void
  const reviewAnswer = vi.fn<TokenSmithBridge['reviewAnswer']>(() => new Promise(resolve => { finishReview = resolve }))
  const cancelChatRequest = vi.fn(async () => {})
  const result: Awaited<ReturnType<TokenSmithBridge['reviewAnswer']>> = {
    totalSentences: 1, claims: [{ claim: message.text, verdict: 'supported', note: '', passages: [1] }],
    missingAssumptions: [], modelName: 'study', durationMs: 10
  }
  window.tokensmith = {
    getAppVersion: async () => 'test', loadAppState: async () => state, saveAppState: async (next: unknown) => next,
    listCollections: async () => [], listMaterials: async () => [], studyDocuments: async () => [], reviewAnswer, cancelChatRequest,
    onMaterialIndexProgress: () => () => {}, onOllamaPullProgress: () => () => {}
  } as unknown as TokenSmithBridge
  render(<App />)
  await userEvent.click(await screen.findByRole('button', { name: 'Saved catalog discussion' }))
  const button = await screen.findByRole('button', { name: 'Verify' })
  expect(screen.getByText(/sends the saved question, answer, reference context and passages to Study model · Custom · course.example/)).toBeTruthy()
  expect(reviewAnswer).toHaveBeenCalledTimes(0)
  await userEvent.click(button)
  const status = within(screen.getByRole('contentinfo', { name: 'Generation status' }))
  expect(await status.findByRole('button', { name: 'Verifying' })).toBeTruthy()
  const firstProgress = reviewAnswer.mock.calls[0][1]
  act(() => firstProgress?.('Verifying statement 2 of 9'))
  expect(status.getByRole('button', { name: 'Verifying statement 2 of 9' })).toBeTruthy()
  await userEvent.click(status.getByRole('button', { name: 'Stop' }))
  expect(cancelChatRequest).toHaveBeenCalledWith(reviewAnswer.mock.calls[0][0].requestId)
  const lateResult = finishReview
  await userEvent.click(await screen.findByRole('button', { name: 'Verify' }))
  act(() => firstProgress?.('Verifying statement 3 of 9'))
  await act(async () => lateResult(result))
  expect(status.getByRole('button', { name: 'Verifying' })).toBeTruthy()
  expect(screen.queryByText(/1 of 1 sentence checked/)).toBeNull()
  await act(async () => finishReview(result))
  expect(await screen.findByText(/1 of 1 sentence checked/)).toBeTruthy()
  expect(status.getByRole('button', { name: 'Verification complete' })).toBeTruthy()
  const summary = screen.getByText('Sentence details')
  const details = summary.closest('details')
  await userEvent.click(summary)
  expect(details?.open).toBe(true)
  screen.getByRole('button', { name: 'Collapse verification details' }).focus()
  await userEvent.keyboard('{Enter}')
  expect(details?.open).toBe(false)
  expect(document.activeElement).toBe(summary)
  expect(screen.getByText('1 supported')).toBeTruthy()
  await userEvent.click(summary)
  expect(details?.open).toBe(true)
  expect(within(details!).getByText('Supported by the sources')).toBeTruthy()
  expect(reviewAnswer).toHaveBeenCalledTimes(2)
  expect(reviewAnswer.mock.calls[0][0]).toMatchObject({
    model: { id: model.id }, question: 'What does the catalog keep?', answer: message.text, sources: [source]
  })
})

it('shows partial coverage, disagreement and the source a reviewer cited after reordering', async () => {
  const open = vi.fn()
  const other = { ...source, citationId: 6, title: 'Other' }
  const cited = { ...source, citationId: 3 }
  const legacy = { ...source, locator: 'Page 12' }
  render(<AnswerReview onOpenSource={open} review={{
    sources: [other, cited, legacy], totalSentences: 41, claims: [
      { claim: 'Records vanish immediately.', verdict: 'contradicted', note: '', supportedConfidence: 0.8,
        passages: [2, 3], evidence: cited.excerpt },
      { claim: 'The reviewer skipped this.', verdict: 'unchecked', note: '', passages: [] }
    ], modelId: 'local', modelName: 'gemma4:e4b', sameModel: true,
    missingAssumptions: [], createdAt: '', durationMs: 1000
  }} />)
  expect(screen.getByText(/1 of 41 sentences checked/)).toBeTruthy()
  expect(screen.getByText(/1 mixed evidence/)).toBeTruthy()
  expect(screen.getByText(/Original excerpt lengths are unavailable/)).toBeTruthy()
  await userEvent.click(screen.getByText('Sentence details'))
  const citation = screen.getByRole('button', { name: 'Open source: Catalog, Page 3' })
  expect(citation.textContent).toBe('[3]')
  expect(screen.getAllByText('Records vanish immediately.')).toHaveLength(1)
  await userEvent.click(citation)
  expect(open).toHaveBeenLastCalledWith(cited, [other, cited, legacy])
  const legacyLink = screen.getByRole('button', { name: 'Open source: Catalog, Page 12' })
  expect(legacyLink.textContent).toBe('Page 12')
  await userEvent.click(legacyLink)
  expect(open).toHaveBeenLastCalledWith(legacy, [other, cited, legacy])
})
