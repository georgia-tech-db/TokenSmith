import React from 'react'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, it, vi } from 'vitest'
import { App } from '../../src/renderer/src/App'
import type { TokenSmithBridge } from '../../src/shared/bridge'

import { AnswerReview } from '../../src/renderer/src/AnswerReview'
import type { ChatMessage, ChatSource, LocalModel } from '../../src/shared/app-state'

vi.mock('pdfjs-dist', () => ({ GlobalWorkerOptions: {}, getDocument: vi.fn() }))

const source: ChatSource = { title: 'Catalog', locator: 'Page 3', excerpt: 'The catalog keeps records.', path: '/fixture/catalog.pdf' }

it('names the destination and data before a legacy review can send anything', async () => {
  const message: ChatMessage = { id: 'saved', role: 'assistant', text: 'The catalog keeps records.', sources: [source] }
  const model: LocalModel = { id: 'cloud', name: 'Study model', engine: 'remote', status: 'ready',
    providerName: 'Custom', remoteModelName: 'study', baseUrl: 'https://course.example/v1', cloudCredentialStatus: 'connected', addedAt: '' }
  const state = {
    activeScreen: 'chat', activeConversationId: 'chat', selectedModelId: model.id,
    conversations: [{ id: 'chat', modelId: model.id, title: 'Saved catalog discussion', period: 'Today', messages: [
      { id: 'question', role: 'user', text: 'What does the catalog keep?' }, message
    ] }], models: [model], materials: [], settings: { application: { suggestionMode: 'off' } }
  }
  const reviewAnswer = vi.fn<TokenSmithBridge['reviewAnswer']>().mockResolvedValue({
    totalSentences: 1, claims: [{ claim: message.text, verdict: 'supported', note: '', passages: [1] }],
    missingAssumptions: [], modelName: 'study', durationMs: 10
  })
  window.tokensmith = {
    getAppVersion: async () => 'test', loadAppState: async () => state, saveAppState: async (next: unknown) => next,
    listCollections: async () => [], listMaterials: async () => [], studyDocuments: async () => [], reviewAnswer,
    onMaterialIndexProgress: () => () => {}, onOllamaPullProgress: () => () => {}
  } as unknown as TokenSmithBridge
  render(<App />)
  await userEvent.click(await screen.findByRole('button', { name: 'Saved catalog discussion' }))
  const button = await screen.findByRole('button', { name: /Verify with Study model · Custom · course.example/ })
  expect(screen.getByText(/sends the saved question, answer, reference context and passages/)).toBeTruthy()
  expect(reviewAnswer).toHaveBeenCalledTimes(0)
  await userEvent.click(button)
  expect(await screen.findByText(/Checked 1 of 1 reviewable prose/)).toBeTruthy()
  expect(reviewAnswer).toHaveBeenCalledTimes(1)
  expect(reviewAnswer.mock.calls[0][0]).toMatchObject({
    model: { id: model.id }, question: 'What does the catalog keep?', answer: message.text, sources: [source]
  })
})

it('shows partial coverage, disagreement and the source a reviewer cited after reordering', async () => {
  const open = vi.fn()
  const other = { ...source, citationId: 6, title: 'Other' }
  const cited = { ...source, citationId: 3 }
  render(<AnswerReview onOpenSource={open} review={{
    sources: [other, cited], totalSentences: 41, claims: [
      { claim: 'Records vanish immediately.', verdict: 'contradicted', note: '', supportedConfidence: 0.8,
        passages: [2], evidence: cited.excerpt },
      { claim: 'The reviewer skipped this.', verdict: 'unchecked', note: '', passages: [] }
    ], modelId: 'local', modelName: 'gemma4:e4b', sameModel: true,
    missingAssumptions: [], createdAt: '', durationMs: 1000
  }} />)
  expect(screen.getByText(/Checked 1 of 41 reviewable prose sentences/)).toBeTruthy()
  expect(screen.getByText(/1 mixed evidence/)).toBeTruthy()
  expect(screen.getByText(/original excerpt boundaries are unavailable/)).toBeTruthy()
  await userEvent.click(screen.getByText('Inspect cited passages'))
  await userEvent.click(screen.getByRole('button', { name: 'Catalog · Page 3' }))
  expect(open).toHaveBeenCalledWith(cited, [other, cited])
})
