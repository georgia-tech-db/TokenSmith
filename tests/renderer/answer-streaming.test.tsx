import React from 'react'
import { act, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, it, vi } from 'vitest'
import { App } from '../../src/renderer/src/App'
import type { TokenSmithBridge } from '../../src/shared/bridge'
import type { EngineChatResponse } from '../../src/shared/engine'

vi.mock('pdfjs-dist', () => ({ GlobalWorkerOptions: {}, getDocument: vi.fn() }))

it('grows one Ollama preview across updates, replaces it on completion and clears it on Stop', async () => {
  const model = { id: 'local', name: 'Local chat', engine: 'ollama', role: 'generator', status: 'ready',
    ollamaModelName: 'test', addedAt: '' }
  const state = {
    activeScreen: 'chat', activeConversationId: 'chat', selectedModelId: model.id,
    conversations: [{ id: 'chat', modelId: model.id, title: 'Study chat', period: 'Today', messages: [] }],
    models: [model], materials: [], settings: { application: { suggestionMode: 'off' } }
  }
  const pending: Array<(reply: EngineChatResponse) => void> = []
  const sendChatMessage = vi.fn<TokenSmithBridge['sendChatMessage']>(() =>
    new Promise(resolve => { pending.push(resolve) }))
  const cancelChatRequest = vi.fn(async () => {})
  window.tokensmith = {
    getAppVersion: async () => 'test', loadAppState: async () => state,
    saveAppState: async (next: unknown) => next, listCollections: async () => [], listMaterials: async () => [],
    studyDocuments: async () => [], resolveChatQuestion: async ({ prompt }: { prompt: string }) =>
      ({ mode: 'standalone', query: prompt, clarification: '', reasoning: false, calculator: false }), sendChatMessage, cancelChatRequest,
    onMaterialIndexProgress: () => () => {}, onOllamaPullProgress: () => () => {}
  } as unknown as TokenSmithBridge

  render(<App />)
  const user = userEvent.setup()
  const input = await screen.findByRole('textbox', { name: 'Message' })
  const send = () => user.click(screen.getByRole('button', { name: 'Send message' }))
  const reply: EngineChatResponse = {
    engineId: 'tokensmith', modelName: model.name, text: 'Final explanation. [S2]',
    sources: [{ citationId: 2, title: 'Notes', locator: 'Page 9', path: '/fixture/notes.pdf', excerpt: 'Logging enables recovery.' }]
  }

  await user.type(input, 'How do transactions work?')
  await send()
  await waitFor(() => expect(sendChatMessage).toHaveBeenCalledTimes(1))
  const [, publish, stream] = sendChatMessage.mock.calls[0]
  act(() => stream?.('**Partial explanation.**'))
  expect((await screen.findByText('Partial explanation.')).tagName).toBe('STRONG')
  // Deliver more text only after the first preview has rendered, with the final reply still pending.
  act(() => stream?.(' Logging enables recovery. [S2]'))
  await waitFor(() => {
    const preview = screen.getByRole('article', { name: 'Streaming answer' })
    expect(preview.textContent).toContain('Partial explanation. Logging enables recovery.')
    expect(preview.textContent).not.toContain('[S2]')
  })
  expect(screen.queryByRole('button', { name: 'Open source: Notes, Page 9' })).toBeNull()
  await act(async () => { publish?.(reply, false); pending[0](reply) })
  expect(await screen.findByRole('button', { name: 'Open source: Notes, Page 9' })).toBeTruthy()
  expect(screen.queryByRole('article', { name: 'Streaming answer' })).toBeNull()
  expect(screen.queryByText('Partial explanation.')).toBeNull()
  expect(screen.getAllByText('Final explanation.')).toHaveLength(1)

  await user.type(input, 'What about rollbacks?')
  await send()
  await waitFor(() => expect(sendChatMessage).toHaveBeenCalledTimes(2))
  const [request, , streamNext] = sendChatMessage.mock.calls[1]
  act(() => streamNext?.('Second preview.'))
  await screen.findByText('Second preview.')
  await user.click(screen.getByRole('button', { name: 'Stop' }))
  expect(cancelChatRequest).toHaveBeenCalledWith(request.requestId)
  await act(async () => { streamNext?.('Late chunk.'); pending[1]({ ...reply, text: 'Late answer.' }) })
  expect(screen.queryByText(/Second preview|Late chunk|Late answer/)).toBeNull()
  expect(screen.getByText('Final explanation.')).toBeTruthy()
})
