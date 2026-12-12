import React from 'react'
import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, it, vi } from 'vitest'
import { App } from '../../src/renderer/src/App'
import { isLocalMathGenerator, reviewModelFor } from '../../src/renderer/src/chat-interactions'
import type { LocalModel, AppStateSnapshot } from '../../src/shared/app-state'
import type { TokenSmithBridge } from '../../src/shared/bridge'
import { advancedMathModelName } from '../../src/shared/advanced-math'
import { defaultOllamaBaseUrl } from '../../src/shared/ollama'

vi.mock('pdfjs-dist', () => ({ GlobalWorkerOptions: {}, getDocument: vi.fn() }))

const cloud: LocalModel = { id: 'cloud', name: 'Study model', engine: 'remote', status: 'ready', role: 'generator',
  providerName: 'Custom', remoteModelName: 'study', baseUrl: 'https://course.example/v1', cloudCredentialStatus: 'connected', addedAt: '' }
const specialist: LocalModel = { id: `ollama:${advancedMathModelName}`, name: advancedMathModelName, engine: 'ollama',
  ollamaBaseUrl: defaultOllamaBaseUrl, ollamaModelName: advancedMathModelName, status: 'ready', role: 'generator', addedAt: '' }
const source = { title: 'Capacity', locator: 'Page 12', path: '/fixture/notes.pdf', citationId: 4, excerpt: 'There are four slots per page.', promptText: null }

function fixture(enabled: boolean, installed: boolean, distribution: 'direct' | 'mas') {
  const state = {
    activeScreen: 'chat', activeConversationId: 'chat', selectedModelId: cloud.id,
    conversations: [{ id: 'chat', modelId: cloud.id, title: 'Study chat', period: 'Today', messages: [] }],
    models: [cloud], materials: [], settings: { application: { advancedMathEnabled: enabled, suggestionMode: 'off' } }
  }
  const bridge = {
    distribution, getAppVersion: async () => 'test', loadAppState: async () => state, saveAppState: vi.fn(async (next: AppStateSnapshot) => next),
    listCollections: async () => [], listMaterials: async () => [], studyDocuments: async () => [],
    onMaterialIndexProgress: () => () => {}, onOllamaPullProgress: () => () => {},
    getOllamaStatus: vi.fn(async () => ({ running: installed, installedApp: installed,
      models: installed ? [{ name: advancedMathModelName }] : [] })),
    resolveChatQuestion: vi.fn(async () => ({ mode: 'standalone', reasoning: false,
      advancedMathPlan: { route: 'math', model: specialist, modelSettings: { contextLength: 8192 }, prompt: 'Calculate the capacity.' } })),
    sendChatMessage: vi.fn<TokenSmithBridge['sendChatMessage']>(async () => ({ engineId: 'tokensmith', modelName: specialist.name, advancedMathUsed: true,
      text: 'The total is eight slots [S4].', sources: [source], reasoning: { modelId: specialist.id, used: false } })),
    reviewAnswer: vi.fn<TokenSmithBridge['reviewAnswer']>().mockResolvedValue({
      modelName: specialist.name, totalSentences: 1, claims: [{ claim: 'The total is eight slots.', verdict: 'supported', note: '', passages: [1] }],
      durationMs: 10, missingAssumptions: []
    })
  }
  window.tokensmith = bridge as unknown as TokenSmithBridge
  return bridge
}

it('saves the actual math model, keeps its citations and verifies locally with a cloud chat default', async () => {
  const bridge = fixture(true, true, 'mas')
  render(<App />)
  const user = userEvent.setup()
  await user.type(await screen.findByRole('textbox', { name: 'Message' }), 'Calculate the capacity.')
  await user.click(screen.getByRole('button', { name: 'Send message' }))
  expect(await screen.findByRole('button', { name: 'Open source: Capacity, Page 12' })).toBeTruthy()
  await waitFor(() => {
    const snapshot = bridge.saveAppState.mock.lastCall?.[0]
    const conversation = snapshot?.conversations.find(item => item.messages.length > 0)
    expect(conversation?.modelId).toBe(cloud.id)
    expect(conversation?.messages.at(-1)).toMatchObject({ answerContext: { modelId: specialist.id, modelSettings: { contextLength: 8192 } } })
  })
  expect(bridge.resolveChatQuestion).toHaveBeenCalledTimes(1)
  const simplify = screen.getByRole('button', { name: 'Explain more simply with Study model · Custom · course.example' })
  expect(bridge.sendChatMessage).toHaveBeenCalledTimes(1)
  await user.click(screen.getByRole('button', { name: /Verify with Ollama qwen2.5-coder:7b/ }))
  await waitFor(() => expect(bridge.reviewAnswer).toHaveBeenCalledTimes(1))
  expect(bridge.reviewAnswer.mock.calls[0][0]).toMatchObject({
    model: { id: specialist.id, engine: 'ollama', ollamaBaseUrl: defaultOllamaBaseUrl }, sources: [source]
  })
  await user.click(simplify)
  expect(bridge.sendChatMessage.mock.lastCall?.[0]).toMatchObject({
    model: { id: cloud.id }, answerToSimplify: 'The total is eight slots [S4].', retrievedSources: [source]
  })
})

it('keeps Advanced Math runtime management out of the App Store build', async () => {
  const bridge = fixture(false, false, 'mas')
  render(<App />)
  const user = userEvent.setup()
  await screen.findByRole('textbox', { name: 'Message' })
  // The existing setup card checks the model inventory once. Math is off.
  expect(bridge.getOllamaStatus).toHaveBeenCalledTimes(1)
  await user.click(within(screen.getByRole('navigation', { name: 'Primary navigation' })).getByRole('button', { name: 'Models' }))
  await screen.findByRole('heading', { name: 'Your models' })
  expect(screen.queryByText('Math Model')).toBeNull()
  expect(screen.queryByRole('button', { name: /Download|Start Ollama|Resume|Pause/ })).toBeNull()
  expect(bridge.getOllamaStatus).toHaveBeenCalledTimes(1)
})

it('an unavailable specialist never falls back to another Ollama endpoint or the original cloud selection', () => {
  const remoteOllama = { ...specialist, ollamaBaseUrl: 'https://other.example' }
  const message = { id: 'saved', role: 'assistant' as const, text: 'The total is eight slots.', advancedMathUsed: true,
    sources: [source], answerContext: { prompt: 'Calculate the capacity.', modelId: cloud.id } }
  expect(isLocalMathGenerator(remoteOllama)).toBe(false)
  expect(reviewModelFor(message, [cloud, remoteOllama], cloud).model).toBeUndefined()
  expect(reviewModelFor(message, [cloud, specialist], cloud).model).toEqual(specialist)
})
