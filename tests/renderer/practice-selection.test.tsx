import { appError } from '../../src/shared/app-errors'
import React from 'react'
import cachePracticeFile from '../../examples/problem-packs/cache-mapping.json'
import { act, render, screen, waitFor } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import userEvent from '@testing-library/user-event'
import { App } from '../../src/renderer/src/App'
import type { TokenSmithBridge } from '../../src/shared/bridge'
import type { StudyDocument, StudyDocumentRef } from '../../src/shared/study-scope'

vi.mock('pdfjs-dist', () => ({ GlobalWorkerOptions: {}, getDocument: vi.fn() }))

const available: StudyDocument = { materialId: 'course/1', documentId: 1, title: 'Notes.md', path: '/notes.md', collectionName: 'Course', chunkCount: 2 }
const valid = { materialId: available.materialId, documentId: 1 }
// Same numeric ID in another library must not match the available document.
const missing = { materialId: 'closed/1', documentId: 1 }
function fixture(scope: StudyDocumentRef[], active = false) {
  const history = { id: 'saved', createdAt: '2026-11-30', updatedAt: '2026-11-30', topic: { title: 'Saved topic' },
    documents: [{ ...available, ...missing }], modelId: 'cloud', modelSettings: {}, questions: [], currentIndex: 0 }
  let state: any = { activeScreen: 'practice', studyScope: scope,
    practice: { mode: 'practice', draftScope: scope, sessions: [history], ...(active ? { activeSessionId: 'saved' } : {}) },
    models: [{ id: 'cloud', name: 'Cloud chat', engine: 'remote', role: 'generator', status: 'ready', remoteModelName: 'test',
      providerId: 'custom', baseUrl: 'https://fixture.example/v1', connectionId: 'fixture', cloudCredentialStatus: 'connected', addedAt: '' }],
    selectedModelId: 'cloud', settings: { application: { suggestionMode: 'off' } }, conversations: [],
    materials: [{ id: available.materialId, collectionId: 'course', title: 'Course', path: '/notes.md', status: 'ready', chunkCount: 2, kind: 'document', addedAt: '' }] }
  let resolve!: (documents: StudyDocument[]) => void
  let reject!: (reason: Error) => void
  const catalog = new Promise<StudyDocument[]>((yes, no) => { resolve = yes; reject = no })
  const bridge = { getAppVersion: async () => 'test', loadAppState: async () => state,
    saveAppState: vi.fn(async next => { state = next; return next }), listEngines: async () => [],
    listCollections: async () => [{ id: 'course', name: 'Course', loaded: true }], listMaterials: async () => state.materials,
    studyDocuments: vi.fn(() => catalog), loadTopicInventory: async () => null,
    sendChatMessage: vi.fn(), cancelChatRequest: vi.fn(async () => {}),
    onMaterialIndexProgress: () => () => {}, onOllamaPullProgress: () => () => {} }
  window.tokensmith = bridge as unknown as TokenSmithBridge
  return { bridge, state: () => state, resolve, reject }
}

it('automatically removes only unavailable Practice selections and persists the repaired scope', async () => {
  const f = fixture([missing, valid]); render(<App />)
  await screen.findByRole('heading', { name: 'Practice' })
  expect(f.state().studyScope).toEqual([missing, valid])
  await act(async () => f.resolve([available]))
  await waitFor(() => expect(f.state().studyScope).toEqual([valid]))
  expect(f.state().practice.draftScope).toEqual([valid])
  expect(f.state().practice.sessions[0].documents[0]).toMatchObject(missing)
  expect(screen.queryByText('Selected documents are unavailable.')).toBeNull()
})

it('clears an entirely unavailable selection without choosing unrelated documents', async () => {
  const f = fixture([missing]); render(<App />)
  await act(async () => f.resolve([available]))
  await screen.findByText('No document selected.')
  await waitFor(() => expect(f.state().studyScope).toEqual([]))
  expect(f.state().practice.sessions).toHaveLength(1)
})

it('preserves selections while loading or on catalog failure, and repairs them after retry', async () => {
  const scope = [missing, valid]
  const f = fixture(scope); render(<App />)
  await waitFor(() => expect(f.bridge.studyDocuments).toHaveBeenCalled())
  expect(f.state().studyScope).toEqual(scope)
  await act(async () => f.reject(Error('Catalog unavailable')))
  expect(f.state().studyScope).toEqual(scope)
  f.bridge.studyDocuments.mockResolvedValue([available])
  const user = (await import('@testing-library/user-event')).default.setup()
  await user.click(screen.getByRole('button', { name: 'Toggle Documents' }))
  await user.click(await screen.findByRole('button', { name: 'Retry' }))
  await waitFor(() => expect(f.state().studyScope).toEqual([valid]))
})

it('keeps an active saved session and its original evidence when its library is unavailable', async () => {
  const f = fixture([missing], true); render(<App />)
  await act(async () => f.resolve([available]))
  await screen.findByText('Open the library to continue this practice.')
  expect(f.state().practice.activeSessionId).toBe('saved')
  expect(f.state().studyScope).toEqual([missing])
  expect(f.state().practice.sessions[0].documents[0]).toMatchObject(missing)
})

function questionFixture() {
  const f = fixture([valid], true)
  const source = { ...available, chunkId: 'one', locator: 'Page 1', excerpt: 'Leaves use sunlight to make sugars.', context: 'Leaves use sunlight to make sugars.' }
  const session = f.state().practice.sessions[0]
  session.documents = [available]
  session.topic = { title: 'Photosynthesis', prepared: true, sources: [source] }
  return { ...f, source }
}

async function startGeneratedPractice(model: Record<string, string>, nextText = 'Sunlight supplies energy.', multipleSources = false, paired = false) {
  const f = questionFixture()
  f.state().practice.sessions = []
  f.state().practice.activeSessionId = undefined
  Object.assign(f.state().models[0], model)
  const sources = multipleSources ? [f.source, { ...f.source, chunkId: 'two' }, { ...f.source, chunkId: 'three' }] : [f.source]
  Object.assign(f.bridge, { searchLibrary: vi.fn(async () => ({ sources })) })
  const reply = (question: string) => ({ text: JSON.stringify({ question, correctAnswer: true,
    objective: 'Photosynthesis', criteria: [{ id: 'c1', description: 'Sunlight', evidence: [{ sourceKey: 'course/1:1:one', quote: f.source.excerpt }] }],
    assumptions: [], explanation: 'Sunlight provides energy.' }), sources: [f.source] })
  let finish!: () => void
  const next = new Promise(resolve => { finish = () => resolve(reply(nextText)) })
  const first = reply('Leaves make sugars.')
  if (paired) first.text = JSON.stringify({ questions: [JSON.parse(first.text), JSON.parse(reply(nextText).text)] })
  f.bridge.sendChatMessage.mockResolvedValueOnce(first).mockReturnValueOnce(next)
  const user = userEvent.setup()
  render(<App />)
  await act(async () => f.resolve([available]))
  await user.type(await screen.findByLabelText('Your topic'), 'Photosynthesis')
  await user.click(screen.getByRole('button', { name: 'Start practice' }))
  await screen.findByRole('button', { name: 'True' })
  return { ...f, user, finish, reply, session: () => f.state().practice.sessions[0] }
}

it.each(['ollama', 'remote'])('serves a pair from one %s request and only saves the second question on Next', async engine => {
  const partner = 'Sunlight supplies energy.'
  const f = await startGeneratedPractice({ engine, ollamaModelName: 'gemma4:e4b' }, partner, false, true)
  expect(f.bridge.sendChatMessage).toHaveBeenCalledTimes(1)
  expect(JSON.parse(f.bridge.sendChatMessage.mock.calls[0][0].prompt).targetAnswers).toHaveLength(2)
  expect(JSON.stringify(f.session())).not.toContain(partner)
  expect(f.session().questions).toHaveLength(1)
  await f.user.click(screen.getByRole('button', { name: 'True' }))
  await f.user.click(screen.getByRole('button', { name: 'Next question' }))
  await waitFor(() => expect(f.session().questions).toHaveLength(2))
  expect(f.session().questions[0].attempts[0].answer).toBe('True')
  expect(f.session().questions[1].text).toBe(partner)
  expect(f.session().questions[1].attempts).toHaveLength(0)
  expect(f.session().currentIndex).toBe(1)
  expect(f.bridge.sendChatMessage).toHaveBeenCalledTimes(1)
})

it('shares one in-flight local question with Next and only commits its passage on advance', async () => {
  const f = await startGeneratedPractice({ engine: 'ollama', ollamaModelName: 'gemma4:26b' })
  await waitFor(() => expect(f.bridge.sendChatMessage).toHaveBeenCalledTimes(2))
  expect(f.bridge.sendChatMessage.mock.calls.map(([request]) => JSON.parse(request.prompt).questionNumber)).toEqual([1, 2])
  expect(f.session().questions).toHaveLength(1)
  expect(f.session().questionSourceCursor).toBe(1)
  expect(f.session().questionTargetAnswer).toBeUndefined()
  await f.user.click(screen.getByRole('button', { name: 'True' }))
  await f.user.click(screen.getByRole('button', { name: 'Next question' }))
  await screen.findByRole('button', { name: 'Preparing question…' })
  await act(async () => f.finish())
  await waitFor(() => expect(f.session().questions).toHaveLength(2))
  expect(f.session().questions[0].attempts[0].answer).toBe('True')
  expect(f.session().currentIndex).toBe(1)
  expect(f.session().questionSourceCursor).toBe(2)
  expect(f.bridge.sendChatMessage).toHaveBeenCalledTimes(2)
})

it('defers replacing a repeated prefetch until Next, then rotates the passage and keeps the key', async () => {
  const f = await startGeneratedPractice({ engine: 'ollama', ollamaModelName: 'gemma4:e4b' }, 'LEAVES make sugars!', true)
  await waitFor(() => expect(f.bridge.sendChatMessage).toHaveBeenCalledTimes(2))
  await act(async () => f.finish())
  expect(f.session().questionSourceCursor).toBe(1)
  expect(f.session().questionTargetAnswer).toBeUndefined()
  expect(screen.queryByRole('alert')).toBeNull()
  await f.user.click(screen.getByRole('button', { name: 'True' }))
  expect(f.bridge.sendChatMessage).toHaveBeenCalledTimes(2)
  f.bridge.sendChatMessage.mockResolvedValueOnce(f.reply('Sunlight supplies energy.')).mockReturnValue(new Promise(() => {}))
  await f.user.click(screen.getByRole('button', { name: 'Next question' }))
  await waitFor(() => expect(f.session().questions).toHaveLength(2))
  const [, repeated, replacement] = f.bridge.sendChatMessage.mock.calls.map(([req]) => JSON.parse(req.prompt))
  expect(repeated.focusSourceKey).toBe('course/1:1:two')
  expect(replacement.focusSourceKey).toBe('course/1:1:three')
  expect(replacement.targetAnswers[0]).toBe(repeated.targetAnswers[0])
  expect(replacement.instruction).toMatch(/different fact/)
  expect(f.session().questions.map((q: { text: string }) => q.text)).toEqual(['Leaves make sugars.', 'Sunlight supplies energy.'])
  expect(f.session().questions[0].attempts[0].answer).toBe('True')
  expect(f.session().questionSourceCursor).toBe(3)
})

it('keeps the answer and waits for an explicit retry when a cloud question repeats', async () => {
  const f = await startGeneratedPractice({ engine: 'remote' }, 'Leaves make sugars.')
  await f.user.click(screen.getByRole('button', { name: 'True' }))
  await f.user.click(screen.getByRole('button', { name: 'Next question' }))
  await act(async () => f.finish())
  expect((await screen.findByRole('alert')).textContent).toMatch(/repeated an earlier question/)
  expect(f.bridge.sendChatMessage).toHaveBeenCalledTimes(2)
  expect(f.session().questions).toHaveLength(1)
  expect(f.session().questions[0].attempts).toHaveLength(1)
  expect(f.session().currentIndex).toBe(0)
  const target = f.session().questionTargetAnswer
  expect(typeof target).toBe('boolean')
  f.bridge.sendChatMessage.mockResolvedValueOnce(f.reply('Sunlight supplies energy.'))
  await f.user.click(screen.getByRole('button', { name: 'Retry question' }))
  await waitFor(() => expect(f.session().questions).toHaveLength(2))
  expect(f.session().questions[1].requestedAnswer).toBe(target)
  expect(f.bridge.sendChatMessage).toHaveBeenCalledTimes(3)
})

it('cancels the local question on leaving Practice and ignores a late reply when returning', async () => {
  const f = await startGeneratedPractice({ engine: 'ollama', ollamaModelName: 'gemma4:26b' })
  await waitFor(() => expect(f.bridge.sendChatMessage).toHaveBeenCalledTimes(2))
  const next = f.bridge.sendChatMessage.mock.calls[1][0]
  await f.user.click(screen.getByRole('button', { name: 'Chat' }))
  expect(f.bridge.cancelChatRequest).toHaveBeenCalledWith(next.requestId)
  await act(async () => f.finish())
  await f.user.click(screen.getByRole('button', { name: 'Practice' }))
  await screen.findByRole('button', { name: 'True' })
  expect(f.session().questions).toHaveLength(1)
  expect(f.session().questionSourceCursor).toBe(1)
  expect(f.bridge.sendChatMessage).toHaveBeenCalledTimes(2)
})

for (const [name, model] of [
  ['cloud provider', { engine: 'remote' }],
  ['hosted Ollama', { engine: 'ollama', ollamaBaseUrl: 'https://provider.example', ollamaModelName: 'test' }],
  ['Ollama cloud model', { engine: 'ollama', ollamaModelName: 'test:cloud' }]
] as const) it(`generates on demand for a ${name}`, async () => {
  const f = await startGeneratedPractice(model)
  await f.user.click(screen.getByRole('button', { name: 'True' }))
  expect(f.bridge.sendChatMessage).toHaveBeenCalledOnce()
  await f.user.click(screen.getByRole('button', { name: 'Next question' }))
  await waitFor(() => expect(f.bridge.sendChatMessage).toHaveBeenCalledTimes(2))
  await act(async () => f.finish())
  await waitFor(() => expect(f.session().questions).toHaveLength(2))
})

for (const structured of [false, true]) for (const engine of ['ollama', 'remote']) it(`${structured ? 'coded' : 'legacy'} ${engine} timeout shows useful advice and retries the same question without losing its documents`, async () => {
  const f = questionFixture()
  Object.assign(f.state().models[0], { engine, name: engine === 'ollama' ? 'Ollama gemma4:26b' : 'Cloud chat', ollamaModelName: 'gemma4:26b' })
  f.bridge.sendChatMessage.mockRejectedValueOnce(structured ? appError('TS-MODEL-003', {modelName:f.state().models[0].name}) : new Error("Error invoking remote method 'engine:chat': TimeoutError: The operation was aborted due to timeout"))
    .mockResolvedValueOnce({ text: JSON.stringify({ question: 'Leaves use sunlight to make sugars.', correctAnswer: true,
      objective: 'Understand photosynthesis', criteria: [{ id: 'c1', description: 'Sunlight provides energy', evidence: [{ sourceKey: 'course/1:1:one', quote: f.source.excerpt }] }],
      assumptions: [], explanation: 'Sunlight provides energy for making sugars.' }), sources: [f.source] })
  render(<App />)
  await act(async () => f.resolve([available]))
  const user = userEvent.setup()
  await user.click(await screen.findByRole('button', { name: 'Retry question' }))
  const alert = await screen.findByRole('alert')
  expect(alert.textContent).toContain(`${f.state().models[0].name} took too long`)
  expect(alert.textContent).toContain('do not need to upload them again')
  expect(alert.textContent).toContain('TS-MODEL-003')
  expect(screen.getByRole('button', { name: engine === 'ollama' ? 'Open Ollama' : 'Reconnect cloud model' })).toBeTruthy()
  expect(f.state().studyScope).toEqual([valid])
  expect(f.state().practice.activeSessionId).toBe('saved')
  await user.click(screen.getByRole('button', { name: 'Retry question' }))
  await waitFor(() => expect(f.state().practice.sessions[0].questions).toHaveLength(1))
  expect(screen.queryByRole('alert')).toBeNull()
  expect(f.bridge.sendChatMessage).toHaveBeenCalledTimes(2)
  for (const [request] of f.bridge.sendChatMessage.mock.calls) {
    expect(request.retrievedSources).toEqual([f.source])
    expect(request.model.engine).toBe(engine)
  }
})

it('reconnects expired cloud credentials in place and keeps the practice session ready to retry', async () => {
  const f = questionFixture(); const model = f.state().models[0]
  f.bridge.sendChatMessage.mockRejectedValueOnce(appError('TS-CLOUD-001', {modelId:model.id}))
  const connect = vi.fn(async () => ({ok:true,value:model}))
  Object.assign(f.bridge, {
    getCloudConnections: async () => ({connections:[],secureStorageAvailable:false}),
    discoverCloudModels: async () => ({ok:true,value:['test']}), connectCloudGenerator: connect, cancelCloudSetup: async () => {}
  })
  render(<App/>); await act(async()=>f.resolve([available])); const user=userEvent.setup()
  await user.click(await screen.findByRole('button',{name:'Retry question'}))
  await user.click(await screen.findByRole('button',{name:'Reconnect cloud model'}))
  await user.type(await screen.findByLabelText(/API key$/, {selector:'input'}), 'replacement-key')
  await user.click(screen.getByRole('button',{name:'Connect and find models'}))
  await user.click(await screen.findByRole('radio',{name:'test'}))
  await user.click(screen.getByRole('button',{name:'Use this model'}))
  await waitFor(()=>expect(screen.queryByRole('dialog')).toBeNull())
  expect(connect).toHaveBeenCalledOnce()
  expect(f.state().practice.activeSessionId).toBe('saved')
  expect(f.state().studyScope).toEqual([valid])
  expect(screen.getByRole('button',{name:'Retry question'})).toBeTruthy()
})

for (const code of ['TS-APP-003','TS-APP-004'] as const) it(`${code} keeps current state and retries saving without losing the selected documents`, async () => {
 const f=fixture([valid]); const save = f.bridge.saveAppState.getMockImplementation()!
 f.bridge.saveAppState.mockRejectedValue(appError(code))
 render(<App/>); await act(async()=>f.resolve([available])); const user=userEvent.setup()
 await screen.findByText(`Error code: ${code}`)
 expect(screen.getByText(/have not been saved/)).toBeTruthy()
 f.bridge.saveAppState.mockImplementation(save)
 await user.click(screen.getByRole('button',{name:'Retry saving'}))
 await waitFor(()=>expect(screen.queryByText(`Error code: ${code}`)).toBeNull())
 expect(f.state().studyScope).toEqual([valid])
 expect(f.state().practice.sessions).toHaveLength(1)
})

it('retains an answered practice question when saving fails, then saves that same answer on retry', async () => {
 const f=questionFixture()
 f.state().practice.sessions[0].questions=[{id:'q1',text:'Leaves use sunlight to make sugars.',format:'true_false',correctAnswer:true,
  rubric:{objective:'Photosynthesis',criteria:[{id:'c1',description:'Sunlight',evidence:[{sourceKey:'course/1:1:one',quote:f.source.excerpt}]}],assumptions:[]},
  referenceAnswer:'Sunlight provides energy.',sources:[f.source],draft:'',attempts:[]}]
 render(<App/>);await act(async()=>f.resolve([available]));const user=userEvent.setup()
 await screen.findByRole('button',{name:'True'})
 const save=f.bridge.saveAppState.getMockImplementation()!
 f.bridge.saveAppState.mockRejectedValue(appError('TS-APP-004'))
 await user.click(screen.getByRole('button',{name:'True'}))
 await screen.findByText('Changes have not been saved. Keep this window open until saving succeeds.')
 expect(screen.getByText('Leaves use sunlight to make sugars.')).toBeTruthy()
 f.bridge.saveAppState.mockImplementation(save)
 await user.click(screen.getByRole('button', { name: 'Retry saving' }))
 await waitFor(()=>expect(screen.queryByText('Changes have not been saved. Keep this window open until saving succeeds.')).toBeNull())
 expect(f.state().practice.sessions[0].questions[0].attempts).toHaveLength(1)
 expect(f.state().practice.sessions[0].questions[0].attempts[0].answer).toBe('True')
})

for (const [message, code] of [
  ['A selected topic is unavailable. Choose topics from the current book preparation.', 'TS-PRACTICE-003'],
  ['No supporting passages were found for this topic in the selected documents.', 'TS-PRACTICE-001']
]) it(`recovers from ${code} with a current topic while preserving the previous session`, async () => {
  const f = questionFixture()
  f.bridge.sendChatMessage.mockRejectedValueOnce(Error(message))
  render(<App />); await act(async () => f.resolve([available]))
  const user = userEvent.setup()
  await user.click(await screen.findByRole('button', { name: 'Retry question' }))
  expect((await screen.findByRole('alert')).textContent).toContain(code)
  await user.click(screen.getByRole('button', { name: 'Choose current topics' }))
  await screen.findByLabelText('Your topic')
  await waitFor(() => expect(f.state().practice.activeSessionId).toBeUndefined())
  expect(f.state().practice.sessions[0].documents).toEqual([available])
  expect(f.state().studyScope).toEqual([valid])
})

it('switches to a smaller model in the same practice session after a memory failure', async () => {
  const f = questionFixture()
  f.state().models.push({ ...f.state().models[0], id: 'small', remoteModelName: 'smaller-model' })
  f.bridge.sendChatMessage.mockRejectedValueOnce(Error('Model requires more system memory.'))
  render(<App />); await act(async () => f.resolve([available]))
  const user = userEvent.setup()
  await user.click(await screen.findByRole('button', { name: 'Retry question' }))
  await user.click(await screen.findByRole('button', { name: 'Choose another practice model' }))
  await user.click(screen.getByRole('button', { name: 'smaller-model' }))
  await waitFor(() => expect(f.state().practice.sessions[0].modelId).toBe('small'))
  expect(f.state().practice.activeSessionId).toBe('saved')
  expect(f.state().practice.sessions[0].documents).toEqual([available])
})

it('explains invalid practice files and reopens the picker without losing history', async () => {
  const f = fixture([valid]); render(<App />); await act(async () => f.resolve([available]))
  const user = userEvent.setup()
  const input = await screen.findByLabelText('Open practice file', { selector: 'input' }) as HTMLInputElement
  const file = (text: string) => Object.assign(new File([text], 'quiz.json', { type: 'application/json' }), { text: async () => text })
  await user.upload(input, file('private malformed content'))
  const alert = await screen.findByRole('alert')
  expect(alert.textContent).toContain('TS-PRACTICE-005')
  expect(alert.textContent).toContain('valid JSON')
  expect(alert.textContent).not.toContain('private malformed')
  const pick = vi.spyOn(input, 'click')
  await user.click(screen.getByRole('button', { name: 'Choose another practice file' }))
  expect(pick).toHaveBeenCalledOnce()
  for (const [raw, reason] of [
    [{ version: 1, items: [] }, 'tokensmith-practice'],
    [{ format: 'tokensmith-problems', version: 1, problems: [] }, 'tokensmith-practice'],
    [{ format: 'tokensmith-practice', version: 2, questions: [] }, 'file version 1'],
    [{ format: 'tokensmith-practice', version: 1, questions: [{ format: 'essay' }] }, 'Question 1. Unsupported question format'],
    [{ format: 'tokensmith-practice', version: 1, questions: [{ format: 'short_answer', feedback: 'immediate', id: 'q' }] }, 'Question 1. Enter text for “text”']
  ] as const) {
    await user.upload(input, file(JSON.stringify(raw)))
    await waitFor(() => expect(screen.getByRole('alert').textContent).toContain(reason))
    expect(screen.getByRole('alert').textContent).toContain('TS-PRACTICE-005')
    expect(f.state().practice.sessions).toHaveLength(1)
  }
  const unreadable = Object.assign(new File([''], 'unreadable.json', { type: 'application/json' }),
    { text: async () => { throw Error('unavailable') } })
  await user.upload(input, unreadable)
  expect((await screen.findByRole('alert')).textContent).toContain('TS-PRACTICE-004')
  await user.upload(input, new File([' '.repeat(2_000_001)], 'oversized.json', { type: 'application/json' }))
  await waitFor(() => expect(screen.getByRole('alert').textContent).toContain('2 MB'))
  expect(screen.getByRole('alert').textContent).toContain('TS-PRACTICE-004')
  const corrected = { format: 'tokensmith-practice', version: 1, id: 'quiz', revision: '1', courseId: 'course', title: 'Quiz',
    questions: [{ id: 'one', feedback: 'on_completion', revision: '1', concept: { id: 'a', title: 'Biology' }, text: 'Leaves use sunlight.', format: 'true_false',
      correctAnswer: true, criteria: ['Light'], explanation: 'Leaves use solar energy.' }] }
  await user.upload(input, file(JSON.stringify(corrected)))
  await waitFor(() => expect(f.state().practice.sessions).toHaveLength(2))
  expect(f.state().practice.sessions[0].assessment.packId).toBe('quiz')
  expect(f.state().practice.sessions[1].id).toBe('saved')
  expect(screen.queryByRole('alert')).toBeNull()
})

it('retries a course pack answer in Practice and keeps the selected library for the next session', async () => {
  const f = fixture([valid])
  const save = f.bridge.saveAppState.getMockImplementation()!
  render(<App />)
  await act(async () => f.resolve([available]))
  const user = userEvent.setup()
  const data = JSON.stringify(cachePracticeFile)
  const file = Object.assign(new File([data], 'cache.json'), { text: async () => data })
  await user.upload(await screen.findByLabelText('Open practice file', { selector: 'input' }), file)
  await user.click(await screen.findByRole('radio', { name: 'Miss' }))
  await user.type(screen.getByLabelText('Explain your reasoning'), 'Block two evicted block zero.')
  f.bridge.saveAppState.mockRejectedValue(appError('TS-APP-004'))
  await user.click(screen.getByRole('button', { name: 'Submit response' }))
  await screen.findByText('Changes have not been saved. Keep this window open until saving succeeds.')
  expect((screen.getByRole('button', { name: 'Next question' }) as HTMLButtonElement).disabled).toBe(true)
  f.bridge.saveAppState.mockImplementation(save)
  await user.click(screen.getByRole('button', { name: 'Retry saving' }))
  await user.click(screen.getByRole('button', { name: 'Next question' }))
  await screen.findByRole('region', { name: 'Practice question 2' })
  expect(f.state().practice.sessions[0].questions[0].attempts).toHaveLength(1)
  await user.click(screen.getByRole('button', { name: 'Choose topics' }))
  await screen.findByLabelText('Your topic')
  expect(f.state().studyScope).toEqual([valid])
  expect(f.bridge.sendChatMessage).not.toHaveBeenCalled()
})

for (const condition of ['missing', 'incomplete', 'stale', 'empty', 'other document']) {
  it(`offers manual practice alone for a ${condition} topic inventory`, async () => {
    const f = fixture([valid])
    f.state().materials[0].collectionRevision = 'r1'
    const load = vi.fn(async () => condition === 'missing' ? null : {
      version: 3, indexRevision: condition === 'stale' ? 'r0' : 'r1', complete: condition !== 'incomplete',
      topics: condition === 'empty' ? [] : [{ id: 'a', title: 'Trees', area: 'Indexing', aliases: [], objectives: [],
        sources: [{ ...valid, documentId: condition === 'other document' ? 2 : 1 }] }]
    })
    Object.assign(f.bridge, { loadTopicInventory: load })
    render(<App />)
    await act(async () => f.resolve([available]))
    await waitFor(() => expect(load).toHaveBeenCalledWith('course'))
    await waitFor(() => expect(screen.queryByText('Loading saved topics…')).toBeNull())
    expect(screen.queryByText(/No chapter topics|Extract topics|Enter your own topic|Indexing/)).toBeNull()
    expect(screen.queryByRole('alert')).toBeNull()
    expect(screen.queryByLabelText('Find a chapter')).toBeNull()
    const user = userEvent.setup()
    await user.type(screen.getByLabelText('Your topic'), 'Cache misses')
    expect((screen.getByRole('button', { name: 'Start practice' }) as HTMLButtonElement).disabled).toBe(false)
    expect(f.bridge.sendChatMessage).not.toHaveBeenCalled()
  })
}

it('keeps retry available for an actual failure reading saved topics', async () => {
  const f = fixture([valid])
  const load = vi.fn().mockRejectedValueOnce(Error('Storage unavailable')).mockResolvedValue(null)
  Object.assign(f.bridge, { loadTopicInventory: load })
  render(<App />)
  await act(async () => f.resolve([available]))
  const user = userEvent.setup()
  await user.click(await screen.findByRole('button', { name: 'Reload topics' }))
  await waitFor(() => expect(load).toHaveBeenCalledTimes(2))
  expect(screen.queryByRole('alert')).toBeNull()
  expect(screen.getByLabelText('Your topic')).toBeTruthy()
})

it('uses the selected documents when a student types a topic even when its title matches an example file', async () => {
  const f = fixture([valid])
  render(<App />)
  await act(async () => f.resolve([available]))
  const user = userEvent.setup()
  const title = 'Which cache accesses miss?'
  const field = await screen.findByLabelText('Your topic') as HTMLInputElement
  expect(field.value).toBe('')
  expect(screen.queryByText('Suggested topics')).toBeNull()
  expect(screen.queryByText(title)).toBeNull()
  await user.type(field, title + '{Enter}')
  await waitFor(() => expect(f.state().practice.sessions[0].topic?.title).toBe(title))
  expect(f.state().practice.sessions[0].documents).toEqual([available])
  expect(f.state().practice.sessions[0].assessment).toBeUndefined()
})

function twoLibraries() {
  const f = fixture([valid])
  f.state().materials[0].collectionRevision = 'r1'
  const trees = { ...available, materialId: 'course/2', title: 'Trees.md', path: '/trees.md' }
  const verse = { ...available, materialId: 'poems/1', collectionName: 'Poems', title: 'Verse.md', path: '/verse.md' }
  for (const doc of [trees, verse]) f.state().materials.push({ ...f.state().materials[0], id: doc.materialId,
    collectionId: doc.materialId.split('/')[0], title: doc.title, path: doc.path })
  const load = vi.fn(async (id: string) => id === 'course' ? {
    version: 3, complete: true, indexRevision: 'r1', topics: [{ id: 'a', title: 'Trees', area: 'Indexing', aliases: [],
      objectives: [], sources: [valid] }]
  } : null)
  const search = vi.fn<TokenSmithBridge['searchLibrary']>().mockResolvedValue({ sources: [] })
  Object.assign(f.bridge, { loadTopicInventory: load, searchLibrary: search,
    resolveChatQuestion: async () => ({ mode: 'standalone', query: 'indexing', clarification: '', reasoning: false }),
    listCollections: async () => [{ id: 'course', name: 'Course', loaded: true }, { id: 'poems', name: 'Poems', loaded: true }] })
  const user = userEvent.setup()
  const showDocuments = async () => {
    if (!screen.queryByRole('checkbox', { name: 'Course' })) await user.click(await screen.findByRole('button', { name: 'Toggle Documents' }))
  }
  const open = async () => {
    render(<App />)
    await act(async () => f.resolve([available, trees, verse]))
    await screen.findByText('Indexing')
    await showDocuments()
  }
  return { ...f, user, load, search, open, showDocuments, trees, verse }
}

it('switches the shared library from a document in Practice and a library checkbox in Chat', async () => {
  const f = twoLibraries()
  const { user, load, search, showDocuments, trees, verse } = f
  await f.open()
  const checkbox = (name: string) => screen.getByRole('checkbox', { name }) as HTMLInputElement
  await user.click(checkbox('Trees.md'))
  expect(checkbox('Notes.md').checked).toBe(true)
  expect(checkbox('Course').checked).toBe(true)
  await user.type(screen.getByLabelText('Your topic'), 'Cache')
  await user.click(checkbox('Verse.md'))
  await waitFor(() => expect(load).toHaveBeenCalledWith('poems'))
  expect(checkbox('Course').checked).toBe(false)
  expect(checkbox('Notes.md').checked).toBe(false)
  expect(checkbox('Trees.md').checked).toBe(false)
  expect(screen.queryByText('Indexing')).toBeNull()
  expect((screen.getByLabelText('Your topic') as HTMLInputElement).value).toBe('')
  await waitFor(() => expect(f.state().studyScope).toEqual([{ materialId: verse.materialId, documentId: 1 }]))
  await user.click(screen.getByRole('button', { name: 'Chat' }))
  await showDocuments()
  expect(checkbox('Poems').checked).toBe(true)
  await user.click(checkbox('Course'))
  expect(checkbox('Poems').checked).toBe(false)
  expect(checkbox('Notes.md').checked).toBe(true)
  expect(checkbox('Trees.md').checked).toBe(true)
  await waitFor(() => expect(f.state().studyScope).toEqual([valid, { materialId: trees.materialId, documentId: 1 }]))
  expect(f.state().practice.draftScope).toEqual(f.state().studyScope)
  await user.type(screen.getByRole('textbox', { name: 'Message' }), 'What is indexing?{Enter}')
  await waitFor(() => expect(search).toHaveBeenCalledOnce())
  expect(search.mock.calls[0][1].map(m => m.id)).toEqual([available.materialId, trees.materialId])
  expect(search.mock.calls[0][5]?.documents).toEqual(f.state().studyScope)
  await user.click(checkbox('Course'))
  await waitFor(() => expect(f.state().studyScope).toEqual([]))
})

it('searches only the newly selected library when starting a manual topic', async () => {
  const f = twoLibraries()
  await f.open()
  await f.user.click(screen.getByRole('checkbox', { name: 'Poems' }))
  await f.user.type(screen.getByLabelText('Your topic'), 'Meter{Enter}')
  await waitFor(() => expect(f.search).toHaveBeenCalledOnce())
  const [query, materials, , , , options] = f.search.mock.calls[0]
  expect(query).toBe('Meter')
  expect(materials.map(m => m.id)).toEqual([f.verse.materialId])
  expect(options?.documents).toEqual([f.verse])
  await waitFor(() => expect(f.state().practice.sessions[0].documents).toEqual([f.verse]))
})

it('opens old mixed-library history without generating a new mixed question', async () => {
  const f = twoLibraries()
  f.state().practice.sessions[0].title = 'Saved topic'
  f.state().practice.sessions[0].documents = [available, f.verse]
  await f.open()
  if (!screen.queryByRole('complementary', { name: 'Practice sessions' }))
    await f.user.click(screen.getByRole('button', { name: 'Toggle history' }))
  await f.user.click(await screen.findByRole('button', { name: /^Saved topic/ }))
  await screen.findByText(/This session used several libraries/)
  expect(screen.queryByRole('button', { name: 'Retry question' })).toBeNull()
  expect(f.state().studyScope).toEqual([valid])
  expect(f.state().practice.sessions[0].documents).toEqual([available, f.verse])
  expect(f.search).not.toHaveBeenCalled()
  expect(f.bridge.sendChatMessage).not.toHaveBeenCalled()
})
