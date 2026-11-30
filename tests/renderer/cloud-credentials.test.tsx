import React from 'react'
import { expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { CloudGeneratorDialog } from '../../src/renderer/src/CloudGeneratorDialog'
import type { LocalModel } from '../../src/shared/app-state'
import type { TokenSmithBridge } from '../../src/shared/bridge'

const chat: LocalModel = { id: 'chat', name: 'Cloud chat', engine: 'remote', role: 'generator', status: 'ready',
  providerId: 'custom', baseUrl: 'https://provider.example/v1', connectionId: 'shared', remoteModelName: 'study-chat', addedAt: '' }
const search: LocalModel = { ...chat, id: 'search', role: 'embedder', remoteModelName: 'study-embedding' }
function fixture({ secure = true, platform = 'linux', saved = true, connected = true } = {}) {
  const connection = { id: 'shared', providerId: 'custom', baseUrl: chat.baseUrl!, remembered: secure, connected }
  const bridge = {
    platform,
    getCloudConnections: vi.fn().mockResolvedValue({ secureStorageAvailable: secure, connections: saved ? [connection] : [] }),
    discoverCloudModels: vi.fn().mockResolvedValue({ ok: true, value: ['study-chat', 'other-chat'] }),
    connectCloudGenerator: vi.fn().mockResolvedValue({ ok: true, value: chat }),
    forgetCloudConnection: vi.fn().mockResolvedValue({ ok: true, value: { connectionIds: ['shared'] } }),
    cancelCloudSetup: vi.fn().mockResolvedValue(undefined)
  }
  window.tokensmith = bridge as unknown as TokenSmithBridge
  const props = { model: chat, localSearch: false, configuredModels: [chat, search], onClose: vi.fn(), onConnected: vi.fn(), onForgotten: vi.fn() }
  return { bridge, props, connection }
}
async function openSaved() {
  const user = userEvent.setup()
  await screen.findByText(/Using your saved connection/)
  return user
}
async function verify(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getByRole('button', { name: 'Connect and find models' }))
  await user.click(await screen.findByRole('radio', { name: 'study-chat' }))
  await user.click(screen.getByRole('button', { name: 'Use this model' }))
}

it('reuses the saved connection without requesting or exposing the saved secret', async () => {
  const f = fixture(); render(<CloudGeneratorDialog {...f.props} />); const user = await openSaved()
  expect(screen.queryByLabelText('Custom connection API key')).toBeNull()
  await verify(user)
  expect(f.bridge.discoverCloudModels.mock.calls[0][0]).toMatchObject({ connectionId: 'shared', apiKey: '' })
  expect(f.bridge.connectCloudGenerator.mock.calls[0][0]).toMatchObject({ connectionId: 'shared', modelId: 'chat', remember: true, apiKey: '' })
  expect(f.props.onConnected).toHaveBeenCalledWith(chat)
})

for (const action of ['Keep key', 'Back', 'Escape']) it(`canceling Forget key with ${action} preserves both models`, async () => {
  const f = fixture(); render(<CloudGeneratorDialog {...f.props} />); const user = await openSaved()
  await user.click(screen.getByRole('button', { name: 'Forget key' }))
  expect(screen.getByText(/All 2 connected models/)).toBeTruthy()
  if (action === 'Escape') fireEvent(screen.getByRole('dialog'), new Event('cancel', { cancelable: true }))
  else await user.click(screen.getByRole('button', { name: action }))
  await screen.findByText(/Using your saved connection/)
  expect(f.bridge.forgetCloudConnection).not.toHaveBeenCalled()
  expect(f.props.onForgotten).not.toHaveBeenCalled(); expect(f.props.onClose).not.toHaveBeenCalled()
})

it('forgetting a shared key clears discovery and requests a new key for all affected models', async () => {
  const f = fixture(); render(<CloudGeneratorDialog {...f.props} />); const user = await openSaved()
  await user.click(screen.getByRole('button', { name: 'Forget key' }))
  await user.click(screen.getByRole('button', { name: 'Forget key' }))
  await screen.findByLabelText('Custom connection API key')
  expect(f.bridge.forgetCloudConnection).toHaveBeenCalledExactlyOnceWith('shared')
  expect(f.props.onForgotten).toHaveBeenCalledExactlyOnceWith(['shared'])
  expect((screen.getByRole('button', { name: 'Connect and find models' }) as HTMLButtonElement).disabled).toBe(true)
  expect(screen.queryByText(/Using your saved connection/)).toBeNull()
  await user.type(screen.getByLabelText('Custom connection API key'), 'replacement-fixture-key')
  await verify(user)
  expect(f.bridge.connectCloudGenerator.mock.calls[0][0]).toMatchObject({ connectionId: undefined, apiKey: 'replacement-fixture-key' })
})

for (const thrown of [false, true]) it(`failed key removal (${thrown ? 'exception' : 'service error'}) preserves credentials and supports retry`, async () => {
  const f = fixture()
  if (thrown) f.bridge.forgetCloudConnection.mockRejectedValueOnce(Error('storage locked'))
  else f.bridge.forgetCloudConnection.mockResolvedValueOnce({ ok: false, error: { code: 'storage', message: 'Unlock credential storage and retry.' } })
  render(<CloudGeneratorDialog {...f.props} />); const user = await openSaved()
  await user.click(screen.getByRole('button', { name: 'Forget key' })); await user.click(screen.getByRole('button', { name: 'Forget key' }))
  expect(await screen.findByRole('alert')).toBeTruthy(); expect(f.props.onForgotten).not.toHaveBeenCalled()
  await user.click(screen.getByRole('button', { name: 'Forget key' }))
  await waitFor(() => expect(f.props.onForgotten).toHaveBeenCalledOnce())
  expect(f.bridge.forgetCloudConnection).toHaveBeenCalledTimes(2)
})

it('changing a shared key retains the connection identity and warns about both models', async () => {
  const f = fixture(); render(<CloudGeneratorDialog {...f.props} />); const user = await openSaved()
  await user.click(screen.getByRole('button', { name: 'Change key' }))
  expect(screen.getByText(/changes apply to all 2 models/)).toBeTruthy()
  const key = screen.getByLabelText('Custom connection API key') as HTMLInputElement
  expect(key.type).toBe('password'); expect(key.value).toBe('')
  await user.type(key, 'replacement-fixture-key')
  await user.click(screen.getByRole('button', { name: 'Show API key' })); expect(key.type).toBe('text')
  await user.click(screen.getByRole('button', { name: 'Hide API key' })); expect(key.type).toBe('password')
  await verify(user)
  expect(f.bridge.connectCloudGenerator.mock.calls[0][0]).toMatchObject({ connectionId: 'shared', apiKey: 'replacement-fixture-key' })
  expect(f.bridge.forgetCloudConnection).not.toHaveBeenCalled()
})

for (const [platform, guidance] of [['darwin', /Keychain Access/], ['win32', /Windows account/], ['linux', /Open and unlock your existing GNOME Keyring/]] as const)
  it(`secure storage unavailable on ${platform} permits session-only recovery`, async () => {
    const f = fixture({ secure: false, platform, connected: false }); render(<CloudGeneratorDialog {...f.props} />)
    const user = userEvent.setup(); const key = await screen.findByLabelText('Custom connection API key')
    await user.click(screen.getByText('How to enable secure storage')); expect(screen.getByText(guidance)).toBeTruthy()
    expect((screen.getByRole('option', { name: 'Remember securely on this device' }) as HTMLOptionElement).disabled).toBe(true)
    await user.type(key, 'session-fixture-key'); await verify(user)
    expect(f.bridge.connectCloudGenerator.mock.calls[0][0].remember).toBe(false)
  })

it('storage failure while connecting can fall back to session-only without repeating discovery', async () => {
  const f = fixture()
  f.bridge.connectCloudGenerator.mockResolvedValueOnce({ ok: false, error: { code: 'storage', message: 'Secure storage locked.' } })
  render(<CloudGeneratorDialog {...f.props} />); const user = await openSaved(); await verify(user)
  await user.click(await screen.findByRole('button', { name: 'Use this session only' }))
  await user.click(screen.getByRole('button', { name: 'Use this model' }))
  await waitFor(() => expect(f.props.onConnected).toHaveBeenCalledOnce())
  expect(f.bridge.connectCloudGenerator.mock.calls[1][0].remember).toBe(false)
  expect(f.bridge.discoverCloudModels).toHaveBeenCalledOnce()
})

it('expired credentials during verification allow a replacement key and a fresh model check', async () => {
  const f = fixture()
  f.bridge.connectCloudGenerator.mockResolvedValueOnce({ ok: false, error: { code: 'credentials', message: 'Key expired.' } })
  render(<CloudGeneratorDialog {...f.props} />); const user = await openSaved(); await verify(user)
  expect(f.props.onConnected).not.toHaveBeenCalled()
  await user.click(await screen.findByRole('button', { name: 'Update API key' }))
  await user.type(screen.getByLabelText('Custom connection API key'), 'renewed-fixture-key'); await verify(user)
  expect(f.bridge.connectCloudGenerator.mock.calls[1][0].apiKey).toBe('renewed-fixture-key')
  expect(f.props.onConnected).toHaveBeenCalledOnce()
})

it('changing the custom endpoint never carries credentials to the new endpoint', async () => {
  const f = fixture(); render(<CloudGeneratorDialog {...f.props} />); const user = await openSaved()
  await user.clear(screen.getByLabelText('API address')); await user.type(screen.getByLabelText('API address'), 'https://different.example/v1')
  expect(screen.queryByText(/Using your saved connection/)).toBeNull()
  expect((screen.getByRole('button', { name: 'Connect and find models' }) as HTMLButtonElement).disabled).toBe(true)
  await user.type(screen.getByLabelText('Custom connection API key'), 'new-endpoint-key'); await verify(user)
  expect(f.bridge.connectCloudGenerator.mock.calls[0][0]).toMatchObject({ connectionId: undefined, baseUrl: 'https://different.example/v1', apiKey: 'new-endpoint-key' })
})

it('Back cancels pending discovery and ignores its late model list', async () => {
  const f = fixture(); let finish!: (value: unknown) => void
  f.bridge.discoverCloudModels.mockImplementationOnce(() => new Promise(resolve => { finish = resolve }))
  render(<CloudGeneratorDialog {...f.props} />); const user = await openSaved()
  await user.click(screen.getByRole('button', { name: 'Connect and find models' }))
  await user.click(screen.getByRole('button', { name: 'Back' }))
  await act(async () => finish({ ok: true, value: ['stale-model'] }))
  expect(screen.getByRole('heading', { name: 'Cloud Model Provider' })).toBeTruthy()
  expect(screen.queryByRole('radio')).toBeNull(); expect(f.bridge.cancelCloudSetup).toHaveBeenCalledOnce()
})

it('missing model discovery supports manual names without choosing an arbitrary model', async () => {
  const f = fixture(); f.bridge.discoverCloudModels.mockResolvedValueOnce({ ok: false, error: { code: 'model', message: 'Discovery unavailable.' } })
  render(<CloudGeneratorDialog {...f.props} />); const user = await openSaved()
  await user.click(screen.getByRole('button', { name: 'Connect and find models' }))
  await user.click(await screen.findByRole('button', { name: 'Enter a model name instead' }))
  const input = screen.getByLabelText('Cloud model name'); await user.clear(input); await user.type(input, 'explicit-model')
  await user.click(screen.getByRole('button', { name: 'Use this model' }))
  expect(f.bridge.connectCloudGenerator.mock.calls[0][0].modelName).toBe('explicit-model')
})

it('switches providers after quota exhaustion without carrying over the key or connection', async () => {
  const f = fixture()
  f.bridge.connectCloudGenerator.mockResolvedValueOnce({ ok: false, error: { code: 'quota', message: 'Account quota exhausted.' } })
  render(<CloudGeneratorDialog {...f.props} />)
  const user = await openSaved()
  await verify(user)
  expect(screen.getByRole('alert').textContent).toContain('TS-CLOUD-003')
  await user.click(screen.getByRole('button', { name: 'Choose another provider' }))
  await user.click(screen.getByRole('button', { name: /^OpenAI/ }))
  const input = screen.getByLabelText('OpenAI API key')
  expect(input).toHaveProperty('value', '')
  await user.type(input, 'second-provider-key')
  await verify(user)
  expect(f.bridge.connectCloudGenerator.mock.calls[1][0]).toMatchObject({ providerId: 'openai', apiKey: 'second-provider-key', connectionId: undefined })
  expect(f.props.onConnected).toHaveBeenCalledOnce()
})

it('lets the student choose an accessible model without re-entering a valid credential', async () => {
  const f = fixture()
  f.bridge.connectCloudGenerator.mockResolvedValueOnce({ ok: false, error: { code: 'access', message: 'This model requires access.' } })
  render(<CloudGeneratorDialog {...f.props} />)
  const user = await openSaved()
  await verify(user)
  await user.click(screen.getByRole('button', { name: 'Choose another model' }))
  expect(screen.getByRole('button', { name: 'Use this model' })).toHaveProperty('disabled', true)
  await user.click(screen.getByRole('radio', { name: 'other-chat' }))
  await user.click(screen.getByRole('button', { name: 'Use this model' }))
  expect(f.bridge.connectCloudGenerator.mock.calls[1][0]).toMatchObject({ modelName: 'other-chat', connectionId: 'shared', apiKey: '' })
  expect(f.props.onConnected).toHaveBeenCalledOnce()
})

it('edits an invalid custom API address and verifies the corrected connection', async () => {
  const f = fixture()
  f.bridge.discoverCloudModels.mockResolvedValueOnce({ ok: false, error: { code: 'configuration', message: 'Check the API address.' } })
  render(<CloudGeneratorDialog {...f.props} />)
  const user = await openSaved()
  await user.click(screen.getByRole('button', { name: 'Connect and find models' }))
  await user.click(screen.getByRole('button', { name: 'Edit API address' }))
  const url = screen.getByLabelText('API address')
  await waitFor(() => expect(document.activeElement).toBe(url))
  await user.clear(url); await user.type(url, 'https://new.example/v1')
  await user.type(screen.getByLabelText('Custom connection API key'), 'key-for-new-address')
  await verify(user)
  expect(f.bridge.connectCloudGenerator.mock.calls[0][0]).toMatchObject({ baseUrl: 'https://new.example/v1', connectionId: undefined, apiKey: 'key-for-new-address' })
})
