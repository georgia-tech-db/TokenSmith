import React from 'react'
import { act, fireEvent, render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import { RecoveryNotice } from '../../src/renderer/src/RecoveryNotice'
import type { TokenSmithBridge } from '../../src/shared/bridge'

it('respects the provider wait time and never resends a paid request automatically', () => {
  vi.useFakeTimers()
  try {
    const retry = vi.fn()
    render(<RecoveryNotice failure={{ code: 'TS-CLOUD-004', retryAt: Date.now() + 3000 }}
      actions={{ retry: { label: 'Retry answer', run: retry } }} />)
    const button = screen.getByRole('button', { name: 'Retry in 3s' })
    fireEvent.click(button)
    expect(retry).not.toHaveBeenCalled()
    act(() => vi.advanceTimersByTime(3000))
    expect(retry).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Retry answer' }))
    expect(retry).toHaveBeenCalledOnce()
  } finally { vi.useRealTimers() }
})

for (const code of ['TS-LIB-005', 'TS-APP-002'] as const) it(`${code} opens the project release page without changing local work`, () => {
  const open = vi.spyOn(window, 'open').mockImplementation(() => null)
  try {
    render(<RecoveryNotice failure={{ code }} actions={{}} />)
    fireEvent.click(screen.getByRole('button', { name: 'Open TokenSmith downloads' }))
    expect(open).toHaveBeenCalledExactlyOnceWith('https://github.com/georgia-tech-db/TokenSmith/releases/latest', '_blank', 'noopener,noreferrer')
  } finally { open.mockRestore() }
})

it('copies just the version and code for an unrecognized failure', async () => {
  const writeText = vi.fn().mockResolvedValue(undefined)
  const previous = Object.getOwnPropertyDescriptor(navigator, 'clipboard')
  Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } })
  window.tokensmith = { getAppVersion: async () => '1.2.3' } as TokenSmithBridge
  try {
    render(<RecoveryNotice failure={{ code: 'TS-APP-999', operation: 'private document text', modelId: 'secret', materialId: '/private/file.pdf' }} actions={{}} />)
    fireEvent.click(screen.getByRole('button', { name: 'Copy error details' }))
    await screen.findByRole('button', { name: 'Error details copied' })
    expect(writeText).toHaveBeenCalledExactlyOnceWith('TokenSmith · 1.2.3 · TS-APP-999')
  } finally {
    if (previous) Object.defineProperty(navigator, 'clipboard', previous)
    else Reflect.deleteProperty(navigator, 'clipboard')
  }
})
