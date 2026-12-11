import React from 'react'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, it, vi } from 'vitest'
import { MessageText } from '../../src/renderer/src/MessageText'
import type { ChatSource } from '../../src/shared/app-state'

const logging: ChatSource = {
  citationId: 2, title: 'Textbook', path: '/fixture/textbook.pdf', locator: 'Page 9',
  excerpt: 'Logging records allow recovery after crashes.'
}

it('opens grouped citations by ID after reordering, preserving literal code markers', async () => {
  const open = vi.fn()
  const transactions = { ...logging, citationId: 1, locator: 'Page 4' }
  render(<MessageText text={'Logging and transactions help recovery. [S1, S2, S99]\n\n`[S2]`'}
    citationSources={[logging, transactions]} onOpenCitation={open} />)

  const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: 'Open source: Textbook, Page 4' }))
  await user.click(screen.getByRole('button', { name: 'Open source: Textbook, Page 9' }))
  expect(open.mock.calls).toEqual([[transactions], [logging]])
  expect(screen.getAllByRole('button')).toHaveLength(2)
  expect(screen.queryByText(/S99/)).toBeNull()
  expect(screen.getByText('[S2]', { selector: 'code' })).toBeTruthy()
})
