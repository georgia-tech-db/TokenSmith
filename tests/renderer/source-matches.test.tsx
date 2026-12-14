import React from 'react'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { expect, it, vi } from 'vitest'
import type { ChatSource } from '../../src/shared/app-state'
import { SourcePane } from '../../src/renderer/src/SourcePane'
import { SourceTray } from '../../src/renderer/src/SourceTray'

const source: ChatSource = {
  title: 'Notes', locator: 'Line 12', path: '/notes.md', excerpt: 'Store differences.', retrievalMode: 'hybrid'
}
const sources: ChatSource[] = [
  { ...source, matchedBy: ['keyword'] },
  { ...source, matchedBy: ['semantic'] },
  { ...source, matchedBy: ['keyword', 'semantic'] },
  source,
  { ...source, retrievalMode: 'starter' }
]

it('labels each result independently and leaves legacy and starter passages unlabeled', async () => {
  const open = vi.fn()
  render(<SourceTray sources={sources} onOpenSource={open} />)
  const cards = screen.getAllByRole('button')
  expect(cards.map(card => within(card).queryAllByText(/ match$/).map(el => el.textContent))).toEqual([
    ['Keyword match'], ['Semantic match'], ['Keyword match', 'Semantic match'], [], []
  ])
  await userEvent.click(within(cards[2]).getByText('Semantic match'))
  expect(open).toHaveBeenCalledWith(sources[2])
})

it('updates labels as the reader changes passages and keeps them outside the passage text', () => {
  const props = { open: true, loading: false, onClose: vi.fn(), onMove: vi.fn(), onDocuments: vi.fn(), onOpenDocument: vi.fn() }
  const pane = (index: number) => <SourcePane {...props} state={{ sources, index }} />
  const { rerender } = render(pane(2))
  expect(screen.getByText('Keyword match')).toBeTruthy()
  expect(screen.getByText('Semantic match')).toBeTruthy()
  expect(screen.getByRole('region', { name: 'Passage text' }).textContent).toBe(source.excerpt)
  rerender(pane(1))
  expect(screen.queryByText('Keyword match')).toBeNull()
  expect(screen.getByText('Semantic match')).toBeTruthy()
  rerender(pane(3))
  expect(screen.queryByText(/ match$/)).toBeNull()
})
