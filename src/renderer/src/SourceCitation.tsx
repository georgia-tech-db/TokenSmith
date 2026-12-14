import type { ChatSource } from '@shared/app-state'

export function SourceCitation({ source, onOpen }: { source: ChatSource; onOpen: (source: ChatSource) => void }) {
  const title = source.documentTitle || source.title
  const location = [title, source.locator].filter(Boolean).join(', ')
  // Older answers may have a locator but no original citation number.
  const label = source.citationId === undefined ? source.locator || title : `[${source.citationId}]`
  return <button className="message-citation" type="button" aria-label={`Open source: ${location}`}
    title={location} onClick={() => onOpen(source)}>{label}</button>
}
