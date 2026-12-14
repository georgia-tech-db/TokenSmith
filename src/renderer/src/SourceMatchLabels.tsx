import type { ChatSource } from '@shared/app-state'

export function SourceMatchLabels({ matchedBy }: Pick<ChatSource, 'matchedBy'>) {
  if (!Array.isArray(matchedBy) || !matchedBy.length) return null
  return <span className="source-match-labels">
    {matchedBy.includes('keyword') && <span>Keyword match</span>}
    {matchedBy.includes('semantic') && <span>Semantic match</span>}
  </span>
}
