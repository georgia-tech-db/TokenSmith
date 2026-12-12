import type { useSourceReader } from './hooks/useSourceReader'
import { RecoveryNotice } from './RecoveryNotice'

export function SourceRecovery({ reader, onLibrary }: { onLibrary?: () => void; reader: ReturnType<typeof useSourceReader> }) {
  if (!reader.failure || !reader.failedSource) return null
  const { source, candidates } = reader.failedSource
  return <RecoveryNotice failure={reader.failure} actions={{ library: onLibrary && { label: 'Open Libraries', run: onLibrary }, retry: { label: 'Reopen source', run: () => reader.open(source, candidates) }, locate: source.materialId ? { label: 'Locate original folder', run: async () => {
    const bridge = window.tokensmith
    if (!bridge) return
    const picked = await bridge.pickMaterialFolder()
    if (picked.canceled || !picked.path) return
    await bridge.locateCollectionFolder(source.materialId!, picked.path, source.path)
    await reader.open(source, candidates)
  } } : undefined }}>{reader.failure.code.startsWith('TS-FILE-') && <p>Choose the original document folder, keeping its filenames and subfolders. Your indexed passages remain available.</p>}</RecoveryNotice>
}
