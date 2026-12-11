import { copyFile, mkdtemp, rm } from 'node:fs/promises'
import { join } from 'node:path'

/** Python writes inside the container; Electron owns the save-panel permission. */
export async function exportViaContainer(root: string, destination: string, produce: (path: string) => Promise<void>): Promise<void> {
  const temporary = await mkdtemp(join(root, 'library-export-'))
  try {
    const archive = join(temporary, 'library.tokensmith')
    await produce(archive)
    await copyFile(archive, destination)
  } finally { await rm(temporary, { recursive: true, force: true }) }
}
