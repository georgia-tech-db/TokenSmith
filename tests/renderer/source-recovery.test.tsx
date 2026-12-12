import React from 'react'
import { render, screen, waitFor } from '@testing-library/react'
import { it, expect, vi } from 'vitest'
import userEvent from '@testing-library/user-event'
import { useSourceReader } from '../../src/renderer/src/hooks/useSourceReader'
import { SourceRecovery } from '../../src/renderer/src/SourceRecovery'
import { appError } from '../../src/shared/app-errors'
import type { TokenSmithBridge } from '../../src/shared/bridge'
import type { ChatSource } from '../../src/shared/app-state'
const source: ChatSource = { materialId: 'course/1', title: 'Notes', locator: 'Page 1', path: '/old/notes.pdf', excerpt: 'Some text.' }
it('locates a missing source and reopens it, with cancellation and wrong-folder recovery', async () => {
 const read = vi.fn().mockRejectedValueOnce(appError('TS-FILE-002'))
   .mockResolvedValue({ kind: 'markdown', title: 'Notes', path: '/new/notes.md', text: 'Some text.' })
 const pick = vi.fn().mockResolvedValueOnce({canceled:true}).mockResolvedValue({canceled:false,path:'/new'})
 const locate = vi.fn().mockRejectedValueOnce(new Error('The file is not in this folder.')).mockResolvedValue(undefined)
 window.tokensmith = {pickMaterialFolder:pick,locateCollectionFolder:locate} as unknown as TokenSmithBridge
 function Fixture() { const reader=useSourceReader(read); return <><button onClick={()=>void reader.open(source,[source])}>Read</button><SourceRecovery reader={reader}/>{reader.state && <p>Document opened</p>}</> }
 render(<Fixture/>);const user=userEvent.setup();await user.click(screen.getByText('Read'))
 await user.click(await screen.findByRole('button',{name:'Locate original folder'}))
 expect(locate).not.toHaveBeenCalled()
 await user.click(screen.getByRole('button',{name:'Locate original folder'}))
 await screen.findByText('The file is not in this folder.')
 expect(read).toHaveBeenCalledTimes(1)
 await user.click(screen.getByRole('button',{name:'Locate original folder'}))
 await screen.findByText('Document opened')
 expect(locate).toHaveBeenLastCalledWith('course/1','/new','/old/notes.pdf')
 await waitFor(()=>expect(screen.queryByRole('alert')).toBeNull())
})
