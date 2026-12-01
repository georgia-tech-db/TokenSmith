import { useState } from 'react'
import type { PracticeSession } from '@shared/practice'
import { exportPractice } from '@shared/practice-study'
import { savePracticeFile } from './save-practice-file'

export function PracticeExportPreview({ session }: { session: PracticeSession }) {
  const [includeText, setIncludeText] = useState(false)
  const [exportStatus, setExportStatus] = useState('')
  const record = exportPractice([session], '', includeText)
  return <div className="guided-panel"><h2>Share this session</h2><p>This record includes submitted answers, times and recorded hints. You can also include the explanations you wrote for multiple-choice answers.</p>
        <label><input type="checkbox" checked={includeText} onChange={e => { setIncludeText(e.target.checked); setExportStatus('') }}/> Include my written explanations</label>
        <pre>{JSON.stringify(record, null, 2)}</pre><button className="primary-action" onClick={async () => {
          try { setExportStatus(await savePracticeFile(record) ? 'Study record saved.' : '') } catch (e) { setExportStatus(String(e)) }
        }}>Save this record</button><p role="status">{exportStatus}</p></div>
}
