import { useState, type ReactNode } from 'react'
import { parsePracticeFile, practiceFileFromSession, reviseHint, type HintRule, type PracticeFile } from '@shared/practice-file'
import type { PracticeSession, PracticeTopic } from '@shared/practice'
import { exportPractice } from '@shared/practice-study'
import { savePracticeFile } from './save-practice-file'

const examples = Object.values(import.meta.glob('../../../examples/problem-packs/*.json', { eager: true, import: 'default' })).map(parsePracticeFile)

export function PracticeTopicForm({ sessions, disabled, busy, onChoose, onChoosePrepared, children }: {
  sessions: PracticeSession[]; disabled: boolean; busy: boolean; children?: ReactNode
  onChoose: (topic: PracticeTopic) => void; onChoosePrepared?: (pack: PracticeFile) => void
}) {
  const [text, setText] = useState('')
  const [selectedId, setSelectedId] = useState<string>()
  const [revised, setRevised] = useState<PracticeFile>()
  const topics = new Map<string, PracticeFile>()
  for (const session of sessions) {
    const file = session.assessment
    if (file && !topics.has(file.packId)) topics.set(file.packId, practiceFileFromSession(session))
  }
  for (const sample of examples) if (!topics.has(sample.id)) topics.set(sample.id, sample)
  if (revised) topics.set(revised.id, revised)
  const selected = onChoosePrepared && selectedId ? topics.get(selectedId) : undefined
  const canStart = !busy && (selected ? Boolean(onChoosePrepared) : !disabled && Boolean(text.trim()))
  return <>
    <form onSubmit={event => {
      event.preventDefault()
      if (!canStart) return
      if (selected) onChoosePrepared?.(selected)
      else onChoose({ title: text.trim() })
    }}>
      <label htmlFor="practice-topic">Your topic</label>
      <div className="composer">
        <input id="practice-topic" value={selected?.title ?? text} maxLength={300} onChange={event => {
          setSelectedId(undefined); setText(event.target.value)
        }} placeholder="Type a topic to practice…" />
        <button className="practice-button is-primary" type="submit" disabled={!canStart}>Start practice</button>
      </div>
    </form>
    {!selected && children}
    {onChoosePrepared && <details className="practice-suggestions" open={disabled || undefined}>
      <summary>Suggested topics</summary>
      <div className="practice-row">{Array.from(topics.values(), pack =>
        <button type="button" className="study-action-button" key={pack.id} aria-pressed={selectedId === pack.id}
          disabled={busy} onClick={() => setSelectedId(pack.id)}>{pack.title}</button>)}</div>
    </details>}
    {selected && <details className="practice-suggestions" key={selected.id}><summary>Topic details</summary>
      <p className="practice-muted">Revision {selected.revision} · {selected.questions.length} questions · Works offline</p>
      {!!selected.hints?.length && <details><summary>Edit course hints</summary>
        <HintEditor key={selected.revision} pack={selected} onSaved={setRevised} />
      </details>}
    </details>}
  </>
}

function HintEditor({ pack, onSaved }: { pack: PracticeFile; onSaved: (pack: PracticeFile) => void }) {
  const [rule, setRule] = useState<HintRule>(pack.hints![0])
  const [reason, setReason] = useState('')
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  return <fieldset className="guided-editor" disabled={saving}><legend>Course hint editor</legend>
    <label>Hint to revise<select value={rule.id} onChange={e => { setRule(pack.hints!.find(h => h.id === e.target.value)!); setReason('') }}>
      {pack.hints!.map(h => <option key={h.id} value={h.id}>{h.prompt}</option>)}</select></label>
    {(['prompt','scaffold','source'] as const).map((field, i) => <label key={field}>{['First hint','Worked step','Course reference'][i]}
      <textarea value={rule[field]} maxLength={12000} onChange={e => setRule({ ...rule, [field]: e.target.value })}/></label>)}
    <label>Reason for correction<input value={reason} maxLength={12000} onChange={e => setReason(e.target.value)}/></label>
    <button className="primary-action" disabled={!reason.trim()} onClick={async () => {
      setSaving(true); setError('')
      try {
        const next = reviseHint(pack, rule, reason)
        if (await savePracticeFile(next)) onSaved(next)
      } catch (e) { setError(String(e)) } finally { setSaving(false) }
    }}>Save revised practice file</button>{error && <p role="alert">{error}</p>}
  </fieldset>
}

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
