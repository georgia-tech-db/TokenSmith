import { ErrorMessageLine } from './ErrorMessageLine'
import { useRetryDelay } from './useRetryDelay'
import { useState } from 'react'
import { appError, errorCatalog, errorMessage, type AppFailure, type RecoveryAction } from '@shared/app-errors'

export function RecoveryNotice({ failure, children, actions, disabled = false, role = 'alert' }: {
  role?: 'status' | 'alert'; failure: AppFailure; children?: React.ReactNode; disabled?: boolean
  actions: Partial<Record<RecoveryAction, { label: string; run: () => void | Promise<unknown> }>>
}) {
  const [busy, setBusy] = useState(false)
  const [actionError, setActionError] = useState('')
  const [copied, setCopied] = useState(false)
  const delay = useRetryDelay(failure.retryAt)
  const available = { ...actions,
    diagnostics: { label: copied ? 'Error details copied' : 'Copy error details', run: async () => {
      const version = await window.tokensmith?.getAppVersion?.()
      const area = ['preparation', 'practice', 'cloud-chat', 'local-chat', 'library', 'import', 'file'].find(item => item === failure.operation)
      await navigator.clipboard.writeText(['TokenSmith', version, failure.code, area].filter(Boolean).join(' · '))
      setCopied(true)
    } },
    update: { label: 'Open TokenSmith downloads', run: () => { window.open('https://github.com/georgia-tech-db/TokenSmith/releases/latest', '_blank', 'noopener,noreferrer') } }
  }
  const allowed: readonly string[] = errorCatalog[failure.code].actions
  const buttons = Object.entries(available).filter(([key, action]) => action && allowed.includes(key))
  if (!buttons.length) buttons.push(['diagnostics', available.diagnostics])
  return <div className="recovery-notice" role={role}>
    <p><ErrorMessageLine code={failure.code}>{errorMessage(appError(failure.code, failure))}</ErrorMessageLine></p>
    {children}
    <div className="recovery-actions">{buttons.map(([key, action]) => action &&
      <button type="button" className="secondary-action" key={key} disabled={busy || disabled || (key === 'retry' && delay > 0)} onClick={async () => {
        setBusy(true); setActionError('')
        try { await action.run() } catch (reason) { setActionError(errorMessage(reason)) }
        finally { setBusy(false) }
      }}>{key === 'retry' && delay > 0 ? `Retry in ${delay}s` : action.label}</button>)}</div>
    {actionError && <p>{actionError}</p>}
  </div>
}
