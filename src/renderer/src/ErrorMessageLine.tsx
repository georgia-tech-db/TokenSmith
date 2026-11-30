import type { ReactNode } from 'react'
import type { AppErrorCode } from '@shared/app-errors'

export function ErrorMessageLine({ code, children }: { code: AppErrorCode; children: ReactNode }) {
  return <><strong className="error-code">Error code: {code}</strong>{' '}<span>{children}</span></>
}
