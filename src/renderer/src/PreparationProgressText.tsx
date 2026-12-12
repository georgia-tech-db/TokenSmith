import { useEffect, useState } from 'react'
import type { MaterialIndexProgress } from '@shared/app-state'
import { preparationProgress } from '@shared/preparation-progress'

export function PreparationProgressText({ status, active = true }: { status?: MaterialIndexProgress; active?: boolean }) {
  const [elapsed, setElapsed] = useState(0)
  useEffect(() => {
    setElapsed(0)
    if (!active) return
    const started = performance.now()
    const timer = window.setInterval(() => setElapsed(performance.now() - started), 1000)
    return () => window.clearInterval(timer)
  }, [status, active])
  const progress = preparationProgress(status, elapsed)
  return <>{active ? progress.text : `${progress.label}${progress.percent === undefined ? '' : ` · ${Math.round(progress.percent)}%`}`}</>
}
