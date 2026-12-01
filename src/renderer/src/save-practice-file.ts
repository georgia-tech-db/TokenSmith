import { practiceRecordFilename } from '@shared/practice-file'

export async function savePracticeFile(value: unknown) {
  const record = JSON.stringify(value, null, 2)
  if (window.tokensmith?.exportPracticeRecord) return window.tokensmith.exportPracticeRecord(record)
  const url = URL.createObjectURL(new Blob([record], { type: 'application/json' }))
  const link = document.createElement('a')
  link.href = url
  link.download = practiceRecordFilename
  document.body.append(link)
  link.click()
  link.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
  return true
}
