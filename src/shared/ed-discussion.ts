export type EdRegion = 'us' | 'au' | 'eu'

export interface ParsedEdCourse {
  courseId: string
  region: EdRegion
}

export interface EdSyncRequest {
  collectionId: string
  courseInput: string
  apiToken?: string
}

export interface EdSyncProgress {
  stage: 'authenticating' | 'fetching' | 'writing' | 'complete' | 'error'
  message: string
  fetched?: number
  total?: number
}

export interface EdSyncResult {
  folderPath: string
  courseId: string
  region: EdRegion
  courseTitle: string
  courseCode?: string
  totalThreads: number
  addedThreads: number
  updatedThreads: number
  fileCount: number
  lastSyncedAt: string
}

export interface EdSyncInfo {
  courseId: string
  region: EdRegion
  courseTitle: string
  courseCode?: string
  lastSyncedAt: string
  threadCount: number
  hasSavedToken: boolean
}

const VALID_REGIONS = new Set<EdRegion>(['us', 'au', 'eu'])

/**
 * Parse an Ed Discussion course URL or numeric course ID into its courseId and region.
 * Supports formats like:
 * - https://edstem.org/us/courses/62622/discussion/
 * - https://us.edstem.org/courses/62622/discussion
 * - 62622
 */
export function parseEdCourseInput(input: string): ParsedEdCourse {
  const trimmed = input.trim()
  if (!trimmed) {
    throw new Error('Enter an Ed Discussion course URL or course ID.')
  }

  if (/^\d+$/.test(trimmed)) {
    return { courseId: trimmed, region: 'us' }
  }

  let url: URL
  try {
    url = new URL(trimmed.startsWith('http') ? trimmed : `https://${trimmed}`)
  } catch {
    throw new Error('Enter a valid Ed Discussion course URL (e.g. https://edstem.org/us/courses/62622/discussion/) or numeric course ID.')
  }

  const hostParts = url.hostname.toLowerCase().split('.')
  let region: EdRegion = 'us'
  if (hostParts.length >= 3 && VALID_REGIONS.has(hostParts[0] as EdRegion)) {
    region = hostParts[0] as EdRegion
  }

  const pathMatch = url.pathname.match(/^(?:\/(us|au|eu))?\/courses\/(\d+)/i)
  if (!pathMatch) {
    throw new Error('Could not find a course ID in that URL. Expected a URL like https://edstem.org/us/courses/62622/discussion/.')
  }

  if (pathMatch[1] && VALID_REGIONS.has(pathMatch[1].toLowerCase() as EdRegion)) {
    region = pathMatch[1].toLowerCase() as EdRegion
  }

  return { courseId: pathMatch[2], region }
}

export function edApiBaseUrl(region: EdRegion): string {
  return `https://${region}.edstem.org/api`
}

export function edThreadWebUrl(region: EdRegion, courseId: string, threadId: number | string): string {
  return `https://edstem.org/${region}/courses/${courseId}/discussion/${threadId}`
}
