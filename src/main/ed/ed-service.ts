import { existsSync } from 'node:fs'
import { mkdir, readdir, readFile, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import {
  edApiBaseUrl,
  parseEdCourseInput,
  type EdRegion,
  type EdSyncInfo,
  type EdSyncProgress,
  type EdSyncRequest,
  type EdSyncResult
} from '../../shared/ed-discussion'
import {
  buildEdMarkdownFiles,
  formatEdThreadMarkdown,
  isAnsweredThread,
  threadCategoryLabel,
  type EdThread
} from './ed-content'
import { loadEdApiToken, saveEdApiToken, type SecretStorageBackend } from './ed-secrets'

const SYNC_STATE_FILE = '.ed-sync.json'
const THREAD_PAGE_LIMIT = 100

interface CachedThreadRecord {
  id: number
  number: number
  title: string
  category: string
  updatedAt: string
  markdown: string
}

interface EdSyncState {
  version: 1
  courseId: string
  region: EdRegion
  courseTitle: string
  courseCode?: string
  lastSyncedAt: string
  threads: Record<string, CachedThreadRecord>
}

export type EdFetch = (input: string, init?: RequestInit) => Promise<Response>

export interface EdSyncDependencies {
  userDataPath: string
  secretStorage?: SecretStorageBackend
  fetchImpl?: EdFetch
}

interface EdUserResponse {
  user?: {
    id?: number
    name?: string
  }
  courses?: Array<{
    course?: {
      id?: number
      code?: string
      name?: string
    }
  }>
}

interface EdCourseResponse {
  course?: {
    id?: number
    code?: string
    name?: string
  }
}

interface EdThreadsListResponse {
  threads?: EdThread[]
}

interface EdThreadDetailResponse {
  thread?: EdThread
}

class EdApiHttpError extends Error {
  constructor(public readonly status: number, message: string) {
    super(message)
  }
}

async function edApiGet<T>(
  fetchImpl: EdFetch,
  baseUrl: string,
  path: string,
  token: string
): Promise<T> {
  const response = await fetchImpl(`${baseUrl}${path}`, {
    method: 'GET',
    headers: {
      Authorization: `Bearer ${token}`,
      Accept: 'application/json'
    }
  })

  if (!response.ok) {
    let detail = ''
    try {
      const body = (await response.text()).trim()
      if (body) detail = ` — ${body.slice(0, 200)}`
    } catch {
      // Ignore body read failures
    }
    if (response.status === 401) {
      throw new EdApiHttpError(401, `Ed Discussion rejected the API token (401)${detail}. Paste a valid Ed API token from your Ed Account Settings.`)
    }
    if (response.status === 403) {
      throw new EdApiHttpError(403, `Ed Discussion denied access to ${path} (403)${detail}. Verify your token and course enrollment.`)
    }
    if (response.status === 404) {
      throw new EdApiHttpError(404, `Ed Discussion course or thread was not found (404)${detail}. Check the course URL or ID.`)
    }
    throw new EdApiHttpError(response.status, `Ed Discussion API error (${response.status})${detail}.`)
  }
  return (await response.json()) as T
}

async function readSyncState(folderPath: string): Promise<EdSyncState | null> {
  const statePath = join(folderPath, SYNC_STATE_FILE)
  if (!existsSync(statePath)) return null
  try {
    const parsed = JSON.parse(await readFile(statePath, 'utf8')) as Partial<EdSyncState>
    if (parsed && parsed.version === 1 && parsed.courseId && parsed.threads && typeof parsed.threads === 'object') {
      return parsed as EdSyncState
    }
  } catch {
    return null
  }
  return null
}

export async function getEdSyncInfo(
  materialPath: string,
  deps: Pick<EdSyncDependencies, 'userDataPath' | 'secretStorage'>
): Promise<EdSyncInfo | null> {
  if (!materialPath) return null
  const state = await readSyncState(materialPath)
  if (!state) return null
  const hasSavedToken = Boolean(await loadEdApiToken(deps.userDataPath, state.region, state.courseId, deps.secretStorage))
  return {
    courseId: state.courseId,
    region: state.region,
    courseTitle: state.courseTitle,
    courseCode: state.courseCode,
    lastSyncedAt: state.lastSyncedAt,
    threadCount: Object.keys(state.threads).length,
    hasSavedToken
  }
}

export async function syncEdDiscussion(
  request: EdSyncRequest,
  collectionPath: string,
  deps: EdSyncDependencies,
  onProgress: (progress: EdSyncProgress) => void = () => {}
): Promise<EdSyncResult> {
  const { courseId, region } = parseEdCourseInput(request.courseInput)
  const providedToken = request.apiToken?.trim().replace(/^Bearer\s+/i, '').trim()
  const token = providedToken || await loadEdApiToken(deps.userDataPath, region, courseId, deps.secretStorage)
  if (!token) {
    throw new Error('Paste your Ed Discussion API token to sync this course.')
  }

  const fetchImpl = deps.fetchImpl ?? fetch
  const baseUrl = edApiBaseUrl(region)

  onProgress({ stage: 'authenticating', message: 'Connecting to Ed Discussion…' })
  let courseCode: string | undefined
  let courseName: string | undefined

  try {
    const userResp = await edApiGet<EdUserResponse>(fetchImpl, baseUrl, '/user', token)
    const matchedCourse = userResp.courses?.find(entry => String(entry.course?.id) === courseId)?.course
    courseCode = matchedCourse?.code?.trim()
    courseName = matchedCourse?.name?.trim()
  } catch (error) {
    if (error instanceof EdApiHttpError && error.status === 401) {
      throw error
    }
  }

  if (!courseCode && !courseName) {
    try {
      const courseResp = await edApiGet<EdCourseResponse>(fetchImpl, baseUrl, `/courses/${courseId}`, token)
      courseCode = courseResp.course?.code?.trim()
      courseName = courseResp.course?.name?.trim()
    } catch (error) {
      if (error instanceof EdApiHttpError && (error.status === 401 || error.status === 404)) {
        throw error
      }
    }
  }

  const courseTitle = [courseCode, courseName].filter(Boolean).join(' — ') || `Ed Course ${courseId}`

  await saveEdApiToken(deps.userDataPath, region, courseId, token, deps.secretStorage)

  const folderPath = join(collectionPath, 'ed-discussion', courseId)
  const previousState = await readSyncState(folderPath)
  const previousThreads = previousState?.threads ?? {}

  onProgress({ stage: 'fetching', message: `Listing threads for ${courseTitle}…` })
  const listedThreads: EdThread[] = []
  let offset = 0
  while (true) {
    const page = await edApiGet<EdThreadsListResponse>(
      fetchImpl,
      baseUrl,
      `/courses/${courseId}/threads?limit=${THREAD_PAGE_LIMIT}&offset=${offset}&sort=new`,
      token
    )
    const batch = page.threads ?? []
    listedThreads.push(...batch)
    onProgress({ stage: 'fetching', message: `Found ${listedThreads.length} threads…`, fetched: listedThreads.length })
    if (batch.length < THREAD_PAGE_LIMIT) break
    offset += THREAD_PAGE_LIMIT
  }

  const nextThreads: Record<string, CachedThreadRecord> = {}
  let addedThreads = 0
  let updatedThreads = 0

  // Pre-filter: only inspect threads that are marked answered
  const candidates = listedThreads.filter(item => Boolean(item.is_answered))

  for (let i = 0; i < candidates.length; i += 1) {
    const summary = candidates[i]
    const idKey = String(summary.id)
    const updatedAt = summary.updated_at || summary.created_at || ''
    const cached = previousThreads[idKey]

    if (cached && cached.updatedAt === updatedAt && updatedAt) {
      nextThreads[idKey] = cached
      continue
    }

    onProgress({
      stage: 'fetching',
      message: `Fetching answered Q&A (${i + 1}/${candidates.length})…`,
      fetched: i + 1,
      total: candidates.length
    })

    const detail = await edApiGet<EdThreadDetailResponse>(fetchImpl, baseUrl, `/threads/${summary.id}`, token)
    const fullThread = detail.thread
    if (!fullThread || !isAnsweredThread(fullThread)) {
      continue
    }

    const category = threadCategoryLabel(fullThread)
    const markdown = formatEdThreadMarkdown(fullThread, courseId, region)
    nextThreads[idKey] = {
      id: fullThread.id,
      number: fullThread.number,
      title: fullThread.title,
      category,
      updatedAt: fullThread.updated_at || fullThread.created_at || updatedAt,
      markdown
    }

    if (cached) {
      updatedThreads += 1
    } else {
      addedThreads += 1
    }
  }

  const totalThreads = Object.keys(nextThreads).length
  if (totalThreads === 0) {
    throw new Error('No answered Q&A threads were found in this course.')
  }

  onProgress({ stage: 'writing', message: `Writing ${totalThreads} answered Q&A threads…` })
  await mkdir(folderPath, { recursive: true })

  const mdFiles = buildEdMarkdownFiles(Object.values(nextThreads), courseTitle)
  const existingEntries = await readdir(folderPath)
  for (const entry of existingEntries) {
    if (entry.endsWith('.md') && !mdFiles.has(entry)) {
      await rm(join(folderPath, entry), { force: true })
    }
  }
  for (const [filename, content] of mdFiles.entries()) {
    await writeFile(join(folderPath, filename), content, 'utf8')
  }

  const lastSyncedAt = new Date().toISOString()
  const nextState: EdSyncState = {
    version: 1,
    courseId,
    region,
    courseTitle,
    courseCode,
    lastSyncedAt,
    threads: nextThreads
  }
  await writeFile(join(folderPath, SYNC_STATE_FILE), JSON.stringify(nextState, null, 2), 'utf8')

  onProgress({ stage: 'complete', message: `Synced ${totalThreads} resolved Q&A threads.` })

  return {
    folderPath,
    courseId,
    region,
    courseTitle,
    courseCode,
    totalThreads,
    addedThreads,
    updatedThreads,
    fileCount: mdFiles.size,
    lastSyncedAt
  }
}
