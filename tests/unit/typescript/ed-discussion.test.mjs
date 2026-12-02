import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { requireTranspiledTs } from './ts-module-loader.mjs'

const { parseEdCourseInput } = requireTranspiledTs('src/shared/ed-discussion.ts')
const {
  edXmlToMarkdown,
  isAnsweredThread,
  formatEdThreadMarkdown
} = requireTranspiledTs('src/main/ed/ed-content.ts')
const { syncEdDiscussion, getEdSyncInfo } = requireTranspiledTs('src/main/ed/ed-service.ts')

test('parseEdCourseInput handles full URLs, regional subdomains, and numeric IDs', () => {
  assert.deepEqual(parseEdCourseInput('https://edstem.org/us/courses/62622/discussion/'), {
    courseId: '62622',
    region: 'us'
  })
  assert.deepEqual(parseEdCourseInput('https://au.edstem.org/courses/12345/discussion/999'), {
    courseId: '12345',
    region: 'au'
  })
  assert.deepEqual(parseEdCourseInput('62622'), {
    courseId: '62622',
    region: 'us'
  })
  assert.throws(() => parseEdCourseInput('not-a-course'), /Could not find a course ID/)
})

test('edXmlToMarkdown converts Ed XML paragraphs, code blocks, lists, and math', () => {
  const xml = '<document version="2.0"><paragraph>How does <bold>B+ tree</bold> splitting work?</paragraph><code-block language="sql">SELECT * FROM t;</code-block><list style="bullet"><list-item><paragraph>Leaf split</paragraph></list-item><list-item><paragraph>Internal split</paragraph></list-item></list><paragraph>Cost is <math>O(\\log n)</math>.</paragraph></document>'
  const md = edXmlToMarkdown(xml)
  assert.match(md, /How does \*\*B\+ tree\*\* splitting work\?/)
  assert.match(md, /```sql\nSELECT \* FROM t;\n```/)
  assert.match(md, /- Leaf split/)
  assert.match(md, /\$O\(\\log n\)\$/)
})

test('isAnsweredThread includes any answered thread regardless of endorsement', () => {
  assert.equal(isAnsweredThread({ id: 1, number: 1, title: 'A', is_answered: false, endorsed_answer_count: 1 }), false)
  assert.equal(isAnsweredThread({ id: 2, number: 2, title: 'B', is_answered: true, endorsed_answer_count: 0, answers: [{ id: 10, is_endorsed: false }] }), true)
  assert.equal(isAnsweredThread({ id: 3, number: 3, title: 'C', is_answered: true, endorsed_answer_count: 1, answers: [{ id: 11, is_endorsed: true }] }), true)
})

test('formatEdThreadMarkdown emits tokensmith:chunk markers and puts endorsed answers first', () => {
  const md = formatEdThreadMarkdown({
    id: 501,
    number: 42,
    title: 'Project 2 Deadlock',
    category: 'Projects',
    is_answered: true,
    endorsed_answer_count: 1,
    content: '<document><paragraph>Why does lock_upgrade deadlock?</paragraph></document>',
    answers: [
      { id: 1, is_endorsed: false, content: '<document><paragraph>Student follow-up answer</paragraph></document>', user: { course_role: 'student' } },
      { id: 2, is_endorsed: true, content: '<document><paragraph>Because two readers wait on each other.</paragraph></document>', user: { course_role: 'ta' } }
    ]
  }, '62622', 'us')

  assert.match(md, /^<!-- tokensmith:chunk id="ed-501" section="#42: Project 2 Deadlock" kind="qa" -->/)
  assert.match(md, /Because two readers wait on each other\./)
  assert.match(md, /Student follow-up answer/)
  assert.ok(md.indexOf('Because two readers wait on each other.') < md.indexOf('Student follow-up answer'))
})

test('syncEdDiscussion fetches all answered threads and supports incremental re-sync', async () => {
  const root = mkdtempSync(join(tmpdir(), 'tokensmith-ed-test-'))
  const collectionPath = join(root, 'collection')
  const userDataPath = join(root, 'userdata')
  const detailCalls = []

  const threadsById = {
    101: {
      id: 101,
      number: 1,
      title: 'Resolved & Endorsed Q',
      category: 'Homework',
      is_answered: true,
      endorsed_answer_count: 1,
      updated_at: '2026-10-01T10:00:00Z',
      content: '<document><paragraph>What is 2PL?</paragraph></document>',
      answers: [{ id: 1001, is_endorsed: true, content: '<document><paragraph>Two-phase locking.</paragraph></document>', user: { course_role: 'instructor' } }]
    },
    102: {
      id: 102,
      number: 2,
      title: 'Unendorsed Q',
      category: 'Homework',
      is_answered: true,
      endorsed_answer_count: 0,
      updated_at: '2026-10-01T11:00:00Z',
      content: '<document><paragraph>Any thoughts?</paragraph></document>',
      answers: [{ id: 1002, is_endorsed: false, content: '<document><paragraph>Maybe</paragraph></document>' }]
    }
  }

  let listThreads = [
    { id: 101, number: 1, title: 'Resolved & Endorsed Q', is_answered: true, endorsed_answer_count: 1, updated_at: '2026-10-01T10:00:00Z' },
    { id: 102, number: 2, title: 'Unendorsed Q', is_answered: true, endorsed_answer_count: 0, updated_at: '2026-10-01T11:00:00Z' },
    { id: 103, number: 3, title: 'Unanswered Q', is_answered: false, endorsed_answer_count: 0, updated_at: '2026-10-01T12:00:00Z' }
  ]

  const mockFetch = async (url, init) => {
    assert.equal(init.headers.Authorization, 'Bearer secret-ed-token')
    assert.equal(init.headers['X-Token'], undefined)
    if (url.endsWith('/api/user')) {
      return new Response(JSON.stringify({
        user: { id: 1, name: 'Student' },
        courses: [{ course: { id: 62622, code: 'CS 6420', name: 'Database Systems' } }]
      }), { status: 200 })
    }
    if (url.endsWith('/api/courses/62622')) {
      return new Response('Forbidden', { status: 403 })
    }
    if (url.includes('/api/courses/62622/threads')) {
      return new Response(JSON.stringify({ threads: listThreads }), { status: 200 })
    }
    const match = url.match(/\/api\/threads\/(\d+)$/)
    if (match) {
      detailCalls.push(Number(match[1]))
      return new Response(JSON.stringify({ thread: threadsById[Number(match[1])] }), { status: 200 })
    }
    return new Response('Not found', { status: 404 })
  }

  try {
    const first = await syncEdDiscussion(
      { collectionId: 'col1', courseInput: 'https://edstem.org/us/courses/62622/discussion/', apiToken: 'secret-ed-token' },
      collectionPath,
      { userDataPath, fetchImpl: mockFetch }
    )

    assert.equal(first.totalThreads, 2)
    assert.equal(first.addedThreads, 2)
    assert.equal(first.courseTitle, 'CS 6420 — Database Systems')
    assert.deepEqual(detailCalls, [101, 102])

    const hwMd = readFileSync(join(first.folderPath, 'EdStem - Homework.md'), 'utf8')
    assert.match(hwMd, /Two-phase locking\./)
    assert.match(hwMd, /Maybe/)

    // Add a new resolved+endorsed thread and re-sync WITHOUT passing apiToken (reuses saved token)
    threadsById[104] = {
      id: 104,
      number: 4,
      title: 'Buffer Pool Policy',
      category: 'Exams',
      is_answered: true,
      endorsed_answer_count: 1,
      updated_at: '2026-10-02T10:00:00Z',
      content: '<document><paragraph>Clock vs LRU?</paragraph></document>',
      answers: [{ id: 1004, is_endorsed: true, content: '<document><paragraph>Clock approximates LRU.</paragraph></document>', user: { course_role: 'ta' } }]
    }
    listThreads = [
      ...listThreads,
      { id: 104, number: 4, title: 'Buffer Pool Policy', is_answered: true, endorsed_answer_count: 1, updated_at: '2026-10-02T10:00:00Z' }
    ]
    detailCalls.length = 0

    const second = await syncEdDiscussion(
      { collectionId: 'col1', courseInput: '62622' },
      collectionPath,
      { userDataPath, fetchImpl: mockFetch }
    )

    assert.equal(second.totalThreads, 3)
    assert.equal(second.addedThreads, 1)
    assert.equal(second.updatedThreads, 0)
    // Threads 101 and 102 were unchanged so only 104 was fetched
    assert.deepEqual(detailCalls, [104])

    const info = await getEdSyncInfo(second.folderPath, { userDataPath })
    assert.equal(info?.threadCount, 3)
    assert.equal(info?.hasSavedToken, true)
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})
