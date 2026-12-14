// Exercise the built Practice UI with synthetic students, a fixed book and a deterministic question provider.
import assert from 'node:assert/strict'
import { mkdtemp, rm } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { _electron as electron } from 'playwright'
import { startDesktopCoverage } from '../helpers/desktop-coverage.mjs'

const model = { id: 'fixture-model', name: 'Practice fixture', engine: 'ollama', role: 'generator',
  ollamaModelName: 'fixture', status: 'ready', addedAt: '2026-01-01' }
const material = { id: 'mathbook/notes', collectionId: 'mathbook', collectionRevision: 'revision-1', collectionTitle: 'Math workbook',
  title: 'Workbook', path: '/fixture/Workbook.md', kind: 'document', status: 'ready', isActive: true, chunkCount: 7 }
const document = { materialId: material.id, collectionId: 'mathbook', documentId: 1, collectionName: 'Math workbook',
  title: 'Workbook.md', path: material.path, chunkCount: 7 }
const scale = 'Map scales'
const perimeter = 'Rectangle perimeters'
const chapter = 'Measurement'
const scaleFeedback = 'Multiply the map length by the scale.'

function scaleItem(length, rate, claim) {
  const distance = length * rate
  return { question: `At ${rate} km per cm, a ${length} cm route represents ${claim} km.`,
    quote: `A ${length} cm route at ${rate} km per cm represents ${distance} km.`, key: distance === claim,
    explanation: `${scaleFeedback} ${length} times ${rate} equals ${distance} km.` }
}
const scaleItems = [scaleItem(3, 4, 7), scaleItem(4, 5, 20), scaleItem(2, 7, 9), scaleItem(5, 3, 15)]
// A differently worded question using the same evidence still earns no extra mastery credit.
scaleItems.push({ ...scaleItems[1], question: 'On a map at 5 km per cm, a road measuring 4 cm has a real length of 20 km.' }, scaleItem(6, 4, 10))
const bank = {
  [perimeter]: [{ question: 'A 3 cm by 5 cm rectangle has a perimeter of 16 cm.', key: true,
    quote: 'A rectangle with sides 3 cm and 5 cm has a perimeter of 16 cm.', explanation: 'Add all four sides.' }],
  [scale]: scaleItems
}
const topics = Object.entries(bank).map(([title, items]) => ({
  id: title, title, area: chapter, aliases: [], objectives: [title], concept: { courseId: 'mathbook', id: title, title },
  sources: items.map((item, index) => ({ ...document, documentTitle: document.title, chunkId: title + '-' + index,
    excerpt: item.quote, context: item.quote, locator: 'Workbook' }))
}))

// The student sees the displayed proposition and, after submission, the displayed feedback.
function student(learnsFromFeedback) {
  let multiply = false
  return {
    answer(statement) {
      const numbers = statement.match(/\d+/g)?.map(Number)
      assert.equal(numbers?.length, 3, statement)
      const [a, b, claim] = numbers
      if (statement.includes('rectangle')) return 2 * (a + b) === claim
      assert.match(statement, /km per cm/)
      return (multiply ? a * b : a + b) === claim
    },
    observe(verdict, explanation) {
      if (learnsFromFeedback && verdict === 'Incorrect' && explanation.includes(scaleFeedback)) multiply = true
    }
  }
}

async function setup(app, page) {
  await page.getByRole('button', { name: 'Add documents', exact: true }).waitFor()
  await page.waitForFunction(async () => Boolean(await window.tokensmith.loadAppState()))
  await app.evaluate(({ ipcMain }, { bank, topics, material, document }) => {
    function handle(channel, fn) { ipcMain.removeHandler(channel); ipcMain.handle(channel, fn) }
    handle('library:list-materials', () => [material])
    handle('library:study-documents', () => [document])
    handle('collections:list', () => [{ id: material.collectionId, name: 'Math workbook', loaded: true }])
    handle('collections:topic-inventory', () => ({ version: 3, complete: true, indexRevision: material.collectionRevision, topics }))
    handle('models:context-metadata', () => ({}))
    handle('engine:chat', (_event, request) => {
      if (request.practiceTask !== 'true_false_question') throw Error('Unexpected model request')
      const source = request.retrievedSources[0]
      const topic = topics.find(t => t.sources.some(s => s.chunkId === source.chunkId))
      const item = bank[topic.title][topic.sources.findIndex(s => s.chunkId === source.chunkId)]
      return { sources: [source], text: JSON.stringify({ question: item.question, correctAnswer: item.key, objective: topic.title,
        criteria: [{ id: 'c1', description: topic.title, evidence: [{ sourceKey: [source.materialId, source.documentId, source.chunkId].join(':'), quote: item.quote }] }],
        assumptions: [], explanation: item.explanation }) }
    })
  }, { bank, topics, material, document })
  await page.evaluate(async ({ model, material, document }) => {
    const state = await window.tokensmith.loadAppState()
    const scope = [{ materialId: material.id, documentId: document.documentId }]
    state.models = [model]; state.selectedModelId = model.id
    Object.assign(state.settings.application, { defaultModelId: model.id, practiceAutoAdvance: false, suggestionMode: 'off', readWhileWaiting: false })
    Object.assign(state, { activeScreen: 'practice', materials: [material], studyScope: scope, practice: { mode: 'practice', draftScope: scope, sessions: [] } })
    await window.tokensmith.saveAppState(state)
  }, { model, material, document })
  await page.reload()
}

async function simulate(learnsFromFeedback) {
  const profile = await mkdtemp(join(tmpdir(), 'tokensmith-student-twin-'))
  let app
  let finishCoverage
  try {
    app = await electron.launch({ executablePath: createRequire(import.meta.url)('electron'), args: [process.cwd(), '--user-data-dir=' + profile] })
    const page = await app.firstWindow()
    finishCoverage = await startDesktopCoverage(app, page)
    page.setDefaultTimeout(10000)
    await setup(app, page)
    const learner = student(learnsFromFeedback)
    const button = name => page.getByRole('button', { name, exact: true })
    const meter = page.locator('.practice-live-mastery').getByRole('meter')
    const score = async () => { await meter.waitFor(); return meter.getAttribute('aria-valuetext') }
    const openChapter = () => page.getByRole('button', { name: /^Measurement.*topics assessed/ }).click()
    const topicScore = title => page.locator('.practice-topic-entry').filter({ has: button(title) }).getByRole('meter').getAttribute('aria-valuetext')
    async function answer(number, item, expectedVerdict) {
      const question = page.getByRole('region', { name: 'Practice question ' + number, exact: true })
      const statement = await question.locator('[data-chat-selectable]').innerText()
      assert.ok(statement.includes(item.question), statement)
      const choice = learner.answer(statement)
      await question.getByRole('button', { name: choice ? 'True' : 'False', exact: true }).click()
      const feedback = question.getByRole('region', { name: 'Practice feedback' })
      const verdict = await feedback.locator('.practice-verdict').innerText()
      assert.equal(verdict, expectedVerdict)
      learner.observe(verdict, await feedback.innerText())
      return score()
    }

    await openChapter()
    assert.equal(await topicScore(scale), 'Not practiced')
    await button(perimeter).click()
    assert.equal(await answer(1, bank[perimeter][0], 'Correct'), '31%')
    await button('Choose topics').click()
    await openChapter()
    assert.equal(await topicScore(scale), 'Not practiced')
    await button(scale).click()
    const trajectory = [await score()]
    const expected = learnsFromFeedback ? ['5%', '10%', '17%', '28%', '28%', '40%'] : ['5%', '1%', '0%', '0%', '0%', '0%']
    for (const [i, item] of scaleItems.entries()) {
      if (i) await button('Next question').click()
      const result = await answer(i + 1, item, learnsFromFeedback && i > 0 ? 'Correct' : 'Incorrect')
      assert.equal(result, expected[i], 'Mastery after scale question ' + (i + 1))
      trajectory.push(result)
      if (i === 1) {
        await page.waitForFunction(async () => (await window.tokensmith.loadAppState()).practice.sessions.some(s => s.topic?.title === 'Map scales' && s.questions[1]?.attempts.length === 1))
        await page.reload()
        assert.equal(await score(), result, 'Saved mastery after reopening Practice')
      }
    }
    await button('View mastery').click()
    const review = page.locator('.practice-review-topics')
    await review.locator('summary').first().click()
    await review.getByText('About this estimate').click()
    await review.getByText(new RegExp('5 independent answers · ' + (learnsFromFeedback ? 4 : 0) + ' correct.*1 repeated')).waitFor()
    await button('Close mastery').click()
    await button('Choose topics').click()
    await openChapter()
    assert.equal(await topicScore(perimeter), '31%', 'Scale practice must preserve perimeter mastery')
    assert.equal(await topicScore(scale), expected.at(-1))
    return trajectory
  } finally {
    try { await finishCoverage?.() } finally {
      try { await app?.close() } finally { await rm(profile, { recursive: true, force: true }) }
    }
  }
}
const adaptive = await simulate(true)
const persistent = await simulate(false)
console.table(adaptive.map((value, i) => ({ observation: i === 0 ? 'Before practice' : i === 5 ? '5 (repeated)' : String(i),
  'Learns from feedback': value, 'Keeps misconception': persistent[i] })))
