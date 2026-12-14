// Regression: the next generated question is prepared while the current one is on screen.
import assert from 'node:assert/strict'
import { createServer } from 'vite'
import { choosePracticeTopic, idlePractice } from './practice-topic-helpers.mjs'
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE || 'playwright')
const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROME_PATH })
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } })
page.setDefaultTimeout(20000)
const server = process.env.PRACTICE_UI_URL ? undefined : await createServer({
  configFile: 'tests/ui/vite.config.mjs', cacheDir: 'node_modules/.vite-practice-prefetch',
  optimizeDeps: { entries: ['tests/ui/practice.html'] }, server: { host: '127.0.0.1', port: 0 }
})
await server?.listen()
const base = process.env.PRACTICE_UI_URL || `http://127.0.0.1:${server.httpServer.address().port}/tests/ui/practice.html`
const practice = page.locator('.practice-frame')
const button = name => practice.getByRole('button', { name, exact: true })
const navigate = name => page.getByRole('navigation', { name: 'Primary navigation' }).getByRole('button', { name, exact: true }).click()
const session = () => page.evaluate(() => window.practiceTest.state().practice.sessions[0])
const calls = kind => page.evaluate(kind => window.practiceTest.calls.filter(c => c.kind === kind).length, kind)
const questions = count => page.waitForFunction(count => window.practiceTest.state().practice.sessions[0].questions.length === count, count)
const trace = () => page.evaluate(() => window.practiceTest.calls.filter(c => ['true_false_question', 'cancel'].includes(c.kind)).map(c => c.kind + (c.request ? ':' + JSON.parse(c.request.prompt).questionNumber : '')))
const generated = count => page.waitForFunction(count => window.practiceTest.calls.filter(c => c.kind === 'true_false_question').length === count, count)
const latestRequest = () => page.evaluate(() => window.practiceTest.calls.findLast(c => c.kind === 'true_false_question').request.requestId)
const release = id => page.evaluate(id => window.practiceTest.releaseQuestion(id), id)
const expectCancelled = id => page.waitForFunction(id => window.practiceTest.calls.some(c => c.kind === 'cancel' && c.id === id), id)
async function open(suffix = '') {
  await page.goto(`${base}?run=${crypto.randomUUID()}&practice${suffix}`)
  await choosePracticeTopic(page); await idlePractice(page)
}
const errors = []; page.on('pageerror', error => errors.push(error.message))
try {
  // The question ahead is requested while the first is unanswered, and nothing about it is saved.
  await open('&many-sources&hold-next')
  await generated(2)
  let saved = await session()
  assert.equal(saved.questions.length, 1)
  assert.equal(saved.questionSourceCursor, 1)
  assert.equal(saved.questionTargetAnswer, undefined)
  assert.equal(await practice.getAttribute('aria-busy'), 'false', 'Answering is not blocked by the question ahead')
  assert.equal(await button('Next question').isDisabled(), true)
  await button('True').click(); await idlePractice(page)
  // Only release request 2. Starting it again on Next would block on the fixture.
  await release(await latestRequest())
  await button('Next question').click()
  await questions(2)
  await idlePractice(page); await generated(3)
  saved = await session()
  assert.equal(saved.currentIndex, 1)
  assert.equal(saved.questionSourceCursor, 2)
  assert.equal(saved.questionTargetAnswer, undefined)
  assert.ok(saved.questions[1].generationMs > 0)
  assert.equal(saved.questions[1].item.origin, 'generated')

  // Next while the question ahead is still being prepared shows the usual Preparing state and makes no extra call.
  await button('False').click(); await idlePractice(page)
  await button('Next question').click()
  await page.waitForFunction(() => document.querySelector('.practice-frame').getAttribute('aria-busy') === 'true')
  assert.equal(await button('Preparing question…').count(), 1)
  assert.equal(await page.locator('.generation-status-label').innerText(), 'Preparing question')
  assert.equal(await calls('true_false_question'), 3)
  await release(await latestRequest())
  await questions(3); await idlePractice(page); await generated(4)

  // Leaving Practice cancels the question ahead. Coming back does not restart it. Next then prepares in view.
  const onLeave = await latestRequest()
  await navigate('Chat')
  await expectCancelled(onLeave)
  await navigate('Practice')
  await page.waitForTimeout(300)
  assert.equal(await calls('true_false_question'), 4)
  await button('True').click(); await idlePractice(page)
  await button('Next question').click()
  await page.waitForFunction(() => document.querySelector('.practice-frame').getAttribute('aria-busy') === 'true')
  await generated(5)
  await release(await latestRequest())
  await questions(4); await idlePractice(page); await generated(6)

  // Match the actual prefetch ID independently of any other cancellation by Chat.
  const onChat = await latestRequest()
  await button('Chat about this question').click()
  await expectCancelled(onChat)
  await navigate('Practice')
  await page.waitForTimeout(300)
  assert.equal(await calls('true_false_question'), 6)

  // Nothing is prepared beyond the final passage.
  await open()
  await generated(2)
  await button('True').click(); await idlePractice(page)
  await button('Next question').click(); await questions(2); await idlePractice(page)
  await page.waitForTimeout(500)
  assert.equal(await calls('true_false_question'), 2, JSON.stringify(await trace()))
  await button('False').click(); await idlePractice(page)
  await button('View results').waitFor()
  assert.equal(await calls('true_false_question'), 2)

  // A failed question ahead is retried in view when asked for, and only that failure is reported.
  await open('&error-next')
  await generated(2)
  await page.waitForTimeout(300)
  assert.equal(await practice.getByRole('alert').count(), 0, 'A failed question ahead is silent')
  await button('True').click(); await idlePractice(page)
  await button('Next question').click()
  await practice.getByRole('alert').waitFor()
  assert.equal(await calls('true_false_question'), 3)
  assert.equal((await session()).questions.length, 1)
  await button('Retry question').click()
  await questions(2); await idlePractice(page)
  assert.equal(await calls('true_false_question'), 4)

  // Reloading while a question is on screen loses the one ahead. Next prepares in view.
  await open('&many-sources')
  await generated(2)
  await page.reload(); await idlePractice(page)
  await page.waitForTimeout(300)
  assert.equal(await calls('true_false_question'), 0, 'An unanswered question does not restart the question ahead after reload')
  await button('True').click(); await idlePractice(page)
  await button('Next question').click(); await questions(2); await idlePractice(page)
  await generated(2)

  // Stop while waiting for the question ahead cancels it. Nothing is saved, no error, Next prepares in view.
  await open('&many-sources&hold-next')
  await generated(2)
  await button('True').click(); await idlePractice(page)
  await button('Next question').click()
  await page.waitForFunction(() => document.querySelector('.practice-frame').getAttribute('aria-busy') === 'true')
  const onStop = await latestRequest()
  await page.locator('.generation-status').getByRole('button', { name: 'Stop', exact: true }).click()
  await idlePractice(page)
  await expectCancelled(onStop)
  assert.equal((await session()).questions.length, 1)
  assert.equal(await practice.getByRole('alert').count(), 0)
  await button('Next question').click(); await generated(3)
  await release(await latestRequest())
  await questions(2); await idlePractice(page); await generated(4)

  // Deleting the session cancels the question ahead.
  await open('&many-sources&hold-next')
  await generated(2)
  page.once('dialog', dialog => dialog.accept())
  const onDelete = await latestRequest()
  await practice.getByRole('button', { name: 'Delete B+ trees', exact: true }).click()
  await practice.getByLabel('Your topic', { exact: true }).waitFor()
  await expectCancelled(onDelete)
  await page.waitForTimeout(300)
  assert.equal(await calls('true_false_question'), 2)

  // Multi-topic sessions: the question ahead follows the same plan, so topics alternate as before.
  await page.goto(`${base}?run=${crypto.randomUUID()}&practice&topic-scope`)
  await practice.getByRole('button', { name: /^Chapter 1 — Indexes/ }).click()
  await practice.getByLabel('Select Tree insertion', { exact: true }).check()
  await practice.getByLabel('Select Hash indexes', { exact: true }).check()
  await practice.getByRole('button', { name: /^Practice (chapter|2 topics)$/ }).click()
  await idlePractice(page); await generated(2)
  const concepts = async () => (await session()).questions.map(q => q.concept?.id)
  await button('True').click(); await idlePractice(page)
  await button('Next question').click(); await questions(2); await idlePractice(page)
  let ids = await concepts()
  assert.notEqual(ids[0], ids[1], 'The question ahead is on the other topic')
  await button('False').click(); await idlePractice(page)
  await button('Next question').click(); await questions(3); await idlePractice(page)
  ids = await concepts()
  assert.equal(ids[2], ids[0], 'Topics keep alternating')
  assert.deepEqual((await session()).questions.map(q => q.item.origin), ['generated', 'generated', 'generated'])
  assert.deepEqual(errors, [])
  console.log('Practice prefetch: prepared ahead while answering, shown without waiting, nothing saved early, Preparing state when still in flight, cancelled on leaving, Chat, Stop or delete, no restart, nothing beyond the final passage, silent failure retried in view, reload, multi-topic alternation.')
} catch (error) {
  console.error('Practice requests:', await trace().catch(() => []))
  console.error((await page.locator('body').innerText()).slice(-1800))
  await page.screenshot({ path: 'practice-prefetch-failure.png' })
  throw error
} finally { await browser.close(); await server?.close() }
