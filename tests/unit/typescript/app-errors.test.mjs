import assert from 'node:assert/strict'
import test from 'node:test'
import { requireTranspiledTs } from './ts-module-loader.mjs'
const { appError, readAppFailure, errorMessage, saveFailure, errorCatalog } = requireTranspiledTs('src/shared/app-errors.ts')

test('stable error payloads survive Electron serialization and saved-state round trips', () => {
 for (const code of Object.keys(errorCatalog)) {
  const error = appError(code, { modelId: 'chat', operation: 'generation' })
  const ipc = new Error(`Error invoking remote method 'engine:chat': Error: ${error.message}`)
  const persisted = JSON.parse(JSON.stringify({error: ipc.message}))
  assert.deepEqual(readAppFailure(persisted.error), {code, modelId:'chat', operation:'generation'})
  assert.equal(errorMessage(ipc), errorCatalog[code].title)
 }
})
test('unknown and malformed payloads cannot supply recovery actions', () => {
 for (const message of ['TOKENSMITH_ERROR:{}', 'TOKENSMITH_ERROR:{', 'TOKENSMITH_ERROR:{"code":"__proto__"}', 'Normal error']) assert.equal(readAppFailure(message), undefined)
 const value = readAppFailure('TOKENSMITH_ERROR:{"code":"TS-CLOUD-001","apiKey":"secret","actions":["erase"]}')
 assert.deepEqual(value, {code:'TS-CLOUD-001'})
})
test('disk-full and other save failures remain distinct', () => {
 assert.equal(saveFailure(Object.assign(new Error('disk full'),{code:'ENOSPC'})).code,'TS-APP-003')
 assert.equal(saveFailure(new Error('permission denied')).code,'TS-APP-004')
 assert.equal(saveFailure(appError('TS-APP-003')).code,'TS-APP-003')
})

const { classifyFailure, retryTime } = requireTranspiledTs('src/shared/app-errors.ts')
test('legacy failures are recognized in the appropriate operation and structured codes win', () => {
  for (const [context, message, code] of [
    ['file', 'EACCES: permission denied', 'TS-FILE-003'], ['file', 'Choose a document folder, PDF, Markdown, or text file.', 'TS-FILE-001'],
    ['preparation', 'Failed to load document (PDFium: Incorrect password error).', 'TS-FILE-004'],
    ['preparation', 'No readable text was found.', 'TS-FILE-007'], ['preparation', 'The collection has inconsistent embedding dimensions.', 'TS-PREP-004'],
    ['library', 'The collection changed. Resume topic generation with the updated documents.', 'TS-LIB-003'],
    ['library', 'The Python engine stopped.', 'TS-APP-001'], ['practice', 'The Python engine worker script was not found.', 'TS-APP-002'],
    ['cloud-chat', 'fetch failed', 'TS-CLOUD-005'], ['local-chat', 'fetch failed', 'TS-MODEL-001'],
    ['practice', 'Could not read the question response: Expected a boolean answer key.', 'TS-MODEL-006'],
    ['library', 'insecure input too long', 'TS-APP-999']
  ]) assert.equal(classifyFailure(new Error(message), context).code, code)
  assert.equal(classifyFailure(new Error('input too long ' + appError('TS-CLOUD-003').message), 'local-chat').code, 'TS-CLOUD-003')
})

test('Retry-After supports both server formats and excludes past or malformed deadlines', () => {
  const now = Date.UTC(2026, 10, 30)
  for (const header of ['10', new Date(now + 10000).toUTCString()]) assert.equal(retryTime(header, now), now + 10000)
  for (const header of ['', 'later', '0', new Date(now - 5000).toUTCString()]) assert.equal(retryTime(header, now), undefined)
})
