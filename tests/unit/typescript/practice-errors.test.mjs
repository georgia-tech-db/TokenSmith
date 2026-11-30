import assert from 'node:assert/strict'
import test from 'node:test'
import { requireTranspiledTs } from './ts-module-loader.mjs'
const { practiceGenerationTimeoutMessage } = requireTranspiledTs('src/shared/practice-errors.ts')
const local = { name: 'Ollama gemma4:26b', engine: 'ollama' }

test('native and IPC-serialized timeouts identify the model and explain recovery', () => {
  for (const reason of [new DOMException('Request expired', 'TimeoutError'),
    new Error('The operation was aborted due to timeout'),
    new Error("Error invoking remote method 'engine:chat': TimeoutError: The operation was aborted due to timeout"),
    "Error invoking remote method 'engine:chat': Error: The operation was aborted due to timeout"]) {
    const message = practiceGenerationTimeoutMessage(reason, local)
    assert.match(message, /^Ollama gemma4:26b took too long to generate a question/)
    assert.match(message, /do not need to upload/)
    assert.match(message, /Retry question/)
    assert.match(message, /restart Ollama/)
    assert.match(message, /new practice session/)
    assert.doesNotMatch(message, /engine:chat|TimeoutError/)
  }
})

test('cloud timeout advice does not ask users to install or restart Ollama', () => {
  const message = practiceGenerationTimeoutMessage(new DOMException('', 'TimeoutError'), { name: 'Cloud chat', engine: 'remote' })
  assert.match(message, /^Cloud chat took too long/)
  assert.match(message, /Check your connection/)
  assert.doesNotMatch(message, /Ollama|local model/)
})

test('cancellation, credentials, missing passages, and invalid model replies retain their original errors', () => {
  for (const reason of [new DOMException('This operation was aborted', 'AbortError'),
    new Error('Cloud request failed with HTTP 401: Invalid API key'),
    new Error('No supporting passages were found.'), new Error('Could not read the question response.'),
    new Error('Invalid setting: timeout'), 'Library unavailable']) {
    assert.equal(practiceGenerationTimeoutMessage(reason, local), undefined)
  }
})
