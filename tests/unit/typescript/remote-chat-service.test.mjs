import assert from 'node:assert/strict'
import { test } from 'node:test'
import { requireTranspiledTs } from './ts-module-loader.mjs'

const { runRemoteStudyEngine } = requireTranspiledTs(
  'src/main/engine/remote-chat-service.ts'
)

const addedAt = new Date(0).toISOString()
const databaseSource = {
  title: 'Database Systems.pdf',
  locator: 'Page 4',
  excerpt: 'Transactions preserve atomicity and durability.'
}

function geminiChatModel(overrides = {}) {
  return {
    id: 'remote-gemini',
    name: 'Gemini 2.5 Flash',
    engine: 'remote',
    source: 'remote',
    status: 'ready',
    providerId: 'gemini',
    providerName: 'Gemini',
    baseUrl: 'https://generativelanguage.googleapis.com/v1beta/openai/',
    apiKey: 'gemini-key',
    remoteModelName: 'gemini-2.5-flash',
    addedAt,
    ...overrides
  }
}

function remoteStudyRequest(overrides = {}) {
  return {
    prompt: 'What is atomicity?',
    messages: [],
    materials: [],
    retrievedSources: [databaseSource],
    model: geminiChatModel(),
    settings: {},
    applicationSettings: {
      suggestionMode: 'off'
    },
    modelSettings: {
      maxLength: 512,
      temperature: 0.2,
      topP: 0.95
    },
    ...overrides
  }
}

async function withMockFetch(fetchImplementation, callback) {
  const originalFetch = globalThis.fetch
  globalThis.fetch = fetchImplementation

  try {
    return await callback()
  } finally {
    globalThis.fetch = originalFetch
  }
}



test('runRemoteStudyEngine sends Gemini chat through OpenAI-compatible chat completions', async () => {
  let requestedUrl = ''
  let requestBody = null

  await withMockFetch(async (url, options) => {
    requestedUrl = String(url)
    requestBody = JSON.parse(String(options.body))
    assert.equal(options.headers['Content-Type'], 'application/json')
    assert.equal(options.headers.Authorization, 'Bearer gemini-key')

    return {
      ok: true,
      json: async () => ({
        choices: [
          {
            message: {
              content: 'Gemini answer.'
            }
          }
        ]
      })
    }
  }, async () => {
    const response = await runRemoteStudyEngine(remoteStudyRequest({
      model: geminiChatModel({
        remoteModelName: 'models/gemini-2.5-flash'
      }),
      modelSettings: {
        systemMessage: 'Answer from sources.',
        maxLength: 512,
        temperature: 0.2,
        topP: 0.95
      }
    }))

    assert.equal(requestedUrl, 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions')
    assert.equal(requestBody.model, 'gemini-2.5-flash')
    assert.match(requestBody.messages[0].content, /^Answer from sources\./)
    assert.match(requestBody.messages[0].content, /undergraduate understand the current question/)
    assert.match(requestBody.messages.at(-1).content, /Transactions preserve atomicity and durability/)
    assert.equal(requestBody.max_tokens, 512)
    assert.equal(response.engineId, 'tokensmith')
    assert.equal(response.text, 'Gemini answer.')
    assert.deepEqual(response.followUpSuggestions, [])
  })
})

test('runRemoteStudyEngine keeps grounded follow-ups on the selected cloud model without local inference', async () => {
  const requestBodies = []

  await withMockFetch(async (url, options) => {
    assert.match(String(url), /^https:\/\/generativelanguage\.googleapis\.com\//)
    const body = JSON.parse(String(options.body))
    requestBodies.push(body)

    return {
      ok: true,
      json: async () => ({
        choices: [
          {
            message: {
              content:
                requestBodies.length === 1
                  ? 'Atomicity makes a transaction all-or-nothing, so rollback matters when part of a transaction fails.'
                  : '1. How does durability differ from atomicity?\n2. Why does rollback matter for atomicity?\n3. Which ACID property covers isolation?'
            }
          }
        ]
      })
    }
  }, async () => {
    const response = await runRemoteStudyEngine(remoteStudyRequest({
      applicationSettings: {
        suggestionMode: 'on',
        followUpSuggestionCount: 2
      },
      modelSettings: {
        maxLength: 512,
        temperature: 0.2,
        topP: 0.95,
        suggestedFollowUpPrompt: 'Suggest follow-up questions.'
      }
    }))

    assert.equal(requestBodies.length, 2)
    assert.equal(requestBodies[1].messages.length, 1)
    assert.match(requestBodies[1].messages.at(-1).content, /Current question:\nWhat is atomicity\?/)
    assert.match(requestBodies[1].messages.at(-1).content, /Latest answer:\nAtomicity makes a transaction all-or-nothing/)
    assert.match(requestBodies[1].messages.at(-1).content, /Generate 2 suggested follow-up questions\.\nSuggest follow-up questions\./)
    assert.match(requestBodies[1].messages.at(-1).content, /Transactions preserve atomicity and durability/)
    assert.equal(requestBodies[1].model, requestBodies[0].model)
    assert.deepEqual(response.followUpSuggestions, [
      'How does durability differ from atomicity?',
      'Why does rollback matter for atomicity?'
    ])
  })
})

test('runRemoteStudyEngine keeps a short model list without inventing extra questions', async () => {
  const requestBodies = []

  await withMockFetch(async (_url, options) => {
    const body = JSON.parse(String(options.body))
    requestBodies.push(body)

    return {
      ok: true,
      json: async () => ({
        choices: [
          {
            message: {
              content:
                requestBodies.length === 1
                  ? 'No. 2Q uses FIFO and LRU queues to balance recency and frequency for scans.'
                  : [
                      'How does 2Q balance recency and frequency?'
                    ].join('\n')
            }
          }
        ]
      })
    }
  }, async () => {
    const response = await runRemoteStudyEngine(remoteStudyRequest({
      prompt: "Isn't contention also a problem in 2Q?",
      applicationSettings: {
        suggestionMode: 'on',
        followUpSuggestionCount: 4
      },
      modelSettings: {
        maxLength: 512,
        temperature: 0.2,
        topP: 0.95
      }
    }))

    assert.equal(requestBodies.length, 2)
    assert.deepEqual(response.followUpSuggestions, [
      'How does 2Q balance recency and frequency?'
    ])
  })
})

test('runRemoteStudyEngine accepts an empty suggestion list without replacing it or the answer', async () => {
  let calls = 0
  await withMockFetch(async () => ({
    ok: true,
    json: async () => ({ choices: [{ message: { content: ++calls === 1
      ? 'Atomicity makes a transaction all-or-nothing.' : '[]' } }] })
  }), async () => {
    const response = await runRemoteStudyEngine(remoteStudyRequest({
      applicationSettings: { suggestionMode: 'on', followUpSuggestionCount: 4 }
    }))
    assert.equal(calls, 2)
    assert.equal(response.text, 'Atomicity makes a transaction all-or-nothing.')
    assert.deepEqual(response.followUpSuggestions, [])
    assert.equal(response.followUpError, undefined)
  })
})

test('runRemoteStudyEngine uses the study-oriented default follow-up prompt', async () => {
  const requestBodies = []

  await withMockFetch(async (_url, options) => {
    const body = JSON.parse(String(options.body))
    requestBodies.push(body)

    return {
      ok: true,
      json: async () => ({
        choices: [
          {
            message: {
              content:
                requestBodies.length === 1
                  ? 'The chapter covers physical storage media such as magnetic disks and flash storage, storage reliability, and how storage choices affect system design.'
                  : 'What are the main categories of storage media?\nHow do magnetic disks and flash storage compare?\nWhy does storage reliability matter?\nHow do storage choices affect system design?'
            }
          }
        ]
      })
    }
  }, async () => {
    const response = await runRemoteStudyEngine(remoteStudyRequest({
      prompt: 'What are the key ideas in this chapter?',
      retrievedSources: [
        {
          title: 'Chapter 12',
          locator: 'Page 1',
          excerpt: 'The chapter discusses physical storage media.'
        }
      ],
      applicationSettings: {
        suggestionMode: 'on',
        followUpSuggestionCount: 4
      },
      modelSettings: {
        maxLength: 512,
        temperature: 0.2,
        topP: 0.95
      }
    }))

    assert.equal(requestBodies.length, 2)
    const followUpPrompt = requestBodies[1].messages.at(-1).content
    assert.match(followUpPrompt, /Suggest up to 4 short next questions an undergraduate student/i)
    assert.match(followUpPrompt, /after the latest answer/i)
    assert.match(followUpPrompt, /small example, an implementation detail, or a limitation/i)
    assert.doesNotMatch(followUpPrompt, /very short factual/i)
    assert.doesNotMatch(followUpPrompt, /cannot be found/i)
    assert.doesNotMatch(followUpPrompt, /\{count\}/)
    assert.deepEqual(response.followUpSuggestions, [
      'What are the main categories of storage media?',
      'How do magnetic disks and flash storage compare?',
      'Why does storage reliability matter?',
      'How do storage choices affect system design?'
    ])
  })
})

test('runRemoteStudyEngine surfaces follow-up generation failures without replacing the answer', async () => {
  let requestCount = 0

  await withMockFetch(async () => {
    requestCount += 1
    if (requestCount === 1) {
      return {
        ok: true,
        json: async () => ({
          choices: [
            {
              message: {
                content: 'Atomicity makes a transaction all-or-nothing.'
              }
            }
          ]
        })
      }
    }

    return {
      ok: false,
      status: 500,
      text: async () => 'suggestion model failed'
    }
  }, async () => {
    const response = await runRemoteStudyEngine(remoteStudyRequest({
      applicationSettings: {
        suggestionMode: 'on',
        followUpSuggestionCount: 2
      }
    }))

    assert.equal(response.text, 'Atomicity makes a transaction all-or-nothing.')
    assert.deepEqual(response.followUpSuggestions, undefined)
    assert.match(response.followUpError, /cloud service could not be reached/)
    assert.equal(response.latencyTrace.spans.at(-1).stage, 'Follow-up suggestions')
    assert.equal(response.latencyTrace.spans.at(-1).status, 'error')
  })
})

test('runRemoteStudyEngine identifies the unavailable model without exposing provider response details', async () => {
  await withMockFetch(async () => ({
    ok: false,
    status: 404,
    text: async () => '{"error":{"message":"model not found"}}'
  }), async () => {
    await assert.rejects(
      runRemoteStudyEngine(remoteStudyRequest({
        prompt: 'What is RAID?',
        retrievedSources: [],
        model: geminiChatModel({
          name: 'Gemini 2.0 Flash',
          remoteModelName: 'models/gemini-2.0-flash'
        }),
        modelSettings: {}
      })),
      error => /TS-MODEL-002/.test(error.message) && /gemini-2\.0-flash/.test(error.message) && !error.message.includes('googleapis.com')
    )
  })
})

test('remote study chat plans with the selected model and receives locally computed decimal results', async () => {
  const calls = []
  await withMockFetch(async (_url, options) => {
    const body = JSON.parse(options.body)
    calls.push(body)
    const content = calls.length === 1
      ? JSON.stringify({ decision: 'calculate', steps: [{ label: 'Sum', op: 'add', args: ['0.1', '0.2'] }] })
      : 'The sum is 0.3.'
    return { ok: true, json: async () => ({ choices: [{ finish_reason: 'stop', message: { content } }] }) }
  }, async () => {
    const answer = await runRemoteStudyEngine(remoteStudyRequest({
      prompt: 'What is 0.1 + 0.2?', calculator: true, retrievedSources: []
    }))
    assert.equal(calls.length, 2)
    assert.equal(calls[0].model, calls[1].model)
    assert.match(calls[0].messages[0].content, /identify the numerical quantities/)
    assert.ok(calls[1].messages.some(m => m.content.includes('"result":"0.3"')))
    assert.equal(answer.text, 'The sum is 0.3.')
    assert.ok(answer.latencyTrace.spans.some(span => span.stage === 'Calculator'))
  })
})
