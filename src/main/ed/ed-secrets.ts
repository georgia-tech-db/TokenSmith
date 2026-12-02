import { existsSync, readFileSync } from 'node:fs'
import { mkdir, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import type { EdRegion } from '../../shared/ed-discussion'

export interface SecretStorageBackend {
  isAsyncEncryptionAvailable?: () => Promise<boolean>
  isEncryptionAvailable?: () => boolean
  encryptStringAsync?: (plainText: string) => Promise<Buffer>
  decryptStringAsync?: (cipherText: Buffer) => Promise<string | { result: string }>
  encryptString?: (plainText: string) => Buffer
  decryptString?: (cipherText: Buffer) => string
}

async function encryptSecret(backend: SecretStorageBackend, plainText: string): Promise<Buffer> {
  if (typeof backend.encryptStringAsync === 'function') {
    return backend.encryptStringAsync(plainText)
  }
  if (typeof backend.encryptString === 'function') {
    return backend.encryptString(plainText)
  }
  throw new Error('No encryption method available.')
}

async function decryptSecret(backend: SecretStorageBackend, cipherText: Buffer): Promise<string> {
  if (typeof backend.decryptStringAsync === 'function') {
    const value = await backend.decryptStringAsync(cipherText)
    return typeof value === 'string' ? value : value.result
  }
  if (typeof backend.decryptString === 'function') {
    return backend.decryptString(cipherText)
  }
  throw new Error('No decryption method available.')
}

async function canEncrypt(backend?: SecretStorageBackend): Promise<boolean> {
  if (!backend) return false
  if (typeof backend.isAsyncEncryptionAvailable === 'function') {
    return backend.isAsyncEncryptionAvailable()
  }
  return typeof backend.isEncryptionAvailable === 'function' ? backend.isEncryptionAvailable() : false
}

const memoryTokens = new Map<string, string>()

function tokenKey(region: EdRegion, courseId: string): string {
  return `${region}:${courseId}`
}

function credentialsPath(userDataPath: string): string {
  return join(userDataPath, 'ed-credentials.json')
}

function readEncryptedStore(filePath: string): Record<string, string> {
  if (!existsSync(filePath)) return {}
  try {
    const parsed = JSON.parse(readFileSync(filePath, 'utf8')) as unknown
    return parsed && typeof parsed === 'object' ? (parsed as Record<string, string>) : {}
  } catch {
    return {}
  }
}

export async function saveEdApiToken(
  userDataPath: string,
  region: EdRegion,
  courseId: string,
  token: string,
  backend?: SecretStorageBackend
): Promise<void> {
  const key = tokenKey(region, courseId)
  const trimmed = token.trim()
  if (!trimmed) return
  memoryTokens.set(key, trimmed)

  if (!(await canEncrypt(backend)) || !backend) {
    return
  }

  try {
    const filePath = credentialsPath(userDataPath)
    const store = readEncryptedStore(filePath)
    store[key] = (await encryptSecret(backend, trimmed)).toString('base64')
    await mkdir(dirname(filePath), { recursive: true })
    await writeFile(filePath, JSON.stringify(store, null, 2), { encoding: 'utf8', mode: 0o600 })
  } catch {
    // OS keyring encryption may be unavailable (e.g. headless Linux/WSL); keep in-memory for this session.
  }
}

export async function loadEdApiToken(
  userDataPath: string,
  region: EdRegion,
  courseId: string,
  backend?: SecretStorageBackend
): Promise<string | undefined> {
  const key = tokenKey(region, courseId)
  const inMemory = memoryTokens.get(key)
  if (inMemory) return inMemory

  if (!(await canEncrypt(backend)) || !backend) {
    return undefined
  }

  const store = readEncryptedStore(credentialsPath(userDataPath))
  const encoded = store[key]
  if (!encoded) return undefined
  try {
    const decrypted = (await decryptSecret(backend, Buffer.from(encoded, 'base64'))).trim()
    if (decrypted) {
      memoryTokens.set(key, decrypted)
      return decrypted
    }
  } catch {
    return undefined
  }
  return undefined
}
