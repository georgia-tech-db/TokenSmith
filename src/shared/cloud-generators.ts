import type { LocalModel } from './app-state'
import type { RemoteProviderId } from './model-providers'

export interface CloudConnection {
  id: string
  providerId: RemoteProviderId
  baseUrl: string
  remembered: boolean
  connected: boolean
}

export interface CloudConnectionInput {
  requestId?: string
  providerId: RemoteProviderId
  connectionId?: string
  baseUrl?: string
  apiKey?: string
  role?: 'generator' | 'embedder'
}

export interface CloudGeneratorInput extends CloudConnectionInput {
  modelName: string
  modelId?: string
  remember: boolean
}

export type CloudErrorCode = 'credentials' | 'access' | 'quota' | 'rate_limit' | 'network' | 'model' | 'storage' | 'configuration'
export const cloudSetupCodes = {
  credentials: 'TS-CLOUD-001', access: 'TS-CLOUD-002', quota: 'TS-CLOUD-003', rate_limit: 'TS-CLOUD-004',
  network: 'TS-CLOUD-005', storage: 'TS-CLOUD-006', configuration: 'TS-CLOUD-007', model: 'TS-MODEL-008'
} as const satisfies Record<CloudErrorCode, import('./app-errors').AppErrorCode>
export interface CloudSetupError { code: CloudErrorCode; message: string; failure?: import('./app-errors').AppFailure }
export type CloudResult<T> = { ok: true; value: T } | { ok: false; error: CloudSetupError }
export interface CloudConnectionStatus {
  connections: CloudConnection[]
  secureStorageAvailable: boolean
}

export interface ForgottenCloudConnections {
  connectionIds: string[]
}

// Keep disconnected generators selectable for repair, without changing embedder eligibility.
export function isCloudGenerator(model: LocalModel): boolean {
  return model.engine === 'remote' && (model.role === 'generator' || model.role === undefined)
}

export function isCloudConnectionModel(model: LocalModel): boolean {
  return model.engine === 'remote' && Boolean(model.connectionId)
}

export function normalizedEndpoint(baseUrl?: string): string | undefined {
  return baseUrl?.trim().replace(/\/+$/, '')
}

export function sameCloudConnection(left: { providerId?: string; baseUrl?: string }, right: { providerId?: string; baseUrl?: string }): boolean {
  return Boolean(left.providerId && left.baseUrl) && left.providerId === right.providerId &&
    normalizedEndpoint(left.baseUrl) === normalizedEndpoint(right.baseUrl)
}

/**
 * A fixed provider owns one credential. Older saved models may still point to
 * separate per-model connections, so attach them to the connection the user
 * has just verified. Custom providers remain separate for each endpoint.
 */
export function attachCloudProviderConnection(models: LocalModel[], connection: LocalModel): LocalModel[] {
  if (!isCloudConnectionModel(connection)) return models
  const endpoint = normalizedEndpoint(connection.baseUrl)
  return models.map(model =>
    model.engine === 'remote' && sameCloudConnection(model, connection)
      ? {
          ...model,
          apiKey: undefined,
          baseUrl: endpoint,
          connectionId: connection.connectionId,
          cloudCredentialStatus: 'connected' as const,
          status: 'ready' as const
        }
      : model
  )
}

export function mergeCloudConnectionModel(models: LocalModel[], incoming: LocalModel): LocalModel[] {
  if (!isCloudConnectionModel(incoming)) return models
  if (models.some(model => model.id === incoming.id && model.engine !== 'remote')) return models
  const existing = models.find(model => model.engine === 'remote' && (
    model.id === incoming.id || (model.connectionId === incoming.connectionId &&
      normalizedEndpoint(model.baseUrl) === normalizedEndpoint(incoming.baseUrl) &&
      model.remoteModelName === incoming.remoteModelName && (model.role ?? 'generator') === (incoming.role ?? 'generator'))
  ))
  const added = { ...incoming, id: existing?.id ?? incoming.id }
  return [added, ...models.filter(model => model.id !== added.id).map(model =>
    isCloudConnectionModel(model) && model.connectionId === added.connectionId
      ? { ...model, cloudCredentialStatus: 'connected' as const, status: 'ready' as const }
      : model
  )]
}

export function disconnectCloudConnectionModels(models: LocalModel[], connectionIds: string[]): LocalModel[] {
  const disconnected = new Set(connectionIds)
  return models.map(model => model.connectionId && disconnected.has(model.connectionId)
    ? { ...model, cloudCredentialStatus: 'reconnect' as const, status: 'needsRuntime' as const }
    : model)
}
