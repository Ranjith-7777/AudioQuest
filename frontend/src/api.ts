export type AudioRecord = {
  id: string
  original_filename: string
  extension: string
  media_type: string
  file_size_bytes: number
  sha256: string
  sample_rate: number | null
  channels: number | null
  duration_seconds: number | null
  decoder_backend: string | null
  status: string
  created_at: string
  updated_at: string
}

export type Job = {
  id: string
  audio_id: string | null
  status: string
  progress_percent: number
  message: string | null
  error_message: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
}

export type SearchResult = {
  rank: number
  audio_id: string
  retrieval_score: number
  combined_score: number | null
  reasoning_status: string
  ses_status: string
  description?: string
  tags?: string[]
  available_views?: string[]
  ses: Record<string, unknown>
  explanation: Record<string, unknown>
}

export type SearchResponse = {
  schema_version: string
  status: string
  query: Record<string, unknown>
  retrieval: Record<string, unknown>
  ranking: Record<string, unknown>
  results: SearchResult[]
  provenance: Record<string, unknown>
}

export type Graph = {
  audio_id: string
  duration_seconds: number
  nodes: Array<{
    event_id: string
    event_class: string
    start_seconds: number
    end_seconds: number
    confidence: number
    raw_score?: number
    uncertainty?: Record<string, unknown>
  }>
  presence_state: Record<string, unknown>
}

export type Readiness = {
  models: Array<Record<string, unknown>>
  research_inference_enabled: boolean
  product_inference_enabled: boolean
  calibrated_evidence_available: boolean
  note: string
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init)
  if (!response.ok) {
    const payload = await response.json().catch(() => ({ message: response.statusText }))
    throw new Error(payload.message ?? payload.detail ?? response.statusText)
  }
  return response.status === 204 ? (undefined as T) : response.json()
}

export const api = {
  listAudio: () => request<{ items: AudioRecord[] }>('/api/v1/audio?page=1&page_size=100'),
  readiness: () => request<Readiness>('/api/v1/models/readiness'),
  health: () => request<Record<string, unknown>>('/api/v1/health'),
  upload: (file: File) => {
    const body = new FormData()
    body.append('file', file)
    return request<AudioRecord>('/api/v1/audio', { method: 'POST', body })
  },
  createIndex: (audioId: string) => request<Job>(`/api/v1/audio/${audioId}/index`, { method: 'POST' }),
  runJob: (jobId: string) => request<Job>(`/api/v1/jobs/${jobId}/run`, { method: 'POST' }),
  getJob: (jobId: string) => request<Job>(`/api/v1/jobs/${jobId}`),
  graph: (audioId: string) => request<Graph>(`/api/v1/audio/${audioId}/graph`),
  search: (query: string) => request<SearchResponse>('/api/v1/search', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ query, page: 1, page_size: 50 }) }),
}

export const audioUrl = (audioId: string) => `/api/v1/audio/${audioId}/content`
