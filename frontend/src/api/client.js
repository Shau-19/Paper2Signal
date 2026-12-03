import axios from 'axios'

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || '/api',
  timeout: 120000,
})

// ── Papers ────────────────────────────────────────────────────────────────────
export const getPapers     = (limit = 100) => api.get(`/papers?limit=${limit}`).then(r => r.data)
export const getPaper      = (id)          => api.get(`/papers/${id}`).then(r => r.data)
export const getPaperBrief = (id)          => api.get(`/papers/${id}/brief`).then(r => r.data)
export const analyzePaper  = (id)          => api.post(`/papers/${id}/analyze`).then(r => r.data)
// export const getAnalyzed   = (limit = 100) => api.get(`/analyzed?limit=${limit}`).then(r => r.data)
export const getAnalyzed   = (limit = 100, recent = false) => api.get(`/analyzed?limit=${limit}&recent=${recent}`).then(r => r.data)
export const getEditions   = ()          => api.get('/editions').then(r => r.data)
export const getEdition    = (day)       => api.get(`/analyzed?day=${day}&limit=500`).then(r => r.data)

// ── Ingest + Async Analyze ────────────────────────────────────────────────────
export const ingestPaper       = (id) => api.post(`/papers/${id}/ingest`).then(r => r.data)
export const analyzeAsync      = (id) => api.post(`/papers/${id}/analyze/async`).then(r => r.data)
export const getJob            = (job_id) => api.get(`/jobs/${job_id}`).then(r => r.data)
export const listJobs          = () => api.get('/jobs').then(r => r.data)

// ── Discovery ─────────────────────────────────────────────────────────────────
export const getHiddenGems  = ()          => api.get('/hidden-gems').then(r => r.data)
export const getThemes      = ()          => api.get('/themes').then(r => r.data)
export const semanticSearch = (q, n = 10) => api.get(`/search?q=${encodeURIComponent(q)}&limit=${n}`).then(r => r.data)
export const getHealth      = ()          => api.get('/health').then(r => r.data)

// ── Chat ──────────────────────────────────────────────────────────────────────
export const globalChat = (message, history = [], n_papers = 5, model_pref = 'auto') =>
  api.post('/chat', { message, history, n_papers, model_pref }).then(r => r.data)

export const deepPaperChat = (id, message, history = [], session_id = null, model_pref = 'auto') =>
  api.post(`/papers/${id}/chat/deep`, { message, history, session_id, model_pref }).then(r => r.data)

// ── Streaming chat (Server-Sent Events over POST) ─────────────────────────────
// axios can't read a response body incrementally in the browser, so streaming
// uses fetch + ReadableStream. Each `data: {...}` frame is one event from the
// RAG engine: status | plan | sources | token | replace | done | error.
const BASE_URL = import.meta.env.VITE_API_URL || '/api'

async function streamSSE(path, body, onEvent, signal) {
  const res = await fetch(`${BASE_URL}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`)
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    let sep
    while ((sep = buffer.indexOf('\n\n')) >= 0) {
      const frame = buffer.slice(0, sep)
      buffer = buffer.slice(sep + 2)
      for (const line of frame.split('\n')) {
        if (line.startsWith('data:')) onEvent(JSON.parse(line.slice(5).trim()))
      }
    }
  }
}

export const streamGlobalChat = ({ message, history, sessionId, modelPref, nPapers = 5 }, onEvent, signal) =>
  streamSSE('/chat/stream',
    { message, history, session_id: sessionId, model_pref: modelPref, n_papers: nPapers }, onEvent, signal)

export const streamDeepChat = (paperId, { message, history, sessionId, modelPref }, onEvent, signal) =>
  streamSSE(`/papers/${paperId}/chat/deep/stream`,
    { message, history, session_id: sessionId, model_pref: modelPref }, onEvent, signal)

// Human-readable progress for status events
export const STAGE_LABELS = {
  planning:       'Planning the search…',
  retrieving:     'Searching…',
  generating:     'Writing…',
  repairing_code: 'Fixing a syntax error in the code…',
}

// ── PDF Index ─────────────────────────────────────────────────────────────────
export const buildPaperIndex = (id) =>
  api.post(`/papers/${id}/index`, {}, { timeout: 300000 }).then(r => r.data)

export const getPaperSession = (id) =>
  api.get(`/papers/${id}/session`).then(r => r.data)

// ── Sessions ──────────────────────────────────────────────────────────────────
export const getSessions = ()    => api.get('/sessions').then(r => r.data)
export const getSession  = (id)  => api.get(`/sessions/${id}`).then(r => r.data)

// ── Activity log (no accounts yet; one local feed) ───────────────────────────
export const getActivity   = ()     => api.get('/activity').then(r => r.data)

// ── Paper map: every paper as a 3D point (PCA of its embedding) + verdict ────
export const getPaperMap   = ()     => api.get('/map').then(r => r.data)

export default api