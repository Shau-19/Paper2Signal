// Shared streaming-chat state for global and deep chat.
// SSE events from the RAG engine: status | plan | sources | token | replace | done | error.
import { useRef, useState } from 'react'

export const STAGES = ['planning', 'retrieving', 'generating']
export const STAGE_TEXT = {
  planning: 'Planning the search',
  retrieving: 'Searching',
  generating: 'Writing',
  repairing_code: 'Fixing a syntax error in the code',
}

export function useChatStream(streamFn) {
  const [msgs, setMsgs] = useState([])
  const [busy, setBusy] = useState(false)
  const [sessionId, setSessionId] = useState(null)
  const history = useRef([])
  const abort = useRef(null)

  const patchLast = (fn) => setMsgs(prev => { const n = [...prev]; n[n.length - 1] = fn(n[n.length - 1]); return n })

  const reset = (initial = [], hist = [], sid = null) => {
    abort.current?.abort()
    setMsgs(initial); history.current = hist; setSessionId(sid); setBusy(false)
  }

  const send = async (text, extra = {}) => {
    const msg = text.trim()
    if (!msg || busy) return
    setMsgs(prev => [...prev, { role: 'user', content: msg }, { role: 'ai', content: '', streaming: true, stage: 'planning' }])
    setBusy(true)
    let answer = '', timer = null
    const flush = () => { timer = null; patchLast(m => ({ ...m, content: answer })) }
    const ctrl = new AbortController(); abort.current = ctrl
    try {
      await streamFn({ message: msg, history: history.current.slice(-8), sessionId, ...extra }, (ev) => {
        switch (ev.type) {
          case 'status': patchLast(m => ({ ...m, stage: ev.stage })); break
          case 'plan':
            if (ev.hop === 2) patchLast(m => ({ ...m, plan: { ...(m.plan || {}), hop2: ev.sub_questions } }))
            else patchLast(m => ({ ...m, plan: { intent: ev.intent, strategy: ev.strategy, subs: ev.sub_questions || [], planner: ev.planner } }))
            break
          case 'sources': patchLast(m => ({ ...m, sources: ev.citations, live: ev.live_arxiv })); break
          case 'token': answer += ev.text; if (!timer) timer = setTimeout(flush, 60); break
          case 'replace': answer = ev.answer; flush(); break
          case 'done':
            clearTimeout(timer); answer = ev.answer
            patchLast(m => ({ ...m, content: ev.answer, streaming: false, stage: null, citations: ev.citations, intent: ev.intent,
                              strategy: ev.strategy, mode: ev.mode, timings: ev.timings_ms, live: ev.live_arxiv ?? m.live }))
            if (ev.session_id) setSessionId(ev.session_id)
            break
          case 'error': patchLast(m => ({ ...m, content: ev.message || 'Something went wrong.', streaming: false, stage: null, error: true })); break
          default:
        }
      }, ctrl.signal)
      history.current = [...history.current, { role: 'user', content: msg }, { role: 'assistant', content: answer }]
    } catch (e) {
      clearTimeout(timer)
      if (e.name !== 'AbortError')
        patchLast(m => ({ ...m, content: answer || 'The backend is not reachable. Is the API server running on port 8000?', streaming: false, stage: null, error: !answer }))
    }
    setBusy(false)
  }

  return { msgs, setMsgs, busy, send, reset, sessionId, history }
}

// "first word 1.9 s · total 5.2 s"
export function timingText(t) {
  if (!t?.total_ms) return ''
  const s = (ms) => `${(ms / 1000).toFixed(1)} s`
  return [t.first_token_ms && `first word ${s(t.first_token_ms)}`, `total ${s(t.total_ms)}`].filter(Boolean).join(' · ')
}
