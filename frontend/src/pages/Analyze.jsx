import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { X, ArrowRight, CheckCircle2, AlertTriangle } from 'lucide-react'
import { getPaper, ingestPaper, analyzeAsync, getHealth } from '../api/client'
import { useStore } from '../store/appStore'

const extractId = (v) => v.match(/(\d{4}\.\d{4,5})/)?.[1] || null

export default function AnalyzeOverlay({ open, initialId = '', onClose }) {
  const navigate = useNavigate()
  const { addJob, addNotification } = useStore()
  const { data: health } = useQuery({ queryKey: ['health'], queryFn: getHealth, staleTime: 60_000 })
  const [input, setInput] = useState('')
  const [phase, setPhase] = useState('idle')        // idle | ingesting | queuing | queued | error
  const [msg, setMsg] = useState('')
  const box = useRef(null)

  useEffect(() => {
    // A live-ArXiv source in the research agent opens this with its id filled in
    if (open) setTimeout(() => { if (initialId) setInput(initialId); box.current?.focus() }, 250)
    else setTimeout(() => { setInput(''); setPhase('idle'); setMsg('') }, 300)
  }, [open, initialId])

  const run = async () => {
    const id = extractId(input)
    if (!id) { setPhase('error'); setMsg('That doesn’t look like an ArXiv link or id. Example: 2407.08608'); return }
    let paperId = id, title = id
    try {
      try { const p = await getPaper(id); paperId = p.id; title = p.title }
      catch (e) {
        if (e.response?.status !== 404) throw e
        setPhase('ingesting'); setMsg('Not in the catalogue yet: fetching it from ArXiv…')
        const ing = await ingestPaper(id); paperId = ing.paper_id; title = ing.title
      }
      setPhase('queuing'); setMsg('Queuing the four-agent pipeline…')
      const job = await analyzeAsync(paperId)
      addJob({ job_id: job.job_id, paper_id: paperId, title })
      addNotification({ type: 'job_started', title, paper_id: paperId, job_id: job.job_id, message: 'Analysis queued. You’ll get a notification when it finishes.' })
      setPhase('queued'); setMsg(title)
    } catch (e) {
      setPhase('error'); setMsg(e.response?.data?.detail || 'Couldn’t reach the backend. Is the API running on port 8000?')
    }
  }

  const busy = phase === 'ingesting' || phase === 'queuing'
  return (
    <>
      <div className={`scrim${open ? ' open' : ''}`} onClick={busy ? undefined : onClose} />
      <div className={`modal${open ? ' open' : ''}`} role="dialog" aria-modal="true" aria-labelledby="analyze-title" aria-hidden={!open}>
        <div className="spread" style={{ marginBottom: 14 }}>
          <span className="kicker">Analyze a paper</span>
          <button className="btn btn-icon sm" onClick={onClose} aria-label="Close"><X size={16} /></button>
        </div>
        <h2 id="analyze-title" className="poster" style={{ fontSize: 'clamp(2.2rem, 5vw, 3.2rem)', marginBottom: 12 }}>Score it for <span className="accent">production</span></h2>

        {phase === 'queued' ? (
          <div className="stack" style={{ gap: 14 }}>
            <div className="banner"><CheckCircle2 size={18} className="v-adopt" /><span>Queued: <b>{msg}</b></span></div>
            <div className="row"><button className="btn btn-primary" onClick={() => { onClose(); navigate('/app/jobs') }}>Watch progress <ArrowRight size={16} /></button>
              <button className="btn btn-ghost" onClick={() => { setPhase('idle'); setInput(''); setMsg('') }}>Analyze another</button></div>
          </div>
        ) : (
          <form className="stack" style={{ gap: 12 }} onSubmit={e => { e.preventDefault(); run() }}>
            <label htmlFor="arxiv-in" className="muted" style={{ fontSize: 'var(--t-sm)' }}>ArXiv link or id</label>
            <div className="row">
              <input id="arxiv-in" ref={box} className="input num" value={input} onChange={e => { setInput(e.target.value); if (phase === 'error') setPhase('idle') }}
                     placeholder="https://arxiv.org/abs/2407.08608" disabled={busy} />
              <button className="btn btn-primary" type="submit" disabled={busy || !input.trim()}>{busy ? <span className="spinner" /> : 'Analyze'}</button>
            </div>
            {phase === 'error' && <div className="banner err"><AlertTriangle size={16} /> {msg}</div>}
            {busy && <p className="muted" role="status">{msg}</p>}
          </form>
        )}

        <div className="stack" style={{ gap: 8, marginTop: 22 }}>
          <span className="kicker">The pipeline (LangGraph)</span>
          {(health?.agents || []).map((a, i) => (
            <div key={a.id} className="row card" style={{ padding: '10px 14px', gap: 12 }}>
              <span className="num accent" style={{ fontWeight: 600 }}>{i + 1}</span>
              <div style={{ flex: 1, minWidth: 0 }}>
                <b style={{ fontSize: 'var(--t-sm)' }}>{a.name}</b> <span className="muted" style={{ fontSize: 'var(--t-sm)' }}>· {a.does}</span>
              </div>
              <span className="tag">{a.model.split('/').pop()}</span>
            </div>
          ))}
        </div>
      </div>
    </>
  )
}
