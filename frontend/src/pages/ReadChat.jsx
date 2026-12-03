// Read & Chat: the PDF on the left, a deep chat grounded in that paper on the right.
// Citations ([[page:N]]) are chips that move the PDF to that page.
import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { ArrowLeft, ArrowUp, ExternalLink, FileSearch, FileText, Compass } from 'lucide-react'
import { streamDeepChat, buildPaperIndex, getPaperSession } from '../api/client'
import { useStore } from '../store/appStore'
import Markdown from '../ui/Markdown'
import ModelSelector from '../ui/ModelSelector'
import { useChatStream } from '../ui/useChatStream'
import { StageBar, PlanLine, MetaLine } from '../ui/ChatParts'
import { Verdict } from '../ui/kit'
import { fmtScore } from '../ui/util'

const indexRequests = {}   // paper id → in-flight index request (StrictMode runs effects twice)

function IndexingPanel({ paper, onDone, onError }) {
  const [secs, setSecs] = useState(0)
  useEffect(() => {
    let cancelled = false
    const t0 = Date.now()
    const tick = setInterval(() => setSecs(Math.floor((Date.now() - t0) / 1000)), 500)
    indexRequests[paper.id] ??= buildPaperIndex(paper.id).finally(() => { delete indexRequests[paper.id] })
    indexRequests[paper.id]
      .then(d => { if (!cancelled) onDone(d) })
      .catch(e => { if (!cancelled) onError(e.response?.data?.detail || 'Indexing failed') })
    return () => { cancelled = true; clearInterval(tick) }
    // once per paper: a re-render must not start a second index build
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [paper.id])
  return (
    <div className="tile" role="status" aria-live="polite" style={{ margin: '0 18px 12px' }}>
      <div className="row"><span className="spinner" /><b>Indexing the full PDF</b><span className="num muted" style={{ marginLeft: 'auto' }}>{secs} s</span></div>
      <p className="muted" style={{ fontSize: 'var(--t-sm)' }}>
        Downloading from ArXiv, then extracting sections, tables and equations, and embedding every passage for search.
        Usually 10–60 s; a 100-page survey takes about two minutes.
      </p>
    </div>
  )
}

function Divider({ width, setWidth }) {
  const drag = useRef(null)
  useEffect(() => {
    const move = (e) => { if (!drag.current) return; setWidth(Math.min(820, Math.max(340, drag.current.w + (drag.current.x - e.clientX)))) }
    const up = () => { drag.current = null; document.body.style.cursor = '' }
    window.addEventListener('mousemove', move); window.addEventListener('mouseup', up)
    return () => { window.removeEventListener('mousemove', move); window.removeEventListener('mouseup', up) }
  }, [setWidth])
  return (
    <div role="separator" aria-orientation="vertical" aria-label="Resize chat" tabIndex={0} aria-valuenow={width}
      onMouseDown={e => { drag.current = { x: e.clientX, w: width }; document.body.style.cursor = 'col-resize' }}
      onKeyDown={e => { if (e.key === 'ArrowLeft') setWidth(w => Math.min(820, w + 30)); if (e.key === 'ArrowRight') setWidth(w => Math.max(340, w - 30)) }}
      style={{ width: 10, cursor: 'col-resize', background: 'var(--border)', flexShrink: 0, display: 'grid', placeItems: 'center' }}>
      <span style={{ width: 3, height: 40, borderRadius: 3, background: 'var(--muted)' }} />
    </div>
  )
}

// Remount per paper so every piece of state starts fresh for the new paper
export default function ReadChatRoute() {
  const paper = useStore(s => s.activePaper)
  return <ReadChat key={paper?.id || 'none'} paper={paper} />
}

function ReadChat({ paper }) {
  const navigate = useNavigate()
  const addSnippet = useStore(s => s.addSnippet)
  const [info, setInfo] = useState(null)          // /papers/{id}/session
  const [indexing, setIndexing] = useState(false)
  const [indexError, setIndexError] = useState('')
  const [modelPref, setModelPref] = useState('auto')
  const [input, setInput] = useState('')
  const [page, setPage] = useState(null)
  const [width, setWidth] = useState(520)
  const bottom = useRef(null)

  const chat = useChatStream((body, onEvent, signal) => streamDeepChat(paper.id, { ...body, modelPref }, onEvent, signal))
  const indexed = Boolean(info?.indexed && info?.doc_id)

  useEffect(() => {
    if (!paper?.id) return
    getPaperSession(paper.id).then(d => {
      setInfo(d)
      const old = (d.messages || []).filter(m => m.role === 'user' || m.role === 'assistant')
      chat.reset(old.map(m => ({ role: m.role === 'assistant' ? 'ai' : 'user', content: m.content })), old, d.sessions?.[0]?.id || null)
    }).catch(() => setInfo({ indexed: false }))
    // load once per paper (the component remounts per paper)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => { bottom.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }) }, [chat.msgs])

  if (!paper) return (
    <div className="page"><div className="tiles">
      <section className="tile span-2 row-2" style={{ minHeight: 280, justifyContent: 'space-between' }}>
        <span className="kicker">Read &amp; Chat</span>
        <h1 className="poster" style={{ fontSize: 'clamp(2.8rem, 7vw, 5rem)' }}>Pick a<br /><span className="accent">paper</span></h1>
        <p className="muted">Open any paper from Today or Explore to read the PDF and ask questions grounded in it.</p>
      </section>
      <button className="tile t-highlight hoverable span-2" style={{ border: 0, textAlign: 'left' }} onClick={() => navigate('/app')}>
        <span className="tile-k">Today</span><span className="h3">Scored papers</span></button>
      <button className="tile t-navy hoverable span-2" style={{ border: 0, textAlign: 'left' }} onClick={() => navigate('/app/explore')}>
        <span className="tile-k"><Compass size={14} /> Explore</span><span className="h3">All papers</span></button>
    </div></div>
  )

  const pdfUrl = `https://arxiv.org/pdf/${paper.id}${page ? `#page=${page}` : ''}`
  const ask = (q) => { chat.send(q); setInput('') }
  const suggestions = indexed
    ? ['Explain the core method step by step', 'What are the key results and baselines?', 'Show the main equation and its terms', 'Implement the core module in PyTorch']
    : ['What problem does this paper solve?', 'What are the main contributions?', 'Is it production-ready?']

  return (
    <div style={{ height: 'calc(100vh - var(--bar-h))', display: 'flex', overflow: 'hidden' }}>
      {/* PDF */}
      <section style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', background: 'var(--surface)' }} aria-label="Paper PDF">
        <div className="row" style={{ padding: '10px 14px', borderBottom: '1px solid var(--border)', gap: 10 }}>
          <button className="btn btn-icon sm" onClick={() => navigate(-1)} aria-label="Back"><ArrowLeft size={16} /></button>
          <b className="clamp2" style={{ flex: 1, fontSize: 'var(--t-sm)', lineHeight: 1.3 }}>{paper.title}</b>
          {paper.overall_score != null && <span className="num" style={{ fontWeight: 600 }}>{fmtScore(paper.overall_score)}</span>}
          {paper.action && <Verdict action={paper.action} />}
          {page && <span className="tag accent">p.{page}</span>}
          <a className="btn btn-ghost btn-sm" href={`https://arxiv.org/abs/${paper.id}`} target="_blank" rel="noreferrer"><ExternalLink size={14} /> ArXiv</a>
        </div>
        <iframe key={pdfUrl} src={pdfUrl} title={`PDF of ${paper.title}`} style={{ flex: 1, border: 0, background: '#fff' }} />
      </section>

      <Divider width={width} setWidth={setWidth} />

      {/* Chat */}
      <section style={{ width, flexShrink: 0, display: 'flex', flexDirection: 'column', background: 'var(--bg)' }} aria-label="Paper chat">
        <header className="panel-head" style={{ padding: '12px 18px' }}>
          <div style={{ flex: 1, minWidth: 0 }}>
            <div className="h3" style={{ fontSize: '1.3rem' }}>Ask this paper</div>
            <div className="row" style={{ gap: 6, marginTop: 4 }}>
              {indexed
                ? <span className="tag accent"><FileText size={11} style={{ display: 'inline', verticalAlign: -1 }} /> Full PDF · {info.sections} sections · {info.pages} pp</span>
                : <span className="tag">Abstract only</span>}
            </div>
          </div>
          <ModelSelector value={modelPref} onChange={setModelPref} />
        </header>

        <div style={{ flex: 1, overflowY: 'auto', padding: '18px 18px 8px' }}>
          {info && !indexed && !indexing && (
            <div className={`banner ${indexError ? 'err' : 'warn'}`} style={{ marginBottom: 16, alignItems: 'flex-start' }}>
              <FileSearch size={18} style={{ flexShrink: 0, marginTop: 2 }} />
              <div style={{ flex: 1 }}>
                {indexError ? <b>Indexing failed: {indexError}</b> : <b>Answering from the abstract only.</b>}
                <div className="muted" style={{ marginTop: 2 }}>Index the full PDF for section-level answers, tables, equations and code.</div>
              </div>
              <button className="btn btn-primary btn-sm" onClick={() => { setIndexError(''); setIndexing(true) }}>Index full PDF</button>
            </div>
          )}

          {chat.msgs.length === 0 && info && (
            <div className="stack" style={{ gap: 10, marginBottom: 10 }}>
              <span className="kicker">{indexed ? 'Ready' : 'Start here'}</span>
              <p className="muted">{indexed
                ? 'I’ve read the full paper. Answers cite pages; click a page chip to jump the PDF there.'
                : 'Ask about the paper’s idea and claims; for details, index the PDF first.'}</p>
            </div>
          )}

          <div className="thread">
            {chat.msgs.map((m, i) => m.role === 'user'
              ? <div key={i} className="msg-user">{m.content}</div>
              : (
                <div key={i} className="msg-ai">
                  {!m.streaming && (m.intent || m.timings) && <MetaLine m={m} />}
                  <PlanLine plan={m.plan} />
                  {m.streaming && !m.content && <StageBar stage={m.stage} />}
                  {m.content && <Markdown text={m.content} onCitePage={setPage}
                                          onSaveCode={(c) => addSnippet({ ...c, source: paper.title })} />}
                </div>
              ))}
            <div ref={bottom} />
          </div>
        </div>

        {indexing && (
          <IndexingPanel paper={paper}
            onDone={d => { setIndexing(false); setInfo(prev => ({ ...prev, indexed: true, doc_id: d.doc_id, sections: d.sections, pages: d.pages })) }}
            onError={err => { setIndexing(false); setIndexError(err) }} />
        )}

        <div className="suggest">
          {suggestions.map(s => <button key={s} className="chip" onClick={() => ask(s)} disabled={chat.busy}>{s}</button>)}
        </div>
        <form className="composer" onSubmit={e => { e.preventDefault(); ask(input) }}>
          <label className="sr-only" htmlFor="deep-q">Question about this paper</label>
          <textarea id="deep-q" className="textarea" rows={1} value={input}
            placeholder={indexed ? 'Ask about a section, an equation, results, or request code…' : 'Ask about this paper…'}
            onChange={e => setInput(e.target.value)}
            onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); ask(input) } }} />
          <button className="btn btn-primary" type="submit" disabled={chat.busy || !input.trim()} aria-label="Send" style={{ width: 46, padding: 0 }}>
            {chat.busy ? <span className="spinner" style={{ borderTopColor: 'var(--onAccent)' }} /> : <ArrowUp size={18} />}
          </button>
        </form>
      </section>
    </div>
  )
}
