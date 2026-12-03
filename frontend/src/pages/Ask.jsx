// Ask: the research agent. One question runs: planner (split / multi-hop) →
// hybrid search over the whole catalogue (MiniLM + BM25 + RRF, cross-encoder
// rerank) or a score list from the database → live ArXiv when the question is
// about recent work or nothing in the catalogue is close. Answers cite both.
// Sources sit in a rail: catalogue papers carry our verdict; live ArXiv papers
// are unscored and can be sent to the four-agent pipeline with one click.
import { useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import { ArrowUp, Plus, BookOpen, ExternalLink, Search, Library as LibraryIcon, Globe, FileText } from 'lucide-react'
import { getHealth } from '../api/client'
import { useStore } from '../store/appStore'
import Markdown from '../ui/Markdown'
import ModelSelector from '../ui/ModelSelector'
import { StageBar, PlanLine } from '../ui/ChatParts'
import { timingText } from '../ui/useChatStream'
import { Verdict } from '../ui/kit'
import { fmtScore } from '../ui/util'

const STARTERS = [
  { k: 'Find',          qs: ['What hidden gems did the Sentinel find?', 'Overhyped papers in Vision'] },
  { k: 'Compare',       qs: ['Compare LoRA and QLoRA for fine-tuning on one GPU', 'Which recent papers reduce LLM inference cost, and which are production-ready?'] },
  { k: 'Explain',       qs: ['Explain how retrieval-augmented generation is evaluated, citing papers', 'What do the papers say about long-context attention?'] },
  { k: 'What’s new',    qs: ['Latest papers on speculative decoding', 'New work on small vision-language models this week'] },
]

const LIVE_WHY = { recency: 'you asked about recent work', weak_local: 'nothing close in the catalogue' }

const isLive = (c) => c.source === 'arxiv_live'

// One line saying where the answer came from, so the source is never hidden
function Searched({ m, total }) {
  const cites = m.citations || m.sources || []
  const nLive = cites.filter(isLive).length
  const fromDb = m.mode === 'database' || cites.some(c => c.source?.startsWith('db:'))
  if (!m.sources && !m.citations) return null
  return (
    <div className="searched">
      <span><LibraryIcon size={12} style={{ display: 'inline', verticalAlign: -2 }} /> {fromDb ? 'Score database' : `Searched ${total ?? 'all'} papers`}</span>
      {(m.live === 'recency' || m.live === 'weak_local') && (
        <span className="live"><Globe size={12} style={{ display: 'inline', verticalAlign: -2 }} /> + ArXiv live ({LIVE_WHY[m.live]}){nLive ? ` · ${nLive} new` : ''}</span>
      )}
      {m.live === 'unavailable' && <span className="paused">ArXiv paused (rate limit): catalogue only</span>}
      {m.intent && <span className="tag accent">{m.intent}</span>}
      {!m.streaming && timingText(m.timings) && <span style={{ marginLeft: 'auto' }}>{timingText(m.timings)}</span>}
    </div>
  )
}

function SourceCard({ c, onRead, onAnalyze }) {
  const live = isLive(c)
  return (
    <div className="source">
      <div className="spread">
        <span className="kicker">{live ? 'Live ArXiv · unscored' : c.source?.startsWith('db:') ? 'Score list' : 'Catalogue'}</span>
        <span className="num" style={{ fontSize: 'var(--t-xs)' }}>{c.id}</span>
      </div>
      <b className="clamp2" style={{ fontSize: 'var(--t-sm)', lineHeight: 1.35 }}>{c.title}</b>
      {!live && (
        <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
          {c.score != null ? <><span className="num" style={{ fontWeight: 600 }}>{fmtScore(c.score)}</span><Verdict action={c.action} /></>
                           : <Verdict action={null} />}
        </div>
      )}
      <div className="row" style={{ gap: 6, marginTop: 2, flexWrap: 'wrap' }}>
        {live
          ? <button className="btn btn-primary btn-sm" onClick={() => onAnalyze(c.id)} title="Ingest it and run the four-agent pipeline"><Search size={14} /> Analyze</button>
          : <button className="btn btn-ghost btn-sm" onClick={() => onRead(c)}><BookOpen size={14} /> Read &amp; Chat</button>}
        <a className="btn btn-ghost btn-sm" href={c.url || `https://arxiv.org/abs/${c.id}`} target="_blank" rel="noreferrer"><ExternalLink size={14} /> ArXiv</a>
      </div>
    </div>
  )
}

function SourceGroups({ cites, onRead, onAnalyze }) {
  const local = cites.filter(c => !isLive(c)), live = cites.filter(isLive)
  return (
    <>
      {local.length > 0 && (
        <div className="stack" style={{ gap: 8 }}>
          <span className="kicker">From your catalogue · {local.length}</span>
          {local.map(c => <SourceCard key={c.id} c={c} onRead={onRead} onAnalyze={onAnalyze} />)}
        </div>
      )}
      {live.length > 0 && (
        <div className="stack" style={{ gap: 8 }}>
          <span className="kicker v-exp">Live from ArXiv · {live.length}</span>
          <p className="muted" style={{ fontSize: 'var(--t-xs)' }}>Not in your catalogue, so no verdict yet. Analyze adds it and scores it.</p>
          {live.map(c => <SourceCard key={c.id} c={c} onRead={onRead} onAnalyze={onAnalyze} />)}
        </div>
      )}
    </>
  )
}

export default function Ask({ chat, modelPref, setModelPref, onAnalyze }) {
  const navigate = useNavigate()
  const { setActivePaper, addSnippet, activePaper } = useStore()
  const { data: health } = useQuery({ queryKey: ['health'], queryFn: getHealth, staleTime: 60_000 })
  const total = health?.papers_count
  const [input, setInput] = useState('')
  const [sel, setSel] = useState(null)          // index of the answer whose sources the rail shows; null = latest
  const bottom = useRef(null)
  const box = useRef(null)

  useEffect(() => { box.current?.focus() }, [])
  useEffect(() => { bottom.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }) }, [chat.msgs.length])

  const latestWithSources = useMemo(() => {
    for (let i = chat.msgs.length - 1; i >= 0; i--) if (chat.msgs[i].role === 'ai' && (chat.msgs[i].citations || chat.msgs[i].sources)) return i
    return -1
  }, [chat.msgs])
  const shownIdx = sel ?? latestWithSources
  const shownMsg = chat.msgs[shownIdx]
  const railCites = shownMsg ? (shownMsg.citations || shownMsg.sources || []) : []
  const railQuestion = shownIdx > 0 ? chat.msgs[shownIdx - 1]?.content : ''

  const ask = (q) => { if (!q.trim() || chat.busy) return; setSel(null); chat.send(q); setInput('') }
  const read = (c) => { setActivePaper({ id: c.id, title: c.title, overall_score: c.score, action: c.action }); navigate('/app/read') }

  return (
    <div className="ask">
      <section className="ask-main" aria-label="Research agent">
        <header className="ask-head">
          <div style={{ minWidth: 0 }}>
            <div className="kicker">Research agent</div>
            <div className="h3" style={{ fontSize: '1.45rem' }}>Ask</div>
          </div>
          <div className="seg" role="group" aria-label="What to ask">
            <button aria-pressed="true"><LibraryIcon size={14} /> All papers + ArXiv</button>
            <button aria-pressed="false" onClick={() => navigate('/app/read')}
                    title={activePaper ? `Deep chat over the full PDF of “${activePaper.title}”` : 'Pick a paper, then chat over its full PDF'}>
              <FileText size={14} /> One paper
            </button>
          </div>
          <div className="row" style={{ marginLeft: 'auto', gap: 8 }}>
            <ModelSelector value={modelPref} onChange={setModelPref} />
            <button className="btn btn-ghost btn-sm" onClick={() => { setSel(null); chat.reset() }} disabled={!chat.msgs.length}>
              <Plus size={14} /> New chat
            </button>
          </div>
        </header>

        <div className="ask-scroll">
          <div className="ask-col">
            {chat.msgs.length === 0 ? (
              <div className="stack" style={{ gap: 22 }}>
                <h1 className="poster" style={{ fontSize: 'clamp(2.6rem, 5vw, 4rem)' }}>What do you<br /><span className="accent">need to know?</span></h1>
                <p className="lede">
                  I search all <span className="num">{total ?? '…'}</span> papers by meaning and by exact terms, rerank them, and read
                  their production and hype scores. For recent work, or when nothing here is close, I search ArXiv live.
                  Multi-part questions are split into separate searches.
                </p>
                <div className="starters">
                  {STARTERS.map(g => (
                    <div key={g.k} className="tile">
                      <span className="tile-k">{g.k}</span>
                      {g.qs.map(q => <button key={q} className="starter" onClick={() => ask(q)}>{q}</button>)}
                    </div>
                  ))}
                </div>
              </div>
            ) : (
              <div className="thread">
                {chat.msgs.map((m, i) => {
                  if (m.role === 'user') return <div key={i} className="msg-user">{m.content}</div>
                  const cites = m.citations || m.sources || []
                  return (
                    <div key={i} className={`msg-ai${i === shownIdx && cites.length ? ' selected' : ''}`}>
                      <Searched m={m} total={total} />
                      <PlanLine plan={m.plan} />
                      {m.streaming && !m.content && <StageBar stage={m.stage} />}
                      {m.content && <Markdown text={m.content} onSaveCode={(c) => addSnippet({ ...c, source: 'Research agent' })} />}
                      {m.streaming && m.content && <StageBar stage={m.stage === 'generating' ? null : m.stage} />}
                      {!m.streaming && cites.length > 0 && (
                        <>
                          <button className="btn btn-ghost btn-sm src-btn" onClick={() => setSel(i)} aria-pressed={i === shownIdx}>
                            {cites.length} sources{cites.some(isLive) ? ` · ${cites.filter(isLive).length} live from ArXiv` : ''}
                          </button>
                          <div className="inline-sources stack" style={{ gap: 14 }}>
                            <SourceGroups cites={cites} onRead={read} onAnalyze={onAnalyze} />
                          </div>
                        </>
                      )}
                    </div>
                  )
                })}
                <div ref={bottom} />
              </div>
            )}
          </div>
        </div>

        <form className="composer" onSubmit={e => { e.preventDefault(); ask(input) }}>
          <label className="sr-only" htmlFor="ask-q">Your question</label>
          <textarea id="ask-q" ref={box} className="textarea" rows={1} value={input}
            placeholder="Find, compare or explain papers, or ask what’s new on ArXiv…"
            onChange={e => setInput(e.target.value)}
            onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); ask(input) } }} />
          <button className="btn btn-primary" type="submit" disabled={chat.busy || !input.trim()} aria-label="Send" style={{ width: 46, padding: 0, flexShrink: 0 }}>
            {chat.busy ? <span className="spinner" style={{ borderTopColor: 'var(--onAccent)' }} /> : <ArrowUp size={18} />}
          </button>
        </form>
      </section>

      <aside className="ask-rail" aria-label="Sources">
        <div className="panel-head" style={{ padding: '14px 18px', flexDirection: 'column', alignItems: 'flex-start', gap: 4 }}>
          <span className="kicker">Sources</span>
          {railQuestion
            ? <span className="clamp2" style={{ fontSize: 'var(--t-sm)', fontWeight: 600 }}>{railQuestion}</span>
            : <span className="muted" style={{ fontSize: 'var(--t-sm)' }}>The papers behind each answer appear here.</span>}
        </div>
        <div className="ask-rail-body">
          {railCites.length > 0
            ? <SourceGroups cites={railCites} onRead={read} onAnalyze={onAnalyze} />
            : (
              <div className="stack" style={{ gap: 12 }}>
                <div className="source" style={{ cursor: 'default' }}>
                  <span className="kicker">From your catalogue</span>
                  <span style={{ fontSize: 'var(--t-sm)' }}>Scored papers, with verdict and score. Open one in Read &amp; Chat for the full PDF.</span>
                </div>
                <div className="source" style={{ cursor: 'default' }}>
                  <span className="kicker v-exp">Live from ArXiv</span>
                  <span style={{ fontSize: 'var(--t-sm)' }}>New papers found on ArXiv. They have no verdict yet; Analyze sends one through the four agents.</span>
                </div>
              </div>
            )}
        </div>
      </aside>
    </div>
  )
}
