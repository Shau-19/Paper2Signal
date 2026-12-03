// Library: what you've collected and done. Replaces the old account page:
// there are no accounts yet (see README roadmap), so saved papers and code
// snippets live in this browser; chat sessions and activity come from the API.
import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useNavigate } from 'react-router-dom'
import { Bookmark, Code2, MessagesSquare, Activity, Copy, Check, Trash2, BookOpen, ChevronDown } from 'lucide-react'
import { getSessions, getActivity, getPapers, getAnalyzed } from '../api/client'
import { useStore } from '../store/appStore'
import { Verdict } from '../ui/kit'
import { fmtScore, timeAgo, useReveal } from '../ui/util'
import { CodeBlock } from '../ui/Markdown'

function Section({ icon, title, count, children }) {
  const Icon = icon
  return (
    <section className="tile" style={{ gap: 14 }}>
      <div className="tile-k"><span className="row" style={{ gap: 8 }}><Icon size={15} /> {title}</span><span className="num">{count}</span></div>
      {children}
    </section>
  )
}

function Snippet({ s, onRemove }) {
  const [open, setOpen] = useState(false)
  const [copied, setCopied] = useState(false)
  return (
    <div className="card" style={{ padding: 12 }}>
      <div className="row" style={{ gap: 8 }}>
        <span className="tag">{s.lang || 'code'}</span>
        <span className="clamp2" style={{ flex: 1, fontSize: 'var(--t-sm)' }}>{s.source}</span>
        <span className="muted" style={{ fontSize: 'var(--t-xs)' }}>{timeAgo(s.addedAt)}</span>
      </div>
      <div className="row" style={{ gap: 6, marginTop: 8 }}>
        <button className="btn btn-ghost btn-sm" onClick={() => setOpen(o => !o)} aria-expanded={open}>
          <ChevronDown size={14} style={{ transform: open ? 'rotate(180deg)' : 'none', transition: 'transform .2s' }} /> {open ? 'Hide' : 'Show'} code
        </button>
        <button className="btn btn-ghost btn-sm" onClick={() => { navigator.clipboard.writeText(s.code); setCopied(true); setTimeout(() => setCopied(false), 1500) }}>
          {copied ? <Check size={14} /> : <Copy size={14} />} {copied ? 'Copied' : 'Copy'}
        </button>
        <button className="btn btn-ghost btn-sm" onClick={onRemove} aria-label="Remove snippet"><Trash2 size={14} /></button>
      </div>
      {open && <div style={{ marginTop: 10 }}><CodeBlock lang={s.lang} code={s.code} /></div>}
    </div>
  )
}

export default function Library() {
  const navigate = useNavigate()
  const { savedPapers, unsavePaper, buildSnippets, removeSnippet, setActivePaper } = useStore()
  const grid = useReveal()
  const { data: sessions = [] } = useQuery({ queryKey: ['sessions'], queryFn: getSessions })
  const { data: activity = [] } = useQuery({ queryKey: ['activity'], queryFn: getActivity, refetchInterval: 15000 })
  const { data: papers = [] } = useQuery({ queryKey: ['papers'], queryFn: () => getPapers(500) })
  const { data: analyzed = [] } = useQuery({ queryKey: ['analyzed', 'all'], queryFn: () => getAnalyzed(500, false) })

  const saved = useMemo(() => {
    const byId = Object.fromEntries([...papers, ...analyzed].map(p => [p.id, { ...(p), ...(analyzed.find(a => a.id === p.id) || {}) }]))
    return savedPapers.map(id => byId[id]).filter(Boolean)
  }, [savedPapers, papers, analyzed])

  const open = (p) => { setActivePaper(p); navigate('/app/read') }
  const deep = sessions.filter(s => s.session_type === 'deep')
  const global = sessions.filter(s => s.session_type === 'global')

  return (
    <div className="page">
      <header className="stack" style={{ gap: 10, marginBottom: 26 }}>
        <span className="kicker">Library</span>
        <h1 className="poster" style={{ fontSize: 'clamp(2.6rem, 6vw, 4.4rem)' }}>Your <span className="accent">research</span></h1>
        <p className="lede">Saved papers and code snippets are kept in this browser. Chat sessions and the activity log come from the server.</p>
      </header>

      <div className="tiles" ref={grid} style={{ gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', alignItems: 'start' }}>
        <Section icon={Bookmark} title="Saved papers" count={saved.length}>
          {saved.length === 0 && <p className="muted">Nothing saved yet. Use <b>Save</b> on any paper in Explore.</p>}
          {saved.map(p => (
            <div key={p.id} className="card row" style={{ padding: 12, gap: 12 }}>
              <span className="num" style={{ fontSize: '1.4rem', minWidth: 42 }}>{fmtScore(p.overall_score)}</span>
              <div style={{ flex: 1, minWidth: 0 }}>
                <b className="clamp2" style={{ fontSize: 'var(--t-sm)' }}>{p.title}</b>
                <div style={{ marginTop: 6 }}><Verdict action={p.action} /></div>
              </div>
              <button className="btn btn-ghost btn-sm" onClick={() => open(p)} aria-label={`Read ${p.title}`}><BookOpen size={14} /></button>
              <button className="btn btn-ghost btn-sm" onClick={() => unsavePaper(p.id)} aria-label="Remove from saved"><Trash2 size={14} /></button>
            </div>
          ))}
        </Section>

        <Section icon={Code2} title="Code snippets" count={buildSnippets.length}>
          {buildSnippets.length === 0 && <p className="muted">Use <b>Save to library</b> on any code block in a chat answer.</p>}
          {buildSnippets.map(s => <Snippet key={s.id} s={s} onRemove={() => removeSnippet(s.id)} />)}
        </Section>

        <Section icon={MessagesSquare} title="Paper chats" count={deep.length}>
          {deep.length === 0 && <p className="muted">No paper chats yet.</p>}
          {deep.slice(0, 12).map(s => (
            <button key={s.id} className="card row" style={{ padding: 12, gap: 12, textAlign: 'left', cursor: 'pointer', width: '100%' }}
                    onClick={() => open({ id: s.paper_id, title: s.paper_title })}>
              <div style={{ flex: 1, minWidth: 0 }}>
                <b className="clamp2" style={{ fontSize: 'var(--t-sm)' }}>{s.paper_title || s.title || s.paper_id}</b>
                <span className="muted" style={{ fontSize: 'var(--t-xs)' }}><span className="num">{s.message_count}</span> messages · {timeAgo(s.last_used)}</span>
              </div>
              <BookOpen size={15} className="muted" />
            </button>
          ))}
          {global.length > 0 && <p className="muted" style={{ fontSize: 'var(--t-xs)' }}>Plus {global.length} conversations with all papers.</p>}
        </Section>

        <Section icon={Activity} title="Activity" count={activity.length}>
          {activity.length === 0 && <p className="muted">Ingests, analyses, PDF indexes and chats appear here.</p>}
          <ol className="stack" style={{ gap: 0, listStyle: 'none' }}>
            {activity.map(a => (
              <li key={a.id} className="row" style={{ gap: 10, padding: '8px 0', borderBottom: '1px solid var(--border)', alignItems: 'flex-start' }}>
                <span className="tag">{a.action_type}</span>
                <span style={{ flex: 1, fontSize: 'var(--t-sm)' }} className="clamp2">{a.details}</span>
                <span className="muted" style={{ fontSize: 'var(--t-xs)', whiteSpace: 'nowrap' }}>{timeAgo(a.timestamp)}</span>
              </li>
            ))}
          </ol>
        </Section>
      </div>
      <style>{`@media (max-width: 860px) { .page .tiles { grid-template-columns: 1fr !important; } }`}</style>
    </div>
  )
}
