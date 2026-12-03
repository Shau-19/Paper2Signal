import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useNavigate } from 'react-router-dom'
import { Search, Bookmark, BookmarkCheck, ExternalLink, Code2, BookOpen } from 'lucide-react'
import { getPapers, getAnalyzed, getThemes } from '../api/client'
import { useStore } from '../store/appStore'
import { Verdict, Flags } from '../ui/kit'
import { fmtScore, useReveal } from '../ui/util'

const FILTERS = [
  { id: 'all',   label: 'All',          test: () => true },
  { id: 'adopt', label: 'Adopt',        test: p => p.action === 'Adopt' },
  { id: 'exp',   label: 'Experiment',   test: p => p.action === 'Strong Experiment' || p.action === 'Experiment' },
  { id: 'skip',  label: 'Skip',         test: p => p.action === 'Skip' },
  { id: 'gems',  label: 'Hidden gems',  test: p => p.hidden_gem },
  { id: 'over',  label: 'Overhyped',    test: p => p.overhyped },
  { id: 'saved', label: 'Saved',        test: (p, saved) => saved.includes(p.id) },
  { id: 'new',   label: 'Not analysed', test: p => !p.is_analyzed },
]
const DIMS = [['Repro', 'reproducibility'], ['Compute', 'compute_cost'], ['Latency', 'latency_score'], ['Adoption', 'adoption']]

export default function Explore() {
  const navigate = useNavigate()
  const { setActivePaper, savedPapers, savePaper, unsavePaper } = useStore()
  const [filter, setFilter] = useState('all')
  const [q, setQ] = useState('')
  const [theme, setTheme] = useState(null)
  const listRef = useReveal()

  const { data: papers = [], isLoading } = useQuery({ queryKey: ['papers'], queryFn: () => getPapers(500) })
  const { data: analyzed = [] } = useQuery({ queryKey: ['analyzed', 'all'], queryFn: () => getAnalyzed(500, false) })
  const { data: themes = [] } = useQuery({ queryKey: ['themes'], queryFn: getThemes })

  const all = useMemo(() => {
    const byId = Object.fromEntries(analyzed.map(a => [a.id, a]))
    const merged = papers.map(p => ({ ...p, ...byId[p.id] }))
    const seen = new Set(merged.map(p => p.id))
    return [...merged, ...analyzed.filter(a => !seen.has(a.id))]
  }, [papers, analyzed])

  const counts = useMemo(() => Object.fromEntries(FILTERS.map(f => [f.id, all.filter(p => f.test(p, savedPapers)).length])), [all, savedPapers])
  const shown = useMemo(() => {
    const f = FILTERS.find(x => x.id === filter)
    const needle = q.trim().toLowerCase()
    return all
      .filter(p => f.test(p, savedPapers))
      .filter(p => !theme || p.cluster_theme === theme)
      .filter(p => !needle || [p.title, p.abstract, p.summary, p.domain].some(t => t?.toLowerCase().includes(needle)))
      .sort((a, b) => (b.overall_score ?? -1) - (a.overall_score ?? -1))
  }, [all, filter, q, theme, savedPapers])

  const open = (p) => { setActivePaper(p); navigate('/app/read') }

  return (
    <div className="page">
      <header className="stack" style={{ gap: 10, marginBottom: 22 }}>
        <span className="kicker">Explore</span>
        <h1 className="poster" style={{ fontSize: 'clamp(2.6rem, 6vw, 4.4rem)' }}>Every <span className="accent">paper</span></h1>
        <p className="lede"><span className="num">{all.length}</span> ingested, <span className="num">{analyzed.length}</span> scored by the pipeline. Search, filter by verdict, open one to read and ask.</p>
      </header>

      <div style={{ position: 'sticky', top: 'var(--bar-h)', zIndex: 5, background: 'var(--bg)', padding: '12px 0 14px', borderBottom: '1px solid var(--border)', marginBottom: 20 }}>
        <div className="row" style={{ maxWidth: 640, marginBottom: 10, position: 'relative' }}>
          <Search size={17} className="muted" style={{ position: 'absolute', left: 14 }} aria-hidden />
          <input className="input" style={{ paddingLeft: 42 }} placeholder={`Search ${all.length} papers by title, abstract or domain`}
                 value={q} onChange={e => setQ(e.target.value)} aria-label="Search papers" />
        </div>
        <div className="chips" role="tablist" aria-label="Filter by verdict">
          {FILTERS.map(f => (
            <button key={f.id} role="tab" aria-selected={filter === f.id} className={`chip${filter === f.id ? ' on' : ''}`} onClick={() => setFilter(f.id)}>
              {f.label} <span className="num">{counts[f.id]}</span>
            </button>
          ))}
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) 280px', gap: 24, alignItems: 'start' }} className="explore-grid">
        <div className="stack" style={{ gap: 12 }} ref={listRef}>
          {isLoading && [...Array(5)].map((_, i) => <div key={i} className="skeleton" style={{ height: 130 }} />)}
          {!isLoading && shown.length === 0 && <div className="card empty"><b>No papers match.</b><span className="muted">Try another filter or search term.</span></div>}
          {shown.slice(0, 120).map(p => {
            const saved = savedPapers.includes(p.id)
            return (
              <article key={p.id} className="card" style={{ padding: '16px 18px', display: 'grid', gridTemplateColumns: 'minmax(0,1fr) auto', gap: 16 }}>
                <div className="stack" style={{ gap: 8, minWidth: 0 }}>
                  <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
                    <span className="kicker">{p.domain || 'Paper'} · <span className="num">{p.id}</span></span>
                    <Flags paper={p} />
                  </div>
                  <button onClick={() => open(p)} style={{ all: 'unset', cursor: 'pointer' }}>
                    <b className="clamp2" style={{ fontSize: 'var(--t-md)', lineHeight: 1.3 }}>{p.title}</b>
                  </button>
                  {(p.summary || p.abstract) && <p className="muted clamp2" style={{ fontSize: 'var(--t-sm)' }}>{p.summary || p.abstract}</p>}
                  {p.is_analyzed && (
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 12, maxWidth: 520 }}>
                      {DIMS.map(([label, key]) => (
                        <div key={key} className="v-exp" style={{ display: 'grid', gap: 4 }} title={`${label} ${p[key] ?? '—'}/10`}>
                          <span className="kicker" style={{ fontSize: '.6875rem' }}>{label} <span className="num">{p[key] ?? '—'}</span></span>
                          <div className="meter"><i style={{ width: `${(p[key] || 0) * 10}%` }} /></div>
                        </div>
                      ))}
                    </div>
                  )}
                  <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
                    <button className="btn btn-ghost btn-sm" onClick={() => open(p)}><BookOpen size={14} /> Read &amp; chat</button>
                    <button className="btn btn-ghost btn-sm" onClick={() => saved ? unsavePaper(p.id) : savePaper(p.id)} aria-pressed={saved}>
                      {saved ? <BookmarkCheck size={14} /> : <Bookmark size={14} />} {saved ? 'Saved' : 'Save'}
                    </button>
                    {p.github_url && <a className="btn btn-ghost btn-sm" href={p.github_url} target="_blank" rel="noreferrer"><Code2 size={14} /> Code{p.github_stars ? ` · ${p.github_stars}` : ''}</a>}
                    <a className="btn btn-ghost btn-sm" href={`https://arxiv.org/abs/${p.id}`} target="_blank" rel="noreferrer"><ExternalLink size={14} /> ArXiv</a>
                  </div>
                </div>
                <div className="stack" style={{ alignItems: 'flex-end', gap: 8 }}>
                  <span className="num" style={{ fontSize: '2rem', lineHeight: 1 }}>{fmtScore(p.overall_score)}</span>
                  <Verdict action={p.action} />
                  {p.hype_score != null && <span className="kicker" style={{ fontSize: '.6875rem' }}>Hype <span className="num">{p.hype_score}/10</span></span>}
                </div>
              </article>
            )
          })}
          {shown.length > 120 && <p className="muted">Showing the first 120 of {shown.length}. Narrow the search to see the rest.</p>}
        </div>

        <aside className="tile" style={{ position: 'sticky', top: 'calc(var(--bar-h) + 120px)' }} aria-label="Research themes">
          <span className="tile-k">Themes</span>
          <p className="muted" style={{ fontSize: 'var(--t-xs)' }}>Clusters found by UMAP + HDBSCAN over paper embeddings.</p>
          <div className="stack" style={{ gap: 4 }}>
            <button className={`chip${!theme ? ' on' : ''}`} onClick={() => setTheme(null)} style={{ justifyContent: 'space-between' }}>All themes</button>
            {themes.slice(0, 12).map(t => (
              <button key={t.theme} className={`chip${theme === t.theme ? ' on' : ''}`} onClick={() => setTheme(theme === t.theme ? null : t.theme)}
                      style={{ justifyContent: 'space-between', textAlign: 'left' }}>
                <span className="clamp2">{t.theme}</span><span className="num">{t.count}</span>
              </button>
            ))}
            {themes.length === 0 && <p className="muted" style={{ fontSize: 'var(--t-xs)' }}>No clusters yet. They appear after the clustering job runs.</p>}
          </div>
        </aside>
      </div>
      <style>{`@media (max-width: 900px) { .explore-grid { grid-template-columns: 1fr !important; } }`}</style>
    </div>
  )
}
