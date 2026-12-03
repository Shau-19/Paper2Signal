// Today: the feed as daily editions. The scraper ingests the newest ArXiv
// submissions once a day; the four-agent pipeline scores them; this page ranks
// one edition (default: the latest) by production score. Older editions are a
// click away in the switcher. The whole catalogue lives in Explore.
import { useLayoutEffect, useMemo, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useNavigate } from 'react-router-dom'
import gsap from 'gsap'
import { ArrowUpRight, Gem, ChevronDown } from 'lucide-react'
import { getEditions, getEdition } from '../api/client'
import { useStore } from '../store/appStore'
import { Verdict, Flags, HypeMeter } from '../ui/kit'
import { fmtScore, motionOn } from '../ui/util'

const FILTERS = [
  { id: 'all',   label: 'All scored',  test: () => true },
  { id: 'adopt', label: 'Adopt',       test: p => p.action === 'Adopt' },
  { id: 'exp',   label: 'Experiment',  test: p => p.action === 'Strong Experiment' || p.action === 'Experiment' },
  { id: 'skip',  label: 'Skip',        test: p => p.action === 'Skip' },
  { id: 'gems',  label: 'Hidden gems', test: p => p.hidden_gem },
  { id: 'over',  label: 'Overhyped',   test: p => p.overhyped },
]
const FIRST = 12

// "2026-05-06" → "Wed 6 May" (the day is a UTC ingest date, so format in UTC)
const fmtDay = (day, long = false) => new Date(`${day}T00:00:00Z`).toLocaleDateString('en-GB',
  long ? { weekday: 'long', day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' }
       : { day: 'numeric', month: 'short', timeZone: 'UTC' })

// One row of the ranking: a ranking reads top-down, so it's a list, not a grid
function RankRow({ p, rank, onOpen }) {
  return (
    <li data-paper>
      <button className={`rank-row${rank <= 3 ? ' top3' : ''}`} onClick={() => onOpen(p)}
              aria-label={`Rank ${rank}: ${p.title}, score ${fmtScore(p.overall_score)}, ${p.action || 'not scored'}`}>
        <span className="rank-no">{String(rank).padStart(2, '0')}</span>
        <span className="rank-score">{fmtScore(p.overall_score)}</span>
        <span className="rank-main">
          <b className="clamp2">{p.title}</b>
          <span className="rank-sub">{p.domain || 'Paper'} · {p.id}</span>
        </span>
        <span className="rank-tags"><Verdict action={p.action} /><Flags paper={p} /></span>
        <span className="rank-hype">{p.hype_score != null ? <HypeMeter hype={p.hype_score} /> : <span className="kicker">Hype —</span>}</span>
        <ArrowUpRight size={18} className="rank-go" aria-hidden />
      </button>
    </li>
  )
}

export default function Today() {
  const navigate = useNavigate()
  const { setActivePaper } = useStore()
  const { data: editions = [], isLoading: edLoading, isError } = useQuery({ queryKey: ['editions'], queryFn: getEditions })
  const [picked, setPicked] = useState(null)
  const day = picked || editions[0]?.day
  const edition = editions.find(e => e.day === day)
  const { data: papers = [], isLoading: pLoading } = useQuery({ queryKey: ['edition', day], queryFn: () => getEdition(day), enabled: Boolean(day) })
  const [filter, setFilter] = useState('all')
  const [showAll, setShowAll] = useState(false)
  const root = useRef(null)
  const isLoading = edLoading || (Boolean(day) && pLoading)

  const counts = useMemo(() => Object.fromEntries(FILTERS.map(f => [f.id, papers.filter(f.test).length])), [papers])
  const gem = useMemo(() => papers.filter(p => p.hidden_gem).sort((a, b) => b.overall_score - a.overall_score)[0], [papers])
  const top = useMemo(() => [...papers].sort((a, b) => (b.overall_score ?? 0) - (a.overall_score ?? 0))[0], [papers])
  const pick = gem || top
  const shown = useMemo(() => {
    const list = papers.filter(FILTERS.find(x => x.id === filter).test)
    return filter === 'over'
      ? list.sort((a, b) => (b.hype_score - b.overall_score) - (a.hype_score - a.overall_score))   // biggest gap first
      : list.sort((a, b) => (b.overall_score ?? 0) - (a.overall_score ?? 0))
  }, [papers, filter])

  const open = (p) => { setActivePaper(p); navigate('/app/read') }
  const chooseDay = (d) => { setPicked(d); setFilter('all'); setShowAll(false) }
  const chooseFilter = (f) => { setFilter(f); setShowAll(false) }

  // Intro: masthead slides up, tiles rise in a stagger (skipped when motion is off)
  useLayoutEffect(() => {
    if (isLoading || !motionOn() || !root.current) return
    const ctx = gsap.context(() => {
      const t = gsap.timeline({ defaults: { ease: 'power4.out' } })
      t.from('.poster .ln > span', { yPercent: 110, duration: 0.9, stagger: 0.1 })
       .from('[data-intro]', { y: 28, autoAlpha: 0, duration: 0.7, stagger: 0.06, clearProps: 'transform,opacity,visibility' }, 0.15)
    }, root)
    return () => ctx.revert()
    // once, when the first edition has loaded
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [edLoading])

  // Paper tiles re-deal when the edition or filter changes
  useLayoutEffect(() => {
    if (isLoading || !motionOn() || !root.current) return
    const ctx = gsap.context(() => {
      gsap.from('[data-paper]', { y: 20, autoAlpha: 0, duration: 0.45, stagger: 0.03, ease: 'power3.out', clearProps: 'transform,opacity,visibility' })
    }, root)
    return () => ctx.revert()
  }, [filter, day, isLoading])

  if (isError) return (
    <div className="page"><div className="banner err">Couldn’t reach the backend. Is the API running on port 8000?</div></div>
  )
  if (edLoading) return (
    <div className="page"><div className="tiles">
      <div className="skeleton span-4" style={{ height: 120 }} />
      <div className="skeleton span-2" style={{ height: 190 }} /><div className="skeleton" style={{ height: 190 }} /><div className="skeleton" style={{ height: 190 }} />
    </div></div>
  )
  if (!edition) return (
    <div className="page"><div className="tiles">
      <section className="tile span-4"><span className="tile-k">No editions yet</span>
        <p className="muted">Nothing has been ingested. Run the pipeline (<span className="num">POST /pipeline/run</span>) or analyze a paper.</p></section>
    </div></div>
  )

  const latest = day === editions[0].day
  const isToday = day === new Date().toISOString().slice(0, 10)
  const waiting = edition.papers - edition.analysed
  const visible = showAll ? shown : shown.slice(0, FIRST)

  return (
    <div className="page" ref={root}>
      {/* Masthead: which edition this is, and the switcher */}
      <header className="masthead">
        <div className="stack" style={{ gap: 10, minWidth: 0 }}>
          <span className="kicker" data-intro>{latest ? 'Latest edition' : 'Earlier edition'} · {fmtDay(day, true)}</span>
          <h1 className="poster" style={{ fontSize: 'clamp(2.6rem, 5.4vw, 4.4rem)' }}>
            <span className="ln"><span>{isToday ? 'Today’s' : latest ? 'The latest' : `The ${fmtDay(day)}`} <span className="accent">signal</span></span></span>
          </h1>
        </div>
        <div className="stack" style={{ gap: 8, alignItems: 'flex-end' }} data-intro>
          <span className="kicker">Editions</span>
          <div className="chips editions" role="tablist" aria-label="Daily editions">
            {editions.slice(0, 6).map(e => (
              <button key={e.day} role="tab" aria-selected={e.day === day} className={`chip${e.day === day ? ' on' : ''}`}
                      onClick={() => chooseDay(e.day)} title={`${e.analysed} of ${e.papers} papers scored`}>
                {fmtDay(e.day)} <span className="num">{e.analysed}/{e.papers}</span>
              </button>
            ))}
          </div>
        </div>
      </header>

      <div className="tiles">
        {/* Sentinel pick for this edition */}
        {pick ? (
          <section className="tile t-feature span-2 hoverable" data-intro role="button" tabIndex={0} onClick={() => open(pick)}
                   onKeyDown={e => e.key === 'Enter' && open(pick)}>
            <span className="arrow"><ArrowUpRight size={17} /></span>
            <span className="tile-k"><span>{gem
              ? <><Gem size={13} style={{ display: 'inline', verticalAlign: -2 }} /> Sentinel pick · hidden gem</>
              : 'Top of this edition · no hidden gem'}</span></span>
            <h2 className="clamp2" style={{ fontSize: 'var(--t-lg)', lineHeight: 1.25, fontWeight: 600, paddingRight: 40 }}>{pick.title}</h2>
            <div className="row" style={{ gap: 26, marginTop: 'auto', alignItems: 'baseline' }}>
              <span><span className="huge">{fmtScore(pick.overall_score)}</span> score</span>
              {pick.hype_score != null && <span><span className="big">{pick.hype_score}/10</span> hype</span>}
            </div>
          </section>
        ) : (
          <section className="tile span-2" data-intro>
            <span className="tile-k">Sentinel pick</span>
            <span className="h3">Nothing scored yet</span>
            <p className="muted" style={{ fontSize: 'var(--t-sm)' }}>Once papers in this edition are scored, the best hidden gem (score ≥ 7, hype ≤ 4) shows here.</p>
          </section>
        )}

        <section className="tile" data-intro>
          <span className="tile-k">Scored</span>
          <span className="huge">{edition.analysed}<span className="muted" style={{ fontSize: '.45em' }}> / {edition.papers}</span></span>
          <div className="meter" style={{ color: 'var(--accent)' }} aria-hidden><i style={{ width: `${(edition.analysed / Math.max(1, edition.papers)) * 100}%` }} /></div>
          <span className="muted" style={{ fontSize: 'var(--t-xs)' }}>
            {waiting > 0 ? `${waiting} ingested but not scored yet` : 'Every paper in this edition is scored'}
          </span>
        </section>

        <section className="tile hoverable" data-intro role="button" tabIndex={0} onClick={() => chooseFilter('adopt')}
                 onKeyDown={e => e.key === 'Enter' && chooseFilter('adopt')}>
          <span className="tile-k">Ready to adopt</span>
          <span className="huge v-adopt">{counts.adopt}</span>
          <span className="muted" style={{ fontSize: 'var(--t-xs)' }}>{counts.over} overhyped · {counts.gems} hidden {counts.gems === 1 ? 'gem' : 'gems'}</span>
        </section>

        {/* Filters */}
        <div className="span-4 spread" data-intro style={{ marginTop: 10, flexWrap: 'wrap' }}>
          <div className="chips" role="tablist" aria-label="Filter this edition">
            {FILTERS.map(f => (
              <button key={f.id} role="tab" aria-selected={filter === f.id} className={`chip${filter === f.id ? ' on' : ''}`} onClick={() => chooseFilter(f.id)}>
                {f.label} <span className="num">{counts[f.id]}</span>
              </button>
            ))}
          </div>
          <span className="kicker">{filter === 'over' ? 'Biggest hype-vs-score gap first' : 'Ranked by production score'}</span>
        </div>

        {pLoading && <div className="span-4 stack" style={{ gap: 8 }}>{Array.from({ length: 5 }, (_, i) => <div key={i} className="skeleton" style={{ height: 72 }} />)}</div>}
        {!pLoading && shown.length === 0 && (
          <div className="tile span-4" data-paper>
            <p className="muted">{papers.length === 0
              ? `None of the ${edition.papers} papers in this edition has been scored yet.`
              : 'No paper in this edition is in this group.'}</p>
          </div>
        )}
        {!pLoading && visible.length > 0 && (
          <ol className="ranked span-4" aria-label="Papers in this edition, ranked">
            {visible.map((p, i) => <RankRow key={p.id} p={p} rank={i + 1} onOpen={open} />)}
          </ol>
        )}
        {!pLoading && shown.length > FIRST && (
          <div className="span-4" style={{ display: 'flex', justifyContent: 'center' }}>
            <button className="btn btn-ghost" onClick={() => setShowAll(s => !s)} aria-expanded={showAll}>
              {showAll ? 'Show the top 12' : `Show all ${shown.length}`}
              <ChevronDown size={16} style={{ transform: showAll ? 'rotate(180deg)' : 'none', transition: 'transform .2s' }} />
            </button>
          </div>
        )}

      </div>
    </div>
  )
}
