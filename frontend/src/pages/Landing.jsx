import { useLayoutEffect, useMemo, useRef } from 'react'
import { useNavigate, Link } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import gsap from 'gsap'
import { Radio, ArrowRight, Sun, Moon, Route, Layers, ListOrdered, MessageSquareQuote } from 'lucide-react'
import { getHealth, getPaperMap } from '../api/client'
import { useStore } from '../store/appStore'
import PaperMap from '../ui/PaperMap'
import { motionOn, useReveal } from '../ui/util'

const LEGEND = [['--adopt', 'Adopt'], ['--exp', 'Experiment'], ['--gem', 'Hidden gem'], ['--over', 'Overhyped'], ['--skip', 'Skip'], ['--faint', 'Not analysed']]

const RAG_STEPS = [
  { Icon: Route, k: 'Plan', title: 'Split the question',
    body: 'An LLM planner (strict JSON) decides: one search, parallel sub-questions, or multi-hop, where the second search is written from what the first one found.' },
  { Icon: Layers, k: 'Retrieve', title: 'Meaning and exact terms',
    body: 'Dense search over MiniLM embeddings (HNSW in ChromaDB) and Okapi BM25 over every passage, fused with reciprocal rank fusion.' },
  { Icon: ListOrdered, k: 'Rerank', title: 'A second, sharper look',
    body: 'A cross-encoder reads each question–passage pair and keeps the best, from both retrievers, within a fixed budget.' },
  { Icon: MessageSquareQuote, k: 'Answer', title: 'Cited, streamed, checked',
    body: 'Answers stream with page citations you can click. Generated Python is syntax-checked and repaired once if it fails to parse.' },
]

export default function Landing() {
  const navigate = useNavigate()
  const { theme, toggleTheme, setActivePaper } = useStore()
  const { data: health } = useQuery({ queryKey: ['health'], queryFn: getHealth })
  const { data: points = [] } = useQuery({ queryKey: ['map'], queryFn: getPaperMap, staleTime: 5 * 60_000 })
  const hero = useRef(null)
  const agentsRef = useReveal()
  const ragRef = useReveal()
  const statsRef = useReveal()

  const domains = useMemo(() => [...new Set(points.map(p => p.domain).filter(Boolean))], [points])
  const counts = useMemo(() => ({
    analysed: points.filter(p => p.action).length,
    adopt: points.filter(p => p.action === 'Adopt').length,
    over: points.filter(p => p.overhyped).length,
  }), [points])

  useLayoutEffect(() => {
    if (!motionOn() || !hero.current) return
    const ctx = gsap.context(() => {
      gsap.timeline({ defaults: { ease: 'power4.out' } })
        .from('.poster .ln > span', { yPercent: 110, duration: 1.05, stagger: 0.12 })
        .from('[data-intro]', { y: 22, autoAlpha: 0, duration: 0.7, stagger: 0.08, clearProps: 'transform,opacity,visibility' }, 0.35)
        .from('.map-tile', { y: 40, scale: 0.96, autoAlpha: 0, duration: 1, clearProps: 'transform,opacity,visibility' }, 0.2)
    }, hero)
    return () => ctx.revert()
  }, [])

  const openPaper = (p) => { setActivePaper({ id: p.id, title: p.title, overall_score: p.score, action: p.action }); navigate('/app/read') }

  return (
    <div>
      <nav className="nav" aria-label="Landing">
        <Link to="/" className="nav-brand"><span className="nav-mark"><Radio size={17} strokeWidth={2.4} /></span><span className="nav-name">Paper2Signal</span></Link>
        <div className="nav-links">
          <a className="nav-link" href="#how">How it works</a>
          <a className="nav-link" href="#ask">Ask it anything</a>
        </div>
        <div className="nav-actions">
          <button className="btn btn-icon" onClick={toggleTheme} aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}>{theme === 'dark' ? <Sun size={17} /> : <Moon size={17} />}</button>
          <button className="btn btn-primary btn-sm" onClick={() => navigate('/app')}>Open the app <ArrowRight size={15} /></button>
        </div>
      </nav>

      <main className="app-root">
        {/* Hero */}
        <section ref={hero} className="page" style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr) minmax(0, 1.15fr)', gap: 32, alignItems: 'center', minHeight: 'calc(100vh - var(--nav-h))', paddingBottom: 40 }} id="hero">
          <div className="stack" style={{ gap: 20 }}>
            <span className="kicker" data-intro>Research radar for ML engineers</span>
            <h1 className="poster" style={{ fontSize: 'clamp(3.6rem, 9vw, 7.6rem)' }}>
              <span className="ln"><span>Research</span></span>
              <span className="ln"><span>into</span></span>
              <span className="ln"><span className="accent">signal</span></span>
            </h1>
            <p className="lede" data-intro>
              Four agents read new ArXiv papers and score them for production readiness, while a GRPO-tuned model predicts the hype.
              Then you can ask questions across every paper, or deep inside one, and get answers with page citations.
            </p>
            <div className="row" data-intro style={{ flexWrap: 'wrap' }}>
              <button className="btn btn-primary" onClick={() => navigate('/app')}>See today’s signal <ArrowRight size={16} /></button>
              <button className="btn btn-ghost" onClick={() => navigate('/app/ask')}>Ask the research agent</button>
            </div>
            <div className="row" data-intro style={{ gap: 26, flexWrap: 'wrap' }}>
              {[[health?.papers_count, 'papers'], [counts.analysed, 'analysed'], [counts.adopt, 'adopt-ready'], [health?.deep_indexed_count, 'PDFs indexed']].map(([n, l]) => (
                <div key={l} className="stack"><span className="num" style={{ fontSize: '1.6rem' }}>{n ?? '–'}</span><span className="kicker" style={{ fontSize: '.6875rem' }}>{l}</span></div>
              ))}
            </div>
          </div>

          <div className="tile map-tile" style={{ height: 'min(68vh, 620px)', padding: 0, overflow: 'hidden' }}>
            {points.length > 0
              ? <PaperMap points={points} theme={theme} onPick={openPaper} />
              : <div style={{ display: 'grid', placeItems: 'center', height: '100%' }} className="muted">{health ? 'Loading the paper map…' : 'Start the API to see the paper map.'}</div>}
            <div style={{ position: 'absolute', left: 16, right: 16, bottom: 14, display: 'flex', flexWrap: 'wrap', gap: '6px 14px', pointerEvents: 'none' }}>
              {LEGEND.map(([v, l]) => <span key={l} className="row" style={{ gap: 6, fontSize: 'var(--t-xs)' }}><i className="dot" style={{ background: `var(${v})` }} />{l}</span>)}
            </div>
            <span className="kicker" style={{ position: 'absolute', top: 16, left: 18, fontSize: '.6875rem' }}>Every paper, placed by meaning · hover, click to open</span>
          </div>
        </section>

        {/* Marquee of real research domains */}
        {domains.length > 0 && (
          <div className="marquee" aria-hidden>
            <div className="marquee-track">{[...domains, ...domains, ...domains, ...domains].map((d, i) => <span key={i}>{d}</span>)}</div>
          </div>
        )}

        {/* Pipeline */}
        <section className="page" id="how">
          <div className="stack" style={{ gap: 10, marginBottom: 26 }}>
            <span className="kicker">How a paper becomes a signal</span>
            <h2 className="h2">Four agents, <span className="accent">one verdict</span></h2>
            <p className="lede">A LangGraph pipeline. Each agent has one job and its own model; the Scorer’s action and the Sentinel’s hype combine into hidden gems and overhyped papers.</p>
          </div>
          <div className="tiles" ref={agentsRef}>
            {(health?.agents || []).map((a, i) => (
              <article key={a.id} className={`tile hoverable${a.id === 'hype' ? ' t-feature' : ''}`} tabIndex={0}>
                <span className="tile-k"><span className="num">0{i + 1}</span><span>{a.model.split('/').pop()}</span></span>
                <span className="h3">{a.name}</span>
                <span style={{ opacity: .85, fontSize: 'var(--t-sm)' }}>{a.does}</span>
              </article>
            ))}
          </div>
        </section>

        {/* RAG */}
        <section className="page" id="ask" style={{ paddingTop: 0 }}>
          <div className="stack" style={{ gap: 10, marginBottom: 26 }}>
            <span className="kicker">Ask it anything</span>
            <h2 className="h2">Answers you can <span className="accent">check</span></h2>
            <p className="lede">The same retrieval pipeline serves questions across all papers and questions inside one PDF, including tables, equations and code.</p>
          </div>
          <div className="tiles" ref={ragRef}>
            {RAG_STEPS.map((step, i) => { const { k, title, body } = step; const StepIcon = step.Icon; return (
              <article key={k} className={`tile hoverable${i === 3 ? ' t-highlight' : ''}`} tabIndex={0}>
                <span className="tile-k"><span>{k}</span><StepIcon size={16} /></span>
                <span className="h3" style={{ fontSize: '1.35rem' }}>{title}</span>
                <span style={{ opacity: .85, fontSize: 'var(--t-sm)' }}>{body}</span>
              </article>
            ) })}
          </div>
        </section>

        {/* Close */}
        <section className="page" style={{ paddingTop: 0 }}>
          <div className="tiles" ref={statsRef}>
            <button className="tile t-navy hoverable span-2" style={{ border: 0, textAlign: 'left', minHeight: 200 }} onClick={() => navigate('/app')}>
              <span className="tile-k">Start</span>
              <span className="poster" style={{ fontSize: 'clamp(2.4rem, 5vw, 3.6rem)' }}>Open today’s<br />signal</span>
            </button>
            <div className="tile">
              <span className="tile-k">Overhyped</span><span className="huge">{counts.over}</span>
              <span className="muted" style={{ fontSize: 'var(--t-xs)' }}>high predicted hype, weak production evidence</span>
            </div>
            <div className="tile t-feature">
              <span className="tile-k">Adopt-ready</span><span className="huge">{counts.adopt}</span>
              <span style={{ opacity: .8, fontSize: 'var(--t-xs)' }}>of {counts.analysed} analysed</span>
            </div>
          </div>
        </section>
      </main>
      <style>{`@media (max-width: 900px) { #hero { grid-template-columns: 1fr !important; min-height: auto !important; } }`}</style>
    </div>
  )
}
