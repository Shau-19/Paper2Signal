import { useNavigate } from 'react-router-dom'
import { Search, BookOpen, X, CheckCircle2, XCircle } from 'lucide-react'
import { useStore } from '../store/appStore'
import { Verdict } from '../ui/kit'
import { fmtScore, timeAgo, useReveal } from '../ui/util'

export default function Jobs({ onAnalyze }) {
  const navigate = useNavigate()
  const { activeJobs, removeJob, clearDoneJobs, setActivePaper } = useStore()
  const grid = useReveal()
  const running = activeJobs.filter(j => j.status === 'pending' || j.status === 'running')
  const finished = activeJobs.filter(j => !running.includes(j))

  const open = (j) => { setActivePaper({ id: j.paper_id, title: j.title, ...(j.result || {}) }); navigate('/app/read') }

  return (
    <div className="page">
      <header className="spread" style={{ marginBottom: 24, alignItems: 'flex-end', flexWrap: 'wrap' }}>
        <div className="stack" style={{ gap: 10 }}>
          <span className="kicker">Jobs</span>
          <h1 className="poster" style={{ fontSize: 'clamp(2.6rem, 6vw, 4.4rem)' }}>Analysis <span className="accent">runs</span></h1>
          <p className="lede">Each run goes Classifier → Scorer → Brief → Sentinel. You can leave this page; you’ll get a notification when it finishes.</p>
        </div>
        <div className="row">
          {finished.length > 0 && <button className="btn btn-ghost" onClick={clearDoneJobs}>Clear finished</button>}
          <button className="btn btn-primary" onClick={onAnalyze}><Search size={16} /> Analyze a paper</button>
        </div>
      </header>

      {activeJobs.length === 0 ? (
        <div className="tiles">
          <button className="tile t-highlight hoverable span-2" style={{ border: 0, textAlign: 'left', minHeight: 180 }} onClick={onAnalyze}>
            <span className="tile-k">No runs yet</span>
            <span className="h3">Analyze your first paper</span>
            <span style={{ opacity: .85 }}>Paste an ArXiv link or id. It takes about a minute.</span>
          </button>
        </div>
      ) : (
        <div className="tiles" ref={grid}>
          {[...running, ...finished].map(j => {
            const done = j.status === 'done', failed = j.status === 'failed'
            return (
              <article key={j.job_id} className={`tile span-2${done ? ' hoverable' : ''}`} onClick={done ? () => open(j) : undefined}
                       role={done ? 'button' : undefined} tabIndex={done ? 0 : undefined}>
                <div className="tile-k">
                  <span className="row" style={{ gap: 8 }}>
                    {done ? <CheckCircle2 size={15} className="v-adopt" /> : failed ? <XCircle size={15} className="v-over" /> : <span className="spinner" style={{ width: 14, height: 14 }} />}
                    {done ? 'Done' : failed ? 'Failed' : j.status === 'running' ? 'Running' : 'Queued'}
                  </span>
                  <span>{timeAgo(j.started_at)}</span>
                </div>
                <b className="clamp2" style={{ fontSize: 'var(--t-md)', lineHeight: 1.3 }}>{j.title}</b>
                {done && j.result && (
                  <div className="row" style={{ gap: 12 }}>
                    <span className="big">{fmtScore(j.result.overall_score)}</span>
                    <Verdict action={j.result.action} />
                    {j.result.hype_score != null && <span className="kicker">Hype <span className="num">{j.result.hype_score}/10</span></span>}
                  </div>
                )}
                {failed && <p className="v-over" style={{ fontSize: 'var(--t-sm)' }}>{j.error}</p>}
                <div className="row" style={{ marginTop: 'auto', gap: 6 }}>
                  {done && <button className="btn btn-primary btn-sm" onClick={e => { e.stopPropagation(); open(j) }}><BookOpen size={14} /> Read &amp; chat</button>}
                  {!running.includes(j) && <button className="btn btn-ghost btn-sm" onClick={e => { e.stopPropagation(); removeJob(j.job_id) }}><X size={14} /> Dismiss</button>}
                </div>
              </article>
            )
          })}
        </div>
      )}
    </div>
  )
}
