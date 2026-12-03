// Pieces shared by global and deep chat: live stage, the multi-hop plan, meta line.
import { STAGES, STAGE_TEXT, timingText } from './useChatStream'

export function StageBar({ stage }) {
  if (!stage) return null
  const i = STAGES.indexOf(stage)
  return (
    <div className="stage" role="status" aria-live="polite">
      <span className="stage-steps" aria-hidden>
        {STAGES.map((s, k) => <i key={s} className={k < i ? 'on' : k === i ? 'now' : ''} />)}
      </span>
      {STAGE_TEXT[stage] || stage}…
    </div>
  )
}

const STRATEGY = { parallel: 'Split into parallel searches', sequential: 'Multi-hop: search, then follow up' }

// Shows how the question was decomposed: the interview-visible part of the RAG.
export function PlanLine({ plan }) {
  if (!plan || plan.strategy === 'single' || !(plan.subs?.length > 1)) return null
  return (
    <div className="plan">
      <b>{STRATEGY[plan.strategy] || 'Planned search'}</b>
      <ol style={{ margin: '4px 0 0 18px' }}>
        {plan.subs.map((s, i) => <li key={i}>{s}</li>)}
        {plan.hop2?.length > 0 && <li><b>Follow-up:</b> {plan.hop2.join(' · ')}</li>}
      </ol>
    </div>
  )
}

const MODE = { local_db: 'Our catalogue', database: 'Score list', arxiv_live: 'Live ArXiv', hybrid: 'Catalogue + live ArXiv',
               deep: 'Full PDF', abstract: 'Abstract only' }

export function MetaLine({ m }) {
  const bits = [m.intent && <span key="i" className="tag accent">{m.intent}</span>,
                m.mode && <span key="m" className="tag">{MODE[m.mode] || m.mode}</span>,
                m.live === 'unavailable' && <span key="l" className="tag">ArXiv paused</span>]
  const t = timingText(m.timings)
  return (
    <div className="msg-meta">
      {bits}
      {t && <span className="num" style={{ marginLeft: 'auto' }}>{t}</span>}
    </div>
  )
}
