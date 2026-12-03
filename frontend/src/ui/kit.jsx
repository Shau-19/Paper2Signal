// Shared UI pieces: verdicts, scores, meters, motion preference, scroll reveal.
import { Check, FlaskConical, Ban, Gem, TrendingUp, CircleDashed } from 'lucide-react'

// ── Verdicts (rules live in backend/agents/verdicts.py; the API sends the flags) ──
const ACTIONS = {
  'Adopt':             { cls: 'v-adopt', Icon: Check,        label: 'Adopt' },
  'Strong Experiment': { cls: 'v-exp',   Icon: FlaskConical, label: 'Strong experiment' },
  'Experiment':        { cls: 'v-exp',   Icon: FlaskConical, label: 'Experiment' },
  'Skip':              { cls: 'v-skip',  Icon: Ban,          label: 'Skip' },
}

export function Verdict({ action, small }) {
  const v = ACTIONS[action]
  if (!v) return <span className="verdict v-none"><CircleDashed aria-hidden /> Not analysed</span>
  return <span className={`verdict ${v.cls}`} style={small ? { fontSize: '.6875rem' } : null}><v.Icon aria-hidden /> {v.label}</span>
}

export function Flags({ paper }) {
  return (
    <>
      {paper.hidden_gem && <span className="verdict v-gem"><Gem aria-hidden /> Hidden gem</span>}
      {paper.overhyped && <span className="verdict v-over"><TrendingUp aria-hidden /> Overhyped</span>}
    </>
  )
}

export function HypeMeter({ hype, label = true }) {
  if (hype == null) return null
  // Neutral on purpose: high hype isn't bad by itself. "Overhyped" (high hype AND a weak score)
  // has its own badge, so the meter must not borrow that colour.
  return (
    <div style={{ display: 'grid', gap: 4, color: 'var(--feature)' }} title={`Predicted hype ${hype}/10 (Sentinel)`}>
      {label && <span className="kicker" style={{ color: 'inherit' }}>Hype <span className="num">{hype}/10</span></span>}
      <div className="meter" aria-hidden><i style={{ width: `${hype * 10}%` }} /></div>
    </div>
  )
}
