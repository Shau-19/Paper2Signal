// Model picker. Names come from /health, so the UI never shows stale models.
// Backend semantics: "auto" and "openai" answer with the OpenAI model and fall
// back to Groq before the first token; "groq" answers with the Groq model.
import { useQuery } from '@tanstack/react-query'
import { getHealth } from '../api/client'

export default function ModelSelector({ value, onChange }) {
  const { data: health } = useQuery({ queryKey: ['health'], queryFn: getHealth, staleTime: 60_000 })
  const m = health?.models || {}
  const short = (id) => (id || '').split('/').pop()
  return (
    <label className="row" style={{ gap: 6 }}>
      <span className="kicker">Model</span>
      <select className="select" value={value} onChange={e => onChange(e.target.value)} aria-label="Answer model">
        <option value="auto">Auto{m.answer ? ` · ${short(m.answer)}` : ''}</option>
        <option value="openai">{short(m.answer) || 'OpenAI'} only</option>
        <option value="groq">{short(m.fallback) || 'Groq'} (Groq)</option>
      </select>
    </label>
  )
}
