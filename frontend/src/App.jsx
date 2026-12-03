import { BrowserRouter, Routes, Route, NavLink, Navigate, useNavigate, Link } from 'react-router-dom'
import { useEffect, useState, useRef } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { LayoutGrid, Compass, BookOpen, Library as LibraryIcon, ListChecks, Search, MessagesSquare,
         Bell, Sun, Moon, Sparkles, Pause, Radio, CheckCircle2, XCircle, Loader2 } from 'lucide-react'
import { useStore } from './store/appStore'
import { getJob, streamGlobalChat } from './api/client'
import { motionOn, setMotion, applyMotion } from './ui/util'
import { useChatStream } from './ui/useChatStream'
import './styles/global.css'

import Landing        from './pages/Landing'
import Today          from './pages/Today'
import Explore        from './pages/Explore'
import ReadChat       from './pages/ReadChat'
import Library        from './pages/Library'
import JobsPage       from './pages/Jobs'
import AnalyzeOverlay from './pages/Analyze'
import Ask            from './pages/Ask'

const queryClient = new QueryClient({ defaultOptions: { queries: { retry: 1, staleTime: 30000 } } })

// ── Job poller: checks running analysis jobs app-wide ─────────────────────────
function JobPoller() {
  const { activeJobs, updateJob, addNotification } = useStore()
  const timer = useRef(null)
  useEffect(() => {
    const running = activeJobs.filter(j => j.status === 'pending' || j.status === 'running')
    if (!running.length) return
    const poll = async () => {
      for (const job of running) {
        try {
          const data = await getJob(job.job_id)
          if (data.status === job.status) continue
          updateJob(job.job_id, { status: data.status, result: data.result, error: data.error })
          if (data.status === 'done')
            addNotification({ type: 'job_done', title: job.title, paper_id: job.paper_id, job_id: job.job_id, result: data.result, message: 'Analysis complete' })
          else if (data.status === 'failed')
            addNotification({ type: 'job_failed', title: job.title, job_id: job.job_id, message: data.error || 'Analysis failed' })
        } catch { /* backend restarting: try again next tick */ }
      }
    }
    poll()
    timer.current = setInterval(poll, 3000)
    return () => clearInterval(timer.current)
  }, [activeJobs, updateJob, addNotification])
  return null
}

// ── Notifications ─────────────────────────────────────────────────────────────
function NotificationBell() {
  const navigate = useNavigate()
  const { notifications, activeJobs, markNotificationRead, setActivePaper } = useStore()
  const [open, setOpen] = useState(false)
  const unread = notifications.filter(n => !n.read).length
  const running = activeJobs.filter(j => j.status === 'pending' || j.status === 'running')

  const pick = (n) => {
    markNotificationRead(n.id); setOpen(false)
    if (n.type === 'job_done' && n.result) { setActivePaper({ id: n.paper_id, ...n.result }); navigate('/app/read') }
    else navigate('/app/jobs')
  }
  const icon = (t) => t === 'job_done' ? <CheckCircle2 size={16} className="v-adopt" /> : t === 'job_failed'
    ? <XCircle size={16} className="v-over" /> : <Loader2 size={16} className="muted" />

  return (
    <div style={{ position: 'relative' }}>
      <button className="btn-icon btn" aria-label={`Notifications${unread ? `, ${unread} unread` : ''}`} onClick={() => setOpen(o => !o)}>
        <Bell size={17} />
        {(unread > 0 || running.length > 0) && (
          <span style={{ position: 'absolute', top: 7, right: 7, width: 8, height: 8, borderRadius: '50%', background: unread ? 'var(--over)' : 'var(--accent)' }}
                className={unread ? '' : 'dot live'} />
        )}
      </button>
      {open && (
        <>
          <div style={{ position: 'fixed', inset: 0, zIndex: 98 }} onClick={() => setOpen(false)} />
          <div className="card notif-pop">
            <div className="spread" style={{ padding: '12px 16px', borderBottom: '1px solid var(--border)' }}>
              <b style={{ fontSize: 'var(--t-sm)' }}>Notifications</b>
              <button className="btn btn-ghost btn-sm" onClick={() => { setOpen(false); navigate('/app/jobs') }}>All jobs</button>
            </div>
            {running.length > 0 && (
              <div className="row" style={{ padding: '10px 16px', borderBottom: '1px solid var(--border)', fontSize: 'var(--t-sm)' }}>
                <span className="dot live accent" /> {running.length} analysis {running.length > 1 ? 'jobs' : 'job'} running
              </div>
            )}
            {notifications.length === 0 && !running.length && <p className="muted" style={{ padding: 16, fontSize: 'var(--t-sm)' }}>Nothing yet. Analysis results will appear here.</p>}
            {notifications.slice(0, 8).map(n => (
              <button key={n.id} onClick={() => pick(n)} className="row"
                style={{ width: '100%', textAlign: 'left', padding: '10px 16px', border: 0, borderBottom: '1px solid var(--border)', cursor: 'pointer',
                         background: n.read ? 'transparent' : 'var(--surface)', alignItems: 'flex-start' }}>
                {icon(n.type)}
                <span style={{ minWidth: 0 }}>
                  <span className="clamp2" style={{ fontSize: 'var(--t-sm)', fontWeight: 600 }}>{n.title}</span>
                  <span className="muted" style={{ fontSize: 'var(--t-xs)' }}>{n.message}</span>
                </span>
              </button>
            ))}
          </div>
        </>
      )}
    </div>
  )
}

// ── Sidebar ───────────────────────────────────────────────────────────────────
// Grouped by job: the daily feed, research (ask across papers / inside one),
// and your own things. Collapses to a top bar on small screens.
function Sidebar({ onAnalyze, asking }) {
  const { theme, toggleTheme, activeJobs, activePaper } = useStore()
  const [motion, setMotionState] = useState(motionOn())
  const running = activeJobs.filter(j => j.status === 'pending' || j.status === 'running').length
  const link = ({ isActive }) => `side-link${isActive ? ' active' : ''}`
  return (
    <aside className="side" aria-label="Main">
      <Link to="/" className="side-brand" aria-label="Paper2Signal home">
        <span className="nav-mark"><Radio size={17} strokeWidth={2.4} /></span>
        <span className="nav-name">Paper2Signal</span>
      </Link>

      <nav className="side-nav">
        <span className="side-k">Feed</span>
        <NavLink to="/app" end className={link}><LayoutGrid size={17} /><span className="lbl">Today</span></NavLink>
        <NavLink to="/app/explore" className={link}><Compass size={17} /><span className="lbl">Explore</span></NavLink>

        <span className="side-k">Research</span>
        <NavLink to="/app/ask" className={link}><MessagesSquare size={17} /><span className="lbl">Ask</span>
          {asking && <span className="dot live" style={{ color: 'var(--accent)', marginLeft: 'auto' }} aria-label="answering" />}</NavLink>
        <NavLink to="/app/read" className={link}><BookOpen size={17} />
          <span className="lbl stack" style={{ minWidth: 0 }}>Read &amp; Chat
            {activePaper && <span className="side-sub">{activePaper.title}</span>}</span></NavLink>

        <span className="side-k">Yours</span>
        <NavLink to="/app/library" className={link}><LibraryIcon size={17} /><span className="lbl">Library</span></NavLink>
        <NavLink to="/app/jobs" className={link}><ListChecks size={17} /><span className="lbl">Jobs</span>
          {running > 0 && <span className="count num">{running}</span>}</NavLink>
      </nav>

      <div className="side-foot">
        <button className="btn btn-primary side-analyze" onClick={onAnalyze}><Search size={15} /> <span className="lbl">Analyze a paper</span></button>
        <div className="row" style={{ gap: 6 }}>
          <NotificationBell />
          <button className="btn btn-icon side-motion" onClick={() => { setMotion(!motion); setMotionState(!motion) }}
            aria-pressed={motion} aria-label={motion ? 'Turn animations off' : 'Turn animations on'} title={motion ? 'Animations on' : 'Animations off'}>
            {motion ? <Sparkles size={17} /> : <Pause size={17} />}
          </button>
          <button className="btn btn-icon" onClick={toggleTheme} aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}>
            {theme === 'dark' ? <Sun size={17} /> : <Moon size={17} />}
          </button>
        </div>
      </div>
    </aside>
  )
}

// ── App shell ─────────────────────────────────────────────────────────────────
function AppShell() {
  const [analyze, setAnalyze] = useState({ open: false, id: '' })
  const openAnalyze = (id = '') => setAnalyze({ open: true, id: typeof id === 'string' ? id : '' })
  // The research agent's conversation lives here, so it survives switching pages
  const [modelPref, setModelPref] = useState('auto')
  const chat = useChatStream((body, onEvent, signal) => streamGlobalChat({ ...body, modelPref }, onEvent, signal))

  useEffect(() => {
    const h = (e) => { if (e.key === 'Escape') setAnalyze(a => ({ ...a, open: false })) }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [])

  return (
    <>
      <JobPoller />
      <div className="shell">
      <Sidebar onAnalyze={() => openAnalyze()} asking={chat.busy} />
      <main className="app-root">
        <Routes>
          <Route index          element={<Today />} />
          <Route path="ask"     element={<Ask chat={chat} modelPref={modelPref} setModelPref={setModelPref} onAnalyze={openAnalyze} />} />
          <Route path="explore" element={<Explore />} />
          <Route path="read"    element={<ReadChat />} />
          <Route path="library" element={<Library />} />
          <Route path="jobs"    element={<JobsPage onAnalyze={() => openAnalyze()} />} />
          <Route path="profile" element={<Navigate to="/app/library" replace />} />
          <Route path="*"       element={<Navigate to="/app" replace />} />
        </Routes>
      </main>
      </div>
      <AnalyzeOverlay open={analyze.open} initialId={analyze.id} onClose={() => setAnalyze(a => ({ ...a, open: false }))} />
    </>
  )
}

function ThemeSync() {
  const { theme } = useStore()
  useEffect(() => { document.documentElement.setAttribute('data-theme', theme) }, [theme])
  useEffect(() => { applyMotion(motionOn()) }, [])
  return null
}

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <ThemeSync />
        <Routes>
          <Route path="/"      element={<Landing />} />
          <Route path="/app/*" element={<AppShell />} />
          <Route path="*"      element={<Navigate to="/" replace />} />
        </Routes>
      </BrowserRouter>
    </QueryClientProvider>
  )
}
