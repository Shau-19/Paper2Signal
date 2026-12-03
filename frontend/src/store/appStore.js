import { create } from 'zustand'
import { persist } from 'zustand/middleware'

// Local app state. There are no accounts yet (see README roadmap), so saved
// papers and code snippets live in this browser's storage.
export const useStore = create(
  persist(
    (set) => ({
      // Paper open in Read & Chat
      activePaper: null,
      setActivePaper: (paper) => set({ activePaper: paper }),

      // Theme
      theme: 'dark',
      toggleTheme: () => set(s => ({ theme: s.theme === 'dark' ? 'light' : 'dark' })),

      // Library: saved papers and code snippets
      savedPapers: [],
      savePaper:   (id) => set(s => ({ savedPapers: s.savedPapers.includes(id) ? s.savedPapers : [...s.savedPapers, id] })),
      unsavePaper: (id) => set(s => ({ savedPapers: s.savedPapers.filter(p => p !== id) })),
      buildSnippets: [],
      addSnippet:    (snippet) => set(s => ({ buildSnippets: [{ ...snippet, id: Date.now(), addedAt: new Date().toISOString() }, ...s.buildSnippets] })),
      removeSnippet: (id) => set(s => ({ buildSnippets: s.buildSnippets.filter(x => x.id !== id) })),

      // Analysis jobs (persisted so they survive navigation and reloads)
      activeJobs: [],
      addJob: (job) => set(s => ({ activeJobs: [{ job_id: job.job_id, paper_id: job.paper_id, title: job.title,
                                                  status: 'pending', started_at: new Date().toISOString() }, ...s.activeJobs] })),
      updateJob: (job_id, updates) => set(s => ({ activeJobs: s.activeJobs.map(j => j.job_id === job_id ? { ...j, ...updates } : j) })),
      removeJob: (job_id) => set(s => ({ activeJobs: s.activeJobs.filter(j => j.job_id !== job_id) })),
      clearDoneJobs: () => set(s => ({ activeJobs: s.activeJobs.filter(j => j.status === 'pending' || j.status === 'running') })),

      // Notifications
      notifications: [],
      addNotification: (n) => set(s => ({ notifications: [{ ...n, id: Date.now(), read: false }, ...s.notifications].slice(0, 20) })),
      markNotificationRead: (id) => set(s => ({ notifications: s.notifications.map(n => n.id === id ? { ...n, read: true } : n) })),
      clearNotifications: () => set({ notifications: [] }),
    }),
    {
      name: 'paper2signal',
      version: 2,
      migrate: (state) => { if (state) delete state.userProfile; return state },
      partialize: (s) => ({
        theme: s.theme, savedPapers: s.savedPapers, buildSnippets: s.buildSnippets, notifications: s.notifications,
        activeJobs: s.activeJobs.filter(j => j.status === 'pending' || j.status === 'running'),
      }),
    }
  )
)
