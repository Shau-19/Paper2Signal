// Non-component helpers: score formatting, motion preference, scroll reveal, relative time.
import { useEffect, useRef } from 'react'

export const fmtScore = (s) => (s == null ? '—' : Number(s).toFixed(1))

// ── Motion preference: OS reduced-motion by default, overridable in the nav ──
const MOTION_KEY = 'p2s-motion'
export function motionOn() {
  const saved = localStorage.getItem(MOTION_KEY)
  if (saved) return saved === 'on'
  return !window.matchMedia('(prefers-reduced-motion: reduce)').matches
}
export function applyMotion(on) {
  document.documentElement.classList.toggle('motion-off', !on)
}
export function setMotion(on) {
  localStorage.setItem(MOTION_KEY, on ? 'on' : 'off')
  applyMotion(on)
}

// ── Scroll reveal: children rise in, staggered, when the box enters view ──────
export function useReveal() {
  const ref = useRef(null)
  useEffect(() => {
    const box = ref.current
    if (!box) return
    if (!motionOn()) return
    ;[...box.children].forEach((k, i) => k.style.setProperty('--k', i))
    box.classList.add('reveal', 'pre')
    const io = new IntersectionObserver(([e]) => {
      if (!e.isIntersecting) return
      box.classList.add('rv'); void box.offsetWidth; box.classList.remove('pre')
      setTimeout(() => box.classList.remove('rv'), 2000)
      io.disconnect()
    }, { threshold: 0.08 })
    io.observe(box)
    return () => io.disconnect()
  }, [])
  return ref
}

export function timeAgo(ts) {
  if (!ts) return ''
  const m = Math.floor((Date.now() - new Date(ts).getTime()) / 60000)
  if (m < 1) return 'just now'
  if (m < 60) return `${m} min ago`
  const h = Math.floor(m / 60)
  if (h < 24) return `${h} h ago`
  return `${Math.floor(h / 24)} d ago`
}
