// three.js map of the catalogue. Each point is a real paper: position = PCA
// projection of its MiniLM embedding (the vectors global search uses), colour =
// its verdict. Faint lines join each paper to its nearest neighbour, so
// clusters of related work are visible. Hover shows the title; click opens it.
import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import gsap from 'gsap'
import { motionOn } from './util'

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#888'

function colourFor(p) {
  if (p.overhyped) return css('--over')
  if (p.hidden_gem) return css('--gem')
  if (p.action === 'Adopt') return css('--adopt')
  if (p.action === 'Strong Experiment' || p.action === 'Experiment') return css('--exp')
  if (p.action === 'Skip') return css('--skip')
  return css('--faint')
}

function dotTexture() {
  const c = document.createElement('canvas'); c.width = c.height = 64
  const g = c.getContext('2d')
  const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32)
  grad.addColorStop(0, 'rgba(255,255,255,1)'); grad.addColorStop(.45, 'rgba(255,255,255,.95)'); grad.addColorStop(1, 'rgba(255,255,255,0)')
  g.fillStyle = grad; g.fillRect(0, 0, 64, 64)
  return new THREE.CanvasTexture(c)
}

export default function PaperMap({ points, theme, onPick }) {
  const host = useRef(null)
  const pickRef = useRef(onPick)
  const [tip, setTip] = useState(null)
  useEffect(() => { pickRef.current = onPick }, [onPick])

  useEffect(() => {
    const el = host.current
    if (!el || !points?.length) return
    const moving = motionOn()
    const W = () => el.clientWidth, H = () => el.clientHeight

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    renderer.setSize(W(), H())
    el.appendChild(renderer.domElement)
    const scene = new THREE.Scene()
    const camera = new THREE.PerspectiveCamera(45, W() / H(), 0.1, 100)
    camera.position.set(0, 0, 6.2)

    const S = 2.3
    const pos = new Float32Array(points.length * 3)
    const col = new Float32Array(points.length * 3)
    const c = new THREE.Color()
    points.forEach((p, i) => {
      pos.set([p.x * S, p.y * S, p.z * S], i * 3)
      c.set(colourFor(p)); col.set([c.r, c.g, c.b], i * 3)
    })
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3))
    geo.setAttribute('color', new THREE.BufferAttribute(col, 3))
    const tex = dotTexture()
    const mat = new THREE.PointsMaterial({ size: 0.11, map: tex, vertexColors: true, transparent: true, alphaTest: 0.05, depthWrite: false })
    const cloud = new THREE.Points(geo, mat)

    // nearest-neighbour links (n² over a few hundred points is ~0.1 M distance checks)
    const seg = []
    for (let i = 0; i < points.length; i++) {
      let best = -1, bd = Infinity
      for (let j = 0; j < points.length; j++) {
        if (i === j) continue
        const dx = pos[i*3]-pos[j*3], dy = pos[i*3+1]-pos[j*3+1], dz = pos[i*3+2]-pos[j*3+2]
        const d = dx*dx + dy*dy + dz*dz
        if (d < bd) { bd = d; best = j }
      }
      if (best >= 0 && bd < 0.6) seg.push(...pos.slice(i*3, i*3+3), ...pos.slice(best*3, best*3+3))
    }
    const lineGeo = new THREE.BufferGeometry()
    lineGeo.setAttribute('position', new THREE.Float32BufferAttribute(seg, 3))
    const lineMat = new THREE.LineBasicMaterial({ color: new THREE.Color(css('--muted')), transparent: true, opacity: theme === 'light' ? 0.28 : 0.18 })
    const links = new THREE.LineSegments(lineGeo, lineMat)

    const group = new THREE.Group()
    group.add(links, cloud)
    group.rotation.x = 0.35
    scene.add(group)

    // hover + click
    const ray = new THREE.Raycaster(); ray.params.Points.threshold = 0.07
    const mouse = new THREE.Vector2(9, 9)
    let hovered = -1, targetX = 0, targetY = 0
    const onMove = (e) => {
      const r = el.getBoundingClientRect()
      mouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1)
      targetX = mouse.y * 0.25; targetY = mouse.x * 0.35
      ray.setFromCamera(mouse, camera)
      const hit = ray.intersectObject(cloud)[0]
      hovered = hit ? hit.index : -1
      el.style.cursor = hovered >= 0 ? 'pointer' : 'default'
      setTip(hovered >= 0 ? { x: Math.min(e.clientX - r.left + 14, r.width - 296), y: e.clientY - r.top + 14, p: points[hovered] } : null)
      if (!moving) renderer.render(scene, camera)
    }
    const onLeave = () => { hovered = -1; setTip(null); mouse.set(9, 9) }
    const onClick = () => { if (hovered >= 0) pickRef.current?.(points[hovered]) }
    el.addEventListener('pointermove', onMove); el.addEventListener('pointerleave', onLeave); el.addEventListener('click', onClick)

    const ro = new ResizeObserver(() => { renderer.setSize(W(), H()); camera.aspect = W() / H(); camera.updateProjectionMatrix(); renderer.render(scene, camera) })
    ro.observe(el)

    let raf = 0
    if (moving) {
      gsap.from(group.scale, { x: 0.2, y: 0.2, z: 0.2, duration: 1.8, ease: 'expo.out' })
      gsap.from(mat, { opacity: 0, duration: 1.2 })
      const tick = () => {
        group.rotation.y += 0.0016
        group.rotation.x += (0.35 + targetX - group.rotation.x) * 0.04
        group.rotation.z += (targetY * 0.2 - group.rotation.z) * 0.04
        renderer.render(scene, camera)
        raf = requestAnimationFrame(tick)
      }
      tick()
    } else {
      renderer.render(scene, camera)
    }

    return () => {
      cancelAnimationFrame(raf); ro.disconnect()
      el.removeEventListener('pointermove', onMove); el.removeEventListener('pointerleave', onLeave); el.removeEventListener('click', onClick)
      geo.dispose(); mat.dispose(); tex.dispose(); lineGeo.dispose(); lineMat.dispose(); renderer.dispose()
      renderer.domElement.remove()
    }
  }, [points, theme])

  return (
    <div ref={host} style={{ position: 'absolute', inset: 0 }} aria-label="Map of all papers, coloured by verdict" role="img">
      {tip && (
        <div className="card" style={{ position: 'absolute', left: tip.x, top: tip.y,
          width: 280, padding: '10px 12px', pointerEvents: 'none', zIndex: 2, boxShadow: '0 16px 32px rgba(0,0,0,.4)' }}>
          <span className="kicker" style={{ fontSize: '.6875rem' }}>{tip.p.domain || 'Paper'} · {tip.p.action || 'not analysed'}{tip.p.score != null ? ` · ${tip.p.score.toFixed(1)}` : ''}</span>
          <b className="clamp2" style={{ display: 'block', fontSize: 'var(--t-sm)', marginTop: 4 }}>{tip.p.title}</b>
        </div>
      )}
    </div>
  )
}
