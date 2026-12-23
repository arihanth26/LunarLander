// Original lunar scene renderer for recorded trajectories (verified benchmark replay).
// Visual effects are driven by recorded simulation events only: exhaust appears when the
// recorded action fired that engine, dust when a leg first touches the ground, and the
// impact flash only when the recorded outcome is a crash.
import { useEffect, useRef, useState } from 'react'
import type { Traj } from '../lib/data'

const W = 20 // world width (Gymnasium: 600 px / SCALE 30)
const H = 400 / 30
const BODY = [[-14, 17], [-17, 0], [-17, -10], [17, -10], [17, 0], [14, 17]].map(([x, y]) => [x / 30, y / 30])

interface P { x: number; y: number; vx: number; vy: number; life: number; max: number; kind: 'fire' | 'dust' | 'spark' }

function mulberry(seed: number) {
  let a = seed >>> 0
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export function usePlayback(n: number, opts: { speed?: number; autoplay?: boolean; loop?: boolean } = {}) {
  const [t, setT] = useState(0)
  const [playing, setPlaying] = useState(opts.autoplay ?? true)
  const speed = useRef(opts.speed ?? 1)
  const [, force] = useState(0)
  useEffect(() => { setT(0) }, [n])
  useEffect(() => {
    if (!playing || n <= 1) return
    let raf = 0
    let last = performance.now()
    let acc = 0
    const tick = (now: number) => {
      acc += ((now - last) / 1000) * 50 * speed.current // simulator runs at 50 steps / s
      last = now
      if (acc >= 1) {
        const k = Math.floor(acc)
        acc -= k
        setT((v) => {
          const nv = v + k
          if (nv >= n - 1) {
            if (opts.loop) return 0
            setPlaying(false)
            return n - 1
          }
          return nv
        })
      }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [playing, n, opts.loop])
  return {
    t, setT, playing, setPlaying,
    speed: speed.current,
    setSpeed: (s: number) => { speed.current = s; force((x) => x + 1) },
    restart: () => { setT(0); setPlaying(true) },
  }
}

export default function LanderCanvas({ traj, t, trail = true, height, label, ghost }:
  { traj: Traj; t: number; trail?: boolean; height?: number; label?: string; ghost?: Traj }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const parts = useRef<P[]>([])
  const lastT = useRef(-1)
  const touched = useRef(false)
  const bg = useRef<{ key: string; stars: number[][]; ridges: number[][][] } | null>(null)

  useEffect(() => {
    const cv = ref.current
    if (!cv) return
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    const cssW = cv.clientWidth
    const cssH = height ?? Math.round(cssW * (H / W))
    if (cv.width !== Math.round(cssW * dpr) || cv.height !== Math.round(cssH * dpr)) {
      cv.width = Math.round(cssW * dpr); cv.height = Math.round(cssH * dpr)
    }
    const ctx = cv.getContext('2d')!
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    const s = Math.min(cssW / W, cssH / H)
    const ox = (cssW - W * s) / 2
    const oy = cssH - (cssH - H * s) / 2
    const X = (x: number) => ox + x * s
    const Y = (y: number) => oy - y * s
    const key = `${traj.seed}-${traj.terrain.x.length}`
    if (!bg.current || bg.current.key !== key) {
      const rnd = mulberry(traj.seed + 7)
      const stars = Array.from({ length: 140 }, () => [rnd() * W, 4 + rnd() * (H - 4), rnd() * 1.2 + 0.2, rnd()])
      const ridges = [0, 1, 2].map((layer) => {
        const pts: number[][] = []
        const base = 6.2 - layer * 1.1
        for (let i = 0; i <= 40; i++) {
          const x = (i / 40) * W
          pts.push([x, base + Math.sin(i * 0.6 + layer * 2 + rnd()) * (0.5 + layer * 0.15) + rnd() * 0.6])
        }
        return pts
      })
      bg.current = { key, stars, ridges }
    }
    // sky
    const g = ctx.createLinearGradient(0, 0, 0, cssH)
    g.addColorStop(0, '#04070d'); g.addColorStop(0.7, '#0a1220'); g.addColorStop(1, '#0d1626')
    ctx.fillStyle = g
    ctx.fillRect(0, 0, cssW, cssH)
    for (const [x, y, r, tw] of bg.current.stars) {
      ctx.globalAlpha = 0.35 + 0.5 * tw
      ctx.fillStyle = '#dfe9f5'
      ctx.fillRect(X(x), Y(y), r, r)
    }
    ctx.globalAlpha = 1
    // earth
    ctx.fillStyle = '#0f2a44'
    ctx.beginPath(); ctx.arc(X(16.4), Y(11.4), s * 0.55, 0, Math.PI * 2); ctx.fill()
    ctx.fillStyle = '#1d4f7a'
    ctx.beginPath(); ctx.arc(X(16.25), Y(11.5), s * 0.42, 0, Math.PI * 2); ctx.fill()
    // mountain silhouettes
    const ridgeCol = ['#0b1422', '#0e1a2b', '#122136']
    bg.current.ridges.forEach((pts, i) => {
      ctx.fillStyle = ridgeCol[i]
      ctx.beginPath(); ctx.moveTo(X(0), Y(0))
      for (const [x, y] of pts) ctx.lineTo(X(x), Y(y))
      ctx.lineTo(X(W), Y(0)); ctx.closePath(); ctx.fill()
    })
    // terrain
    const tr = traj.terrain
    ctx.beginPath(); ctx.moveTo(X(tr.x[0]), Y(0))
    tr.x.forEach((x, i) => ctx.lineTo(X(x), Y(tr.y[i])))
    ctx.lineTo(X(tr.x[tr.x.length - 1]), Y(0)); ctx.closePath()
    const tg = ctx.createLinearGradient(0, Y(tr.pad_y + 1), 0, Y(0))
    tg.addColorStop(0, '#3a4556'); tg.addColorStop(0.25, '#283241'); tg.addColorStop(1, '#141b26')
    ctx.fillStyle = tg; ctx.fill()
    ctx.strokeStyle = '#6f7f94'; ctx.lineWidth = 1.2
    ctx.beginPath(); tr.x.forEach((x, i) => (i ? ctx.lineTo(X(x), Y(tr.y[i])) : ctx.moveTo(X(x), Y(tr.y[i])))); ctx.stroke()
    // rocks
    const rr = mulberry(traj.seed + 99)
    for (let i = 0; i < 26; i++) {
      const x = rr() * W
      const j = Math.min(tr.x.length - 2, Math.max(0, Math.floor((x / W) * (tr.x.length - 1))))
      const yy = tr.y[j] + (tr.y[j + 1] - tr.y[j]) * ((x - tr.x[j]) / (tr.x[j + 1] - tr.x[j] || 1))
      if (x > tr.pad_x1 - 0.3 && x < tr.pad_x2 + 0.3) continue
      ctx.fillStyle = rr() > 0.5 ? '#4a5567' : '#394354'
      ctx.beginPath(); ctx.ellipse(X(x), Y(yy) - 1, (0.06 + rr() * 0.1) * s, (0.03 + rr() * 0.05) * s, 0, 0, Math.PI * 2); ctx.fill()
    }
    // landing pad
    ctx.fillStyle = '#1b2533'
    ctx.fillRect(X(tr.pad_x1), Y(tr.pad_y), (tr.pad_x2 - tr.pad_x1) * s, 0.12 * s)
    ctx.strokeStyle = '#43d9f5'; ctx.lineWidth = 2
    ctx.beginPath(); ctx.moveTo(X(tr.pad_x1), Y(tr.pad_y)); ctx.lineTo(X(tr.pad_x2), Y(tr.pad_y)); ctx.stroke()
    for (const px of [tr.pad_x1, tr.pad_x2]) {
      ctx.strokeStyle = '#94a5b8'; ctx.lineWidth = 1.5
      ctx.beginPath(); ctx.moveTo(X(px), Y(tr.pad_y)); ctx.lineTo(X(px), Y(tr.pad_y + 1.1)); ctx.stroke()
      const blink = (t >> 4) % 2 === 0
      ctx.fillStyle = blink ? '#ffad55' : '#6b4a25'
      ctx.beginPath(); ctx.arc(X(px), Y(tr.pad_y + 1.15), 3, 0, Math.PI * 2); ctx.fill()
    }
    const st = traj.state
    const i = Math.max(0, Math.min(t, st.length - 1))
    // ghost (e.g. reference agent)
    if (ghost) {
      const gs = ghost.state
      ctx.strokeStyle = 'rgba(255,173,85,0.45)'; ctx.setLineDash([4, 5]); ctx.lineWidth = 1.5
      ctx.beginPath()
      for (let k = 0; k <= Math.min(i, gs.length - 1); k += 2) (k ? ctx.lineTo(X(gs[k][0]), Y(gs[k][1])) : ctx.moveTo(X(gs[k][0]), Y(gs[k][1])))
      ctx.stroke(); ctx.setLineDash([])
    }
    if (trail) {
      ctx.lineWidth = 1.6
      for (let k = 2; k <= i; k += 2) {
        ctx.strokeStyle = `rgba(67,217,245,${0.08 + 0.5 * (k / Math.max(1, i))})`
        ctx.beginPath(); ctx.moveTo(X(st[k - 2][0]), Y(st[k - 2][1])); ctx.lineTo(X(st[k][0]), Y(st[k][1])); ctx.stroke()
      }
    }
    const [lx, ly, ang] = st[i]
    const a = i < traj.act.length ? traj.act[i] : 0
    const eng = i < traj.engine.length ? traj.engine[i] : [0, 0]
    // particles: reset on scrub backwards
    if (t < lastT.current) { parts.current = []; touched.current = false }
    const steps = Math.max(0, Math.min(6, t - lastT.current))
    lastT.current = t
    const rnd = Math.random
    const ca = Math.cos(ang), sa = Math.sin(ang)
    const toW = (bx: number, by: number) => [lx + bx * ca - by * sa, ly + bx * sa + by * ca]
    for (let k = 0; k < steps; k++) {
      if (eng[0] > 0) {
        for (let q = 0; q < 4; q++) {
          const [nx, ny] = toW((rnd() - 0.5) * 0.2, -0.42)
          const sp = 2.5 + rnd() * 2
          parts.current.push({ x: nx, y: ny, vx: sa * sp + (rnd() - 0.5), vy: -ca * sp + (rnd() - 0.5), life: 0, max: 18 + rnd() * 10, kind: 'fire' })
        }
      }
      if (eng[1] > 0) {
        const side = a === 1 ? -1 : 1
        const [nx, ny] = toW(side * 0.6, 0.15)
        parts.current.push({ x: nx, y: ny, vx: side * ca * 2.2, vy: side * sa * 2.2, life: 0, max: 10, kind: 'fire' })
      }
    }
    const contact = st[i][5] || st[i][6]
    if (contact && !touched.current) {
      touched.current = true
      for (let q = 0; q < 40; q++) parts.current.push({ x: lx + (rnd() - 0.5) * 0.8, y: ly - 0.6, vx: (rnd() - 0.5) * 3, vy: rnd() * 1.2, life: 0, max: 40 + rnd() * 30, kind: 'dust' })
    }
    const crashed = traj.outcome === 'crash' && i >= st.length - 1
    if (crashed && steps > 0 && !parts.current.some((p) => p.kind === 'spark')) {
      for (let q = 0; q < 70; q++) parts.current.push({ x: lx, y: ly, vx: (rnd() - 0.5) * 6, vy: rnd() * 4, life: 0, max: 30 + rnd() * 30, kind: 'spark' })
    }
    parts.current = parts.current.filter((p) => p.life < p.max)
    for (const p of parts.current) {
      p.life += steps || 0.5
      p.x += (p.vx / 50) * (steps || 0.5); p.y += (p.vy / 50) * (steps || 0.5)
      if (p.kind !== 'fire') p.vy -= 0.08
      const f = 1 - p.life / p.max
      if (p.kind === 'fire') ctx.fillStyle = `rgba(255,${120 + 100 * f},${60 * f},${0.75 * f})`
      else if (p.kind === 'dust') ctx.fillStyle = `rgba(150,160,175,${0.45 * f})`
      else ctx.fillStyle = `rgba(255,${100 + 120 * f},80,${f})`
      const r = p.kind === 'dust' ? 2.4 : 1.8 + 1.5 * f
      ctx.beginPath(); ctx.arc(X(p.x), Y(p.y), r, 0, Math.PI * 2); ctx.fill()
    }
    // shadow
    const groundY = tr.pad_y
    const hgt = Math.max(0, ly - groundY)
    ctx.fillStyle = `rgba(0,0,0,${Math.max(0, 0.45 - hgt * 0.05)})`
    ctx.beginPath(); ctx.ellipse(X(lx), Y(groundY) + 2, s * (0.6 + hgt * 0.05), s * 0.08, 0, 0, Math.PI * 2); ctx.fill()
    // lander
    if (!crashed) {
      ctx.save()
      ctx.translate(X(lx), Y(ly)); ctx.rotate(-ang); ctx.scale(s, -s)
      ctx.lineJoin = 'round'
      // legs
      for (const side of [-1, 1]) {
        const on = side < 0 ? st[i][5] : st[i][6]
        ctx.strokeStyle = on ? '#42d392' : '#aab6c6'; ctx.lineWidth = 0.05
        ctx.beginPath(); ctx.moveTo(side * 0.38, -0.2); ctx.lineTo(side * 0.72, -0.72); ctx.stroke()
        ctx.beginPath(); ctx.moveTo(side * 0.5, -0.32); ctx.lineTo(side * 0.66, -0.36); ctx.stroke()
        ctx.fillStyle = '#d8e1ec'; ctx.fillRect(side * 0.72 - 0.1, -0.78, 0.2, 0.06)
      }
      // nozzle
      ctx.fillStyle = '#5a6576'
      ctx.beginPath(); ctx.moveTo(-0.12, -0.33); ctx.lineTo(0.12, -0.33); ctx.lineTo(0.18, -0.46); ctx.lineTo(-0.18, -0.46); ctx.closePath(); ctx.fill()
      // body
      const bg2 = ctx.createLinearGradient(-0.6, 0, 0.6, 0)
      bg2.addColorStop(0, '#9aa8ba'); bg2.addColorStop(0.5, '#e7edf4'); bg2.addColorStop(1, '#7d8aa0')
      ctx.fillStyle = bg2
      ctx.beginPath(); BODY.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath(); ctx.fill()
      ctx.strokeStyle = '#2b3646'; ctx.lineWidth = 0.025; ctx.stroke()
      // panels + window + RCS pods
      ctx.strokeStyle = 'rgba(43,54,70,0.6)'; ctx.lineWidth = 0.015
      ctx.beginPath(); ctx.moveTo(-0.55, 0); ctx.lineTo(0.55, 0); ctx.moveTo(-0.18, -0.33); ctx.lineTo(-0.18, 0); ctx.moveTo(0.18, -0.33); ctx.lineTo(0.18, 0); ctx.stroke()
      ctx.fillStyle = '#0b2533'
      ctx.beginPath(); ctx.ellipse(0, 0.24, 0.16, 0.11, 0, 0, Math.PI * 2); ctx.fill()
      ctx.fillStyle = 'rgba(67,217,245,0.85)'
      ctx.beginPath(); ctx.ellipse(-0.04, 0.27, 0.06, 0.035, 0, 0, Math.PI * 2); ctx.fill()
      ctx.fillStyle = '#ffad55'
      ctx.fillRect(-0.6, 0.08, 0.06, 0.1); ctx.fillRect(0.54, 0.08, 0.06, 0.1)
      ctx.restore()
    }
    if (crashed) {
      ctx.fillStyle = 'rgba(255,100,124,0.9)'
      ctx.font = '600 14px "IBM Plex Mono", monospace'
      ctx.fillText('IMPACT', X(lx) - 26, Y(ly) - 30)
    }
    if (label) {
      ctx.fillStyle = 'rgba(6,10,18,0.7)'
      ctx.fillRect(10, 10, ctx.measureText(label).width + 26, 26)
      ctx.fillStyle = '#f0f5fa'; ctx.font = '500 13px Inter, sans-serif'
      ctx.fillText(label, 22, 28)
    }
    const wind = traj.scenario.wind
    if (wind > 0) {
      ctx.fillStyle = '#94a5b8'; ctx.font = '12px "IBM Plex Mono", monospace'
      const wx = cssW < 520 ? 14 : cssW - 190, wy = cssW < 520 ? (label ? 54 : 26) : 26
      ctx.fillText(`WIND ${wind.toFixed(1)}  TURB ${traj.scenario.turbulence.toFixed(2)}`, wx, wy)
    }
  }, [traj, t, trail, height, label, ghost])

  return <canvas ref={ref} style={{ width: '100%', height: height ?? 'auto', aspectRatio: height ? undefined : `${W} / ${H}`, display: 'block', borderRadius: 10, border: '1px solid #1c2a3b' }} role="img" aria-label={`Recorded landing replay: ${traj.label}, outcome ${traj.outcome}`} />
}

export function Telemetry({ traj, t }: { traj: Traj; t: number }) {
  const i = Math.max(0, Math.min(t, traj.state.length - 1))
  const [x, y, ang, vx, vy, l, r] = traj.state[i]
  const pad = (traj.terrain.pad_x1 + traj.terrain.pad_x2) / 2
  const reward = traj.rew.slice(0, i).reduce((a, b) => a + b, 0)
  const eng = traj.engine[Math.min(i, traj.engine.length - 1)] ?? [0, 0]
  const items: [string, string][] = [
    ['Altitude', `${(y - traj.terrain.pad_y).toFixed(2)} m`], ['Horiz. vel', `${vx.toFixed(2)} m/s`],
    ['Vert. vel', `${vy.toFixed(2)} m/s`], ['Attitude', `${((ang * 180) / Math.PI).toFixed(1)}°`],
    ['Pad offset', `${(x - pad).toFixed(2)} m`], ['Main engine', eng[0] > 0 ? 'FIRING' : 'off'],
    ['Side RCS', eng[1] > 0 ? 'FIRING' : 'off'], ['Legs', `${l ? 'L' : '–'} ${r ? 'R' : '–'}`],
    ['Reward', reward.toFixed(1)], ['Time', `${(i / 50).toFixed(2)} s`],
  ]
  return <div className="tele" aria-live="off">{items.map(([k, v]) => <div key={k}><div className="k">{k}</div><div className="v">{v}</div></div>)}</div>
}
