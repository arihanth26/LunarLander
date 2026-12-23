// Small dependency-light SVG charts with confidence intervals, tooltips and CSV export.
import { useMemo, useState } from 'react'
import { scaleLinear } from 'd3'

export interface Series { key: string; label: string; color: string; x: number[]; y: number[]; lo?: number[]; hi?: number[]; faint?: boolean }

export function LineChart({ series, xLabel, yLabel, yDomain, height = 300, xFormat = (v: number) => `${(v / 1e6).toFixed(1)}M`, yFormat = (v: number) => v.toFixed(2) }:
  { series: Series[]; xLabel: string; yLabel: string; yDomain?: [number, number]; height?: number; xFormat?: (v: number) => string; yFormat?: (v: number) => string }) {
  const w = 760, h = height, m = { l: 52, r: 16, t: 12, b: 40 }
  const [hover, setHover] = useState<number | null>(null)
  const xs = series.flatMap((s) => s.x)
  const ys = series.flatMap((s) => [...s.y, ...(s.lo ?? []), ...(s.hi ?? [])]).filter((v) => isFinite(v))
  const x = scaleLinear().domain([Math.min(...xs, 0), Math.max(...xs, 1)]).range([m.l, w - m.r])
  const y = scaleLinear().domain(yDomain ?? [Math.min(...ys, 0), Math.max(...ys, 1)]).nice().range([h - m.b, m.t])
  const path = (px: number[], py: number[]) => px.map((v, i) => `${i ? 'L' : 'M'}${x(v).toFixed(1)},${y(py[i]).toFixed(1)}`).join('')
  const hx = hover == null ? null : x.invert(hover)
  return (
    <svg viewBox={`0 0 ${w} ${h}`} width="100%" role="img" aria-label={`${yLabel} versus ${xLabel}`}
      onMouseMove={(e) => { const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect(); setHover(((e.clientX - r.left) / r.width) * w) }}
      onMouseLeave={() => setHover(null)}>
      {y.ticks(5).map((t) => <g key={t}><line x1={m.l} x2={w - m.r} y1={y(t)} y2={y(t)} stroke="#1c2a3b" /><text x={m.l - 8} y={y(t) + 4} fill="#64758a" fontSize="11" textAnchor="end" fontFamily="IBM Plex Mono">{yFormat(t)}</text></g>)}
      {x.ticks(6).map((t) => <text key={t} x={x(t)} y={h - m.b + 18} fill="#64758a" fontSize="11" textAnchor="middle" fontFamily="IBM Plex Mono">{xFormat(t)}</text>)}
      <text x={(m.l + w - m.r) / 2} y={h - 6} fill="#94a5b8" fontSize="12" textAnchor="middle">{xLabel}</text>
      <text x={14} y={(h - m.b) / 2} fill="#94a5b8" fontSize="12" textAnchor="middle" transform={`rotate(-90 14 ${(h - m.b) / 2})`}>{yLabel}</text>
      {series.map((s) => s.lo && s.hi ? <path key={s.key + 'b'} d={path(s.x, s.hi) + s.x.slice().reverse().map((v, i) => `L${x(v).toFixed(1)},${y(s.lo![s.lo!.length - 1 - i]).toFixed(1)}`).join('') + 'Z'} fill={s.color} opacity={0.14} /> : null)}
      {series.map((s) => <path key={s.key} d={path(s.x, s.y)} fill="none" stroke={s.color} strokeWidth={s.faint ? 1 : 2.2} opacity={s.faint ? 0.25 : 1} />)}
      {hx != null && hover! > m.l && hover! < w - m.r && (
        <g>
          <line x1={hover!} x2={hover!} y1={m.t} y2={h - m.b} stroke="#26384d" />
          {series.filter((s) => !s.faint).map((s, k) => {
            let j = 0
            for (let i = 0; i < s.x.length; i++) if (Math.abs(s.x[i] - hx) < Math.abs(s.x[j] - hx)) j = i
            return <text key={s.key} x={Math.min(hover! + 8, w - 190)} y={m.t + 14 + 15 * k} fill={s.color} fontSize="11" fontFamily="IBM Plex Mono">{`${s.label}: ${yFormat(s.y[j])}`}</text>
          })}
        </g>
      )}
    </svg>
  )
}

export function BarCI({ rows, max = 1, format = (v: number) => `${(100 * v).toFixed(0)}%` }:
  { rows: { label: string; value: number; lo?: number; hi?: number; color: string; note?: string }[]; max?: number; format?: (v: number) => string }) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 9 }}>
      {rows.map((r) => (
        <div key={r.label} style={{ display: 'grid', gridTemplateColumns: 'minmax(120px, 34%) 1fr 64px', alignItems: 'center', gap: 12 }}>
          <div style={{ fontSize: 13, color: '#c8d3df' }}>{r.label}{r.note && <span className="note"> · {r.note}</span>}</div>
          <div style={{ position: 'relative', height: 14, background: '#0a111b', borderRadius: 4 }}>
            <div style={{ position: 'absolute', left: 0, top: 0, bottom: 0, width: `${Math.max(0, (100 * r.value) / max)}%`, background: r.color, borderRadius: 4, opacity: 0.85 }} />
            {r.lo != null && r.hi != null && <div style={{ position: 'absolute', top: 5, height: 4, left: `${(100 * r.lo) / max}%`, width: `${(100 * (r.hi - r.lo)) / max}%`, background: '#f0f5fa', opacity: 0.6 }} />}
          </div>
          <div className="mono" style={{ fontSize: 13, textAlign: 'right' }}>{format(r.value)}</div>
        </div>
      ))}
    </div>
  )
}

export function downloadCSV(name: string, rows: Record<string, unknown>[]) {
  if (!rows.length) return
  const cols = Object.keys(rows[0])
  const csv = [cols.join(','), ...rows.map((r) => cols.map((c) => JSON.stringify(r[c] ?? '')).join(','))].join('\n')
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }))
  a.download = name
  a.click()
}

export function useSmoothed(y: number[], k: number) {
  return useMemo(() => y.map((_, i) => { const a = y.slice(Math.max(0, i - k), i + 1); return a.reduce((p, c) => p + c, 0) / a.length }), [y, k])
}
