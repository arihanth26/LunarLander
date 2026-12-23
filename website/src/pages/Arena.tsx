import { useMemo, useState } from 'react'
import LanderCanvas, { Telemetry, usePlayback } from '../components/LanderCanvas'
import { LineChart } from '../components/Charts'
import { useData, type Replays, type Traj } from '../lib/data'

const ACTIONS = ['coast', 'left RCS', 'main engine', 'right RCS']

function scenarioText(s: Record<string, number>) {
  const bits = [`g ${s.gravity.toFixed(1)}`]
  if (s.wind > 0) bits.push(`wind ${s.wind.toFixed(1)}`)
  if (s.turbulence > 0) bits.push(`turb ${s.turbulence.toFixed(2)}`)
  if (s.obs_noise > 0) bits.push(`sensor noise ${s.obs_noise.toFixed(3)}`)
  if (s.obs_dropout > 0) bits.push(`dropout ${(100 * s.obs_dropout).toFixed(0)}%`)
  if (s.action_delay > 0) bits.push(`delay ${s.action_delay} steps`)
  if (s.action_noise > 0) bits.push(`actuator noise ${(100 * s.action_noise).toFixed(0)}%`)
  if (s.engine < 1) bits.push(`engine ${(100 * s.engine).toFixed(0)}%`)
  return bits.join(' · ')
}

function cum(r: number[]) { let s = 0; return r.map((v) => (s += v)) }

export default function Arena() {
  const { data, error } = useData<Replays>('replays.json')
  const [k, setK] = useState(0)
  const pair = data?.pairs[k]
  const n = pair ? Math.max(pair.a.state.length, pair.b.state.length) : 0
  const pb = usePlayback(n, { autoplay: true })
  const diverge = useMemo(() => {
    if (!pair) return -1
    const m = Math.min(pair.a.act.length, pair.b.act.length)
    for (let i = 0; i < m; i++) if (pair.a.act[i] !== pair.b.act[i]) return i
    return -1
  }, [pair])
  if (error) return <div className="wrap" style={{ padding: 60 }}><p>Replay data failed to load: {error}</p></div>
  if (!data || !pair) return <div className="wrap" style={{ padding: 60 }}><p>Loading recorded replays…</p></div>
  const side = (t: Traj) => {
    const i = Math.min(pb.t, t.state.length - 1)
    const done = pb.t >= t.state.length - 1
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        <LanderCanvas traj={t} t={pb.t} label={t.label} />
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <span className="chip">action: {ACTIONS[t.act[Math.min(i, t.act.length - 1)]] ?? '—'}</span>
          {t.extra.probs && <span className="chip">p(action) {Math.max(...t.extra.probs[Math.min(i, t.extra.probs.length - 1)]).toFixed(2)}</span>}
          {t.extra.q && <span className="chip">max Q {Math.max(...t.extra.q[Math.min(i, t.extra.q.length - 1)]).toFixed(1)}</span>}
          {done && <span className={`chip ${t.success ? 'ok' : 'bad'}`}>{t.success ? 'landed' : t.outcome.replace(/_/g, ' ')} · return {t.return}</span>}
        </div>
        <Telemetry traj={t} t={pb.t} />
      </div>
    )
  }
  const ca = cum(pair.a.rew), cb = cum(pair.b.rew)
  return (
    <div className="wrap" style={{ padding: '40px 24px' }}>
      <div className="section-head">
        <span className="eyebrow">Agent Arena · verified benchmark replay</span>
        <h1 style={{ fontSize: 'clamp(1.8rem,3.4vw,2.6rem)' }}>Same lander, same seed, same disturbances</h1>
        <p>Both agents start from the identical initial state and experience the identical disturbance schedule. Trajectories were recorded from the Python Gymnasium simulator; contrasting pairs are genuine outcomes selected by running both agents, not staged.</p>
      </div>
      <div className="panel tight" style={{ display: 'flex', gap: 12, flexWrap: 'wrap', alignItems: 'center', marginBottom: 18 }}>
        <label className="note" htmlFor="pair">Matchup</label>
        <select id="pair" value={k} onChange={(e) => { setK(+e.target.value); pb.restart() }}>
          {data.pairs.map((p, i) => <option key={i} value={i}>{p.a.label} vs {p.b.label} — {p.curated}</option>)}
        </select>
        <button className="btn" onClick={() => pb.setPlaying(!pb.playing)}>{pb.playing ? 'Pause' : 'Play'}</button>
        <button className="btn" onClick={pb.restart}>Replay</button>
        <button className="btn" onClick={() => { pb.setPlaying(false); pb.setT(Math.min(n - 1, pb.t + 1)) }}>Step</button>
        <select aria-label="Playback speed" value={pb.speed} onChange={(e) => pb.setSpeed(+e.target.value)}>
          {[0.25, 0.5, 1, 2, 4].map((s) => <option key={s} value={s}>{s}×</option>)}
        </select>
        <input aria-label="Timeline" type="range" min={0} max={n - 1} value={pb.t} onChange={(e) => { pb.setPlaying(false); pb.setT(+e.target.value) }} style={{ flex: 1, minWidth: 160 }} />
        <span className="mono note">{(pb.t / 50).toFixed(2)} s</span>
      </div>
      <p className="note" style={{ marginBottom: 14 }}>Scenario ({pair.a.group.replace('_', ' ')}): {scenarioText(pair.a.scenario)} · seed {pair.a.seed}
        {diverge >= 0 && <> · first decision divergence at step {diverge} ({(diverge / 50).toFixed(2)} s): {ACTIONS[pair.a.act[diverge]]} vs {ACTIONS[pair.b.act[diverge]]}</>}</p>
      <div className="grid g2">{side(pair.a)}{side(pair.b)}</div>
      <div className="panel" style={{ marginTop: 20 }}>
        <h3>Cumulative reward</h3>
        <LineChart height={240} xLabel="time (s)" yLabel="cumulative reward" xFormat={(v) => (v / 50).toFixed(0)} yFormat={(v) => v.toFixed(0)}
          series={[{ key: 'a', label: pair.a.label, color: '#43D9F5', x: ca.map((_, i) => i), y: ca }, { key: 'b', label: pair.b.label, color: '#FFAD55', x: cb.map((_, i) => i), y: cb }]} />
      </div>
    </div>
  )
}
