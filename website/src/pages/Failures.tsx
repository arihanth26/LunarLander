import { useState } from 'react'
import LanderCanvas, { usePlayback } from '../components/LanderCanvas'
import { BarCI } from '../components/Charts'
import { pct, useData, type Agg, type CI, type Replays, type Results } from '../lib/data'

const METHOD = { tpe: 'TPE (Bayesian optimisation)', cmaes: 'CMA-ES', cem: 'Cross-entropy method', lhs: 'Latin hypercube', random: 'Uniform random' } as Record<string, string>
const DIMS = ['gravity', 'wind', 'turbulence', 'obs_noise', 'obs_dropout', 'action_delay', 'action_noise', 'engine']

function FailureReplay({ rep }: { rep: Replays }) {
  const [k, setK] = useState(0)
  const f = rep.failures[k]
  const n = f ? Math.max(...f.runs.map((r) => r.state.length)) : 0
  const pb = usePlayback(n, { autoplay: true })
  if (!f) return <p className="note">No confirmed failure replays recorded yet.</p>
  return (
    <div className="panel">
      <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center', marginBottom: 12 }}>
        <select aria-label="Failure scenario" value={k} onChange={(e) => { setK(+e.target.value); pb.restart() }}>
          {rep.failures.map((x, i) => <option key={x.sid} value={i}>{x.sid} · found by {METHOD[x.method] ?? x.method} · p(fail) {pct(x.p_fail)}</option>)}
        </select>
        <button className="btn" onClick={pb.restart}>Replay</button>
        <span className="note">{DIMS.filter((d) => f.scenario[d] !== undefined).map((d) => `${d} ${Number(f.scenario[d]).toFixed(d === 'action_delay' ? 0 : 2)}`).join(' · ')}</span>
      </div>
      <div className="grid g3">
        {f.runs.map((t) => (
          <div key={t.agent}>
            <LanderCanvas traj={t} t={pb.t} label={t.label} />
            {pb.t >= t.state.length - 1 && <span className={`chip ${t.success ? 'ok' : 'bad'}`} style={{ marginTop: 8, display: 'inline-block' }}>{t.success ? 'landed' : t.outcome.replace(/_/g, ' ')}</span>}
          </div>
        ))}
      </div>
      <p className="note" style={{ marginTop: 10 }}>Single recorded episodes on a confirmed failure scenario of PPO-standard (confirmed on 20 fresh seeds). One episode is illustrative; rates come from the tables below.</p>
    </div>
  )
}

export default function Failures() {
  const { data: r } = useData<Results>('results.json')
  const { data: rep } = useData<Replays>('replays.json')
  const [target, setTarget] = useState(0)
  if (!r) return <div className="wrap" style={{ padding: 60 }}><p>Loading…</p></div>
  const s = r.search
  const methods = Object.keys(METHOD).filter((m) => s[m])
  const metric = (m: string, f: string) => (s[m][f] as CI)
  const reg = r.registries[target]
  const fd = r.failure_driven.ppo ?? {}
  const fdRows: [string, string][] = [['standard/c0', 'Standard (cycle-0 base)'], ['dr/c0', 'Domain randomisation'], ['fd/c1', 'Failure-driven · cycle 1'], ['fddiv/c1', 'Diversity-aware FD · cycle 1'],
    ['fd/c2', 'Failure-driven · cycle 2'], ['fddiv/c2', 'Diversity-aware FD · cycle 2'], ['fd/c3', 'Failure-driven · cycle 3'], ['xstd_steps/c1', 'Extra standard training (matched steps, c1)'],
    ['xdr_steps/c1', 'Extra DR training (matched steps, c1)'], ['xstd_total/c1', 'Extra standard (matched total sims, c1)'], ['xdr_total/c1', 'Extra DR (matched total sims, c1)'],
    ['xstd_steps/c2', 'Extra standard (matched steps, c2)'], ['xdr_steps/c2', 'Extra DR (matched steps, c2)']]
  const cell = (v?: Agg, f: keyof Agg = 'ood') => { const c = v?.[f] as CI | undefined; return c ? <>{pct(c[0])}<span className="ci">{pct(c[1])}–{pct(c[2])}</span></> : '—' }
  return (
    <div className="wrap" style={{ padding: '40px 24px' }}>
      <div className="section-head">
        <span className="eyebrow">Failure Discovery Lab</span>
        <h1 style={{ fontSize: 'clamp(1.8rem,3.4vw,2.6rem)' }}>Find a scenario that breaks this agent</h1>
        <p>Scenarios are points in an eight-dimensional disturbance space. Five search methods get the same simulation budget (1,200 episodes per search). Candidate failures are deduplicated, re-tested on 20 fresh seeds, and counted only if a reference robust policy can still land in that scenario — so impossible conditions are reported separately instead of inflating the score.</p>
      </div>
      <div className="grid g3" style={{ marginBottom: 22 }}>
        <div className="panel"><h3>Confirmed failures / 1,000 sims</h3><div style={{ marginTop: 12 }}><BarCI max={Math.max(0.01, ...methods.map((m) => metric(m, 'confirmed_per_1000_sims')?.[2] ?? 0))} format={(v) => v.toFixed(2)}
          rows={methods.map((m) => ({ label: METHOD[m], value: metric(m, 'confirmed_per_1000_sims')?.[0] ?? 0, lo: metric(m, 'confirmed_per_1000_sims')?.[1], hi: metric(m, 'confirmed_per_1000_sims')?.[2], color: '#FF647C', note: `n=${s[m].n}` }))} /></div></div>
        <div className="panel"><h3>Screening failures / 1,000 sims</h3><div style={{ marginTop: 12 }}><BarCI max={Math.max(1, ...methods.map((m) => metric(m, 'screen_failures_per_1000_sims')?.[2] ?? 0))} format={(v) => v.toFixed(1)}
          rows={methods.map((m) => ({ label: METHOD[m], value: metric(m, 'screen_failures_per_1000_sims')?.[0] ?? 0, lo: metric(m, 'screen_failures_per_1000_sims')?.[1], hi: metric(m, 'screen_failures_per_1000_sims')?.[2], color: '#FFAD55' }))} /></div></div>
        <div className="panel"><h3>Simulations to first confirmed failure</h3><div style={{ marginTop: 12 }}><BarCI max={1200} format={(v) => (v ? v.toFixed(0) : 'none')}
          rows={methods.map((m) => ({ label: METHOD[m], value: metric(m, 'first_confirmed_sims')?.[0] ?? 0, color: '#43D9F5' }))} /></div>
          <p className="note">Lower is better; "none" = no confirmed failure within budget.</p></div>
      </div>
      <h2 style={{ margin: '10px 0 12px' }}>Replay a confirmed failure</h2>
      {rep && <FailureReplay rep={rep} />}
      <h2 style={{ margin: '28px 0 12px' }}>Verified failure database</h2>
      <div className="panel">
        <p className="note" style={{ marginBottom: 10 }}>Method in use: verified precomputed failure database (Python simulator, confirmed on fresh seeds). Not a live browser search.</p>
        <select aria-label="Target policy" value={target} onChange={(e) => setTarget(+e.target.value)}>
          {r.registries.map((g, i) => <option key={i} value={i}>{g.target} — {g.n} confirmed failures, {g.clusters} clusters, {g.cost} sims</option>)}
        </select>
        {reg && <div className="table-wrap" style={{ marginTop: 12 }}><table><thead><tr><th>ID</th><th>Found by</th><th>p(fail)</th><th>Type</th>{DIMS.map((d) => <th key={d}>{d.replace('_', ' ')}</th>)}</tr></thead>
          <tbody>{reg.failures.map((f) => <tr key={f.sid}><td className="mono">{f.sid}</td><td>{METHOD[f.method] ?? f.method}</td><td className="num">{pct(f.p_fail)}</td><td>{f.failure_type?.replace(/_/g, ' ')}</td>
            {DIMS.map((d) => <td key={d} className="num">{Number(f.scenario[d]).toFixed(d === 'action_delay' ? 0 : 2)}</td>)}</tr>)}
            {!reg.failures.length && <tr><td colSpan={12} className="note">No solvable confirmed failure for this target within the budget.</td></tr>}</tbody></table></div>}
      </div>
      <h2 style={{ margin: '28px 0 12px' }}>Failure-driven retraining vs matched controls (PPO, 5 seeds)</h2>
      <div className="panel">
        <div className="table-wrap"><table><thead><tr><th>Policy</th><th>Seeds</th><th>Nominal</th><th>OOD</th><th>Worst group</th></tr></thead>
          <tbody>{fdRows.filter(([k]) => fd[k]).map(([k, label]) => <tr key={k}><td>{label}</td><td className="num">{fd[k].n_seeds}</td><td className="num">{cell(fd[k], 'g_nominal')}</td><td className="num">{cell(fd[k], 'ood')}</td><td className="num">{cell(fd[k], 'worst_group')}</td></tr>)}</tbody></table></div>
        <p className="note" style={{ marginTop: 10 }}>Each cycle warm-starts from the previous policy and trains 40% of the base budget on a 40/30/30 mix of nominal, randomised and discovered scenarios. Controls warm-start from the same base policy with the same training steps (matched A) or with discovery simulations added (matched B). Later cycles appear as they complete.</p>
      </div>
    </div>
  )
}
