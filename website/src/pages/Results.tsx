import { useMemo, useState } from 'react'
import { BarCI, LineChart, downloadCSV, type Series } from '../components/Charts'
import { ALGO_COLORS, STRATEGY_NAMES, pct, num, useData, type Agg, type Results as R } from '../lib/data'

const Cell = ({ c, f = pct }: { c?: [number, number, number] | null; f?: (v: number) => string }) =>
  <td className="num">{c ? f(c[0]) : '—'}{c && c[1] !== c[2] && <span className="ci">{f(c[1])}–{f(c[2])}</span>}</td>

function AlgoTable({ rows }: { rows: [string, Agg][] }) {
  return (
    <div className="table-wrap"><table>
      <thead><tr><th>Agent</th><th>Seeds</th><th>Overall success</th><th>Nominal</th><th>OOD</th><th>Worst group</th><th>Return IQM</th><th>CVaR 10%</th><th>Crash rate</th></tr></thead>
      <tbody>{rows.map(([k, v]) => (
        <tr key={k}><td><span style={{ display: 'inline-block', width: 9, height: 9, borderRadius: 2, background: ALGO_COLORS[k] ?? '#94a5b8', marginRight: 8 }} />{v.name ?? k}</td>
          <td className="num">{v.n_seeds}</td><Cell c={v.success} /><Cell c={v.g_nominal} /><Cell c={v.ood} /><Cell c={v.worst_group} />
          <Cell c={v.iqm} f={(x) => num(x, 0)} /><Cell c={v.cvar10} f={(x) => num(x, 0)} /><Cell c={v.crash} /></tr>))}</tbody>
    </table></div>
  )
}

function Explorer({ r }: { r: R }) {
  const keys = Object.keys(r.curves).sort()
  const [sel, setSel] = useState<string[]>(keys.filter((k) => k.startsWith('lunar/')))
  const [metric, setMetric] = useState<'val_success' | 'val_return' | 'val_nominal_success'>('val_success')
  const [axis, setAxis] = useState<'step' | 'wall'>('step')
  const [raw, setRaw] = useState(false)
  const series: Series[] = useMemo(() => {
    const out: Series[] = []
    for (const k of sel) {
      const runs = r.curves[k] ?? []
      const algo = k.split('/')[1]
      const color = ALGO_COLORS[algo] ?? '#94a5b8'
      if (raw) runs.forEach((c, i) => out.push({ key: `${k}-${i}`, label: `${k} s${c.seed}`, color, x: c[axis], y: (c[metric] ?? []) as number[], faint: true }))
      const L = Math.min(...runs.map((c) => (c[metric] ?? []).length))
      if (!isFinite(L) || L === 0) continue
      const x = runs[0][axis].slice(0, L)
      const ys = Array.from({ length: L }, (_, j) => runs.map((c) => (c[metric] as number[])[j]).filter((v) => isFinite(v)))
      const mean = ys.map((a) => a.reduce((p, q) => p + q, 0) / a.length)
      const se = ys.map((a, j) => Math.sqrt(a.reduce((p, q) => p + (q - mean[j]) ** 2, 0) / Math.max(1, a.length - 1) / a.length))
      out.push({ key: k, label: `${k} (n=${runs.length})`, color, x, y: mean, lo: mean.map((m, j) => m - 1.96 * se[j]), hi: mean.map((m, j) => m + 1.96 * se[j]) })
    }
    return out
  }, [sel, metric, axis, raw, r])
  return (
    <div className="panel">
      <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center', marginBottom: 12 }}>
        <select aria-label="Metric" value={metric} onChange={(e) => setMetric(e.target.value as typeof metric)}>
          <option value="val_success">Validation success (all groups)</option><option value="val_nominal_success">Validation nominal success</option><option value="val_return">Validation return</option>
        </select>
        <select aria-label="X axis" value={axis} onChange={(e) => setAxis(e.target.value as typeof axis)}><option value="step">Environment steps</option><option value="wall">Wall-clock seconds</option></select>
        <label className="note"><input type="checkbox" checked={raw} onChange={(e) => setRaw(e.target.checked)} /> show individual seeds</label>
        <button className="btn" onClick={() => downloadCSV('lunarpilot_curves.csv', series.filter((s) => !s.faint).flatMap((s) => s.x.map((x, i) => ({ series: s.label, x, y: s.y[i], lo: s.lo?.[i], hi: s.hi?.[i] }))))}>Download CSV</button>
      </div>
      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 10 }}>
        {keys.map((k) => <button key={k} className="chip" style={{ cursor: 'pointer', borderColor: sel.includes(k) ? ALGO_COLORS[k.split('/')[1]] : undefined, color: sel.includes(k) ? 'var(--text)' : undefined, background: 'transparent' }}
          aria-pressed={sel.includes(k)} onClick={() => setSel(sel.includes(k) ? sel.filter((x) => x !== k) : [...sel, k])}>{k}</button>)}
      </div>
      <LineChart series={series} xLabel={axis === 'step' ? 'environment steps' : 'wall-clock (s)'} yLabel={metric.replace(/_/g, ' ')}
        xFormat={axis === 'step' ? undefined : (v) => v.toFixed(0)} yFormat={metric === 'val_return' ? (v) => v.toFixed(0) : (v) => v.toFixed(2)} />
      <p className="note">Shaded band: mean ± 1.96 standard errors across seeds. Validation uses the validation split only.</p>
    </div>
  )
}

function Sweeps({ r }: { r: R }) {
  const cfgs = Object.keys(r.sweeps).sort()
  const axes = Array.from(new Set(cfgs.flatMap((c) => Object.keys(r.sweeps[c]))))
  const [axis, setAxis] = useState(axes.includes('wind') ? 'wind' : axes[0])
  const [sel, setSel] = useState<string[]>(cfgs.filter((c) => /^(ppo|double_dqn)\/(standard|dr|curriculum_dr)$/.test(c)))
  const palette = ['#43D9F5', '#FFAD55', '#42D392', '#FF647C', '#8C7CF0', '#E8C547', '#7FB2C6', '#F06C9B']
  const series = sel.filter((c) => r.sweeps[c]?.[axis]).map((c, i) => {
    const pts = r.sweeps[c][axis]
    return { key: c, label: c, color: palette[i % palette.length], x: pts.map((p) => p.x), y: pts.map((p) => p.mean), lo: pts.map((p) => p.lo), hi: pts.map((p) => p.hi) }
  })
  return (
    <div className="panel">
      <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginBottom: 10 }}>
        <select aria-label="Disturbance axis" value={axis} onChange={(e) => setAxis(e.target.value)}>{axes.map((a) => <option key={a}>{a}</option>)}</select>
        {cfgs.map((c) => <button key={c} className="chip" style={{ cursor: 'pointer', background: 'transparent', color: sel.includes(c) ? 'var(--text)' : undefined, borderColor: sel.includes(c) ? 'var(--cyan)' : undefined }} aria-pressed={sel.includes(c)}
          onClick={() => setSel(sel.includes(c) ? sel.filter((x) => x !== c) : [...sel, c])}>{c}</button>)}
      </div>
      <LineChart series={series} xLabel={axis} yLabel="landing success" yDomain={[0, 1]} xFormat={(v) => v.toFixed(axis === 'action_delay' ? 0 : 2)} />
      <p className="note">One disturbance varied from nominal; 20 episodes per value per seed, band = bootstrap 95% CI over seeds.</p>
    </div>
  )
}

const ROUTER: Record<string, string> = {
  random: 'Random choice', best_fixed: 'Best single policy (chosen on router-train)', rules: 'Hand-written rules',
  logreg: 'Logistic regression', gbt: 'Gradient-boosted trees', mlp_sklearn: 'MLP (scikit-learn)', router_mlp: 'Router MLP (PyTorch → ONNX)',
  linucb: 'LinUCB bandit', privileged_oracle: 'Privileged oracle (sees hidden parameters)', retrospective_oracle: 'Retrospective oracle (upper bound)',
  fallback: 'Fallback policy only', episode_router: 'Episode-level router', online_router: 'Online switching router',
}
const candName = (k: string) => {
  const p = k.split('/') // main/lunar/algo/strategy/sN  or fd/lunar/algo/variant/sN/cK
  const algo = p[2] === 'ppo' ? 'PPO' : p[2] === 'double_dqn' ? 'Double DQN' : p[2]
  const st = p[0] === 'fd' ? `failure-driven ${p[5]}` : (STRATEGY_NAMES[p[3]] ?? p[3])
  return `${algo} · ${st}`
}
const sd = (v: number) => `${v >= 0 ? '+' : '−'}${Math.abs(100 * v).toFixed(1)} pp`

function Routing({ r }: { r: R }) {
  const off = r.routing?.offline
  const cl = r.routing?.closed_loop
  if (!off && !cl) return null
  return (
    <div className="panel">
      <h3>Adaptive policy routing (RQ5)</h3>
      <p className="note" style={{ margin: '4px 0 12px' }}>
        A router watches the first 25 steps of an episode (flown by a fallback policy) and picks one of {off?.candidates.length ?? 12} trained policies using observable context only: sensor jitter, stale-reading rate, dynamics residuals and an actuation-lag estimate.
        Routers are trained on {off?.n_train.toLocaleString()} router-train scenarios and scored on {off?.n_eval.toLocaleString()} disjoint router-eval scenarios, where every candidate was flown on every scenario, so the comparison is paired.
      </p>
      {off && <div className="table-wrap"><table><thead><tr><th>Selector</th><th>Success</th><th>Worst group</th><th>Δ vs best single policy (95% CI)</th><th>Decision latency</th></tr></thead>
        <tbody>{Object.entries(off.table).map(([k, v]) => { const d = typeof v.delta_vs_best_fixed === 'number' ? v.delta_vs_best_fixed : 0; const ci = v.delta_ci95
          const cls = ci && ci[0] > 0 ? 'pos' : ci && ci[1] < 0 ? 'neg' : ''
          return <tr key={k}><td>{ROUTER[k] ?? k}</td><td className="num">{pct(v.success, 1)}</td><td className="num">{pct(v.worst_group, 1)}</td>
            <td className="num">{k === 'best_fixed' ? 'reference' : <span className={`delta ${cls}`}>{sd(d)}{ci && <span className="ci">{sd(ci[0])} to {sd(ci[1])}</span>}</span>}</td>
            <td className="num">{v.latency_ms != null ? `${v.latency_ms.toFixed(2)} ms` : '—'}</td></tr> })}</tbody></table></div>}
      {cl && <>
        <h3 style={{ marginTop: 18 }}>Closed loop: router actually flying the episodes</h3>
        <div className="table-wrap" style={{ marginTop: 8 }}><table><thead><tr><th>Mode</th><th>Episodes</th><th>Success</th><th>Worst group</th><th>Δ vs best single policy (95% CI)</th><th>Switches / episode</th><th>Latency p50</th></tr></thead>
          <tbody>{Object.entries(cl).map(([k, v]) => { const d = Array.isArray(v.delta_vs_best_fixed) ? v.delta_vs_best_fixed : null
            const cls = d && d[1] > 0 ? 'pos' : d && d[2] < 0 ? 'neg' : ''
            return <tr key={k}><td>{ROUTER[k] ?? k}</td><td className="num">{v.n}</td><td className="num">{pct(v.success, 1)}</td><td className="num">{pct(v.worst_group, 1)}</td>
              <td className="num">{d ? <span className={`delta ${cls}`}>{sd(d[0])}<span className="ci">{sd(d[1])} to {sd(d[2])}</span></span> : 'reference'}</td>
              <td className="num">{v.switches_mean?.toFixed(2) ?? '—'}</td><td className="num">{v.latency_ms_p50 != null ? `${v.latency_ms_p50.toFixed(2)} ms` : '—'}</td></tr> })}</tbody></table></div>
        <p className="note" style={{ marginTop: 8 }}>Closed-loop intervals use a conservative unpaired normal approximation, because per-episode outcomes were not saved for this run. Closed-loop latency includes feature extraction.</p>
      </>}
      {off && <details style={{ marginTop: 12 }}><summary>Candidate policies</summary>
        <div className="table-wrap" style={{ marginTop: 8 }}><table><thead><tr><th>#</th><th>Policy</th><th>Router-eval success when used everywhere</th></tr></thead>
          <tbody>{off.candidates.map((c, i) => <tr key={c}><td className="num">{i}</td><td>{candName(c)}{i === off.best_fixed ? ' (best single policy)' : ''}</td><td className="num">{pct(off.per_candidate_eval_success?.[i], 1)}</td></tr>)}</tbody></table></div></details>}
    </div>
  )
}

export default function Results() {
  const { data: r, error } = useData<R>('results.json')
  const [algo, setAlgo] = useState('ppo')
  if (error) return <div className="wrap" style={{ padding: 60 }}><p>Results failed to load: {error}</p></div>
  if (!r) return <div className="wrap" style={{ padding: 60 }}><p>Loading results…</p></div>
  const order = (o: Record<string, Agg>) => Object.entries(o).sort((a, b) => (b[1].success?.[0] ?? 0) - (a[1].success?.[0] ?? 0))
  const strat = r.strategies[algo] ?? {}
  const sOrder = Object.keys(STRATEGY_NAMES).filter((k) => strat[k])
  return (
    <div className="wrap" style={{ padding: '40px 24px' }}>
      <div className="section-head">
        <span className="eyebrow">Results · updated {r.generated}</span>
        <h1 style={{ fontSize: 'clamp(1.8rem,3.4vw,2.6rem)' }}>Algorithms, strategies and robustness</h1>
        <p>Held-out test suite: 100 episodes in each of five groups (nominal, in-distribution, mild OOD, severe OOD, combined OOD) per trained seed. Intervals are 95% bootstrap intervals over seeds; runs still training are not included.</p>
      </div>
      <section style={{ display: 'flex', flexDirection: 'column', gap: 22 }}>
        <div className="panel"><h3 style={{ marginBottom: 10 }}>Discrete control (RQ1)</h3><AlgoTable rows={order(r.algorithms.lunar ?? {})} /></div>
        <div className="panel"><h3 style={{ marginBottom: 10 }}>Continuous control — LunarLanderContinuous</h3><AlgoTable rows={order(r.algorithms.lunar_cont ?? {})} /></div>
        <div><h2 style={{ margin: '18px 0 12px' }}>Training explorer</h2><Explorer r={r} /></div>
        <div>
          <h2 style={{ margin: '18px 0 12px' }}>Domain randomisation and curricula (RQ2)</h2>
          <div className="panel">
            <div style={{ display: 'flex', gap: 10, marginBottom: 14 }}>
              {Object.keys(r.strategies).map((a) => <button key={a} className={`btn ${a === algo ? 'primary' : ''}`} onClick={() => setAlgo(a)}>{r.algorithms.lunar[a]?.name ?? a}</button>)}
            </div>
            <div className="grid g2">
              <div><h3>Nominal success</h3><BarCI rows={sOrder.map((k) => ({ label: STRATEGY_NAMES[k], value: strat[k].g_nominal?.[0] ?? 0, lo: strat[k].g_nominal?.[1], hi: strat[k].g_nominal?.[2], color: '#43D9F5', note: `n=${strat[k].n_seeds}` }))} /></div>
              <div><h3>Out-of-distribution success</h3><BarCI rows={sOrder.map((k) => ({ label: STRATEGY_NAMES[k], value: strat[k].ood?.[0] ?? 0, lo: strat[k].ood?.[1], hi: strat[k].ood?.[2], color: '#FFAD55' }))} /></div>
            </div>
            <p className="note" style={{ marginTop: 12 }}>All strategies use the same tuned hyperparameters and the same training budget.</p>
          </div>
        </div>
        <div><h2 style={{ margin: '18px 0 12px' }}>Sensitivity to each disturbance</h2><Sweeps r={r} /></div>
        <div className="grid g2">
          {Object.entries(r.ablations).map(([a, d]) => (
            <div className="panel" key={a}><h3>Ablations — {r.algorithms.lunar[a]?.name ?? a}</h3>
              <p className="note" style={{ margin: '4px 0 12px' }}>Full tuned configuration: {pct(r.algorithms.lunar[a]?.success?.[0])} overall success</p>
              <BarCI rows={Object.entries(d).map(([k, v]) => ({ label: k.replace(/_/g, ' '), value: v.success?.[0] ?? 0, lo: v.success?.[1], hi: v.success?.[2], color: '#8C7CF0', note: `n=${v.n_seeds}` }))} /></div>))}
          {Object.entries(r.model_size).map(([a, d]) => (
            <div className="panel" key={a + 'size'}><h3>Network size — {r.algorithms.lunar[a]?.name ?? a}</h3>
              <BarCI rows={Object.entries(d).sort((x, y) => parseInt(x[0]) - parseInt(y[0])).map(([k, v]) => ({ label: k, value: v.success?.[0] ?? 0, lo: v.success?.[1], hi: v.success?.[2], color: '#42D392', note: `n=${v.n_seeds}` }))} /></div>))}
        </div>
        <Routing r={r} />
        <div className="panel">
          <h3>Throughput benchmark (RQ7, Wave 1)</h3>
          <p className="note" style={{ margin: '4px 0 12px' }}>Environment steps per second per learner, measured on PACE ICE. Small policy networks are latency-bound: a CPU core beats a datacenter GPU per learner, while several learners can share one GPU with linear aggregate scaling.</p>
          <div className="table-wrap"><table><thead><tr><th>Configuration</th><th>Per learner</th><th>Aggregate</th><th>Hardware</th></tr></thead>
            <tbody>{r.benchmark.map((b) => <tr key={b.key}><td className="mono">{b.key}</td><td className="num">{b.per_learner_sps.toFixed(0)}</td><td className="num">{b.aggregate_sps.toFixed(0)}</td><td className="note">{b.hardware}</td></tr>)}</tbody></table></div>
        </div>
      </section>
    </div>
  )
}
