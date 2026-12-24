import { useState } from 'react'
import LanderCanvas, { usePlayback } from '../components/LanderCanvas'
import { BarCI } from '../components/Charts'
import { pct, useData, type Agg, type CI, type Paired, type Replays, type Results } from '../lib/data'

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
  const [obj, setObj] = useState<'regret' | 'severity'>('regret')
  if (!r) return <div className="wrap" style={{ padding: 60 }}><p>Loading…</p></div>
  const s = (obj === 'regret' && r.search_regret ? r.search_regret : r.search)
  const methods = Object.keys(METHOD).filter((m) => s[m])
  const metric = (m: string, f: string) => (s[m][f] as CI)
  const reg = r.registries[target]
  const cell = (v?: Agg, f: keyof Agg = 'ood') => { const c = v?.[f] as CI | undefined; return c ? <>{pct(c[0])}<span className="ci">{pct(c[1])}–{pct(c[2])}</span></> : '—' }
  return (
    <div className="wrap" style={{ padding: '40px 24px' }}>
      <div className="section-head">
        <span className="eyebrow">Failure Discovery Lab</span>
        <h1 style={{ fontSize: 'clamp(1.8rem,3.4vw,2.6rem)' }}>Find a scenario that breaks this agent</h1>
        <p>Scenarios are points in an eight-dimensional disturbance space. Five search methods get the same simulation budget (1,200 episodes per search). Candidate failures are deduplicated, re-tested on 20 fresh seeds, and counted only if a reference robust policy can still land in that scenario — so impossible conditions are reported separately instead of inflating the score.</p>
      </div>
      {r.search_regret && <div className="panel" style={{ marginBottom: 16 }}>
        <div className="seg" role="group" aria-label="Search objective" style={{ marginBottom: 10 }}>
          <button className={obj === 'regret' ? 'on' : ''} onClick={() => setObj('regret')}>Solvability-aware objective (amendment A1)</button>
          <button className={obj === 'severity' ? 'on' : ''} onClick={() => setObj('severity')}>Original severity objective (pre-registered)</button>
        </div>
        <p className="note">{obj === 'regret'
          ? 'Each candidate scores how much worse the target does than a reference policy flown on the same scenarios and seeds; reference episodes count against the same 1,200-simulation budget. Under this objective every method finds 4–30× more confirmed solvable failures, and no guided method beats uniform random search by the pre-registered 1.5× margin.'
          : 'As pre-registered: candidates score by severity alone. Almost every scenario in this space fails screening, and the 20 most severe per search are nearly all unsolvable even for the reference policies, so the metric penalises methods that optimise severity well (CMA-ES scores zero). Kept unchanged for transparency; see the protocol amendment.'}</p>
      </div>}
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
      <Retraining r={r} cell={cell} />
    </div>
  )
}

const VARIANT: Record<string, string> = { fd: 'Failure-driven', fddiv: 'Diversity-aware failure-driven' }
const CONTROL: Record<string, string> = {
  xstd_steps: 'extra standard training · matched steps', xstd_total: 'extra standard training · matched total sims',
  xdr_steps: 'extra DR training · matched steps', xdr_total: 'extra DR training · matched total sims',
  standard_c0: 'cycle-0 standard policy', dr_c0: 'DR policy (full budget)',
}

function Delta({ p }: { p?: Paired }) {
  if (!p?.diff) return <>—</>
  const [m, lo, hi] = p.diff
  const cls = lo > 0 ? 'pos' : hi < 0 ? 'neg' : ''
  const s = (v: number) => `${v >= 0 ? '+' : '−'}${Math.abs(100 * v).toFixed(1)}`
  return <span className={`delta ${cls}`}>{s(m)} pp<span className="ci">{s(lo)} to {s(hi)}</span></span>
}

function Retraining({ r, cell }: { r: Results; cell: (v?: Agg, f?: keyof Agg) => React.ReactNode }) {
  const algos = Object.keys(r.fd_compare ?? {})
  const [algo, setAlgo] = useState(algos.includes('ppo') ? 'ppo' : algos[0])
  const [mode, setMode] = useState<'fixed' | 'selected'>('fixed')
  const cmp = r.fd_compare?.[algo]
  const fd = r.failure_driven[algo] ?? {}
  const name = r.algorithms.lunar[algo]?.name ?? algo
  if (!cmp) return null
  const rows = Object.entries(cmp[mode])
  const absRows = Object.keys(fd).filter((k) => fd[k].n_seeds >= 5).sort((a, b) => {
    const [va, ca] = a.split('/'); const [vb, cb] = b.split('/')
    return ca.localeCompare(cb) || va.localeCompare(vb)
  })
  return (
    <>
      <h2 style={{ margin: '28px 0 12px' }}>Does retraining on discovered failures help? (RQ4)</h2>
      <div className="panel">
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginBottom: 12 }}>
          <div className="seg" role="group" aria-label="Algorithm">{algos.map((a) => <button key={a} className={a === algo ? 'on' : ''} onClick={() => setAlgo(a)}>{r.algorithms.lunar[a]?.name ?? a}</button>)}</div>
          <div className="seg" role="group" aria-label="Cycle">
            <button className={mode === 'fixed' ? 'on' : ''} onClick={() => setMode('fixed')}>Fixed cycle {cmp.fixed_cycle} (pre-registered)</button>
            <button className={mode === 'selected' ? 'on' : ''} onClick={() => setMode('selected')}>Cycle selected on validation</button>
          </div>
        </div>
        <p className="note" style={{ marginBottom: 10 }}>
          Paired differences on the held-out test suite, {name}, failure-driven minus control. Each seed's failure-driven run and its controls warm-start from the same cycle-0 policy, so differences are taken within a seed and then bootstrapped over the {cmp.seeds.length} seeds.
          Green or red = 95% interval excludes zero. With 5 seeds an exact two-sided Wilcoxon test cannot go below p = 0.0625, so the intervals and win counts carry the evidence.
        </p>
        <div className="table-wrap"><table><thead><tr><th>Failure-driven variant</th><th>Compared with</th><th>Δ OOD success</th><th>Δ worst group</th><th>Δ nominal</th><th>Seeds won (OOD)</th></tr></thead>
          <tbody>{rows.map(([k, v]) => { const [va, ...rest] = k.split('_vs_'); const ctl = rest.join('_vs_'); return (
            <tr key={k}><td>{VARIANT[va] ?? va}</td><td>{CONTROL[ctl] ?? ctl}</td><td className="num"><Delta p={v.ood} /></td><td className="num"><Delta p={v.worst_group} /></td><td className="num"><Delta p={v.nominal} /></td><td className="num">{v.ood.wins}/{v.ood.n}</td></tr>) })}</tbody></table></div>
        {mode === 'selected' && <p className="note" style={{ marginTop: 8 }}>Selected cycle per seed (validation split only; a cycle is accepted when validation OOD success rises ≥ 2 pp without a nominal drop &gt; 3 pp): {Object.entries(cmp.selected_cycles).map(([v, m]) => `${VARIANT[v] ?? v}: ${Object.values(m).map((c) => `c${c}`).join(', ')}`).join(' · ')}. Controls are compared at the same cycle, i.e. the same budget.</p>}
        <details style={{ marginTop: 14 }}><summary>Absolute success by cycle (all policies with 5 seeds)</summary>
          <div className="table-wrap" style={{ marginTop: 10 }}><table><thead><tr><th>Policy / cycle</th><th>Seeds</th><th>Nominal</th><th>OOD</th><th>Worst group</th></tr></thead>
            <tbody>{absRows.map((k) => <tr key={k}><td className="mono">{k}</td><td className="num">{fd[k].n_seeds}</td><td className="num">{cell(fd[k], 'g_nominal')}</td><td className="num">{cell(fd[k], 'ood')}</td><td className="num">{cell(fd[k], 'worst_group')}</td></tr>)}</tbody></table></div>
          <p className="note" style={{ marginTop: 8 }}>Cycles 4–5 run only for seeds that were still improving on validation, so they are left out here to avoid survivor bias.</p>
        </details>
        <p className="note" style={{ marginTop: 10 }}>Each cycle warm-starts from the previous policy and trains 40% of the base budget on a 40/30/30 mix of nominal, randomised and discovered scenarios. Matched-steps controls get the same training steps; matched-total controls also get the discovery and confirmation simulations as extra training.</p>
      </div>
    </>
  )
}
