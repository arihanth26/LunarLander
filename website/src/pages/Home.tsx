import { Link } from 'react-router-dom'
import { useEffect, useState } from 'react'
import LanderCanvas, { Telemetry, usePlayback } from '../components/LanderCanvas'
import { BarCI } from '../components/Charts'
import { ALGO_COLORS, pct, useData, type Replays, type Results } from '../lib/data'

function Hero() {
  const { data } = useData<Replays>('replays.json')
  const [k, setK] = useState(0)
  const hero = data?.replays.hero ?? []
  const traj = hero[k % Math.max(1, hero.length)]
  const pb = usePlayback(traj?.state.length ?? 0, { autoplay: true })
  useEffect(() => {
    if (traj && !pb.playing && pb.t >= traj.state.length - 1) {
      const id = setTimeout(() => { setK((v) => v + 1); pb.restart() }, 1600)
      return () => clearTimeout(id)
    }
  }, [pb.playing, pb.t, traj, pb])
  return (
    <div style={{ position: 'relative' }}>
      {traj ? <LanderCanvas traj={traj} t={pb.t} /> : <div style={{ aspectRatio: '20 / 13.33', background: '#0a1220', borderRadius: 10 }} />}
      {traj && (
        <div style={{ position: 'absolute', left: 12, bottom: 12, display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <span className="chip">{traj.label}</span>
          <span className="chip">Recorded replay · seed {traj.seed}</span>
          {pb.t >= traj.state.length - 1 && <span className={`chip ${traj.success ? 'ok' : 'bad'}`}>{traj.success ? `Landed · ${traj.td_speed?.toFixed(2)} m/s touchdown` : traj.outcome}</span>}
        </div>
      )}
    </div>
  )
}

export default function Home() {
  const { data: r } = useData<Results>('results.json')
  const { data: rep } = useData<Replays>('replays.json')
  const lunar = r?.algorithms.lunar ?? {}
  const ranked = Object.entries(lunar).filter(([, v]) => v.success && v.n_seeds >= 3).sort((a, b) => b[1].success![0] - a[1].success![0])
  const best = ranked[0]
  const ppoS = r?.strategies.ppo
  const drGain = ppoS?.dr?.ood && ppoS?.standard?.ood ? ppoS.dr.ood[0] - ppoS.standard.ood[0] : null
  const tel = rep?.replays.hero[0]
  const sr = r?.search_regret
  const cpk = (v?: Record<string, unknown>) => ((v?.confirmed_per_1000_sims as number[] | null)?.[0])?.toFixed(2) ?? '—'
  const fdOf = (a: string) => {
    const f = r?.fd_compare?.[a]?.fixed
    if (!f) return null
    return Object.fromEntries(Object.entries(f).filter(([k]) => k.startsWith('fd_vs_')).map(([k, v]) => [k.slice(6), v]))
  }
  const fdPpo = fdOf('ppo'), fdDqn = fdOf('double_dqn')
  const rt = r?.routing?.offline?.table, cl = r?.routing?.closed_loop
  const pp = (v: number | null | undefined) => (v == null ? '—' : `${v >= 0 ? '+' : '−'}${Math.abs(100 * v).toFixed(0)} pp`)
  return (
    <>
      <section className="wrap" style={{ paddingTop: 40, paddingBottom: 56 }}>
        <div className="hero-grid">
          <Hero />
          <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
            <span className="eyebrow">Reinforcement learning · robustness research</span>
            <h1>LunarPilot</h1>
            <p style={{ fontSize: 17 }}>
              Trained autopilots land a spacecraft under wind, turbulence, altered gravity, sensor noise, actuation delay and engine loss.
              The project measures which algorithms stay reliable, automatically searches for conditions that break them, and retrains on the failures it finds.
            </p>
            {r && best && (
              <div className="grid g3" style={{ gap: 14 }}>
                <div className="kpi"><span className="v">{pct(best[1].g_nominal?.[0])}</span><span className="l">{best[1].name} nominal landing success</span><span className="s">{best[1].n_seeds} seeds · held-out test</span></div>
                <div className="kpi"><span className="v">{r.compute.training_runs}</span><span className="l">training runs completed</span><span className="s">{r.compute.hpo_trials} tuning trials</span></div>
                <div className="kpi"><span className="v">{(r.compute.evaluation_episodes / 1000).toFixed(0)}k</span><span className="l">evaluation episodes</span><span className="s">updated {r.generated}</span></div>
              </div>
            )}
            <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
              <Link className="btn primary" to="/arena">Compare agents</Link>
              <Link className="btn" to="/results">Explore results</Link>
              <Link className="btn" to="/failures">Failure lab</Link>
              <a className="btn" href="https://github.com/arihanth26/LunarLander">View GitHub</a>
            </div>
          </div>
        </div>
      </section>

      <section className="section">
        <div className="wrap">
          <div className="section-head">
            <span className="eyebrow">The control problem</span>
            <h2>Eight numbers in, one of four actions out, fifty times a second</h2>
            <p>The agent observes position, velocity, attitude, angular rate and two leg-contact sensors. It chooses to fire nothing, the left or right attitude thruster, or the main engine. A landing counts as successful only when the simulator reports the craft at rest on both legs inside the pad markers — never by reward alone.</p>
          </div>
          {tel && <Telemetry traj={tel} t={Math.floor(tel.state.length * 0.6)} />}
        </div>
      </section>

      <section className="section">
        <div className="wrap">
          <div className="section-head">
            <span className="eyebrow">Demonstration</span>
            <h2>Forty seconds of recorded flights</h2>
            <p>An autonomous landing, two agents on the same seed, standard versus domain-randomised PPO in wind outside the training range, and an automatically discovered failure. Every frame is rendered from episodes recorded in the Python simulator.</p>
          </div>
          <video controls preload="metadata" playsInline style={{ width: '100%', borderRadius: 10, border: '1px solid #1c2a3b', background: '#000' }}
            src={`${import.meta.env.BASE_URL}media/lunarpilot_hero.mp4`} aria-label="LunarPilot demonstration video" />
        </div>
      </section>

      {r && (
        <section className="section">
          <div className="wrap">
            <div className="section-head">
              <span className="eyebrow">Measured findings · in progress</span>
              <h2>What the experiments show so far</h2>
              <p>Confidence intervals are 95% bootstrap intervals over independent training seeds, evaluated on a held-out test suite that no tuning or selection step ever reads.</p>
            </div>
            <div className="grid g2">
              <div className="panel">
                <h3>Overall success across all disturbance groups</h3>
                <p className="note" style={{ margin: '4px 0 16px' }}>Discrete LunarLander, standard training, tuned hyperparameters</p>
                <BarCI rows={ranked.map(([k, v]) => ({ label: v.name ?? k, value: v.success![0], lo: v.success![1], hi: v.success![2], color: ALGO_COLORS[k] ?? '#94a5b8', note: `n=${v.n_seeds}` }))} />
              </div>
              <div className="panel" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
                {best && <div><h3>{best[1].name} is the most reliable algorithm tested</h3><p>{pct(best[1].g_nominal?.[0])} nominal and {pct(best[1].ood?.[0])} out-of-distribution success; the Stable-Baselines3 reference implementation reaches {pct(lunar.sb3_ppo?.g_nominal?.[0])} / {pct(lunar.sb3_ppo?.ood?.[0])}, which cross-validates the original implementation.</p></div>}
                {drGain != null && <div><h3>Domain randomisation buys {Math.round(drGain * 100)} points of OOD success</h3><p>For PPO, OOD success moves from {pct(ppoS!.standard.ood![0])} to {pct(ppoS!.dr.ood![0])}; curriculum + randomisation reaches {pct(ppoS!.curriculum_dr?.ood?.[0])} while keeping nominal success at {pct(ppoS!.curriculum_dr?.g_nominal?.[0])}.</p></div>}
                {sr && <div><h3>With a fair objective, guided search does not beat random search</h3><p>
                  Scoring candidates by how much worse the target does than a reference policy, CEM confirms {cpk(sr.cem)} solvable failures per 1,000 simulations, CMA-ES {cpk(sr.cmaes)}, uniform random {cpk(sr.random)} and TPE {cpk(sr.tpe)}: no guided method reaches the pre-registered 1.5× advantage over random. Under the original severity-only objective most confirmed failures were impossible scenarios, and CMA-ES scored zero; both analyses are in the Failure Lab.</p></div>}
                {fdPpo && fdDqn && <div><h3>Failure-driven retraining helps the value-based agent, not PPO</h3><p>
                  Paired over 5 seeds at the pre-registered cycle 3: for Double DQN, failure-driven retraining beats matched extra standard training by {pp(fdDqn.xstd_steps?.ood.diff?.[0])} OOD ({fdDqn.xstd_steps?.ood.wins}/{fdDqn.xstd_steps?.ood.n} seeds), at a nominal cost of {pp(fdDqn.xstd_steps?.nominal.diff?.[0])}. Against matched DR its OOD success is level ({pp(fdDqn.xdr_steps?.ood.diff?.[0])}, interval includes zero) while nominal success is {pp(fdDqn.xdr_steps?.nominal.diff?.[0])} higher, because DR training degrades this agent's nominal flying.
                  For PPO it beats extra standard training ({pp(fdPpo.xstd_steps?.ood.diff?.[0])}) but trails matched DR ({pp(fdPpo.xdr_steps?.ood.diff?.[0])}).</p></div>}
                {rt && <div><h3>A context router edges out the best single policy offline; closed loop is inconclusive</h3><p>
                  Choosing among 12 policies from 25 steps of observable context, the router MLP gains {pp(rt.router_mlp?.delta_vs_best_fixed as number)} (95% CI {pp(rt.router_mlp?.delta_ci95?.[0])} to {pp(rt.router_mlp?.delta_ci95?.[1])}) over the best single policy. Flying the episodes itself, the episode-level router is {pp(cl?.episode_router?.success != null && cl?.best_fixed ? cl.episode_router.success - cl.best_fixed.success : null)} ahead on 300 episodes, within noise.</p></div>}
              </div>
            </div>
          </div>
        </section>
      )}
    </>
  )
}
