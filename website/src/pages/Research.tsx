import { pct, useData, type Results } from '../lib/data'

const RQS = [
  ['RQ1', 'Which algorithms give the best sample efficiency, stability and landing reliability?'],
  ['RQ2', 'Does domain randomisation improve performance under unseen conditions?'],
  ['RQ3', 'Does optimisation-guided failure discovery find weaknesses faster than random search?'],
  ['RQ4', 'Does failure-driven retraining improve unseen-condition robustness at matched total simulation budget?'],
  ['RQ5', 'Can a context-aware policy router beat the strongest single policy under mixed conditions?'],
  ['RQ6', 'Do the findings generalise from LunarLander to BipedalWalker?'],
  ['RQ7', 'What are the trade-offs between reliability, compute, model size and inference latency?'],
]

export default function Research() {
  const { data: r } = useData<Results>('results.json')
  return (
    <div className="wrap" style={{ padding: '40px 24px', display: 'flex', flexDirection: 'column', gap: 28 }}>
      <div className="section-head">
        <span className="eyebrow">Research</span>
        <h1 style={{ fontSize: 'clamp(1.8rem,3.4vw,2.6rem)' }}>Failure-driven robust RL and adaptive policy selection</h1>
        <p>A pre-registered protocol fixes hypotheses, budgets, metrics and statistics before large-scale runs. Seeds are the experimental unit; a held-out test suite is generated from its own random stream and is never read by any tuning, selection or retraining rule.</p>
      </div>
      <div className="panel"><h3 style={{ marginBottom: 12 }}>Research questions</h3>
        <div className="table-wrap"><table><tbody>{RQS.map(([k, q]) => <tr key={k}><td className="mono" style={{ width: 70, color: 'var(--cyan)' }}>{k}</td><td>{q}</td></tr>)}</tbody></table></div></div>
      <div className="grid g2">
        <div className="panel"><h3>Algorithms</h3><p style={{ marginTop: 8 }}>Original PyTorch implementations of DQN, Double DQN, Dueling Double DQN, a Rainbow-style DQN (double, dueling, prioritised replay with importance sampling, n-step returns, noisy networks and C51), A2C and PPO (discrete and continuous). Stable-Baselines3 SAC and TD3 for continuous control, plus SB3 DQN and PPO as reference checks. Random and heuristic baselines.</p></div>
        <div className="panel"><h3>Disturbances</h3><p style={{ marginTop: 8 }}>Gravity, wind and turbulence use Gymnasium's native parameters. Engine and motor strength scale the simulator's thrust and torque constants exactly; terrain friction and hull pushes are applied in Box2D. Sensor noise, stale-sensor dropout, actuation delay, actuator noise and fuel budgets are wrappers. With all disturbances at zero the environment matches Gymnasium bit for bit (unit-tested).</p></div>
        <div className="panel"><h3>Failure discovery</h3><p style={{ marginTop: 8 }}>Uniform random search, Latin hypercube sampling, TPE, CMA-ES and the cross-entropy method search a bounded disturbance space under equal simulation budgets. Screening uses 4 episodes per candidate; survivors are deduplicated, confirmed on 20 fresh seeds and checked for solvability with reference policies.</p></div>
        <div className="panel"><h3>Failure-driven retraining</h3><p style={{ marginTop: 8 }}>Up to five cycles of search → confirm → cluster → retrain on a 40/30/30 nominal / randomised / hard mixture with historical replay and adaptive per-scenario weighting. Controls receive the same training steps, or the same total simulations including discovery cost, so extra training alone cannot explain an improvement.</p></div>
        <div className="panel"><h3>Adaptive routing</h3><p style={{ marginTop: 8 }}>A router selects among candidate policies from observable context only — sensor jitter, stale-reading rate, dynamics residuals as wind, gravity and thrust proxies, and an estimated actuation lag — at episode level and with online switching (dwell time, hysteresis, confidence threshold, fallback). Compared with the best fixed policy, rules, logistic regression, gradient-boosted trees, an MLP, a LinUCB bandit, a privileged-information oracle and a retrospective oracle.</p></div>
        <div className="panel"><h3>Statistics</h3><p style={{ marginTop: 8 }}>Episodes are averaged within each seed; 95% stratified bootstrap intervals over seeds; Wilcoxon signed-rank tests for paired comparisons, Welch and Mann–Whitney otherwise; Hedges' g and probability of improvement; Holm–Bonferroni correction within each question.</p></div>
      </div>
      {r && <div className="panel"><h3>Status</h3><p style={{ marginTop: 8 }}>{r.compute.tasks_done.toLocaleString()} experiment tasks completed so far ({r.compute.training_runs} training runs, {r.compute.hpo_trials} tuning trials, {r.compute.evaluation_episodes.toLocaleString()} evaluation episodes). Results on this site update as the remaining waves finish; LunarLander retraining and routing are complete, BipedalWalker results are pending. The PPO reference check: original {pct(r.algorithms.lunar.ppo?.g_nominal?.[0])} vs SB3 {pct(r.algorithms.lunar.sb3_ppo?.g_nominal?.[0])} nominal success.</p></div>}
      <div className="panel"><h3>Limitations</h3><p style={{ marginTop: 8 }}>Two environments cannot establish universal generalisation. Engine-efficiency and friction changes are exact parameter scalings, but wrappers such as delay and dropout are idealised sensor and actuator models. Interim results are shown while experiments run and may change; the final report states every negative result.</p></div>
    </div>
  )
}
