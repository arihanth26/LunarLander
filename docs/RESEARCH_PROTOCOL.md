# LunarPilot research protocol

Frozen on 2026-12-23 (IST), before any large-scale experiment launched. Later changes are listed
under "Amendments", with dates and reasons. Every number in the README, website and report must
come from runs that follow this protocol.

## 1. Research questions and hypotheses

| RQ | Question | Hypothesis (H1) | Primary metric | Minimum meaningful effect |
|---|---|---|---|---|
| RQ1 | Which algorithms give the best sample efficiency, stability and landing reliability? | Value-based methods with replay (Double/Dueling/Rainbow) need fewer environment steps than on-policy methods to reach the target, and PPO is the most stable across seeds. | Nominal success rate at the end of the budget; steps to reach the target | 5 percentage points (pp) of success; 20% fewer steps |
| RQ2 | Does domain randomisation improve performance under unseen conditions? | Domain randomisation (DR) raises out-of-distribution (OOD) success, at a nominal cost of at most 3 pp. | OOD success (mild + severe + combined groups) | 5 pp |
| RQ3 | Does optimisation-guided failure discovery find weaknesses faster than random search? | TPE and CMA-ES find more unique *confirmed* failures per 1,000 simulations than uniform random search or Latin hypercube sampling (LHS). | Confirmed unique failures per 1,000 simulations | 1.5× |
| RQ4 | Does failure-driven retraining improve unseen-condition robustness at matched total simulation budget? | Failure-driven retraining beats both standard training and DR on held-out OOD success and worst-group success, at the same total simulator interactions (discovery cost included). | Held-out OOD success; worst-group success | 5 pp |
| RQ5 | Can a context-aware router beat the strongest single policy under mixed conditions? | An observable-context router beats the best fixed policy on mixed held-out conditions. | Success on the mixed held-out suite | 3 pp, with overhead under 0.1 ms per decision |
| RQ6 | Do the findings hold on both LunarLander and BipedalWalker? | The sign of the RQ2 and RQ4 effects is the same on both environments. | Same metrics as RQ2/RQ4 (walker: completion rate) | Effect in the same direction, with a CI excluding 0 on at least one environment |
| RQ7 | What are the trade-offs between reliability, compute, model size and latency? | Small MLP policies keep their reliability in browser ONNX inference at under 1 ms per step. | Success rate against parameters and latency | Descriptive |

H0 for each RQ is "no difference". Effects smaller than the minimum meaningful effect are
reported as "no practically meaningful difference", even when statistically significant.

## 2. Environments and disturbances

- Gymnasium 1.1.1: `LunarLander-v3` (discrete and continuous) and `BipedalWalker-v3`.
  Horizons are 1,000 steps for LunarLander and 1,600 for BipedalWalker (hardcore terrain uses
  the same 1,600-step horizon).
- Disturbances, defined in `src/lunarpilot/environments/disturbances.py`:
  - **Native Gymnasium parameters:** gravity, wind, turbulence, hardcore terrain.
  - **Exact simulator extensions:** engine/motor strength (the Gymnasium thrust and torque
    constants are scaled during each step), terrain friction (fixture definitions), external
    hull pushes (Ornstein–Uhlenbeck horizontal force).
  - **Wrappers:** observation noise, stale-observation dropout, actuation delay, action
    perturbation, fuel budget.
- With zero disturbance, the wrappers reproduce plain Gymnasium bit for bit (unit test
  `test_zero_disturbance_matches_gymnasium`).
- Outcomes come from simulator state, never from reward:
  - **LunarLander:** success = lander asleep, both legs in contact, |x| ≤ 0.2 (helipad);
    `crash` = body contact; `out_of_bounds` = |x| ≥ 1; `landed_off_pad`; `timeout`;
    `fuel_exhaustion` when the fuel budget ran out and the episode did not succeed.
  - **BipedalWalker:** success = reached the end of the terrain; `fall` = hull contact or
    walking backwards off the start; `timeout`.

## 3. Scenario partitions and random streams

- **Training-time randomisation range (in-distribution):** `LUNAR_DR` / `WALKER_DR`.
- **Evaluation groups:**
  - `nominal`;
  - `in_dist` (drawn from the training range);
  - `mild_ood` and `severe_ood` (one axis pushed outside the training range into the
    mild or severe band);
  - `combined_ood` (three axes pushed into the mild band);
  - walker only: `hardcore` terrain.
- **Splits:** `val` (model selection, tuning, retraining-cycle acceptance), `router-train`,
  `router-eval` and `test` (final reporting only). Each split draws its scenarios and episode
  seeds from its own hashed random stream (`stream_seed(name, …)`). The test suite is only
  materialised by the final-evaluation stage, and no planner rule may read test results to
  make a decision.
- **Failure discovery** has two streams: `search` for screening and `confirm` for
  confirmation, which uses fresh seeds.

## 4. Algorithms and implementation origin

- **Original PyTorch implementations:**
  - DQN, Double DQN, Dueling Double DQN;
  - Rainbow-style DQN (Double + Dueling + prioritised experience replay (PER) with
    importance-sampling correction + n-step + Noisy Nets + C51);
  - A2C, PPO (discrete and continuous).
- **Stable-Baselines3 2.6.0** (trusted reference):
  - SAC and TD3 for continuous control;
  - SB3 DQN and SB3 PPO as cross-checks of the original implementations.
- **Baselines:** a random agent and the Gymnasium heuristic LunarLander controller.

## 5. Budgets

Training budgets (environment steps), fixed for all strategies of an algorithm:

| Env | Algorithm | Steps |
|---|---|---|
| LunarLander | DQN, Double, Dueling, Rainbow | 500k |
| LunarLander | PPO, A2C | 1.5M |
| LunarLander continuous | SAC, TD3 / PPO | 300k / 1.5M |
| BipedalWalker | PPO | 5M |
| BipedalWalker | SAC / TD3 | 600k / 800k |

**Tuning.** Every tuned algorithm gets the same budget: TPE over a declared search space, with
12–20 trials at 30–40% of the budget, after which the top 4–6 continue to the full budget
(successive halving, resuming the same run). The selection criterion is the validation score,
`val_score = mean success over the validation suite + mean return / 1000`. All strategies of an
algorithm (standard, DR, curricula, failure-driven) reuse that algorithm's selected
hyperparameters, so no strategy gets extra tuning.

**Matched budgets for RQ4.**
- (A) *Matched training steps:* the failure-driven policy and every control see the same
  number of training environment steps.
- (B) *Matched total simulation:* discovery and confirmation simulations are counted too.
  Controls get the extra budget as additional standard training or additional DR training.

## 6. Metrics

- **Performance:** success rate; return (mean, median, interquartile mean (IQM), standard
  deviation, CVaR at 10%); crash, timeout and out-of-bounds rates; landing error; touchdown
  speed and angle; episode length; engine usage and fuel (throttle-steps, a proxy).
  Walker adds distance, fall rate and energy proxy (Σ|torque command|).
- **Robustness:** nominal success, OOD success, worst-group success, generalisation gap
  (nominal − OOD), degradation curves along each disturbance axis.
- **Efficiency:** steps to target, defined as the first evaluation with validation nominal
  success ≥ 0.8 for LunarLander, or validation completion ≥ 0.5 for walker; wall-clock time;
  steps/s; CPU and GPU hours; parameter count.
- **Inference:** P50/P95/P99 latency for PyTorch, ONNX Runtime and the browser.

## 7. Statistics

- The experimental unit is the **independent training seed**. Episodes within a seed are
  averaged first; seeds are never treated as replicates of one another's episodes.
- 95% CIs use a stratified bootstrap over seeds (10,000 resamples). Hierarchical bootstrap
  (seeds, then episodes) is used for per-group rates.
- Paired comparisons (the same seed index and the same evaluation episodes) use a Wilcoxon
  signed-rank test. Unpaired comparisons use Welch's t-test and the Mann–Whitney U test.
- Effect sizes: Cohen's d (Hedges-corrected) and the probability of improvement.
- Multiple comparisons within one RQ family use Holm–Bonferroni correction.
- Discrete and continuous control are analysed separately. Failed or diverged seeds are kept
  and reported; none is dropped.

## 8. Model selection and stopping

- The checkpoint used is the one with the best validation score within each run. Final
  checkpoints are evaluated as well, for transparency.
- **Failure-driven cycles (at most 5):** a cycle is accepted if validation OOD success improves
  by at least 2 pp without a nominal drop of more than 3 pp. Iteration stops after two
  consecutive non-improving cycles.
- **HPO:** a study finishes once its declared trials and promotions complete; there are no
  ad-hoc extra trials.
- **Evaluation sample sizes:** 100 episodes per group per seed on the final test suite,
  increased where the 95% CI half-width exceeds 3 pp.

## 9. Leakage controls

- No decision rule in the planner reads test-split results.
- Router inputs are observable quantities only (observations, action history, derived
  statistics). Hidden simulator parameters are used only by the clearly labelled
  privileged-information oracle.
- Router training and evaluation use disjoint scenario streams and disjoint episode seeds.
- Discovered failure scenarios used for retraining come from the `search`/`confirm` streams and
  are checked to be disjoint from the test suite (a normalised distance threshold is reported).

## Amendments

**A1 (2026-12-23 IST): solvability-aware objective for RQ3.**
- *Observed:* under the pre-registered severity objective, nearly every candidate in the
  plausible search space fails screening (about 250 per 1,000 simulations for every method,
  i.e. about all candidates at 4 episodes each). Confirmation then re-tests each search's 20 most
  severe candidates, which are almost all unsolvable by the reference policies too. The
  pre-registered metric (confirmed *solvable* failures per 1,000 simulations) therefore
  penalises methods that optimise severity well; CMA-ES scored zero.
- *Change:* every RQ3 search is repeated with a regret objective, f(target) − f(reference),
  where a reference policy flies the same scenarios and seeds. Reference episodes are charged
  to the same 1,200-simulation budget, so candidates per search are halved. Screening,
  de-duplication, confirmation on fresh seeds and the solvability check are unchanged.
- *Reporting:* the original analysis is kept and reported unchanged; the amended analysis is
  reported next to it whatever its outcome. The failure-driven retraining cycles (RQ4) keep
  their original searches, so RQ4 results are unaffected.

**A2 (2026-12-24 IST): BipedalWalker SAC tuning-space defect.**
- *Observed:* the SAC search space varied `train_freq` over {1, 8, 64} while `gradient_steps`
  stayed at its default of 64. Trials with `train_freq` 1 or 8 therefore ran 64 or 8
  gradient updates per environment step instead of one, at about 1 and 7 steps/s against about 88.
  Five such trials had run for about 24 hours without completing 180,000 steps.
- *Change:* the 9 affected trials are re-run with `gradient_steps = train_freq` (one update
  per environment step, as intended and as in the reference configuration), with the same
  sampled values and seeds. The originals are retired, not counted as failures, and are not used
  for promotion or selection. The study keeps its declared 12 trials and 4 promotions. TD3 and
  PPO spaces were not affected.

**D1 (2026-12-24 IST, deviation disclosed, no design change): resume defect in SB3 tuning continuations.**
- *Observed:* a continuation run (rung 1 of successive halving) is seeded from its rung-0 parent.
  The seeding step checked only for `ckpt.pt`, which the SB3 agents (SAC, TD3) never write, so on
  every resume after a preemption it copied the parent's model, metadata and metrics back over the
  run's own newer checkpoint. The replay buffer, which the parent no longer has, was kept.
- *Affected:* the four BipedalWalker TD3 rung-1 trials (t0, t3, t7, t10) and the four
  BipedalWalker SAC rung-1 trials. The TD3 trials were preempted 20 to 24 times each and completed
  only once a single allocation covered the whole 200k-to-800k continuation. Their step counts are
  correct, but each final run started from the rung-0 model with a replay buffer that still held
  transitions from a discarded attempt of the same configuration. All LunarLander continuations
  and the BipedalWalker continuous-PPO ones finished in one attempt and are unaffected.
- *Consequence:* this touches only which configuration is selected. All candidates were affected
  in the same way, and every main, robustness and retraining run trains from scratch and does not
  use this path. The selections stand and are reported with this note.
- *Fix:* seeding happens once per run, and a file the run has re-saved since is never overwritten
  (regression test `test_continuation_seeds_once_and_keeps_newer_own_checkpoint`).
