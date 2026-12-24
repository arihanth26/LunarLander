# LunarPilot

**Failure-driven robust reinforcement learning and adaptive policy selection under environmental uncertainty.**

[Live demo](https://arihanth26.github.io/LunarLander/) · [Results](https://arihanth26.github.io/LunarLander/#/results) · [Failure Lab](https://arihanth26.github.io/LunarLander/#/failures) · [Research protocol](docs/RESEARCH_PROTOCOL.md) · [Reproduce](#reproduce-the-experiments)

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C) ![Gymnasium](https://img.shields.io/badge/Gymnasium-1.1.1-0081A5) ![Status](https://img.shields.io/badge/experiments-in%20progress-FFAD55)

> **Status (2026-12-24 15:41 IST):** experiments are still running on Georgia Tech's PACE ICE cluster. Every number below is generated from completed runs by `scripts/make_readme.py`; LunarLander retraining and routing are complete; BipedalWalker results will be added as they finish.

## Demonstration

[![LunarPilot demonstration — recorded episodes from trained policies](assets/videos/lunarpilot_hero.gif)](assets/videos/lunarpilot_hero.mp4)

*42 s, 1080p ([MP4](assets/videos/lunarpilot_hero.mp4)). All footage is rendered from episodes recorded in the Python Gymnasium simulator with trained policies — an autonomous landing, a same-seed comparison of two agents, standard vs. domain-randomised PPO in wind outside the training range, and an automatically discovered failure.*

## Overview

The agent observes eight numbers — position, velocity, attitude, angular rate and two leg-contact sensors — and chooses one of four actions fifty times per second (coast, left or right attitude thruster, main engine). LunarPilot asks what happens when the world changes: wind, turbulence, different gravity, sensor noise and dropout, actuation delay, actuator noise and engine loss. It compares algorithms and training strategies, **automatically searches for conditions that break a trained policy**, retrains on confirmed failures under matched budgets, and routes between specialist policies using only observable context.

A landing counts as successful only when the simulator reports the craft at rest on both legs inside the pad — never by reward alone. A held-out test suite with its own random stream is never read by any tuning, selection or retraining rule.

## Key findings (so far)

1. **PPO is the most reliable algorithm tested:** 95% nominal and 49% out-of-distribution success over 10 seeds. The Stable-Baselines3 reference reaches 97% / 47%, independently validating the original implementation.
2. **Domain randomisation trades nominal for robust performance; curriculum + randomisation avoids the trade-off:** PPO OOD success rises from 49% to 55% with randomisation (nominal 95% → 89%), while curriculum + randomisation reaches 55% OOD at 95% nominal.
3. **With a fair objective, guided failure search does not beat random search.** The pre-registered severity objective mostly surfaced *impossible* scenarios (even robust reference policies fail there), so it scored CMA-ES at zero. Under the documented amendment that scores how much worse the target does than a reference policy, every method finds 4–30× more confirmed solvable failures: CEM 2.26, CMA-ES 2.22, LHS 2.05, uniform random 1.84 and TPE 1.01 per 1,000 simulations. No guided method reaches the pre-registered 1.5× advantage over random, so the RQ3 hypothesis is **not supported**; CEM finds its first confirmed failure soonest.
4. **Failure-driven retraining helps the value-based agent but not PPO.** Paired over 5 seeds at the pre-registered cycle 3, failure-driven Double DQN beats matched extra standard training by +20.3 (+12.3 to +27.9) pp OOD (5/5 seeds), at a nominal cost of −23.2 (−31.8 to −11.0) pp. Against matched DR its OOD success is level (+4.0 (−7.7 to +15.7) pp) while nominal success is +19.6 (−4.6 to +44.6) pp higher. For PPO it beats extra standard training (+5.5 (+3.3 to +7.7) pp) but trails matched DR (−3.2 (−5.5 to −1.5) pp). The RQ4 hypothesis (beat both standard and DR controls) is therefore **not supported** as stated; failure-driven training is a nominal-preserving alternative to DR for the value-based agent.
5. **A context router beats the best single policy offline, not yet in closed loop.** Choosing among 12 policies from 25 steps of observable context, the router MLP gains +5.7 (+2.3 to +9.2) pp at 0.10 ms per decision. Flying the episodes itself, the episode-level router is ahead by +3.3 (−4.2 to +10.9) pp on 300 episodes, within noise, and online switching does not help.
6. **Small policy networks are latency-bound:** one CPU core trains a DQN learner ~3× faster than a datacenter GPU per learner, which shaped the cluster strategy (see [Training efficiency](#training-efficiency)).

## Interactive website

**https://arihanth26.github.io/LunarLander/** — Agent Arena (synchronised same-seed comparisons with telemetry and the first decision divergence), training explorer with confidence bands and CSV export, robustness sweeps, the Failure Discovery Lab and research write-up.

| Mission | Agent Arena | Results |
|---|---|---|
| ![Home](assets/images/screens/home-desktop.png) | ![Arena](assets/images/screens/arena-desktop.png) | ![Results](assets/images/screens/results-desktop.png) |

## Research questions

| | Question |
|---|---|
| RQ1 | Which algorithms provide the best sample efficiency, training stability and landing reliability? |
| RQ2 | Does domain randomisation improve performance under previously unseen conditions? |
| RQ3 | Can optimisation-guided failure discovery identify weaknesses more efficiently than random search? |
| RQ4 | Does failure-driven retraining improve unseen-condition robustness under matched total simulation budgets? |
| RQ5 | Can a context-aware policy router outperform the strongest individual policy under heterogeneous conditions? |
| RQ6 | Do the findings generalise across LunarLander and BipedalWalker? |
| RQ7 | What trade-offs exist between reliability, compute, model size and inference latency? |

Hypotheses, budgets, metrics and statistics were fixed before large-scale runs in [docs/RESEARCH_PROTOCOL.md](docs/RESEARCH_PROTOCOL.md).

## Algorithms

| Family | Implementations | Origin |
|---|---|---|
| Value-based | DQN, Double DQN, Dueling Double DQN, Rainbow-style DQN (double, dueling, prioritised replay + IS, n-step, noisy nets, C51) | original PyTorch |
| Policy gradient | A2C, PPO (discrete and continuous, GAE, clipping, KL stop) | original PyTorch |
| Continuous control | SAC, TD3 | Stable-Baselines3 2.6 |
| Reference checks | SB3 DQN, SB3 PPO | Stable-Baselines3 2.6 |
| Baselines | random, Gymnasium heuristic controller | — |

## Algorithm comparison

Held-out test suite: 100 episodes in each of five groups (nominal, in-distribution, mild OOD, severe OOD, combined OOD) per seed; 95% bootstrap CIs over seeds. Algorithms with fewer seeds are still training.

| Agent | Seeds | Overall success (95% CI) | Nominal | OOD | Worst group | Return IQM | Crash rate |
|---|---|---|---|---|---|---|---|
| PPO | 10 | 62% (60–64) | 95% | 49% | 42% | 253 | 16% |
| SB3 PPO (reference) | 5 | 61% (60–63) | 97% | 47% | 38% | 243 | 22% |
| Dueling Double DQN | 10 | 43% (37–49) | 80% | 28% | 19% | 164 | 36% |
| Rainbow-style DQN | 10 | 42% (29–52) | 72% | 30% | 21% | 185 | 24% |
| DQN | 10 | 40% (34–46) | 78% | 24% | 16% | 150 | 19% |
| Heuristic controller | 1 | 34% | 50% | 26% | 20% | 155 | 42% |
| Double DQN | 10 | 30% (25–37) | 81% | 14% | 11% | 137 | 30% |
| SB3 DQN (reference) | 5 | 26% (23–30) | 74% | 10% | 6% | 118 | 36% |
| A2C | 10 | 20% (14–25) | 33% | 13% | 8% | 57 | 48% |
| Random | 1 | 0% | 0% | 0% | 0% | -175 | 89% |

**Continuous control (LunarLanderContinuous)**

| Agent | Seeds | Overall success (95% CI) | Nominal | OOD | Worst group | Return IQM | Crash rate |
|---|---|---|---|---|---|---|---|
| PPO (continuous) | 5 | 61% (57–65) | 92% | 49% | 36% | 244 | 10% |
| Heuristic controller | 1 | 58% | 93% | 45% | 40% | 266 | 16% |
| SAC | 5 | 46% (41–51) | 66% | 35% | 26% | 216 | 16% |
| TD3 | 5 | 46% (42–49) | 62% | 38% | 30% | 204 | 18% |
| Random | 1 | 0% | 0% | 0% | 0% | -239 | 67% |

## Domain randomisation and curriculum learning

Same tuned hyperparameters and training budget for every strategy (PPO):

| Strategy | Seeds | Nominal | OOD (95% CI) | Worst group |
|---|---|---|---|---|
| Standard | 10 | 95% | 49% (47–52) | 42% |
| Domain randomisation | 8 | 89% | 55% (52–57) | 44% |
| Fixed curriculum | 8 | 76% | 41% (27–53) | 32% |
| Adaptive curriculum | 8 | 93% | 55% (51–58) | 44% |
| Curriculum + DR | 8 | 95% | 55% (53–58) | 46% |
| DR: wind only | 4 | 96% | 52% (49–55) | 42% |
| DR: gravity only | 4 | 94% | 50% (47–52) | 42% |
| DR: sensors only | 4 | 95% | 51% (48–53) | 42% |
| DR: actuation only | 4 | 98% | 49% (48–51) | 39% |
| DR: engine only | 4 | 95% | 49% (48–51) | 42% |

## Automatic failure discovery

Eight-dimensional disturbance space, 1,200 simulations per search; candidates are screened on 4 episodes, deduplicated, confirmed on 20 fresh seeds and counted only if a reference robust policy can still land (impossible scenarios are reported separately).

**Amended analysis (solvability-aware objective, [amendment A1](docs/RESEARCH_PROTOCOL.md#amendments))**

| Method | Searches | Confirmed solvable failures / 1,000 sims (95% CI) | Confirmed but unsolvable (per search) | Sims to first confirmed failure |
|---|---|---|---|---|
| TPE | 24 | 1.01 (0.62–1.42) | 18.6 | 407 |
| CMA-ES | 24 | 2.22 (1.42–3.12) | 16.5 | 448 |
| Cross-entropy method | 24 | 2.26 (1.77–2.81) | 16.2 | 151 |
| Latin hypercube | 24 | 2.05 (1.46–2.67) | 17.0 | 357 |
| Uniform random | 24 | 1.84 (1.28–2.40) | 17.5 | 253 |

**Original pre-registered analysis (severity objective)**

| Method | Searches | Confirmed solvable failures / 1,000 sims (95% CI) | Confirmed but unsolvable (per search) | Sims to first confirmed failure |
|---|---|---|---|---|
| TPE | 34 | 0.47 (0.20–0.81) | 19.6 | 52 |
| CMA-ES | 34 | 0.00 (0.00–0.00) | 20.0 | none found |
| Cross-entropy method | 24 | 0.17 (0.03–0.35) | 19.8 | 41 |
| Latin hypercube | 24 | 0.07 (0.00–0.17) | 19.9 | 318 |
| Uniform random | 24 | 0.00 (0.00–0.00) | 20.0 | none found |

## Failure-driven retraining

Each cycle searches for failures of the current policy (TPE + CMA-ES, 600 simulations each), confirms them, and retrains for 40% of the base budget on a 40/30/30 mix of nominal, randomised and discovered scenarios. Every control warm-starts from the same cycle-0 policy as the failure-driven run of that seed, so the tables report **paired differences (failure-driven minus control)** at the pre-registered cycle 3, bootstrapped over 5 seeds. Matched-steps controls get the same training steps; matched-total controls also get the discovery simulations as extra training. With 5 seeds an exact two-sided Wilcoxon test cannot go below p = 0.0625, so the intervals and win counts carry the evidence. The website also shows each seed's cycle selected on the validation split: it leads to the same conclusions, and for Double DQN it additionally beats matched-steps DR on OOD success (+12.0 (+5.3 to +19.9) pp).

**Double DQN**

| Compared with | Δ OOD success, pp (95% CI) | Δ worst group, pp | Δ nominal, pp | Seeds won (OOD) |
|---|---|---|---|---|
| Extra standard training, matched steps | +20.3 (+12.3 to +27.9) | +12.0 (+6.0 to +17.8) | −23.2 (−31.8 to −11.0) | 5/5 |
| Extra standard training, matched total sims | +20.8 (+10.9 to +30.8) | +14.6 (+9.0 to +20.2) | −13.4 (−32.0 to +7.0) | 5/5 |
| Extra DR training, matched steps | +4.0 (−7.7 to +15.7) | −0.4 (−10.6 to +8.4) | +19.6 (−4.6 to +44.6) | 3/5 |
| Extra DR training, matched total sims | +1.5 (−5.2 to +9.3) | +1.8 (−1.4 to +5.0) | +34.8 (+13.8 to +48.4) | 2/5 |
| Cycle-0 standard policy | +18.1 (+13.1 to +23.1) | +9.6 (+5.2 to +13.6) | −13.4 (−35.8 to +10.6) | 5/5 |
| DR policy (full budget) | +1.7 (−14.6 to +13.8) | +0.6 (−13.8 to +11.8) | +29.2 (−2.6 to +61.0) | 4/5 |

**PPO**

| Compared with | Δ OOD success, pp (95% CI) | Δ worst group, pp | Δ nominal, pp | Seeds won (OOD) |
|---|---|---|---|---|
| Extra standard training, matched steps | +5.5 (+3.3 to +7.7) | +3.8 (+2.2 to +6.0) | −0.8 (−3.0 to +1.2) | 5/5 |
| Extra standard training, matched total sims | +3.1 (−0.5 to +7.5) | +0.8 (−5.4 to +6.8) | −1.8 (−3.4 to −0.2) | 4/5 |
| Extra DR training, matched steps | −3.2 (−5.5 to −1.5) | −4.0 (−7.6 to −0.2) | +1.8 (−0.6 to +4.2) | 0/5 |
| Extra DR training, matched total sims | −3.0 (−5.3 to −0.6) | −4.0 (−5.8 to −1.8) | +1.0 (−0.2 to +2.2) | 1/5 |
| Cycle-0 standard policy | +4.6 (+1.5 to +7.6) | +1.4 (−1.8 to +5.8) | +2.4 (+0.0 to +4.8) | 4/5 |
| DR policy (full budget) | +0.1 (−2.1 to +2.7) | −1.4 (−3.8 to +2.4) | +7.2 (+1.0 to +14.4) | 2/5 |

## Adaptive policy routing

A router watches the first 25 steps of an episode (flown by a fallback policy) and picks one of 12 trained policies from observable context only. Offline comparison on 600 router-eval scenarios on which every candidate was flown (paired):

| Selector | Success | Worst group | Δ vs best single policy, pp (95% CI) | Latency |
|---|---|---|---|---|
| Best single policy (chosen on router-train) | 65.8% | 42.5% | reference | — |
| Hand-written rules | 41.8% | 16.7% | −24.0 (−28.5 to −19.2) | — |
| Logistic regression | 72.2% | 50.8% | +6.3 (+2.7 to +9.8) | 6.20 ms |
| Gradient-boosted trees | 69.8% | 43.3% | +4.0 (+0.5 to +7.7) | 30.69 ms |
| Router MLP (PyTorch → ONNX) | 71.5% | 48.3% | +5.7 (+2.3 to +9.2) | 0.10 ms |
| LinUCB bandit | 66.8% | 40.0% | +1.0 (−2.0 to +4.3) | — |
| Privileged oracle (hidden parameters) | 69.8% | 45.0% | +4.0 (+0.3 to +7.5) | — |
| Retrospective oracle (upper bound) | 89.5% | 70.8% | +23.7 (+20.3 to +27.2) | — |

## Training efficiency

| Configuration | Steps/s per learner | Aggregate steps/s | Hardware |
|---|---|---|---|
| `lunar/dqn/cpu/k1` | 1341 | 1243 | INTEL(R) XEON(R) GOLD 6548Y+ |
| `lunar/dqn/cuda/k1` | 429 | 404 | NVIDIA L40S |
| `lunar/dqn/cuda/k4` | 429 | 1589 | NVIDIA L40S |
| `lunar/rainbow/cpu/k1` | 412 | 393 | INTEL(R) XEON(R) GOLD 6548Y+ |
| `lunar/rainbow/cuda/k1` | 128 | 123 | NVIDIA A100-PCIE-40GB |
| `lunar/ppo/cpu/k1` | 3583 | 3305 | INTEL(R) XEON(R) GOLD 6548Y+ |
| `lunar/ppo/cuda/k1` | 950 | 901 | NVIDIA A40 |
| `walker/sac/cpu/k1` | 40 | 40 | Intel(R) Xeon(R) Gold 6226 CPU @ 2.70GHz |
| `walker/sac/cuda/k4` | 45 | 179 | NVIDIA A40 |

## HPC experimentation

Experiments run on **Georgia Tech PACE ICE** through a self-managing pipeline: a file-based task queue, packing workers inside Slurm allocations, and a small controller job that plans dependent experiments from completed results (e.g. tuned hyperparameters → 10-seed benchmarks → failure search → retraining cycles), keeps the queue filled within the account's QOS limits (concurrent GPU-minutes, submitted jobs), prefers the fastest free GPU type, and checkpoints every task before its walltime so it resumes in a later allocation. So far: **3,060 tasks** — 733 training runs, 185 tuning trials, 390,040 evaluation episodes, 321 task-hours.

```mermaid
flowchart LR
  P[Planner\nexperiment graph] -->|tasks| Q[(File queue)]
  C[Controller job] --> P
  C -->|sbatch within QOS| W1[GPU-node workers]
  C -->|sbatch| W2[CPU workers]
  Q --> W1 & W2
  W1 & W2 -->|results, checkpoints| O[(Outputs)]
  O --> P
  O --> S[Status / ETA]
  O --> A[Aggregation] --> WEB[Website · README · report]
```

## Repository structure

```
src/lunarpilot/      environments, agents, buffers, networks, training, evaluation,
                     failure_search, curriculum, routing, orchestration
scripts/             deploy, remote status, data aggregation, replays, videos, README
configs/cluster/     PACE ICE limits and worker sizing
tests/               unit tests (Bellman targets, Double DQN, C51, PER, n-step, GAE, wrappers) + pipeline test
website/             React + TypeScript + Vite site (GitHub Pages)
docs/                research protocol and engineering notes
```

## Installation

```bash
python -m pip install uv
python -m uv venv .venv && python -m uv pip install -e ".[dev]"
python -m pytest -q tests
```

## Train and evaluate an agent

```bash
python -m lunarpilot.training.run spec.json      # spec: env, algo, strategy, seed, steps, hp, out
```

## Run the website

```bash
cd website && npm install && npm run dev
```

## Reproduce the experiments

```bash
python scripts/deploy_remote.py     # upload code to the cluster
python scripts/remote.py resume     # start the controller (idempotent)
python scripts/remote.py status     # live wave status and ETA
python scripts/remote.py collect    # pull results (no checkpoints)
python scripts/build_site_data.py && python scripts/make_readme.py
```

## Limitations

- Results are interim; seeds still training are excluded, and some cells have few seeds.
- Two environments cannot establish universal generalisation.
- Delay, dropout and sensor-noise models are idealised wrappers; gravity, wind, engine efficiency and friction use exact simulator parameters.
- The pre-registered failure-search objective rewarded severity alone and mostly found unsolvable scenarios; both the original and the amended (solvability-aware) analyses are reported.
- The BipedalWalker SAC tuning space had a defect (update ratio varied with `train_freq`); the 9 affected trials were re-run as documented in amendment A2.
- Domain randomisation with the hyperparameters tuned for standard training degrades Double DQN's nominal success sharply; part of the failure-driven advantage over the DR controls for Double DQN reflects that weakness of DR for this agent, not only a strength of failure-driven training.
- Five seeds per retraining arm; differences of a few points are within noise.
- The closed-loop router comparison stored only aggregate outcomes, so its interval is a conservative unpaired approximation.
- The website's replays are recorded Python episodes; it does not claim browser physics reproduces Gymnasium scores.

## Author

**Arihanth Jayavijayan** — Georgia Institute of Technology

## Acknowledgments

Gymnasium and Box2D, Stable-Baselines3, Optuna, CMA, PyTorch. Presentation inspired by the clarity of [juliankappler/lunar-lander](https://github.com/juliankappler/lunar-lander); all code, artwork, results and text here are original. Compute: PACE ICE at Georgia Tech.
