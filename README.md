# LunarPilot

**Failure-driven robust reinforcement learning and adaptive policy selection under environmental uncertainty.**

[Live demo](https://arihanth26.github.io/LunarLander/) · [Results](https://arihanth26.github.io/LunarLander/#/results) · [Failure Lab](https://arihanth26.github.io/LunarLander/#/failures) · [Research protocol](docs/RESEARCH_PROTOCOL.md) · [Reproduce](#reproduce-the-experiments)

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C) ![Gymnasium](https://img.shields.io/badge/Gymnasium-1.1.1-0081A5) ![Status](https://img.shields.io/badge/experiments-in%20progress-FFAD55)

> **Status (2026-12-23 12:25 IST):** experiments are still running on Georgia Tech's PACE ICE cluster. Every number below is generated from completed runs by `scripts/make_readme.py`; routing, BipedalWalker and later retraining cycles will be added as they finish.

## Demonstration

[![LunarPilot demonstration — recorded episodes from trained policies](assets/videos/lunarpilot_hero.gif)](assets/videos/lunarpilot_hero.mp4)

*42 s, 1080p ([MP4](assets/videos/lunarpilot_hero.mp4)). All footage is rendered from episodes recorded in the Python Gymnasium simulator with trained policies — an autonomous landing, a same-seed comparison of two agents, standard vs. domain-randomised PPO in wind outside the training range, and an automatically discovered failure.*

## Overview

The agent observes eight numbers — position, velocity, attitude, angular rate and two leg-contact sensors — and chooses one of four actions fifty times per second (coast, left or right attitude thruster, main engine). LunarPilot asks what happens when the world changes: wind, turbulence, different gravity, sensor noise and dropout, actuation delay, actuator noise and engine loss. It compares algorithms and training strategies, **automatically searches for conditions that break a trained policy**, retrains on confirmed failures under matched budgets, and routes between specialist policies using only observable context.

A landing counts as successful only when the simulator reports the craft at rest on both legs inside the pad — never by reward alone. A held-out test suite with its own random stream is never read by any tuning, selection or retraining rule.

## Key findings (so far)

1. **PPO is the most reliable algorithm tested:** 95% nominal and 49% out-of-distribution success over 10 seeds. The Stable-Baselines3 reference reaches 97% / 47%, independently validating the original implementation.
2. **Domain randomisation trades nominal for robust performance; curriculum + randomisation avoids the trade-off:** PPO OOD success rises from 49% to 55% with randomisation (nominal 95% → 89%), while curriculum + randomisation reaches 55% OOD at 95% nominal.
3. **Guided search finds confirmed failures that uniform search misses:** at equal budgets TPE confirms 0.47 unique, solvable failures per 1,000 simulations; uniform random search confirmed 0.00. CMA-ES underperformed in this setting (see Limitations).
4. **Failure-driven retraining has not (yet) beaten matched domain randomisation.** After cycle 1, failure-driven PPO reaches 53% OOD success versus 52% for its base policy (overlapping intervals, no clear gain) and 56% for the matched extra-DR control. Further cycles are running and will be reported regardless of outcome.
5. **Small policy networks are latency-bound:** one CPU core trains a DQN learner ~3× faster than a datacenter GPU per learner, which shaped the cluster strategy (see [Training efficiency](#training-efficiency)).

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
| Rainbow-style DQN | 1 | 62% | 92% | 48% | 31% | 242 | 12% |
| SB3 PPO (reference) | 5 | 61% (60–63) | 97% | 47% | 38% | 243 | 22% |
| Dueling Double DQN | 6 | 46% (36–53) | 79% | 31% | 21% | 165 | 33% |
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

| Method | Searches | Confirmed solvable failures / 1,000 sims | Screening failures / 1,000 sims | Sims to first confirmed failure |
|---|---|---|---|---|
| TPE | 34 | 0.47 | 248.0 | 52 |
| CMA-ES | 34 | 0.00 | 246.9 | none found |
| Cross-entropy method | 24 | 0.17 | 248.1 | 41 |
| Latin hypercube | 24 | 0.07 | 228.2 | 318 |
| Uniform random | 24 | 0.00 | 227.3 | none found |

## Failure-driven retraining

| Policy | Seeds | Nominal | OOD (95% CI) | Worst group |
|---|---|---|---|---|
| Standard (base policy, cycle 0) | 5 | 95% | 52% (50–54) | 45% |
| Domain randomisation | 5 | 91% | 57% (55–59) | 48% |
| Failure-driven, cycle 1 | 5 | 96% | 53% (51–56) | 45% |
| Diversity-aware failure-driven, cycle 1 | 5 | 97% | 54% (52–56) | 46% |
| Extra standard training (matched steps, c1) | 5 | 98% | 51% (49–53) | 42% |
| Extra DR training (matched steps, c1) | 5 | 99% | 56% (54–59) | 48% |
| Extra standard (matched total sims, c1) | 5 | 99% | 53% (51–55) | 46% |
| Extra DR (matched total sims, c1) | 5 | 98% | 59% (57–61) | 52% |

Controls warm-start from the same base policy with the same training steps (matched A) or with discovery simulations added (matched B).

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

Experiments run on **Georgia Tech PACE ICE** through a self-managing pipeline: a file-based task queue, packing workers inside Slurm allocations, and a small controller job that plans dependent experiments from completed results (e.g. tuned hyperparameters → 10-seed benchmarks → failure search → retraining cycles), keeps the queue filled within the account's QOS limits (concurrent GPU-minutes, submitted jobs), prefers the fastest free GPU type, and checkpoints every task before its walltime so it resumes in a later allocation. So far: **1,915 tasks** — 519 training runs, 177 tuning trials, 251,460 evaluation episodes, 114 task-hours.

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
- CMA-ES with restarts found no confirmed failures within budget in this space; this is under investigation and reported as observed.
- The website's replays are recorded Python episodes; it does not claim browser physics reproduces Gymnasium scores.

## Author

**Arihanth Jayavijayan** — Georgia Institute of Technology

## Acknowledgments

Gymnasium and Box2D, Stable-Baselines3, Optuna, CMA, PyTorch. Presentation inspired by the clarity of [juliankappler/lunar-lander](https://github.com/juliankappler/lunar-lander); all code, artwork, results and text here are original. Compute: PACE ICE at Georgia Tech.
