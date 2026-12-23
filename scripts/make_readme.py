"""Generate README.md from website/public/data/results.json so README and website agree.

    python scripts/make_readme.py
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
D = json.loads((REPO / "website" / "public" / "data" / "results.json").read_text())
SITE = "https://arihanth26.github.io/LunarLander/"
STRAT = {"standard": "Standard", "dr": "Domain randomisation", "curriculum": "Fixed curriculum",
         "adaptive_curriculum": "Adaptive curriculum", "curriculum_dr": "Curriculum + DR", "dr_wind": "DR: wind only",
         "dr_gravity": "DR: gravity only", "dr_obs": "DR: sensors only", "dr_act": "DR: actuation only", "dr_engine": "DR: engine only"}
METHOD = {"tpe": "TPE", "cmaes": "CMA-ES", "cem": "Cross-entropy method", "lhs": "Latin hypercube", "random": "Uniform random"}


def p(c, d=0):
    return "—" if not c else f"{100 * c[0]:.{d}f}%"


def pci(c):
    return "—" if not c else (f"{100 * c[0]:.0f}% ({100 * c[1]:.0f}–{100 * c[2]:.0f})" if c[1] != c[2] else f"{100 * c[0]:.0f}%")


def n(c, d=0):
    return "—" if not c else f"{c[0]:.{d}f}"


def algo_table(env):
    rows = sorted(D["algorithms"].get(env, {}).items(), key=lambda kv: -(kv[1].get("success") or [0])[0])
    out = ["| Agent | Seeds | Overall success (95% CI) | Nominal | OOD | Worst group | Return IQM | Crash rate |",
           "|---|---|---|---|---|---|---|---|"]
    for k, v in rows:
        out.append(f"| {v.get('name', k)} | {v['n_seeds']} | {pci(v.get('success'))} | {p(v.get('g_nominal'))} | {p(v.get('ood'))} | "
                   f"{p(v.get('worst_group'))} | {n(v.get('iqm'))} | {p(v.get('crash'))} |")
    return "\n".join(out)


def strat_table(algo):
    s = D["strategies"].get(algo, {})
    out = ["| Strategy | Seeds | Nominal | OOD (95% CI) | Worst group |", "|---|---|---|---|---|"]
    for k, name in STRAT.items():
        if k in s:
            v = s[k]
            out.append(f"| {name} | {v['n_seeds']} | {p(v.get('g_nominal'))} | {pci(v.get('ood'))} | {p(v.get('worst_group'))} |")
    return "\n".join(out)


def search_table():
    out = ["| Method | Searches | Confirmed solvable failures / 1,000 sims | Screening failures / 1,000 sims | Sims to first confirmed failure |",
           "|---|---|---|---|---|"]
    for k, name in METHOD.items():
        v = D["search"].get(k)
        if v:
            first = v.get("first_confirmed_sims")
            out.append(f"| {name} | {v['n']} | {n(v.get('confirmed_per_1000_sims'), 2)} | {n(v.get('screen_failures_per_1000_sims'), 1)} | "
                       f"{n(first) if first else 'none found'} |")
    return "\n".join(out)


def fd_table():
    fd = D["failure_driven"].get("ppo", {})
    names = [("standard/c0", "Standard (base policy, cycle 0)"), ("dr/c0", "Domain randomisation"),
             ("fd/c1", "Failure-driven, cycle 1"), ("fddiv/c1", "Diversity-aware failure-driven, cycle 1"),
             ("fd/c2", "Failure-driven, cycle 2"), ("fddiv/c2", "Diversity-aware failure-driven, cycle 2"),
             ("fd/c3", "Failure-driven, cycle 3"), ("xstd_steps/c1", "Extra standard training (matched steps, c1)"),
             ("xdr_steps/c1", "Extra DR training (matched steps, c1)"), ("xstd_total/c1", "Extra standard (matched total sims, c1)"),
             ("xdr_total/c1", "Extra DR (matched total sims, c1)")]
    out = ["| Policy | Seeds | Nominal | OOD (95% CI) | Worst group |", "|---|---|---|---|---|"]
    for k, name in names:
        if k in fd:
            v = fd[k]
            out.append(f"| {name} | {v['n_seeds']} | {p(v.get('g_nominal'))} | {pci(v.get('ood'))} | {p(v.get('worst_group'))} |")
    return "\n".join(out)


def bench_table():
    keep = ["lunar/dqn/cpu/k1", "lunar/dqn/cuda/k1", "lunar/dqn/cuda/k4", "lunar/rainbow/cpu/k1", "lunar/rainbow/cuda/k1",
            "lunar/ppo/cpu/k1", "lunar/ppo/cuda/k1", "walker/sac/cpu/k1", "walker/sac/cuda/k4"]
    b = {x["key"]: x for x in D["benchmark"]}
    out = ["| Configuration | Steps/s per learner | Aggregate steps/s | Hardware |", "|---|---|---|---|"]
    for k in keep:
        if k in b:
            out.append(f"| `{k}` | {b[k]['per_learner_sps']:.0f} | {b[k]['aggregate_sps']:.0f} | {b[k]['hardware']} |")
    return "\n".join(out)


def main():
    a = D["algorithms"]["lunar"]
    ppo, sb3 = a.get("ppo", {}), a.get("sb3_ppo", {})
    s = D["strategies"].get("ppo", {})
    c = D["compute"]
    fd = D["failure_driven"].get("ppo", {})
    best_search = max(D["search"].items(), key=lambda kv: (kv[1].get("confirmed_per_1000_sims") or [0])[0])
    txt = f"""# LunarPilot

**Failure-driven robust reinforcement learning and adaptive policy selection under environmental uncertainty.**

[Live demo]({SITE}) · [Results]({SITE}#/results) · [Failure Lab]({SITE}#/failures) · [Research protocol](docs/RESEARCH_PROTOCOL.md) · [Reproduce](#reproduce-the-experiments)

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C) ![Gymnasium](https://img.shields.io/badge/Gymnasium-1.1.1-0081A5) ![Status](https://img.shields.io/badge/experiments-in%20progress-FFAD55)

> **Status ({D['generated']}):** experiments are still running on Georgia Tech's PACE ICE cluster. Every number below is generated from completed runs by `scripts/make_readme.py`; routing, BipedalWalker and later retraining cycles will be added as they finish.

## Demonstration

[![LunarPilot demonstration — recorded episodes from trained policies](assets/videos/lunarpilot_hero.gif)](assets/videos/lunarpilot_hero.mp4)

*42 s, 1080p ([MP4](assets/videos/lunarpilot_hero.mp4)). All footage is rendered from episodes recorded in the Python Gymnasium simulator with trained policies — an autonomous landing, a same-seed comparison of two agents, standard vs. domain-randomised PPO in wind outside the training range, and an automatically discovered failure.*

## Overview

The agent observes eight numbers — position, velocity, attitude, angular rate and two leg-contact sensors — and chooses one of four actions fifty times per second (coast, left or right attitude thruster, main engine). LunarPilot asks what happens when the world changes: wind, turbulence, different gravity, sensor noise and dropout, actuation delay, actuator noise and engine loss. It compares algorithms and training strategies, **automatically searches for conditions that break a trained policy**, retrains on confirmed failures under matched budgets, and routes between specialist policies using only observable context.

A landing counts as successful only when the simulator reports the craft at rest on both legs inside the pad — never by reward alone. A held-out test suite with its own random stream is never read by any tuning, selection or retraining rule.

## Key findings (so far)

1. **PPO is the most reliable algorithm tested:** {p(ppo.get('g_nominal'))} nominal and {p(ppo.get('ood'))} out-of-distribution success over {ppo.get('n_seeds')} seeds. The Stable-Baselines3 reference reaches {p(sb3.get('g_nominal'))} / {p(sb3.get('ood'))}, independently validating the original implementation.
2. **Domain randomisation trades nominal for robust performance; curriculum + randomisation avoids the trade-off:** PPO OOD success rises from {p(s.get('standard', {}).get('ood'))} to {p(s.get('dr', {}).get('ood'))} with randomisation (nominal {p(s.get('standard', {}).get('g_nominal'))} → {p(s.get('dr', {}).get('g_nominal'))}), while curriculum + randomisation reaches {p(s.get('curriculum_dr', {}).get('ood'))} OOD at {p(s.get('curriculum_dr', {}).get('g_nominal'))} nominal.
3. **Guided search finds confirmed failures that uniform search misses:** at equal budgets {METHOD[best_search[0]]} confirms {n(best_search[1].get('confirmed_per_1000_sims'), 2)} unique, solvable failures per 1,000 simulations; uniform random search confirmed {n(D['search'].get('random', {}).get('confirmed_per_1000_sims'), 2)}. CMA-ES underperformed in this setting (see Limitations).
4. **Failure-driven retraining has not (yet) beaten matched domain randomisation.** After cycle 1, failure-driven PPO reaches {p(fd.get('fd/c1', {}).get('ood'))} OOD success versus {p(fd.get('standard/c0', {}).get('ood'))} for its base policy (overlapping intervals, no clear gain) and {p(fd.get('xdr_steps/c1', {}).get('ood'))} for the matched extra-DR control. Further cycles are running and will be reported regardless of outcome.
5. **Small policy networks are latency-bound:** one CPU core trains a DQN learner ~3× faster than a datacenter GPU per learner, which shaped the cluster strategy (see [Training efficiency](#training-efficiency)).

## Interactive website

**{SITE}** — Agent Arena (synchronised same-seed comparisons with telemetry and the first decision divergence), training explorer with confidence bands and CSV export, robustness sweeps, the Failure Discovery Lab and research write-up.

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

{algo_table('lunar')}

**Continuous control (LunarLanderContinuous)**

{algo_table('lunar_cont')}

## Domain randomisation and curriculum learning

Same tuned hyperparameters and training budget for every strategy (PPO):

{strat_table('ppo')}

## Automatic failure discovery

Eight-dimensional disturbance space, 1,200 simulations per search; candidates are screened on 4 episodes, deduplicated, confirmed on 20 fresh seeds and counted only if a reference robust policy can still land (impossible scenarios are reported separately).

{search_table()}

## Failure-driven retraining

{fd_table()}

Controls warm-start from the same base policy with the same training steps (matched A) or with discovery simulations added (matched B).

## Training efficiency

{bench_table()}

## HPC experimentation

Experiments run on **Georgia Tech PACE ICE** through a self-managing pipeline: a file-based task queue, packing workers inside Slurm allocations, and a small controller job that plans dependent experiments from completed results (e.g. tuned hyperparameters → 10-seed benchmarks → failure search → retraining cycles), keeps the queue filled within the account's QOS limits (concurrent GPU-minutes, submitted jobs), prefers the fastest free GPU type, and checkpoints every task before its walltime so it resumes in a later allocation. So far: **{c['tasks_done']:,} tasks** — {c['training_runs']} training runs, {c['hpo_trials']} tuning trials, {c['evaluation_episodes']:,} evaluation episodes, {c['task_core_minutes'] / 60:,.0f} task-hours.

```mermaid
flowchart LR
  P[Planner\\nexperiment graph] -->|tasks| Q[(File queue)]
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
"""
    (REPO / "README.md").write_text(txt, encoding="utf-8")
    print("README.md written", len(txt), "chars")


if __name__ == "__main__":
    main()
