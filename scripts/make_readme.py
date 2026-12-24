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


def search_table(key="search"):
    out = ["| Method | Searches | Confirmed solvable failures / 1,000 sims (95% CI) | Confirmed but unsolvable (per search) | Sims to first confirmed failure |",
           "|---|---|---|---|---|"]
    for k, name in METHOD.items():
        v = D.get(key, {}).get(k)
        if v:
            first = v.get("first_confirmed_sims")
            c = v.get("confirmed_per_1000_sims")
            ci = f"{c[0]:.2f} ({c[1]:.2f}–{c[2]:.2f})" if c else "—"
            out.append(f"| {name} | {v['n']} | {ci} | {n(v.get('confirmed_unsolvable'), 1)} | {n(first) if first else 'none found'} |")
    return "\n".join(out)


CTRL = {"xstd_steps": "Extra standard training, matched steps", "xstd_total": "Extra standard training, matched total sims",
        "xdr_steps": "Extra DR training, matched steps", "xdr_total": "Extra DR training, matched total sims",
        "standard_c0": "Cycle-0 standard policy", "dr_c0": "DR policy (full budget)"}


def pp(c):
    """signed percentage-point difference with CI"""
    if not c:
        return "—"
    s = lambda v: f"{'+' if v >= 0 else '−'}{abs(100 * v):.1f}"  # noqa: E731
    return f"{s(c[0])} ({s(c[1])} to {s(c[2])})"


def fd_table(algo):
    cmp = D.get("fd_compare", {}).get(algo)
    if not cmp:
        return "_pending_"
    out = ["| Compared with | Δ OOD success, pp (95% CI) | Δ worst group, pp | Δ nominal, pp | Seeds won (OOD) |",
           "|---|---|---|---|---|"]
    for ctl, name in CTRL.items():
        v = cmp["fixed"].get(f"fd_vs_{ctl}")
        if v:
            out.append(f"| {name} | {pp(v['ood']['diff'])} | {pp(v['worst_group']['diff'])} | {pp(v['nominal']['diff'])} | "
                       f"{v['ood']['wins']}/{v['ood']['n']} |")
    return "\n".join(out)


def router_table():
    off = D.get("routing", {}).get("offline")
    if not off:
        return "_pending_"
    names = {"best_fixed": "Best single policy (chosen on router-train)", "rules": "Hand-written rules", "logreg": "Logistic regression",
             "gbt": "Gradient-boosted trees", "router_mlp": "Router MLP (PyTorch → ONNX)", "linucb": "LinUCB bandit",
             "privileged_oracle": "Privileged oracle (hidden parameters)", "retrospective_oracle": "Retrospective oracle (upper bound)"}
    out = ["| Selector | Success | Worst group | Δ vs best single policy, pp (95% CI) | Latency |", "|---|---|---|---|---|"]
    for k, name in names.items():
        v = off["table"].get(k)
        if v:
            d = "reference" if k == "best_fixed" else pp([v["delta_vs_best_fixed"], *v["delta_ci95"]])
            lat = f"{v['latency_ms']:.2f} ms" if v.get("latency_ms") else "—"
            out.append(f"| {name} | {p([v['success']], 1)} | {p([v['worst_group']], 1)} | {d} | {lat} |")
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
    fdc = D.get("fd_compare", {})
    fdp = {k[6:]: v for k, v in fdc.get("ppo", {}).get("fixed", {}).items() if k.startswith("fd_vs_")}
    fdq = {k[6:]: v for k, v in fdc.get("double_dqn", {}).get("fixed", {}).items() if k.startswith("fd_vs_")}
    rt = D.get("routing", {}).get("offline", {}).get("table", {})
    cl = D.get("routing", {}).get("closed_loop", {})
    cpk = lambda m: n(D.get('search_regret', {}).get(m, {}).get('confirmed_per_1000_sims'), 2)  # noqa: E731
    txt = f"""# LunarPilot

**Failure-driven robust reinforcement learning and adaptive policy selection under environmental uncertainty.**

[Live demo]({SITE}) · [Results]({SITE}#/results) · [Failure Lab]({SITE}#/failures) · [Research protocol](docs/RESEARCH_PROTOCOL.md) · [Reproduce](#reproduce-the-experiments)

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C) ![Gymnasium](https://img.shields.io/badge/Gymnasium-1.1.1-0081A5) ![Status](https://img.shields.io/badge/experiments-in%20progress-FFAD55)

> **Status ({D['generated']}):** experiments are still running on Georgia Tech's PACE ICE cluster. Every number below is generated from completed runs by `scripts/make_readme.py`; LunarLander retraining and routing are complete; BipedalWalker results will be added as they finish.

## Demonstration

[![LunarPilot demonstration — recorded episodes from trained policies](assets/videos/lunarpilot_hero.gif)](assets/videos/lunarpilot_hero.mp4)

*42 s, 1080p ([MP4](assets/videos/lunarpilot_hero.mp4)). All footage is rendered from episodes recorded in the Python Gymnasium simulator with trained policies — an autonomous landing, a same-seed comparison of two agents, standard vs. domain-randomised PPO in wind outside the training range, and an automatically discovered failure.*

## Overview

The agent observes eight numbers — position, velocity, attitude, angular rate and two leg-contact sensors — and chooses one of four actions fifty times per second (coast, left or right attitude thruster, main engine). LunarPilot asks what happens when the world changes: wind, turbulence, different gravity, sensor noise and dropout, actuation delay, actuator noise and engine loss. It compares algorithms and training strategies, **automatically searches for conditions that break a trained policy**, retrains on confirmed failures under matched budgets, and routes between specialist policies using only observable context.

A landing counts as successful only when the simulator reports the craft at rest on both legs inside the pad — never by reward alone. A held-out test suite with its own random stream is never read by any tuning, selection or retraining rule.

## Key findings (so far)

1. **PPO is the most reliable algorithm tested:** {p(ppo.get('g_nominal'))} nominal and {p(ppo.get('ood'))} out-of-distribution success over {ppo.get('n_seeds')} seeds. The Stable-Baselines3 reference reaches {p(sb3.get('g_nominal'))} / {p(sb3.get('ood'))}, independently validating the original implementation.
2. **Domain randomisation trades nominal for robust performance; curriculum + randomisation avoids the trade-off:** PPO OOD success rises from {p(s.get('standard', {}).get('ood'))} to {p(s.get('dr', {}).get('ood'))} with randomisation (nominal {p(s.get('standard', {}).get('g_nominal'))} → {p(s.get('dr', {}).get('g_nominal'))}), while curriculum + randomisation reaches {p(s.get('curriculum_dr', {}).get('ood'))} OOD at {p(s.get('curriculum_dr', {}).get('g_nominal'))} nominal.
3. **With a fair objective, guided failure search does not beat random search.** The pre-registered severity objective mostly surfaced *impossible* scenarios (even robust reference policies fail there), so it scored CMA-ES at zero. Under the documented amendment that scores how much worse the target does than a reference policy, every method finds 4–30× more confirmed solvable failures: CEM {cpk('cem')}, CMA-ES {cpk('cmaes')}, LHS {cpk('lhs')}, uniform random {cpk('random')} and TPE {cpk('tpe')} per 1,000 simulations. No guided method reaches the pre-registered 1.5× advantage over random, so the RQ3 hypothesis is **not supported**; CEM finds its first confirmed failure soonest.
4. **Failure-driven retraining helps the value-based agent but not PPO.** Paired over 5 seeds at the pre-registered cycle 3, failure-driven Double DQN beats matched extra standard training by {pp(fdq.get('xstd_steps', {}).get('ood', {}).get('diff'))} pp OOD ({fdq.get('xstd_steps', {}).get('ood', {}).get('wins')}/5 seeds), at a nominal cost of {pp(fdq.get('xstd_steps', {}).get('nominal', {}).get('diff'))} pp. Against matched DR its OOD success is level ({pp(fdq.get('xdr_steps', {}).get('ood', {}).get('diff'))} pp) while nominal success is {pp(fdq.get('xdr_steps', {}).get('nominal', {}).get('diff'))} pp higher. For PPO it beats extra standard training ({pp(fdp.get('xstd_steps', {}).get('ood', {}).get('diff'))} pp) but trails matched DR ({pp(fdp.get('xdr_steps', {}).get('ood', {}).get('diff'))} pp). The RQ4 hypothesis (beat both standard and DR controls) is therefore **not supported** as stated; failure-driven training is a nominal-preserving alternative to DR for the value-based agent.
5. **A context router beats the best single policy offline, not yet in closed loop.** Choosing among 12 policies from 25 steps of observable context, the router MLP gains {pp([rt.get('router_mlp', {}).get('delta_vs_best_fixed'), *rt.get('router_mlp', {}).get('delta_ci95', [0, 0])]) if rt.get('router_mlp') else '—'} pp at {rt.get('router_mlp', {}).get('latency_ms', 0):.2f} ms per decision. Flying the episodes itself, the episode-level router is ahead by {pp(cl.get('episode_router', {}).get('delta_vs_best_fixed'))} pp on 300 episodes, within noise, and online switching does not help.
6. **Small policy networks are latency-bound:** one CPU core trains a DQN learner ~3× faster than a datacenter GPU per learner, which shaped the cluster strategy (see [Training efficiency](#training-efficiency)).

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

**Amended analysis (solvability-aware objective, [amendment A1](docs/RESEARCH_PROTOCOL.md#amendments))**

{search_table('search_regret')}

**Original pre-registered analysis (severity objective)**

{search_table('search')}

## Failure-driven retraining

Each cycle searches for failures of the current policy (TPE + CMA-ES, 600 simulations each), confirms them, and retrains for 40% of the base budget on a 40/30/30 mix of nominal, randomised and discovered scenarios. Every control warm-starts from the same cycle-0 policy as the failure-driven run of that seed, so the tables report **paired differences (failure-driven minus control)** at the pre-registered cycle 3, bootstrapped over 5 seeds. Matched-steps controls get the same training steps; matched-total controls also get the discovery simulations as extra training. With 5 seeds an exact two-sided Wilcoxon test cannot go below p = 0.0625, so the intervals and win counts carry the evidence. The website also shows each seed's cycle selected on the validation split: it leads to the same conclusions, and for Double DQN it additionally beats matched-steps DR on OOD success ({pp(fdc.get('double_dqn', {}).get('selected', {}).get('fd_vs_xdr_steps', {}).get('ood', {}).get('diff'))} pp).

**Double DQN**

{fd_table('double_dqn')}

**PPO**

{fd_table('ppo')}

## Adaptive policy routing

A router watches the first 25 steps of an episode (flown by a fallback policy) and picks one of 12 trained policies from observable context only. Offline comparison on {D.get('routing', {}).get('offline', {}).get('n_eval', '—')} router-eval scenarios on which every candidate was flown (paired):

{router_table()}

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
"""
    (REPO / "README.md").write_text(txt, encoding="utf-8")
    print("README.md written", len(txt), "chars")


if __name__ == "__main__":
    main()
