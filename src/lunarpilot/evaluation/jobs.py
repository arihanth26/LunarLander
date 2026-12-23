"""Evaluation task: evaluate one policy on a scenario suite.

spec:
  run        training task id (policy loaded from ROOT/o/<run>), or "random"/"heuristic"
  env        environment name
  suite      "val" | "test" | "router-train" | "router-eval" | "sweep:<axis>" | "registry:<task>"
  n          episodes per group (suites) or per sweep value
  which      "best" | "final"
  record     number of trajectories to record (flight recorder / website), default 0

Writes episodes.csv (one row per episode) and summary.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SWEEPS = {
    "lunar": {"wind": np.linspace(0, 20, 9), "gravity": np.linspace(-12, -4, 9), "obs_noise": np.linspace(0, 0.3, 7),
              "action_delay": np.arange(0, 5), "engine": np.linspace(0.5, 1.0, 6), "turbulence": np.linspace(0, 2, 5),
              "action_noise": np.linspace(0, 0.3, 7), "obs_dropout": np.linspace(0, 0.4, 5)},
    "walker": {"friction": np.linspace(0.4, 2.5, 8), "obs_noise": np.linspace(0, 0.3, 7), "action_delay": np.arange(0, 5),
               "engine": np.linspace(0.5, 1.0, 6), "push": np.linspace(0, 80, 9), "action_noise": np.linspace(0, 0.3, 7)},
}


def build_episodes(env: str, suite: str, n: int, root: Path):
    from lunarpilot.environments.disturbances import Scenario, scenario_suite, stream_seed, sweep
    from lunarpilot.evaluation.runner import EpisodeSpec, episodes_from_suite

    if suite.startswith("sweep:"):
        axis = suite.split(":", 1)[1]
        base = "lunar" if env.startswith("lunar") else "walker"
        items = sweep(env, axis, SWEEPS[base][axis])
        eps = []
        for j, (g, s) in enumerate(items):
            for r in range(n):
                eps.append(EpisodeSpec(g, s, int(stream_seed("eval", "sweep", env, axis, j, r) % (2**31))))
        return eps
    if suite.startswith("registry:"):
        reg = json.loads((root / "o" / suite.split(":", 1)[1] / "registry.json").read_text())
        eps = []
        for item in reg["failures"]:
            s = Scenario.from_dict(item["scenario"])
            for r in range(n):
                eps.append(EpisodeSpec(f"F{item['rank']}", s, int(stream_seed("confirm", "reg-eval", item["sid"], r) % (2**31)),
                                       tag=item["sid"]))
        return eps
    return episodes_from_suite(scenario_suite(env, suite, n, seed=0),
                               stream_seed("eval", suite, env) % (2**31))


def main_task(spec: dict) -> int:
    import pandas as pd

    from lunarpilot.configure import threads_from_spec
    from lunarpilot.environments.factory import make_env
    from lunarpilot.evaluation.policies import HeuristicLunarPolicy, RandomPolicy, load_policy
    from lunarpilot.evaluation.runner import run_episodes, summarize

    threads_from_spec(spec)
    root, out = Path(spec["root"]), Path(spec["out"])
    env = spec["env"]
    run = spec["run"]
    extra_fn = None
    if run == "random":
        policy, meta = RandomPolicy(make_env(env).action_space, seed=0), {"algo": "random"}
    elif run == "heuristic":
        policy, meta = HeuristicLunarPolicy(continuous=env == "lunar_cont"), {"algo": "heuristic"}
    else:
        policy, meta = load_policy(root / "o" / run, spec.get("which", "best"))
        extra_fn = getattr(policy, "extra", None)
    eps = build_episodes(env, spec["suite"], int(spec["n"]), root)
    n_rec = int(spec.get("record", 0))
    recs = run_episodes(env, policy, eps, n_parallel=int(spec.get("parallel", 32)), record=n_rec > 0,
                        record_extra=extra_fn, max_record=n_rec)
    trajs = [r.pop("trajectory") for r in recs if "trajectory" in r]
    pd.DataFrame(recs).to_csv(out / "episodes.csv", index=False)
    summ = summarize(recs)
    summ["meta"] = {**meta, "suite": spec["suite"], "n": spec["n"], "episodes": len(recs)}
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float))
    if trajs:
        (out / "trajectories.json").write_text(json.dumps(trajs))
    return 0
