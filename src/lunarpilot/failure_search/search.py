"""Optimisation-guided failure discovery over the disturbance space.

All methods search the unit hypercube (mapped to bounded physical parameters by
`disturbances.from_unit`) under an identical simulation budget (episodes).  Each
candidate is screened with `k` episodes; promising failures are later confirmed
on fresh seeds (`confirm` stream) and checked for solvability against reference
policies so that trivially impossible scenarios are reported separately.

Objective (higher = worse for the policy), each term normalised to [0, 1]:
  0.55 * (1 - success) + 0.15 * crash/fall rate + 0.20 * return shortfall
  + 0.10 * touchdown-speed excess (LunarLander) / energy excess (Walker)
"""

from __future__ import annotations

import time

import numpy as np

from lunarpilot.environments.disturbances import dims_for, from_unit, stream_seed, to_unit
from lunarpilot.evaluation.runner import EpisodeSpec, run_episodes

SCREEN_FAIL_SUCCESS = 0.25  # screening: success rate <= 25% of k episodes
CONFIRM_FAIL_SUCCESS = 0.5  # confirmation: success <= 50% on fresh seeds (p_fail >= 0.5)


def objective(env: str, recs: list[dict]) -> dict:
    succ = float(np.mean([r["success"] for r in recs]))
    ret = float(np.mean([r["return"] for r in recs]))
    if env.startswith("lunar"):
        bad = float(np.mean([r["outcome"] in ("crash", "out_of_bounds") for r in recs]))
        short = float(np.clip((200.0 - ret) / 400.0, 0, 1))
        tds = np.array([r.get("td_speed", np.nan) for r in recs], float)
        extra = float(np.clip((np.nanmean(tds) - 1.0) / 3.0, 0, 1)) if np.isfinite(tds).any() else 1.0
    else:
        bad = float(np.mean([r["outcome"] == "fall" for r in recs]))
        short = float(np.clip((300.0 - ret) / 400.0, 0, 1))
        extra = float(np.clip(1.0 - np.mean([max(r.get("distance", 0), 0) for r in recs]), 0, 1))
    f = 0.55 * (1 - succ) + 0.15 * bad + 0.20 * short + 0.10 * extra
    outcomes = [r["outcome"] for r in recs]
    return {"f": f, "success": succ, "return": ret, "bad": bad,
            "dominant": max(set(outcomes), key=outcomes.count)}


class Evaluator:
    """Evaluates batches of unit-cube candidates with k episodes each, tracking budget."""

    def __init__(self, env, policy, k, stream, bounds=None, ref=None):
        """`ref` (optional): a reference policy flown on the same scenarios and seeds.  The
        objective then becomes a regret, f(target) - f(reference): high only where the target
        fails AND the reference still copes, i.e. solvable failures (protocol amendment A1).
        Reference episodes count against the simulation budget."""
        self.env, self.policy, self.k, self.stream, self.bounds, self.ref = env, policy, k, stream, bounds, ref
        self.sims = 0
        self.trace: list[dict] = []
        self.t0 = time.time()

    @property
    def sims_per_candidate(self) -> int:
        return self.k * (2 if self.ref is not None else 1)

    def __call__(self, units: list[np.ndarray]) -> list[float]:
        eps = []
        idx0 = len(self.trace)
        scen = [from_unit(self.env, u, bounds=self.bounds) for u in units]
        for i, s in enumerate(scen):
            for r in range(self.k):
                eps.append(EpisodeSpec(str(i), s, int(stream_seed(self.stream, idx0 + i, r) % (2**31))))
        recs = run_episodes(self.env, self.policy, eps, n_parallel=min(64, len(eps)))
        by = {}
        for r in recs:
            by.setdefault(r["group"], []).append(r)
        by_ref = {}
        if self.ref is not None:  # same scenarios, same seeds (common random numbers)
            for r in run_episodes(self.env, self.ref, eps, n_parallel=min(64, len(eps))):
                by_ref.setdefault(r["group"], []).append(r)
        fs = []
        for i, (u, s) in enumerate(zip(units, scen)):
            o = objective(self.env, by[str(i)])
            if self.ref is not None:
                o_ref = objective(self.env, by_ref[str(i)])
                o = {**o, "f_target": o["f"], "ref_success": o_ref["success"], "f": o["f"] - o_ref["f"]}
            self.sims += self.sims_per_candidate
            self.trace.append({"i": idx0 + i, "sims": self.sims, "t": time.time() - self.t0,
                               "u": [float(x) for x in u], "scenario": s.to_dict(), **o})
            fs.append(o["f"])
        return fs


def run_search(method: str, ev: Evaluator, budget_sims: int, dim: int, seed: int, batch: int = 8) -> None:
    g = np.random.default_rng(seed)
    n_cand = budget_sims // ev.sims_per_candidate
    if method == "random":
        while len(ev.trace) < n_cand:
            ev([g.random(dim) for _ in range(min(batch, n_cand - len(ev.trace)))])
    elif method == "lhs":
        from scipy.stats import qmc

        pts = qmc.LatinHypercube(d=dim, seed=seed).random(n_cand)
        for s in range(0, n_cand, batch):
            ev(list(pts[s:s + batch]))
    elif method == "tpe":
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(
            seed=seed, n_startup_trials=min(20, n_cand // 5), multivariate=True, constant_liar=True))
        while len(ev.trace) < n_cand:
            trials = [study.ask() for _ in range(min(batch, n_cand - len(ev.trace)))]
            units = [np.array([t.suggest_float(f"u{j}", 0.0, 1.0) for j in range(dim)]) for t in trials]
            for t, f in zip(trials, ev(units)):
                study.tell(t, f)
    elif method == "cmaes":
        import cma

        # restarts keep the search from collapsing onto a single failure mode
        while len(ev.trace) < n_cand:
            es = cma.CMAEvolutionStrategy(g.random(dim), 0.3, {"bounds": [0, 1], "popsize": batch, "seed": int(g.integers(1, 2**31)),
                                                            "verbose": -9, "maxiter": 25})
            while not es.stop() and len(ev.trace) < n_cand:
                xs = es.ask()[: n_cand - len(ev.trace)]
                fs = ev([np.asarray(x) for x in xs])
                if len(fs) < es.popsize:
                    break
                es.tell(xs, [-f for f in fs])
    elif method == "cem":
        mu, sd = np.full(dim, 0.5), np.full(dim, 0.3)
        while len(ev.trace) < n_cand:
            n = min(batch * 2, n_cand - len(ev.trace))
            xs = np.clip(g.normal(mu, sd, size=(n, dim)), 0, 1)
            fs = np.array(ev(list(xs)))
            elite = xs[np.argsort(-fs)[: max(2, n // 5)]]
            mu = 0.7 * elite.mean(0) + 0.3 * mu
            sd = np.maximum(0.7 * elite.std(0) + 0.3 * sd, 0.05)
    else:
        raise ValueError(method)


def dedupe(cands: list[dict], min_dist: float) -> list[dict]:
    """Greedy diversity filter in normalised parameter space (highest objective first)."""
    kept: list[dict] = []
    for c in sorted(cands, key=lambda c: -c.get("f", c.get("severity") or 0.0)):
        u = np.asarray(c["u"])
        if all(np.linalg.norm(u - np.asarray(k["u"])) / np.sqrt(len(u)) >= min_dist for k in kept):
            kept.append(c)
    return kept


def confirm(env, policy, cands: list[dict], n: int, refs: list, ref_n: int) -> list[dict]:
    """Fresh-seed confirmation (target policy) and solvability check (reference pool)."""
    from lunarpilot.environments.disturbances import Scenario

    out = []
    for j, c in enumerate(cands):
        s = Scenario.from_dict(c["scenario"])
        eps = [EpisodeSpec("c", s, int(stream_seed("confirm", c["key"], r) % (2**31))) for r in range(n)]
        recs = run_episodes(env, policy, eps, n_parallel=min(32, n))
        o = objective(env, recs)
        c = {**c, "confirm_success": o["success"], "confirm_return": o["return"], "confirm_f": o["f"],
             "failure_type": o["dominant"], "confirm_n": n, "p_fail": 1.0 - o["success"]}
        c["confirmed"] = o["success"] <= CONFIRM_FAIL_SUCCESS
        if c["confirmed"] and refs:
            best = 0.0
            for ref in refs:
                eps_r = [EpisodeSpec("r", s, int(stream_seed("confirm", "ref", c["key"], r) % (2**31))) for r in range(ref_n)]
                best = max(best, float(np.mean([r["success"] for r in run_episodes(env, ref, eps_r, n_parallel=ref_n)])))
                if best >= 0.5:
                    break
            c["solvable_by_reference"] = best
            c["solvable"] = best >= 0.5
        out.append(c)
    return out


def cluster(units: np.ndarray, threshold: float = 0.25) -> np.ndarray:
    if len(units) <= 1:
        return np.zeros(len(units), dtype=int)
    from scipy.cluster.hierarchy import fcluster, linkage

    z = linkage(units / np.sqrt(units.shape[1]), method="average")
    return fcluster(z, t=threshold, criterion="distance") - 1


def unit_of(env: str, scenario_dict: dict) -> np.ndarray:
    from lunarpilot.environments.disturbances import Scenario

    return to_unit(env, Scenario.from_dict(scenario_dict))


def dims(env: str) -> int:
    return len(dims_for(env)[0])
