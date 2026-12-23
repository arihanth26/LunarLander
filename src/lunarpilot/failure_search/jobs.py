"""Failure-discovery tasks.

mode "search"   : run one search method against one target policy (equal budget),
                  screen -> dedupe -> confirm on fresh seeds -> solvability check.
                  spec: target, env, method, budget, k, seed, refs[], confirm_n, max_confirm
mode "registry" : merge confirmed failures from several search tasks (and earlier
                  registries for historical replay), cluster them and write
                  registry.json used by failure-driven retraining and the website.
                  spec: env, target, searches[], previous[], cycle, max_items
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


def _search(spec: dict) -> int:
    from lunarpilot.environments.disturbances import LUNAR_PLAUSIBLE, LUNAR_STRESS, WALKER_PLAUSIBLE
    from lunarpilot.evaluation.policies import load_policy
    from lunarpilot.failure_search import search as fs

    root, out = Path(spec["root"]), Path(spec["out"])
    env = spec["env"]
    policy, meta = load_policy(root / "o" / spec["target"])
    bounds = {"plausible": LUNAR_PLAUSIBLE if env.startswith("lunar") else WALKER_PLAUSIBLE,
              "stress": LUNAR_STRESS}.get(spec.get("bounds", "plausible"))
    k = int(spec.get("k", 4))
    refs = [load_policy(root / "o" / r)[0] for r in spec.get("refs", []) if (root / "o" / r).exists()]
    objective = spec.get("objective", "severity")
    if objective == "regret" and not refs:
        raise RuntimeError("regret objective needs a reference policy")
    stream = f"search/{spec['target']}/{spec['method']}/{spec['seed']}" + ("/regret" if objective == "regret" else "")
    ev = fs.Evaluator(env, policy, k, stream=stream, bounds=bounds, ref=refs[0] if objective == "regret" else None)
    t0 = time.time()
    fs.run_search(spec["method"], ev, int(spec["budget"]), fs.dims(env), int(spec["seed"]))
    search_s = time.time() - t0
    screened = [dict(c, key=f"{spec['target']}/{spec['method']}/{spec['seed']}/{c['i']}") for c in ev.trace
                if c["success"] <= fs.SCREEN_FAIL_SUCCESS]
    uniq = fs.dedupe(screened, float(spec.get("min_dist", 0.15)))[: int(spec.get("max_confirm", 20))]
    t1 = time.time()
    confirmed = fs.confirm(env, policy, uniq, int(spec.get("confirm_n", 20)), refs, int(spec.get("ref_n", 10)))
    confirm_s = time.time() - t1
    good = [c for c in confirmed if c["confirmed"] and c.get("solvable", True)]
    impossible = [c for c in confirmed if c["confirmed"] and not c.get("solvable", True)]
    units = np.array([c["u"] for c in good]) if good else np.zeros((0, fs.dims(env)))
    pd_mean = float(np.mean([np.linalg.norm(a - b) / np.sqrt(len(a)) for i, a in enumerate(units) for b in units[i + 1:]])) \
        if len(units) > 1 else 0.0
    budget = int(spec["budget"])
    res = {
        "target": spec["target"], "method": spec["method"], "seed": spec["seed"], "env": env, "budget_sims": budget,
        "objective": objective,
        "k": k, "candidates": len(ev.trace), "screen_failures": len(screened), "deduped": len(uniq),
        "confirmed_solvable": len(good), "confirmed_unsolvable": len(impossible),
        "confirmed_per_1000_sims": 1000.0 * len(good) / budget,
        "screen_failures_per_1000_sims": 1000.0 * len(screened) / budget,
        "first_confirmed_sims": min((c["sims"] for c in good), default=None),
        "first_screen_failure_sims": min((c["sims"] for c in screened), default=None),
        "diversity_mean_pairwise": pd_mean,
        "n_clusters": int(len(set(fs.cluster(units)))) if len(units) else 0,
        "severity_mean_pfail": float(np.mean([c["p_fail"] for c in good])) if good else 0.0,
        "mean_objective": float(np.mean([c["f"] for c in ev.trace])),
        "search_seconds": search_s, "confirm_seconds": confirm_s,
        "confirm_sims": sum(c["confirm_n"] for c in confirmed) + sum(int(spec.get("ref_n", 10)) * len(refs)
                                                                     for c in confirmed if c["confirmed"]),
        "policy": meta,
    }
    (out / "trace.json").write_text(json.dumps(ev.trace))
    (out / "confirmed.json").write_text(json.dumps(confirmed, default=float))
    (out / "result.json").write_text(json.dumps(res, indent=1, default=float))
    return 0


def _registry(spec: dict) -> int:
    from lunarpilot.failure_search import search as fs

    root, out = Path(spec["root"]), Path(spec["out"])
    env = spec["env"]
    items, cost = [], 0
    for sid in spec["searches"]:
        d = root / "o" / sid
        res = json.loads((d / "result.json").read_text())
        cost += res["budget_sims"] + res["confirm_sims"]
        for c in json.loads((d / "confirmed.json").read_text()):
            if c["confirmed"] and c.get("solvable", True):
                items.append({**c, "method": res["method"], "search_task": sid, "cycle": int(spec.get("cycle", 0))})
    for prev in spec.get("previous", []):  # historical failures for replay / forgetting tracking
        p = json.loads((root / "o" / prev / "registry.json").read_text())
        for it in p["failures"]:
            if it.get("cycle", 0) < int(spec.get("cycle", 0)):
                items.append({**it, "f": it.get("severity") or 0.0, "confirm_f": it.get("severity"),
                              "key": it.get("discovery_key")})
    # global de-duplication across methods, keep most severe
    items = fs.dedupe(sorted(items, key=lambda c: -c.get("p_fail", 0)), float(spec.get("min_dist", 0.12)))
    items = items[: int(spec.get("max_items", 64))]
    units = np.array([c["u"] for c in items]) if items else np.zeros((0, fs.dims(env)))
    labels = fs.cluster(units) if len(items) else []
    reg = []
    for rank, (c, lab) in enumerate(zip(items, labels)):
        reg.append({"rank": rank, "sid": c.get("sid") or f"F{spec.get('cycle', 0)}-{rank:03d}",
                    "scenario": c["scenario"], "u": c["u"], "cluster": int(lab), "method": c.get("method"),
                    "target": spec["target"], "cycle": c.get("cycle", 0), "p_fail": c.get("p_fail"),
                    "confirm_success": c.get("confirm_success"), "confirm_return": c.get("confirm_return"),
                    "failure_type": c.get("failure_type"), "severity": c.get("confirm_f", c.get("f")),
                    "discovery_key": c.get("key"), "search_task": c.get("search_task")})
    out_reg = {"env": env, "target": spec["target"], "cycle": int(spec.get("cycle", 0)), "discovery_cost_sims": cost,
               "n": len(reg), "n_clusters": int(len(set(labels))) if len(reg) else 0, "failures": reg}
    (out / "registry.json").write_text(json.dumps(out_reg, indent=1, default=float))
    # hard-scenario list in the format used by FailureDrivenSampler
    (out / "hard.json").write_text(json.dumps([{"scenario": r["scenario"], "cluster": r["cluster"], "cycle": r["cycle"],
                                                "p_fail": r["p_fail"]} for r in reg]))
    (out / "result.json").write_text(json.dumps({"status": "done", "n": len(reg), "cost": cost}))
    return 0


def main_task(spec: dict) -> int:
    from lunarpilot.configure import threads_from_spec

    threads_from_spec(spec)
    return _search(spec) if spec.get("mode", "search") == "search" else _registry(spec)
