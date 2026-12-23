"""End-to-end smoke test of the research pipeline at tiny scale (CPU, ~2-4 min).

train -> evaluate -> failure search (all methods) -> registry -> failure-driven
retraining (warm start) -> routing data -> router fit (+ONNX) -> online routing.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from lunarpilot.evaluation import jobs as eval_jobs
from lunarpilot.failure_search import jobs as fs_jobs
from lunarpilot.routing import jobs as route_jobs
from lunarpilot.training import run as train_run

pytestmark = pytest.mark.slow


def _train(root: Path, tid: str, algo: str, strategy="standard", steps=3000, **extra):
    spec = {"id": tid, "env": "lunar", "algo": algo, "strategy": strategy, "seed": 1, "steps": steps,
            "eval_every": steps, "val_episodes": 1, "out": str(root / "o" / tid), "root": str(root),
            "hp": {"learning_starts": 500, "n_envs": 4} if "dqn" in algo else {"n_steps": 64, "n_envs": 4}, **extra}
    assert train_run.main_task(spec) == 0
    return tid


def test_pipeline(tmp_path):
    root = tmp_path
    (root / "q" / "done").mkdir(parents=True)
    a = _train(root, "ta", "dqn")
    b = _train(root, "tb", "ppo", strategy="dr")
    # evaluation on a suite and a sweep
    for suite in ("val", "sweep:wind"):
        spec = {"id": "e" + suite[:3], "run": a, "env": "lunar", "suite": suite, "n": 1, "out": str(root / "o" / ("e" + suite[:3])),
                "root": str(root), "record": 1}
        os.makedirs(spec["out"], exist_ok=True)
        assert eval_jobs.main_task(spec) == 0
    summ = json.loads((root / "o" / "eval" / "summary.json").read_text())
    assert "overall" in summ and (root / "o" / "eval" / "trajectories.json").exists()
    # failure search, every method, equal small budget
    searches = []
    for m in ("random", "lhs", "tpe", "cmaes", "cem"):
        sid = f"s_{m}"
        out = root / "o" / sid
        out.mkdir(parents=True)
        spec = {"mode": "search", "target": a, "env": "lunar", "method": m, "seed": 0, "budget": 32, "k": 2,
                "refs": [b], "confirm_n": 2, "max_confirm": 2, "ref_n": 2, "out": str(out), "root": str(root)}
        assert fs_jobs.main_task(spec) == 0
        r = json.loads((out / "result.json").read_text())
        assert r["candidates"] == 16 and r["budget_sims"] == 32
        searches.append(sid)
    reg = root / "o" / "reg"
    reg.mkdir()
    assert fs_jobs.main_task({"mode": "registry", "env": "lunar", "target": a, "searches": searches, "previous": [],
                              "cycle": 1, "out": str(reg), "root": str(root)}) == 0
    hard = json.loads((reg / "hard.json").read_text())
    # failure-driven retraining warm-started from the target (works with an empty registry too)
    _train(root, "fd1", "dqn", strategy="failure_driven", steps=2000, hard=str(reg / "hard.json"),
           warm_start=str(root / "o" / a / "best.pt"))
    assert isinstance(hard, list)
    # routing: data for two splits, fit, online evaluation
    data = []
    for split in ("router-train", "router-eval"):
        did = f"rd_{split}"
        out = root / "o" / did
        out.mkdir()
        spec = {"mode": "data", "env": "lunar", "split": split, "chunk": 0, "scenarios_per_chunk": 10,
                "candidates": [a, b, "fd1"], "fallback": b, "out": str(out), "root": str(root)}
        assert route_jobs.main_task(spec) == 0
        (root / "q" / "done" / f"{did}.json").write_text(json.dumps({"spec": {"split": split}}))
        data.append(did)
    fit = root / "o" / "fit"
    fit.mkdir()
    assert route_jobs.main_task({"mode": "fit", "env": "lunar", "data": data, "candidates": [a, b, "fd1"],
                                 "candidate_keys": ["main/dqn", "main/ppo/dr", "fd/dqn"], "fallback": b,
                                 "out": str(fit), "root": str(root)}) == 0
    res = json.loads((fit / "result.json").read_text())
    assert "router_mlp" in res["table"] and (fit / "router.onnx").exists()
    ev = root / "o" / "rev"
    ev.mkdir()
    assert route_jobs.main_task({"mode": "evaluate", "env": "lunar", "fit": "fit", "candidates": [a, b, "fd1"],
                                 "candidate_keys": ["a", "b", "c"], "fallback": b, "n_per_group": 1,
                                 "out": str(ev), "root": str(root)}) == 0
    assert "online_router" in json.loads((ev / "result.json").read_text())["modes"]
