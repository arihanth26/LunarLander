"""Train one experiment from a JSON spec:  python -m lunarpilot.training.run SPEC.json

Spec keys: id, env, algo, strategy, seed, steps, hp, device, threads, out,
deadline (epoch seconds, optional), eval_every, hard (failure registry list or
path), sampler_kw, warm_start (checkpoint path), val_episodes.

Writes into `out`: metrics.csv, ckpt.pt (resumable), best.pt, final.pt,
result.json.  Exit code 0 = finished, 75 = deadline reached (resume later).
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ALGOS_DQN = ("dqn", "double_dqn", "dueling_dqn", "rainbow")
ALGOS_PG = ("ppo", "a2c", "ppo_cont")
ALGOS_SB3 = ("sac", "td3", "sb3_ppo", "sb3_dqn")


def make_validator(env: str, seed: int, n_per_group: int):
    """Validation evaluator (val split only).  val_score = mean success over the
    grouped validation suite, with mean return / 1000 as a tie-breaker."""
    from lunarpilot.environments.disturbances import scenario_suite, stream_seed
    from lunarpilot.evaluation.runner import episodes_from_suite, run_episodes, summarize

    suite = scenario_suite(env, "val", n_per_group, seed=0)
    eps = episodes_from_suite(suite, stream_seed("eval", "val", env) % (2**31))

    def evaluate(policy) -> dict:
        recs = run_episodes(env, policy, eps, n_parallel=min(32, len(eps)))
        s = summarize(recs)
        ov = s["overall"]
        out = {"val_success": ov["success"], "val_return": ov["return_mean"],
               "val_nominal_success": s.get("nominal", {}).get("success", np.nan),
               "val_nominal_return": s.get("nominal", {}).get("return_mean", np.nan),
               "val_ood_success": s.get("ood", {}).get("success", np.nan),
               "val_worst_group": s.get("worst_group_success", np.nan)}
        out["val_score"] = out["val_success"] + out["val_return"] / 1000.0
        return out

    return evaluate


def main(spec_path: str) -> int:
    return main_task(json.loads(Path(spec_path).read_text()))


SEED_FILES = ("ckpt.pt", "best.pt", "metrics.csv", "sb3_model.zip", "sb3_buffer.pkl", "sb3_meta.pt")


def seed_from_parent(src: Path, out: Path) -> None:
    """Seed a continuation run from its parent's files, once.

    A file the run has re-saved since (newer than the parent's copy, which copy2 stamps with the
    parent's mtime) is never overwritten.  SB3 runs write no ckpt.pt, so the earlier
    ckpt.pt-only guard re-seeded them on every resume and discarded each allocation's progress.
    """
    import shutil

    if (out / ".seeded").exists():
        return
    for name in SEED_FILES:
        s, d = src / name, out / name
        if s.exists() and not (d.exists() and d.stat().st_mtime > s.stat().st_mtime + 1):
            shutil.copy2(s, d)
    (out / ".seeded").touch()


def main_task(spec: dict) -> int:
    Path(spec["out"]).mkdir(parents=True, exist_ok=True)
    Path(spec["out"], "spec.json").write_text(json.dumps(spec, indent=1))
    from lunarpilot.training.common import (
        Deadline,
        RunContext,
        atomic_json,
        configure_threads,
        load_checkpoint,
        pick_device,
        seed_everything,
    )

    configure_threads(int(spec.get("threads", 1)))
    import torch

    from lunarpilot.curriculum.samplers import make_sampler
    from lunarpilot.environments.factory import VecEnv

    out = Path(spec["out"])
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / "result.json"
    if result_path.exists() and json.loads(result_path.read_text()).get("status") == "done":
        return 0
    seed = int(spec["seed"])
    seed_everything(seed)
    if spec.get("resume_from"):
        seed_from_parent(Path(spec["resume_from"]), out)
    device = pick_device(spec.get("device", "cpu"))
    ctx = RunContext(out, spec, Deadline(spec.get("deadline")), device)
    env, algo, strategy = spec["env"], spec["algo"], spec.get("strategy", "standard")
    hard = spec.get("hard")
    if isinstance(hard, str):
        hard = json.loads(Path(hard).read_text())
    sampler = make_sampler(env, strategy, hard=hard, **spec.get("sampler_kw", {}))
    evaluator = make_validator(env, seed, int(spec.get("val_episodes", 6)))
    warm = None
    if spec.get("warm_start"):
        ws = Path(spec["warm_start"])
        if algo in ALGOS_SB3:
            z = ws.parent / "best_sb3.zip"
            warm = {"sb3_params": str(z if z.exists() else ws.parent / "final_sb3.zip")}
        else:
            warm = load_checkpoint(ws) or load_checkpoint(ws.parent / "final.pt")
            if warm is None:
                raise FileNotFoundError(f"warm start checkpoint missing: {ws}")
            warm = warm.get("agent", warm)
    steps = int(spec["steps"])
    t0 = time.time()
    status = "error"
    try:
        if algo in ALGOS_DQN:
            from lunarpilot.agents import dqn

            hp = dqn.build_hparams(algo, spec.get("hp"))
            venv = VecEnv(env, int(hp["n_envs"]), seed, sampler=sampler)
            code = dqn.train(ctx, venv, hp, steps, sampler, evaluator, warm_start=warm)
        elif algo in ALGOS_PG:
            from lunarpilot.agents import pg

            hp = pg.build_hparams(algo, spec.get("hp"))
            venv = VecEnv(env, int(hp["n_envs"]), seed, sampler=sampler)
            code = pg.train(ctx, venv, algo, hp, steps, sampler, evaluator, warm_start=warm)
        elif algo in ALGOS_SB3:
            from lunarpilot.agents import sb3_agents

            hp = spec.get("hp") or {}
            code = sb3_agents.train(ctx, env, algo, hp, steps, sampler, evaluator, warm_start=warm)
        else:
            raise ValueError(f"unknown algo {algo}")
        status = "done" if code == 0 else "preempted"
    except FloatingPointError as e:
        code, status = 3, f"diverged: {e}"
    res = {"id": spec.get("id"), "status": status, "exit_code": code, "env": env, "algo": algo,
           "strategy": strategy, "seed": seed, "steps": steps, "wall_this_alloc": time.time() - t0,
           "wall_total": ctx.wall(), "device": str(device),
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
           "host_cpu": platform.processor() or platform.machine(), "threads": int(spec.get("threads", 1)),
           "pid": os.getpid()}
    if status == "done":
        best = load_checkpoint(out / "best.pt")
        res["best_val"] = best.get("val") if best else None
        res["best_step"] = best.get("step") if best else None
        if hasattr(sampler, "history"):
            res["curriculum_history"] = sampler.history
    atomic_json(res, result_path if status == "done" else out / "last_attempt.json")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
