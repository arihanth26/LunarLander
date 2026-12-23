"""Throughput benchmark task: K concurrent independent learners on one allocation.

spec: algo, env, steps, learners (K), device, hp (optional overrides)
Measures per-learner and aggregate environment steps / second excluding
evaluation, so the planner can choose CPU vs GPU and learners-per-GPU.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path


def _learner(args):
    i, spec, cores = args
    if cores is not None:
        try:
            os.sched_setaffinity(0, cores)
        except (AttributeError, OSError):
            pass
    import torch

    torch.set_num_threads(1)
    from lunarpilot.curriculum.samplers import make_sampler
    from lunarpilot.environments.factory import VecEnv
    from lunarpilot.training.common import Deadline, RunContext, pick_device

    out = Path(spec["out"]) / f"l{i}"
    ctx = RunContext(out, {**spec, "seed": 1000 + i, "eval_every": 10**12, "ckpt_every": 10**12},
                     Deadline(None), pick_device(spec["device"]))
    env, algo, steps = spec["env"], spec["algo"], int(spec["steps"])
    sampler = make_sampler(env, "dr")
    evaluator = lambda policy: {}  # noqa: E731  (benchmark excludes evaluation)
    t0 = time.time()
    if algo in ("dqn", "double_dqn", "dueling_dqn", "rainbow"):
        from lunarpilot.agents import dqn

        hp = dqn.build_hparams(algo, {"learning_starts": 1000, **spec.get("hp", {})})
        venv = VecEnv(env, int(hp["n_envs"]), 1000 + i, sampler=sampler)
        dqn.train(ctx, venv, hp, steps, sampler, evaluator)
    elif algo in ("ppo", "a2c", "ppo_cont"):
        from lunarpilot.agents import pg

        hp = pg.build_hparams(algo, spec.get("hp", {}))
        venv = VecEnv(env, int(hp["n_envs"]), 1000 + i, sampler=sampler)
        pg.train(ctx, venv, algo, hp, steps, sampler, evaluator)
    else:
        from lunarpilot.agents import sb3_agents

        sb3_agents.train(ctx, env, algo, {"learning_starts": 1000, **spec.get("hp", {})}, steps, sampler, evaluator)
    return {"learner": i, "seconds": time.time() - t0, "sps": steps / (time.time() - t0)}


def main_task(spec: dict) -> int:
    k = int(spec.get("learners", 1))
    try:
        cores = sorted(os.sched_getaffinity(0))
    except AttributeError:
        cores = None
    args = [(i, spec, [cores[i % len(cores)]] if cores else None) for i in range(k)]
    t0 = time.time()
    if k == 1:
        res = [_learner(args[0])]
    else:
        with mp.get_context("spawn").Pool(k) as pool:
            res = pool.map(_learner, args)
    wall = time.time() - t0
    gpu = None
    if spec["device"] == "cuda":
        import torch

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    out = {"algo": spec["algo"], "env": spec["env"], "device": spec["device"], "gpu": gpu, "learners": k,
           "steps_per_learner": int(spec["steps"]), "wall": wall, "per_learner": res,
           "aggregate_sps": k * int(spec["steps"]) / wall, "hp": spec.get("hp", {}),
           "cpu_model": _cpu_model()}
    Path(spec["out"], "result.json").write_text(json.dumps(out, indent=1))
    for i in range(k):  # benchmark checkpoints are not needed
        for f in Path(spec["out"], f"l{i}").glob("*.pt"):
            f.unlink()
    return 0


def _cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform

    return platform.processor()
