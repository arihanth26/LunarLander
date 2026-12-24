"""Deterministic, idempotent experiment planner (the remote experiment graph).

`plan(q, cfg)` inspects completed results and adds every task whose inputs now
exist.  Task ids are hashes of a readable key, so re-planning never duplicates
work.  The controller calls it every cycle; nothing here needs an interactive
session.  Stages:

  W1  throughput benchmarks + default-hyperparameter pilots (LunarLander, Walker)
  W2  TPE hyperparameter search with successive halving (rung 0 -> rung 1)
  W3+ defined in `stages_w3plus` (benchmarking, robustness, failure discovery,
      failure-driven retraining, routing, cross-environment validation, export)
"""

from __future__ import annotations

import hashlib
import json
import os

from lunarpilot.orchestration.queue import Queue

LUNAR_DISCRETE = ["dqn", "double_dqn", "dueling_dqn", "rainbow", "ppo", "a2c"]
WALKER = ["ppo_cont", "sac", "td3"]
GPU_ALGOS = {"sac", "td3"}  # W1 benchmark: small-MLP learners are 3-4x faster per learner on CPU

# full training budgets (environment steps), fixed by the research protocol
BUDGET = {
    ("lunar", "dqn"): 500_000, ("lunar", "double_dqn"): 500_000, ("lunar", "dueling_dqn"): 500_000,
    ("lunar", "rainbow"): 500_000, ("lunar", "ppo"): 1_500_000, ("lunar", "a2c"): 1_500_000,
    ("lunar", "sb3_dqn"): 500_000, ("lunar", "sb3_ppo"): 1_500_000,
    ("lunar_cont", "sac"): 300_000, ("lunar_cont", "td3"): 300_000, ("lunar_cont", "ppo_cont"): 1_500_000,
    ("walker", "ppo_cont"): 5_000_000, ("walker", "sac"): 600_000, ("walker", "td3"): 800_000,
}

WALKER_PPO_HP = dict(n_envs=16, n_steps=2048, batch_size=1024, n_epochs=10, gamma=0.99, gae_lambda=0.95,
                     lr=3e-4, ent_coef=0.0, normalize_obs=True, clip=0.2, hidden=(64, 64), log_std_init=-0.5)
LUNAR_CONT_PPO_HP = dict(n_envs=16, n_steps=1024, batch_size=256, n_epochs=10, gamma=0.999, gae_lambda=0.98,
                         lr=3e-4, ent_coef=0.0, normalize_obs=True)


def tid(key: str) -> str:
    return "k" + hashlib.blake2b(key.encode(), digest_size=5).hexdigest()


def default_hp(env: str, algo: str) -> dict:
    if algo == "ppo_cont":
        return dict(WALKER_PPO_HP if env == "walker" else LUNAR_CONT_PPO_HP)
    return {}


def est_minutes(env: str, algo: str, steps: int, gpu: bool) -> float:
    """Initial runtime guesses; replaced by measured medians once tasks finish."""
    per_100k = {"dqn": 2.0, "double_dqn": 2.0, "dueling_dqn": 2.2, "rainbow": 6.0, "ppo": 0.8, "a2c": 0.9,
                "ppo_cont": 1.0, "sac": 6.0, "td3": 4.0, "sb3_dqn": 3.0, "sb3_ppo": 1.0}[algo]
    if gpu and algo in ("sac", "td3", "rainbow"):
        per_100k *= 0.5
    return per_100k * steps / 100_000 + 3


def train_task(key: str, wave: int, family: str, env: str, algo: str, seed: int, steps: int, hp: dict | None = None,
               strategy: str = "standard", deps: list[str] | None = None, priority: int = 0, gpu: bool | None = None,
               extra: dict | None = None) -> dict:
    g = (algo in GPU_ALGOS) if gpu is None else gpu
    spec = {"env": env, "algo": algo, "seed": seed, "steps": steps, "strategy": strategy,
            "hp": {**default_hp(env, algo), **(hp or {})}, "key": key}
    spec.update(extra or {})
    return {"id": tid(key), "key": key, "kind": "train", "wave": wave, "family": family, "cpus": 1, "gpu": int(g),
            "resumable": True, "deps": deps or [], "priority": priority,
            "est_min": est_minutes(env, algo, steps, g), "spec": spec}


# ------------------------------------------------------------------ Wave 1


def wave1(q: Queue) -> list[dict]:
    tasks = []
    # throughput benchmarks: CPU vs GPU, learners per GPU, environment counts
    bench = [("lunar", "dqn", 40_000), ("lunar", "rainbow", 20_000), ("lunar", "ppo", 100_000),
             ("lunar", "a2c", 100_000), ("walker", "sac", 15_000), ("walker", "td3", 20_000),
             ("walker", "ppo_cont", 100_000)]
    for env, algo, steps in bench:
        for device, ks in (("cpu", [1]), ("cuda", [1, 2, 4])):
            for k in ks:
                key = f"bench/{env}/{algo}/{device}/k{k}"
                tasks.append({"id": tid(key), "key": key, "kind": "bench", "wave": 1, "family": "bench",
                              "cpus": k, "gpu": int(device == "cuda"), "est_min": 12, "priority": 10,
                              "spec": {"env": env, "algo": algo, "steps": steps, "learners": k, "device": device,
                                       "hp": default_hp(env, algo), "key": key}})
    for n_envs in (4, 8, 16, 32):
        key = f"bench/lunar/ppo/cpu/envs{n_envs}"
        tasks.append({"id": tid(key), "key": key, "kind": "bench", "wave": 1, "family": "bench", "cpus": 1, "gpu": 0,
                      "est_min": 10, "priority": 10,
                      "spec": {"env": "lunar", "algo": "ppo", "steps": 100_000, "learners": 1, "device": "cpu",
                               "hp": {"n_envs": n_envs, "n_steps": max(64, 16384 // n_envs)}, "key": key}})
    for bs in (64, 256):
        key = f"bench/lunar/dqn/cpu/bs{bs}"
        tasks.append({"id": tid(key), "key": key, "kind": "bench", "wave": 1, "family": "bench", "cpus": 1, "gpu": 0,
                      "est_min": 10, "priority": 10,
                      "spec": {"env": "lunar", "algo": "dqn", "steps": 40_000, "learners": 1, "device": "cpu",
                               "hp": {"batch_size": bs}, "key": key}})
    # default-hyperparameter pilots (correctness + early results), 2 seeds each
    for algo in LUNAR_DISCRETE:
        for s in (0, 1):
            tasks.append(train_task(f"pilot/lunar/{algo}/s{s}", 1, f"pilot-{algo}", "lunar", algo, 900 + s,
                                    BUDGET[("lunar", algo)], priority=8))
    for algo in WALKER:
        for s in (0, 1):
            tasks.append(train_task(f"pilot/walker/{algo}/s{s}", 1, f"pilot-w-{algo}", "walker", algo, 900 + s,
                                    BUDGET[("walker", algo)], priority=9))
    return tasks


# ------------------------------------------------------------------ Wave 2 (HPO)

HPO_SPACE = {
    "dqn_like": {"lr": ("log", 1e-4, 2e-3), "batch_size": ("cat", [64, 128, 256]), "buffer_size": ("cat", [50_000, 100_000, 300_000]),
                 "target_update": ("cat", [250, 1000, 4000]), "eps_fraction": ("float", 0.05, 0.3),
                 "eps_end": ("float", 0.01, 0.1), "gamma": ("cat", [0.98, 0.99, 0.995]), "train_freq": ("cat", [4, 8]),
                 "gradient_steps": ("cat", [1, 2])},
    "rainbow": {"lr": ("log", 6e-5, 1e-3), "batch_size": ("cat", [64, 128, 256]), "n_step": ("cat", [3, 5]),
                "target_update": ("cat", [1000, 2000, 4000]), "gamma": ("cat", [0.99, 0.995]),
                "per_alpha": ("float", 0.4, 0.7), "v_min": ("cat", [-200.0, -300.0]), "v_max": ("cat", [200.0, 300.0])},
    "ppo": {"lr": ("log", 1e-4, 1e-3), "n_steps": ("cat", [256, 512, 1024, 2048]), "batch_size": ("cat", [64, 128, 256, 512]),
            "n_epochs": ("cat", [4, 8, 10]), "gamma": ("cat", [0.99, 0.995, 0.999]), "gae_lambda": ("cat", [0.9, 0.95, 0.98]),
            "ent_coef": ("log", 1e-5, 2e-2), "clip": ("cat", [0.1, 0.2, 0.3])},
    "a2c": {"lr": ("log", 1e-4, 3e-3), "n_steps": ("cat", [5, 8, 16, 32]), "gamma": ("cat", [0.99, 0.995, 0.999]),
            "gae_lambda": ("cat", [0.9, 0.95, 1.0]), "ent_coef": ("log", 1e-6, 1e-2), "n_envs": ("cat", [8, 16]),
            "optimizer": ("cat", ["rmsprop", "adam"])},
    "ppo_cont": {"lr": ("log", 1e-4, 1e-3), "n_steps": ("cat", [1024, 2048]), "batch_size": ("cat", [256, 1024, 4096]),
                 "n_epochs": ("cat", [5, 10]), "gae_lambda": ("cat", [0.9, 0.95]), "clip": ("cat", [0.1, 0.2, 0.3]),
                 "log_std_init": ("float", -1.0, 0.0)},
    "sac": {"learning_rate": ("log", 1e-4, 1e-3), "batch_size": ("cat", [256, 512]), "gamma": ("cat", [0.98, 0.99]),
            "tau": ("cat", [0.005, 0.01, 0.02]), "train_freq": ("cat", [1, 8, 64]), "learning_starts": ("cat", [5000, 10000])},
    "td3": {"learning_rate": ("log", 1e-4, 1e-3), "batch_size": ("cat", [100, 256, 512]), "gamma": ("cat", [0.98, 0.99]),
            "tau": ("cat", [0.005, 0.01]), "action_noise_sigma": ("float", 0.05, 0.3), "policy_delay": ("cat", [2, 3])},
}
HPO_STUDIES = {  # (env, algo): (space, n_trials_rung0, rung0 budget fraction, promoted to rung1)
    ("lunar", "dqn"): ("dqn_like", 20, 0.4, 6), ("lunar", "double_dqn"): ("dqn_like", 20, 0.4, 6),
    ("lunar", "dueling_dqn"): ("dqn_like", 20, 0.4, 6), ("lunar", "rainbow"): ("rainbow", 16, 0.4, 5),
    ("lunar", "ppo"): ("ppo", 20, 0.4, 6), ("lunar", "a2c"): ("a2c", 16, 0.4, 5),
    ("walker", "ppo_cont"): ("ppo_cont", 12, 0.3, 4), ("walker", "sac"): ("sac", 12, 0.3, 4),
    ("walker", "td3"): ("td3", 12, 0.3, 4),
}
HPO_PARALLEL = 10  # in-flight trials per study, so TPE learns from earlier trials


def _space_to_optuna(space: dict):
    import optuna

    d = {}
    for k, (kind, *a) in space.items():
        if kind == "log":
            d[k] = optuna.distributions.FloatDistribution(a[0], a[1], log=True)
        elif kind == "float":
            d[k] = optuna.distributions.FloatDistribution(a[0], a[1])
        else:
            d[k] = optuna.distributions.CategoricalDistribution(a[0])
    return d


def read_result(q: Queue, task_id: str) -> dict | None:
    p = q.root / "o" / task_id / "result.json"
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _utd_bug(env: str, algo: str, t: dict) -> bool:
    """Amendment A2: the walker SAC space varied train_freq while gradient_steps stayed at the
    default 64, so train_freq 1/8 meant 64/8 gradient updates per environment step (unintended,
    ~1-7 steps/s).  Such trials are re-run as `t{i}r` with gradient_steps = train_freq."""
    hp = t.get("spec", {}).get("hp", {})
    return (algo == "sac" and env == "walker" and "gradient_steps" not in hp
            and int(hp.get("train_freq", 64)) != 64)


def _supersede(q: Queue, t: dict) -> None:
    """Retire an original trial that is pending (not running): move it out of the active queue,
    flagged so that status files do not count it as a failure.  Running ones are retired the
    next time they return to the queue."""
    src = q.path("pending", t["id"])
    if not src.exists():
        return
    tmp = src.with_name(src.name + ".edit")
    try:
        os.rename(src, tmp)
    except OSError:
        return
    d = json.loads(tmp.read_text())
    d["superseded"] = "amendment A2: re-run as revised trial with gradient_steps = train_freq"
    tmp.write_text(json.dumps(d, indent=1))
    os.rename(tmp, q.path("failed", t["id"]))
    q.log("superseded", id=t["id"], key=t.get("key"))


def _revised_trial(q: Queue, t: dict, env: str, algo: str, full: int) -> dict:
    key = t["key"] + "r"
    hp = {**t["spec"]["hp"], "gradient_steps": int(t["spec"]["hp"]["train_freq"])}
    return train_task(key, 2, f"hpo-{algo}", env, algo, t["spec"]["seed"], t["spec"]["steps"], hp=hp, priority=7,
                      extra={"hpo_params": t["spec"]["hpo_params"],
                             "eval_every": t["spec"].get("eval_every") or max(10_000, t["spec"]["steps"] // 8),
                             "schedule_steps": full, "revises": t["key"]})


def wave2(q: Queue) -> list[dict]:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tasks = []
    done = q.done_ids()
    for (env, algo), (space_name, n0, frac, n_promote) in HPO_STUDIES.items():
        space = HPO_SPACE[space_name]
        dists = _space_to_optuna(space)
        full = BUDGET[(env, algo)]
        r0_steps = int(full * frac)
        trials = []  # existing rung-0 trials, in creation order
        for i in range(n0):
            t = q.read(q.path("done", tid(f"hpo/{env}/{algo}/t{i}"))) or q.read(q.path("pending", tid(f"hpo/{env}/{algo}/t{i}"))) \
                or q.read(q.path("claimed", tid(f"hpo/{env}/{algo}/t{i}"))) or q.read(q.path("failed", tid(f"hpo/{env}/{algo}/t{i}")))
            if t is None:
                break
            if _utd_bug(env, algo, t):  # amendment A2: use the corrected re-run in its place
                _supersede(q, t)
                rt = _revised_trial(q, t, env, algo, full)
                tasks.append(rt)
                t = q.read(q.path("done", rt["id"])) or rt
            trials.append(t)
        in_flight = sum(1 for t in trials if t["id"] not in done)
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=int(tid(env + algo)[1:], 16) % 2**31, n_startup_trials=6,
                                                                       multivariate=True))
        for t in trials:
            if t["id"] in done:
                r = read_result(q, t["id"])
                v = (r or {}).get("best_val", {}) or {}
                if "val_score" in v:
                    study.add_trial(optuna.trial.create_trial(params=t["spec"]["hpo_params"], distributions=dists,
                                                              value=float(v["val_score"])))
        i = len(trials)
        par = n0 if env == "walker" else HPO_PARALLEL  # walker is the critical path: all trials at once
        while i < n0 and in_flight < par:
            trial = study.ask(dists)
            params = {k: (v.item() if hasattr(v, "item") else v) for k, v in trial.params.items()}
            key = f"hpo/{env}/{algo}/t{i}"
            tk = train_task(key, 2, f"hpo-{algo}", env, algo, 100 + i, r0_steps, hp=params, priority=5,
                            extra={"hpo_params": params, "eval_every": max(10_000, r0_steps // 8),
                                   "schedule_steps": full})
            tasks.append(tk)
            study.tell(trial, state=optuna.trial.TrialState.FAIL)  # placeholder so the next ask differs
            in_flight += 1
            i += 1
        # successive halving: when all rung-0 trials are done, continue the best to full budget
        if len(trials) == n0 and all(t["id"] in done for t in trials):
            scored = []
            for t in trials:
                r = read_result(q, t["id"])
                v = ((r or {}).get("best_val") or {}).get("val_score")
                if v is not None:
                    scored.append((v, t))
            scored.sort(key=lambda x: -x[0])
            for _, t in scored[:n_promote]:
                key = f"hpo1/{env}/{algo}/{t['key'].rsplit('/', 1)[1]}"
                tasks.append(train_task(key, 2, f"hpo-{algo}", env, algo, t["spec"]["seed"], full,
                                        hp=t["spec"]["hp"], priority=6, deps=[t["id"]],
                                        extra={"hpo_params": t["spec"]["hpo_params"],
                                               "resume_from": str(q.root / "o" / t["id"]),
                                               "schedule_steps": full, "rung": 1}))
    return tasks


def best_hp(q: Queue, env: str, algo: str) -> dict | None:
    """Selected configuration = highest validation score among rung-1 trials.
    Returns None until every promoted trial of the study is done."""
    space_name, n0, frac, n_promote = HPO_STUDIES[(env, algo)]
    best, best_v, seen = None, -1e9, 0
    names = [f"t{i}" for i in range(n0)] + [f"t{i}r" for i in range(n0)]  # r = amendment A2 re-run
    for name in names:
        t = q.read(q.path("done", tid(f"hpo1/{env}/{algo}/{name}")))
        if t is None:
            if q.state_of(tid(f"hpo1/{env}/{algo}/{name}")) is not None:
                return None  # still running
            continue
        seen += 1
        r = read_result(q, t["id"])
        v = ((r or {}).get("best_val") or {}).get("val_score")
        if v is not None and v > best_v:
            best, best_v = t["spec"]["hp"], v
    return best if seen else None


# ------------------------------------------------------------------ driver


def plan(q: Queue, cfg: dict) -> int:
    tasks = wave1(q) + wave2(q)
    try:
        from lunarpilot.orchestration import stages

        tasks += stages.stages_w3plus(q, cfg)
    except ImportError:
        pass
    known = q.known_ids()
    added = sum(q.add(t, known) for t in tasks)
    if added:
        q.log("planner_added", n=added)
    return added


def is_complete(q: Queue) -> bool:
    return (q.root / "q" / "COMPLETE").exists()
