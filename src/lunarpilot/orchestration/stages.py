"""Waves 3-7 of the experiment graph.  Every rule only reads *validation* results
(or training completion); test-suite results are produced here but never read by
any decision rule (protocol section 9)."""

from __future__ import annotations

import json

from lunarpilot.orchestration.planner import (
    BUDGET,
    GPU_ALGOS,
    HPO_STUDIES,
    LUNAR_DISCRETE,
    WALKER,
    best_hp,
    default_hp,
    read_result,
    tid,
    train_task,
)
from lunarpilot.orchestration.queue import Queue

MAIN_SEEDS = range(10)
STRAT_SEEDS = range(8)
STRATEGIES = ["dr", "curriculum", "adaptive_curriculum", "curriculum_dr"]
DR_FACTORS = {"dr_wind": "dr:wind,turbulence", "dr_gravity": "dr:gravity", "dr_obs": "dr:obs_noise,obs_dropout",
              "dr_act": "dr:action_delay,action_noise", "dr_engine": "dr:engine"}
FD_SEEDS = range(5)
FD_CYCLES_FIXED = 3
FD_CYCLES_MAX = 5
FD_CYCLE_FRAC = 0.4  # extra training per cycle, as a fraction of the base budget
SEARCH_METHODS = ["random", "lhs", "tpe", "cmaes", "cem"]
EVAL_N = {"lunar": 100, "lunar_cont": 60, "walker": 40}
AVG_EP_STEPS = {"lunar": 350, "lunar_cont": 350, "walker": 1200}  # used to convert discovery sims -> steps


class Ctx:
    def __init__(self, q: Queue):
        self.q = q
        self.done = q.done_ids()
        self.tasks: list[dict] = []

    def is_done(self, key: str) -> bool:
        return tid(key) in self.done

    def res(self, key: str) -> dict | None:
        return read_result(self.q, tid(key)) if self.is_done(key) else None

    def out(self, key: str) -> str:
        return str(self.q.root / "o" / tid(key))

    def add(self, t: dict) -> None:
        self.tasks.append(t)


def val_of(c: Ctx, key: str, field: str = "val_score") -> float | None:
    r = c.res(key)
    return ((r or {}).get("best_val") or {}).get(field)


def hp_for(c: Ctx, env: str, algo: str) -> dict | None:
    if (env, algo) in HPO_STUDIES:
        hp = best_hp(c.q, env, algo)
        return None if hp is None else hp
    return default_hp(env, algo)


def eval_task(c: Ctx, run_key: str, env: str, suite: str, n: int, wave: int, family: str, record: int = 0,
              which: str = "best", priority: int = 1) -> dict:
    key = f"eval/{run_key}/{suite}/{which}/n{n}"
    est = {"lunar": 3, "lunar_cont": 3, "walker": 10}[env] * (n / 50)
    return {"id": tid(key), "key": key, "kind": "eval", "wave": wave, "family": family, "cpus": 1, "gpu": 0,
            "deps": [tid(run_key)], "est_min": est + 2, "priority": priority,
            "spec": {"run": tid(run_key), "env": env, "suite": suite, "n": n, "which": which, "record": record,
                     "key": key}}


def evals_for_run(c: Ctx, run_key: str, env: str, wave: int, sweeps: bool) -> None:
    c.add(eval_task(c, run_key, env, "test", EVAL_N[env], wave, f"eval-{env}"))
    if sweeps:
        from lunarpilot.evaluation.jobs import SWEEPS

        for axis in SWEEPS["lunar" if env.startswith("lunar") else "walker"]:
            c.add(eval_task(c, run_key, env, f"sweep:{axis}", 20, wave, f"sweep-{env}"))


# ---------------------------------------------------------------- W3 benchmarking


def representative(c: Ctx, env: str, family: list[str]) -> str | None:
    """Algorithm with the best validation score among tuned rung-1 trials of `family`
    (independent of any test result).  None until all studies in `family` finish."""
    best, best_v = None, -1e9
    for algo in family:
        if best_hp(c.q, env, algo) is None:
            return None
        _, n0, _, _ = HPO_STUDIES[(env, algo)]
        for i in range(n0):
            v = val_of(c, f"hpo1/{env}/{algo}/t{i}")
            if v is not None and v > best_v:
                best, best_v = algo, v
    return best


def w3(c: Ctx) -> dict:
    reps = {}
    for algo in LUNAR_DISCRETE:
        hp = hp_for(c, "lunar", algo)
        if hp is None:
            continue
        for s in MAIN_SEEDS:
            k = f"main/lunar/{algo}/standard/s{s}"
            c.add(train_task(k, 3, f"main-{algo}", "lunar", algo, s, BUDGET[("lunar", algo)], hp=hp, priority=4))
            evals_for_run(c, k, "lunar", 3, sweeps=s < 5)
    for algo in ("sb3_dqn", "sb3_ppo"):
        for s in range(5):
            k = f"ref/lunar/{algo}/standard/s{s}"
            c.add(train_task(k, 3, f"ref-{algo}", "lunar", algo, s, BUDGET[("lunar", algo)], priority=3, gpu=False))
            evals_for_run(c, k, "lunar", 3, sweeps=False)
    for algo in ("sac", "td3", "ppo_cont"):
        for s in range(5):
            k = f"main/lunar_cont/{algo}/standard/s{s}"
            c.add(train_task(k, 3, f"cont-{algo}", "lunar_cont", algo, s, BUDGET[("lunar_cont", algo)], priority=3))
            evals_for_run(c, k, "lunar_cont", 3, sweeps=False)
    for base in ("random", "heuristic"):
        for env in ("lunar", "lunar_cont"):
            key = f"eval/{base}/{env}/test"
            c.add({"id": tid(key), "key": key, "kind": "eval", "wave": 3, "family": "eval-baseline", "cpus": 1,
                   "gpu": 0, "est_min": 5, "spec": {"run": base, "env": env, "suite": "test", "n": EVAL_N[env]}})
    # representative value-based and policy-gradient methods for robustness studies
    rv = representative(c, "lunar", ["dqn", "double_dqn", "dueling_dqn", "rainbow"])
    rp = representative(c, "lunar", ["ppo", "a2c"])
    for algo in [a for a in (rv, rp) if a]:
        reps[algo] = True
        hp = hp_for(c, "lunar", algo)
        for strat in STRATEGIES:
            for s in STRAT_SEEDS:
                k = f"main/lunar/{algo}/{strat}/s{s}"
                c.add(train_task(k, 3, f"strat-{algo}", "lunar", algo, s, BUDGET[("lunar", algo)], hp=hp,
                                 strategy=strat, priority=4))
                evals_for_run(c, k, "lunar", 3, sweeps=s < 5)
        for name, strat in DR_FACTORS.items():
            for s in range(4):
                k = f"main/lunar/{algo}/{name}/s{s}"
                c.add(train_task(k, 3, f"drf-{algo}", "lunar", algo, s, BUDGET[("lunar", algo)], hp=hp,
                                 strategy=strat, priority=2))
                evals_for_run(c, k, "lunar", 3, sweeps=s < 2)
    # walker baselines (W3 continuous-control benchmarking)
    for algo in WALKER:
        hp = hp_for(c, "walker", algo)
        if hp is None:
            continue
        for s in MAIN_SEEDS:
            k = f"main/walker/{algo}/standard/s{s}"
            c.add(train_task(k, 3, f"walker-{algo}", "walker", algo, s, BUDGET[("walker", algo)], hp=hp, priority=4))
            evals_for_run(c, k, "walker", 3, sweeps=s < 3)
    return {"lunar_value": rv, "lunar_pg": rp}


# ---------------------------------------------------------------- W4 failure discovery


def search_task(c: Ctx, target_key: str, env: str, method: str, seed: int, budget: int, wave: int, family: str,
                refs: list[str], k: int = 4, objective: str = "severity") -> dict:
    key = f"search/{target_key}/{method}/b{budget}/s{seed}" + ("/regret" if objective == "regret" else "")
    deps = [tid(target_key)] + [tid(r) for r in refs]
    return {"id": tid(key), "key": key, "kind": "search", "wave": wave, "family": family, "cpus": 1, "gpu": 0,
            "deps": deps, "est_min": (budget / 1000) * {"lunar": 6, "lunar_cont": 6, "walker": 30}[env] + 5,
            "priority": 3,
            "spec": {"mode": "search", "target": tid(target_key), "env": env, "method": method, "seed": seed,
                     "budget": budget, "k": k, "refs": [tid(r) for r in refs], "confirm_n": 20, "max_confirm": 20,
                     "objective": objective, "key": key}}


def registry_task(c: Ctx, key: str, env: str, target_key: str, searches: list[str], previous: list[str], cycle: int,
                  wave: int, family: str) -> dict:
    return {"id": tid(key), "key": key, "kind": "search", "wave": wave, "family": family, "cpus": 1, "gpu": 0,
            "deps": [tid(s) for s in searches] + [tid(p) for p in previous], "est_min": 2, "priority": 5,
            "spec": {"mode": "registry", "env": env, "target": tid(target_key), "searches": [tid(s) for s in searches],
                     "previous": [tid(p) for p in previous], "cycle": cycle, "key": key}}


def w4(c: Ctx, reps: dict) -> None:
    """RQ3: compare search methods at equal budget on fixed target policies."""
    for algo in [a for a in (reps.get("lunar_value"), reps.get("lunar_pg")) if a]:
        refs = [f"main/lunar/{algo}/dr/s6", f"main/lunar/{algo}/curriculum_dr/s6", f"main/lunar/{algo}/dr/s7"]
        for strat in ("standard", "dr"):
            for s in range(3):
                target = f"main/lunar/{algo}/{strat}/s{s}"
                searches = []
                for m in SEARCH_METHODS:
                    for ss in (0, 1):
                        t = search_task(c, target, "lunar", m, ss, 1200, 4, f"search-{algo}", refs)
                        c.add(t)
                        searches.append(t["key"])
                reg = registry_task(c, f"registry/{target}/c0", "lunar", target, searches, [], 0, 4, f"registry-{algo}")
                c.add(reg)
                # cross-policy vulnerability transfer: other algorithms' policies on these failures
                for other in LUNAR_DISCRETE:
                    for os_ in range(3):
                        rk = f"main/lunar/{other}/standard/s{os_}"
                        key = f"eval/{rk}/registry:{reg['id']}/best/n10"
                        c.add({"id": tid(key), "key": key, "kind": "eval", "wave": 4, "family": "transfer",
                               "cpus": 1, "gpu": 0, "deps": [tid(rk), reg["id"]], "est_min": 4, "priority": 1,
                               "spec": {"run": tid(rk), "env": "lunar", "suite": f"registry:{reg['id']}", "n": 10}})
                # Protocol amendment A1 (2026-12-23): the same comparison with a solvability-aware
                # (regret) objective.  Reported alongside the original, pre-registered analysis.
                searches_r = []
                for m in SEARCH_METHODS:
                    for ss in (0, 1):
                        t = search_task(c, target, "lunar", m, ss, 1200, 4, f"search2-{algo}", refs, objective="regret")
                        c.add(t)
                        searches_r.append(t["key"])
                c.add(registry_task(c, f"registry/{target}/c0r", "lunar", target, searches_r, [], 0, 4, f"registry2-{algo}"))


# ---------------------------------------------------------------- W5 failure-driven retraining


def fd_pipeline(c: Ctx, env: str, algo: str, hp: dict, wave: int) -> None:
    """Per-seed iterative pipeline:
       cycle 0 policy = standard policy of that seed
       cycle k: search (TPE + CMA-ES, 600 sims each) on policy_{k-1} -> registry_k (with
       history) -> retrain policy_k warm-started from policy_{k-1} for FD_CYCLE_FRAC*budget
       steps with the 40/30/30 mixture (and the diversity-aware variant).
       Controls warm-started from the same cycle-0 policy:
         xstd_steps_k / xdr_steps_k : same cumulative training steps (matched A)
         xstd_total_k / xdr_total_k : + discovery & confirmation simulations converted
                                      to environment steps (matched B)
    """
    base_budget = BUDGET[(env, algo)]
    extra = int(FD_CYCLE_FRAC * base_budget)
    for s in FD_SEEDS:
        base = f"main/{env}/{algo}/standard/s{s}"
        refs = [f"main/{env}/{algo}/dr/s6", f"main/{env}/{algo}/dr/s7"] if env == "lunar" else \
               [f"main/{env}/{algo}/dr/s5"]
        for variant in ("fd", "fddiv"):
            prev_policy = base
            prev_regs: list[str] = []
            cum_steps, cum_sims = 0, 0
            for cycle in range(1, FD_CYCLES_MAX + 1):
                if cycle > FD_CYCLES_FIXED and not _keep_going(c, env, algo, variant, s, cycle):
                    break
                searches = []
                for m in ("tpe", "cmaes"):
                    t = search_task(c, prev_policy, env, m, cycle, 600, wave, f"fdsearch-{env}", refs)
                    c.add(t)
                    searches.append(t["key"])
                reg_key = f"registry/{env}/{algo}/{variant}/s{s}/c{cycle}"
                c.add(registry_task(c, reg_key, env, prev_policy, searches, prev_regs, cycle, wave, f"fdreg-{env}"))
                cum_steps += extra
                reg_res = c.res(reg_key)
                if reg_res is not None:
                    cum_sims += int(reg_res.get("cost", 0))
                pol_key = f"fd/{env}/{algo}/{variant}/s{s}/c{cycle}"
                c.add(train_task(pol_key, wave, f"fd-{env}", env, algo, 500 + s, extra, hp=hp,
                                 strategy="failure_driven" if variant == "fd" else "failure_driven_div",
                                 deps=[tid(reg_key)], priority=6,
                                 extra={"hard": str(c.q.root / "o" / tid(reg_key) / "hard.json"),
                                        "warm_start": str(c.q.root / "o" / tid(prev_policy) / "best.pt"),
                                        "schedule_steps": extra, "fd_cycle": cycle}))
                evals_for_run(c, pol_key, env, wave, sweeps=(cycle == FD_CYCLES_FIXED and s < 3))
                c.add(eval_task(c, pol_key, env, "val", 40, wave, f"fdval-{env}", priority=6))
                # forgetting: evaluate this policy on every registry so far (resolved / persistent failures)
                for rk in prev_regs + [reg_key]:
                    key = f"eval/{pol_key}/registry:{tid(rk)}/best/n10"
                    c.add({"id": tid(key), "key": key, "kind": "eval", "wave": wave, "family": f"forget-{env}",
                           "cpus": 1, "gpu": 0, "deps": [tid(pol_key), tid(rk)], "est_min": 4, "priority": 2,
                           "spec": {"run": tid(pol_key), "env": env, "suite": f"registry:{tid(rk)}", "n": 10}})
                # matched controls (only for the standard FD variant; shared by fddiv)
                if variant == "fd":
                    for ctl, strat in (("xstd", "standard"), ("xdr", "dr")):
                        k1 = f"ctl/{env}/{algo}/{ctl}_steps/s{s}/c{cycle}"
                        c.add(train_task(k1, wave, f"ctl-{env}", env, algo, 700 + s, cum_steps, hp=hp, strategy=strat,
                                         priority=5, extra={"warm_start": str(c.q.root / "o" / tid(base) / "best.pt"),
                                                            "schedule_steps": cum_steps}, deps=[tid(base)]))
                        evals_for_run(c, k1, env, wave, sweeps=False)
                        if reg_res is not None:
                            total = cum_steps + cum_sims * AVG_EP_STEPS[env]
                            k2 = f"ctl/{env}/{algo}/{ctl}_total/s{s}/c{cycle}"
                            c.add(train_task(k2, wave, f"ctl-{env}", env, algo, 800 + s, total, hp=hp,
                                             strategy=strat, priority=5,
                                             extra={"warm_start": str(c.q.root / "o" / tid(base) / "best.pt"),
                                                    "schedule_steps": total, "matched_total_sims": cum_sims},
                                             deps=[tid(base)]))
                            evals_for_run(c, k2, env, wave, sweeps=False)
                prev_policy = pol_key
                prev_regs = prev_regs + [reg_key]
                if not c.is_done(pol_key):
                    break  # later cycles need this policy


def _keep_going(c: Ctx, env, algo, variant, s, cycle) -> bool:
    """Protocol 8: continue beyond the fixed cycles while validation OOD success
    improves >= 2 pp without nominal drop > 3 pp; stop after two non-improving cycles."""
    def val(cyc):
        if cyc == 0:
            return None
        r = c.q.read(c.q.path("done", tid(f"eval/fd/{env}/{algo}/{variant}/s{s}/c{cyc}/val/best/n40")))
        if r is None:
            return None
        p = c.q.root / "o" / r["id"] / "summary.json"
        try:
            d = json.loads(p.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        return d.get("ood", {}).get("success"), d.get("nominal", {}).get("success")
    hist = [val(k) for k in range(1, cycle)]
    if any(h is None for h in hist):
        return False
    gains = [(hist[i][0] - hist[i - 1][0] >= 0.02 and hist[i - 1][1] - hist[i][1] <= 0.03) for i in range(1, len(hist))]
    return not (len(gains) >= 2 and not gains[-1] and not gains[-2])


def w5(c: Ctx, reps: dict) -> None:
    for algo in [a for a in (reps.get("lunar_value"), reps.get("lunar_pg")) if a]:
        fd_pipeline(c, "lunar", algo, hp_for(c, "lunar", algo), 5)
    # routing datasets and routers (episode-level and online)
    if reps.get("lunar_value") and reps.get("lunar_pg"):
        _routing(c, reps)


def _routing(c: Ctx, reps: dict) -> None:
    rv, rp = reps["lunar_value"], reps["lunar_pg"]
    cands = []
    for algo in (rv, rp):
        cands += [f"main/lunar/{algo}/standard/s0", f"main/lunar/{algo}/dr/s0", f"main/lunar/{algo}/curriculum_dr/s0",
                  f"fd/lunar/{algo}/fd/s0/c{FD_CYCLES_FIXED}"]
    cands += [f"main/lunar/{rv}/dr_wind/s0", f"main/lunar/{rv}/dr_act/s0", f"main/lunar/{rv}/dr_obs/s0",
              f"main/lunar/{rv}/dr_engine/s0"]
    if not all(c.is_done(k) for k in cands):
        return
    data = []
    for split, n_chunks in (("router-train", 8), ("router-eval", 4)):
        for ch in range(n_chunks):
            key = f"routerdata/lunar/{split}/{ch}"
            data.append(key)
            c.add({"id": tid(key), "key": key, "kind": "router", "wave": 5, "family": "routerdata", "cpus": 1,
                   "gpu": 0, "deps": [tid(k) for k in cands], "est_min": 40, "priority": 5,
                   "spec": {"mode": "data", "env": "lunar", "split": split, "chunk": ch, "n_chunks": n_chunks,
                            "scenarios_per_chunk": 150, "candidates": [tid(k) for k in cands],
                            "candidate_keys": cands, "fallback": tid(f"main/lunar/{rv}/dr/s0"), "key": key}})
    key = "router/lunar/fit"
    c.add({"id": tid(key), "key": key, "kind": "router", "wave": 5, "family": "router", "cpus": 4, "gpu": 0,
           "deps": [tid(d) for d in data], "est_min": 30, "priority": 6,
           "spec": {"mode": "fit", "env": "lunar", "data": [tid(d) for d in data], "candidates": [tid(k) for k in cands],
                    "candidate_keys": cands, "fallback": tid(f"main/lunar/{rv}/dr/s0"), "key": key}})
    key2 = "router/lunar/evaluate"
    c.add({"id": tid(key2), "key": key2, "kind": "router", "wave": 5, "family": "router", "cpus": 1, "gpu": 0,
           "deps": [tid(key)], "est_min": 60, "priority": 6,
           "spec": {"mode": "evaluate", "env": "lunar", "fit": tid(key), "candidates": [tid(k) for k in cands],
                    "candidate_keys": cands, "fallback": tid(f"main/lunar/{rv}/dr/s0"), "n_per_group": 60,
                    "key": key2}})


# ---------------------------------------------------------------- W6 cross-env, ablations, export


ABLATIONS = {
    "rainbow": {"no_per": {"per": False}, "no_nstep": {"n_step": 1}, "no_noisy": {"noisy": False},
                "no_c51": {"atoms": 1}, "no_dueling": {"dueling": False}, "no_double": {"double": False}},
    "ppo": {"no_gae": {"gae_lambda": 1.0}, "no_clip": {"clip": 100.0}, "no_advnorm": {"norm_adv": False},
            "no_entropy": {"ent_coef": 0.0}, "obs_norm": {"normalize_obs": True}},
    "dqn": {"no_target": {"target_update": 4}, "small_buffer": {"buffer_size": 10_000},
            "huge_lr": {"lr": 3e-3}},
}
SIZES = [(32, 32), (64, 64), (128, 128), (256, 256), (512, 512)]


def w6(c: Ctx, reps: dict) -> None:
    for algo, abl in ABLATIONS.items():
        hp = hp_for(c, "lunar", algo)
        if hp is None:
            continue
        for name, over in abl.items():
            for s in range(4):
                k = f"abl/lunar/{algo}/{name}/s{s}"
                c.add(train_task(k, 6, f"abl-{algo}", "lunar", algo, s, BUDGET[("lunar", algo)], hp={**hp, **over},
                                 priority=2))
                evals_for_run(c, k, "lunar", 6, sweeps=False)
    for algo in [a for a in (reps.get("lunar_value"), reps.get("lunar_pg")) if a]:
        hp = hp_for(c, "lunar", algo)
        for size in SIZES:
            for s in range(3):
                k = f"size/lunar/{algo}/{size[0]}x{size[1]}/s{s}"
                c.add(train_task(k, 6, f"size-{algo}", "lunar", algo, s, BUDGET[("lunar", algo)],
                                 hp={**hp, "hidden": list(size)}, priority=2))
                evals_for_run(c, k, "lunar", 6, sweeps=False)
        # independent replication with fresh seeds of the principal comparison
        for strat in ("standard", "dr", "curriculum_dr"):
            for s in range(20, 25):
                k = f"rep/lunar/{algo}/{strat}/s{s}"
                c.add(train_task(k, 6, f"rep-{algo}", "lunar", algo, s, BUDGET[("lunar", algo)], hp=hp,
                                 strategy=strat, priority=2))
                evals_for_run(c, k, "lunar", 6, sweeps=False)
    # walker robust training + failure-driven pipeline on the best walker algorithm
    rw = representative(c, "walker", WALKER) if all(best_hp(c.q, "walker", a) is not None for a in WALKER) else None
    if rw:
        hp = hp_for(c, "walker", rw)
        for algo in WALKER:
            hpa = hp_for(c, "walker", algo)
            for s in range(6):
                k = f"main/walker/{algo}/dr/s{s}"
                c.add(train_task(k, 6, f"walker-dr-{algo}", "walker", algo, s, BUDGET[("walker", algo)], hp=hpa,
                                 strategy="dr", priority=4))
                evals_for_run(c, k, "walker", 6, sweeps=s < 3)
        fd_pipeline(c, "walker", rw, hp, 6)


def stages_w3plus(q: Queue, cfg: dict) -> list[dict]:
    c = Ctx(q)
    reps = w3(c)
    w4(c, reps)
    w5(c, reps)
    w6(c, reps)
    _ = GPU_ALGOS
    return c.tasks
