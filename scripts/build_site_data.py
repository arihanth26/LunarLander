"""Aggregate collected experiment results into JSON for the website, README and figures.

    python scripts/build_site_data.py        (reads artifacts/remote, writes website/public/data)

Every number is computed from completed task outputs. The unit of analysis is the
independent training seed: episodes are averaged within a seed first, then 95%
bootstrap confidence intervals are taken over seeds.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
R = REPO / "artifacts" / "remote"
OUT = REPO / "website" / "public" / "data"
GROUPS = ["nominal", "in_dist", "mild_ood", "severe_ood", "combined_ood"]
NAMES = {"dqn": "DQN", "double_dqn": "Double DQN", "dueling_dqn": "Dueling Double DQN", "rainbow": "Rainbow-style DQN",
         "ppo": "PPO", "a2c": "A2C", "sb3_dqn": "SB3 DQN (reference)", "sb3_ppo": "SB3 PPO (reference)",
         "sac": "SAC", "td3": "TD3", "ppo_cont": "PPO (continuous)", "random": "Random", "heuristic": "Heuristic controller"}


def boot_ci(x, n=10_000, seed=0):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) == 0:
        return None
    if len(x) == 1:
        return [float(x[0]), float(x[0]), float(x[0])]
    g = np.random.default_rng(seed)
    m = x[g.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def load():
    tasks = {}
    for p in (R / "q" / "done").glob("*.json"):
        t = json.loads(p.read_text())
        tasks[t["key"]] = t
    return tasks


def summary(t):
    p = R / "o" / t["id"] / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def result(t):
    p = R / "o" / t["id"] / "result.json"
    return json.loads(p.read_text()) if p.exists() else None


def run_metrics(summ: dict) -> dict:
    d = {"success": summ["overall"]["success"], "return": summ["overall"]["return_mean"],
         "iqm": summ["overall"]["return_iqm"], "cvar10": summ["overall"]["cvar10"],
         "crash": summ["overall"].get("rate_crash"), "timeout": summ["overall"].get("rate_timeout"),
         "worst_group": summ.get("worst_group_success"), "ood": summ.get("ood", {}).get("success"),
         "gap": summ.get("generalization_gap"), "td_speed": summ["overall"].get("td_speed"),
         "landing_error": summ["overall"].get("landing_error"), "fuel": summ["overall"].get("fuel_used"),
         "length": summ["overall"].get("length")}
    for g in GROUPS:
        if g in summ:
            d[f"g_{g}"] = summ[g]["success"]
    return d


def aggregate(rows: list[dict]) -> dict:
    out = {"n_seeds": len(rows)}
    if not rows:
        return out
    for k in rows[0]:
        vals = [r.get(k) for r in rows]
        out[k] = boot_ci([v for v in vals if v is not None])
    return out


def test_evals(tasks, prefix: str):
    """{run_key: summary} for test-suite evaluations of runs whose key starts with prefix."""
    res = {}
    for k, t in tasks.items():
        if k.startswith(f"eval/{prefix}") and "/test/" in k:
            run = k[len("eval/"):].split("/test/")[0]
            s = summary(t)
            if s:
                res[run] = s
    return res


def paired(a: list[float], b: list[float], seed=0) -> dict:
    """Paired difference a-b over seeds: mean, bootstrap 95% CI, wins, Wilcoxon p (two-sided)."""
    d = np.asarray(a) - np.asarray(b)
    out = {"n": int(len(d)), "diff": boot_ci(d.tolist(), seed=seed), "wins": int((d > 0).sum())}
    try:
        out["wilcoxon_p"] = float(stats.wilcoxon(d).pvalue) if len(d) >= 2 and np.any(d != 0) else None
    except ValueError:
        out["wilcoxon_p"] = None
    return out


def fd_compare(tasks) -> dict:
    """RQ4.  Each failure-driven seed s and every control seed s start from the same cycle-0
    policy, so comparisons are paired by s.  Primary: the pre-registered fixed cycle 3 (all
    seeds reach it).  Secondary: the protocol-8 selected cycle per seed, chosen on the
    validation split only, compared with each control at that same cycle (matched budget)."""
    def test(run):
        t = tasks.get(f"eval/{run}/test/best/n100")
        return summary(t) if t else None

    def val(run):
        t = tasks.get(f"eval/{run}/val/best/n40")
        s = summary(t) if t else None
        return (s["ood"]["success"], s["nominal"]["success"]) if s else None

    metric = {"ood": lambda s: s["ood"]["success"], "worst_group": lambda s: s["worst_group_success"],
              "nominal": lambda s: s["nominal"]["success"]}
    out = {}
    algos = sorted({k.split("/")[2] for k in tasks if k.startswith("fd/lunar/")})
    for algo in algos:
        seeds = sorted({int(k.split("/")[4][1:]) for k in tasks if k.startswith(f"fd/lunar/{algo}/fd/")})
        res = {"seeds": seeds, "fixed_cycle": 3, "fixed": {}, "selected": {}, "selected_cycles": {}}
        controls = ["xstd_steps", "xstd_total", "xdr_steps", "xdr_total"]
        for variant in ("fd", "fddiv"):
            # selected cycle per seed (validation only)
            sel = {}
            for s in seeds:
                best, bv = None, None
                for cyc in range(1, 6):
                    v = val(f"fd/lunar/{algo}/{variant}/s{s}/c{cyc}")
                    if v is None:
                        break
                    if bv is None or (v[0] - bv[0] >= 0.02 and bv[1] - v[1] <= 0.03):
                        best, bv = cyc, v
                if best:
                    sel[s] = best
            res["selected_cycles"][variant] = sel
            for mode, cyc_of in (("fixed", lambda s: 3), ("selected", lambda s: sel.get(s))):
                for ctl in controls + ["standard_c0", "dr_c0"]:
                    pairs = {m: ([], []) for m in metric}
                    for s in seeds:
                        cyc = cyc_of(s)
                        if cyc is None:
                            continue
                        a = test(f"fd/lunar/{algo}/{variant}/s{s}/c{cyc}")
                        b = (test(f"main/lunar/{algo}/{ctl[:-3]}/s{s}") if ctl.endswith("_c0")
                             else test(f"ctl/lunar/{algo}/{ctl}/s{s}/c{cyc}"))
                        if a and b:
                            for m, f in metric.items():
                                pairs[m][0].append(f(a))
                                pairs[m][1].append(f(b))
                    if pairs["ood"][0]:
                        res[mode][f"{variant}_vs_{ctl}"] = {m: paired(*pairs[m]) for m in metric}
        out[algo] = res
    return out


def routing(tasks) -> dict:
    out = {}
    fit = tasks.get("router/lunar/fit")
    ev = tasks.get("router/lunar/evaluate")
    if fit and result(fit):
        r = result(fit)
        out["offline"] = {"table": r["table"], "candidates": r["candidate_keys"], "best_fixed": r["best_fixed"],
                          "n_train": r["n_train"], "n_eval": r["n_eval"], "model_bytes": r.get("model_bytes"),
                          "per_candidate_eval_success": r.get("per_candidate_eval_success")}
    if ev and result(ev):
        r = result(ev)
        out["closed_loop"] = r["modes"]
        # no per-episode outputs were saved for this task: conservative unpaired normal CI
        bf = r["modes"].get("best_fixed")
        for mode, v in r["modes"].items():
            if bf and mode != "best_fixed":
                se = np.sqrt(v["success"] * (1 - v["success"]) / v["n"] + bf["success"] * (1 - bf["success"]) / bf["n"])
                d = v["success"] - bf["success"]
                v["delta_vs_best_fixed"] = [d, d - 1.96 * se, d + 1.96 * se]
                v["delta_ci_method"] = "unpaired normal approximation (conservative)"
        p = R / "o" / ev["id"] / "episodes.csv"
        if p.exists():  # paired episode-level CI vs best fixed (same scenarios and seeds)
            df = pd.read_csv(p)
            if {"mode", "success", "episode"} <= set(df.columns):
                piv = df.pivot_table(index="episode", columns="mode", values="success")
                rng = np.random.default_rng(0)
                for mode in piv.columns:
                    if mode == "best_fixed":
                        continue
                    d = (piv[mode] - piv["best_fixed"]).dropna().to_numpy()
                    bs = rng.choice(d, (10_000, len(d))).mean(1)
                    out["closed_loop"][mode]["delta_vs_best_fixed"] = [float(d.mean()), *np.percentile(bs, [2.5, 97.5]).tolist()]
    return out


def main():
    tasks = load()
    OUT.mkdir(parents=True, exist_ok=True)
    data = {}
    # ---------------------------------------------------------------- algorithms (RQ1)
    algos = {}
    for env in ("lunar", "lunar_cont"):
        ev = test_evals(tasks, f"main/{env}/")
        ev.update({k: v for k, v in test_evals(tasks, f"ref/{env}/").items()})
        by = collections.defaultdict(list)
        for run, s in ev.items():
            _, e, algo, strat, seed = run.split("/")
            if strat == "standard":
                by[algo].append(run_metrics(s))
        for base in ("random", "heuristic"):
            t = tasks.get(f"eval/{base}/{env}/test")
            if t and summary(t):
                by[base] = [run_metrics(summary(t))]
        algos[env] = {a: {"name": NAMES.get(a, a), **aggregate(rows)} for a, rows in by.items()}
    data["algorithms"] = algos
    # ---------------------------------------------------------------- strategies (RQ2)
    strat = collections.defaultdict(lambda: collections.defaultdict(list))
    for run, s in test_evals(tasks, "main/lunar/").items():
        _, _, algo, st, seed = run.split("/")
        strat[algo][st].append(run_metrics(s))
    data["strategies"] = {a: {st: aggregate(v) for st, v in d.items()} for a, d in strat.items()
                          if len(d) > 1}
    # replication (fresh seeds 20-24)
    rep = collections.defaultdict(lambda: collections.defaultdict(list))
    for run, s in test_evals(tasks, "rep/lunar/").items():
        _, _, algo, st, seed = run.split("/")
        rep[algo][st].append(run_metrics(s))
    data["replication"] = {a: {st: aggregate(v) for st, v in d.items()} for a, d in rep.items()}
    # ---------------------------------------------------------------- sweeps
    sw = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    for k, t in tasks.items():
        if k.startswith("eval/main/lunar/") and "/sweep:" in k:
            run, rest = k[len("eval/"):].split("/sweep:")
            axis = rest.split("/")[0]
            _, _, algo, st, seed = run.split("/")
            p = R / "o" / t["id"] / "episodes.csv"
            if not p.exists():
                continue
            df = pd.read_csv(p, usecols=["group", "success", "return"])
            for g, d in df.groupby("group"):
                val = float(str(g).split("=")[1])
                sw[f"{algo}/{st}"][axis][val].append(float(d["success"].mean()))
    data["sweeps"] = {cfg: {axis: [{"x": x, **dict(zip(("mean", "lo", "hi"), boot_ci(v), strict=True))} for x, v in sorted(vals.items())]
                            for axis, vals in axes.items()} for cfg, axes in sw.items()}
    # ---------------------------------------------------------------- learning curves
    curves = collections.defaultdict(list)
    for k, t in tasks.items():
        if (k.startswith("main/lunar/") and "/standard/" in k) or k.startswith("main/lunar_cont/"):
            p = R / "o" / t["id"] / "metrics.csv"
            if p.exists():
                m = pd.read_csv(p)
                cols = [c for c in ("step", "wall", "val_success", "val_return", "val_nominal_success", "train_return") if c in m]
                curves[k.split("/")[1] + "/" + k.split("/")[2]].append({c: m[c].round(4).tolist() for c in cols} |
                                                                     {"seed": t["spec"]["seed"]})
    data["curves"] = curves
    # ---------------------------------------------------------------- failure search (RQ3)
    # original pre-registered objective (severity) and amendment A1 (regret) are kept apart
    srch = {"severity": collections.defaultdict(list), "regret": collections.defaultdict(list)}
    for k, t in tasks.items():
        if k.startswith("search/main/"):
            r = result(t)
            if r and "method" in r:
                srch["regret" if k.endswith("/regret") else "severity"][r["method"]].append(r)
    fields = ("confirmed_per_1000_sims", "screen_failures_per_1000_sims", "first_confirmed_sims",
              "diversity_mean_pairwise", "n_clusters", "severity_mean_pfail", "confirmed_unsolvable", "search_seconds")
    for obj, name in (("severity", "search"), ("regret", "search_regret")):
        data[name] = {m: {"n": len(v), **{f: boot_ci([x.get(f) for x in v if x.get(f) is not None]) for f in fields}}
                      for m, v in srch[obj].items()}
    regs = []
    for k, t in tasks.items():
        if k.startswith("registry/main/") and not k.endswith("/c0r"):
            p = R / "o" / t["id"] / "registry.json"
            if p.exists():
                reg = json.loads(p.read_text())
                regs.append({"target": "/".join(k.split("/")[1:6]), "n": reg["n"], "clusters": reg["n_clusters"],
                             "cost": reg["discovery_cost_sims"], "failures": reg["failures"][:24]})
    data["registries"] = regs
    # ---------------------------------------------------------------- failure-driven retraining (RQ4)
    fd = collections.defaultdict(lambda: collections.defaultdict(list))
    for run, s in {**test_evals(tasks, "fd/lunar/"), **test_evals(tasks, "ctl/lunar/")}.items():
        parts = run.split("/")  # fd/lunar/algo/variant/sN/cK  or ctl/lunar/algo/name/sN/cK
        fd[parts[2]][f"{parts[3]}/{parts[5]}"].append(run_metrics(s))
    for algo in list(fd):
        for run, s in test_evals(tasks, f"main/lunar/{algo}/").items():
            st, seed = run.split("/")[3:5]
            if st in ("standard", "dr") and int(seed[1:]) < 5:
                fd[algo][f"{st}/c0"].append(run_metrics(s))
    data["failure_driven"] = {a: {k: aggregate(v) for k, v in d.items()} for a, d in fd.items()}
    data["fd_compare"] = fd_compare(tasks)
    data["routing"] = routing(tasks)
    # ---------------------------------------------------------------- ablations & model size (RQ7)
    abl = collections.defaultdict(lambda: collections.defaultdict(list))
    for run, s in test_evals(tasks, "abl/lunar/").items():
        _, _, algo, name, seed = run.split("/")
        abl[algo][name].append(run_metrics(s))
    data["ablations"] = {a: {n: aggregate(v) for n, v in d.items()} for a, d in abl.items()}
    size = collections.defaultdict(lambda: collections.defaultdict(list))
    for run, s in test_evals(tasks, "size/lunar/").items():
        _, _, algo, sz, seed = run.split("/")
        size[algo][sz].append(run_metrics(s))
    data["model_size"] = {a: {n: aggregate(v) for n, v in d.items()} for a, d in size.items()}
    # ---------------------------------------------------------------- compute / benchmark
    bench = []
    for k, t in tasks.items():
        if k.startswith("bench/"):
            r = result(t)
            if r:
                bench.append({"key": k[6:], "aggregate_sps": r["aggregate_sps"],
                              "per_learner_sps": float(np.mean([x["sps"] for x in r["per_learner"]])),
                              "hardware": r["gpu"] or r["cpu_model"]})
    data["benchmark"] = sorted(bench, key=lambda b: b["key"])
    minutes = sum(sum(h.get("minutes", 0) for h in t["history"]) for t in tasks.values())
    kinds = collections.Counter(t["kind"] for t in tasks.values())
    episodes = 0
    for t in tasks.values():
        if t["kind"] == "eval":
            s = summary(t)
            if s:
                episodes += s.get("meta", {}).get("episodes", 0)
    data["compute"] = {"tasks_done": len(tasks), "by_kind": dict(kinds), "task_core_minutes": minutes,
                       "evaluation_episodes": episodes,
                       "training_runs": sum(1 for t in tasks.values() if t["kind"] == "train"),
                       "hpo_trials": sum(1 for k in tasks if k.startswith(("hpo/", "hpo1/")))}
    data["generated"] = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%d %H:%M IST")
    (OUT / "results.json").write_text(json.dumps(data, default=float))
    print(f"wrote {OUT / 'results.json'} ({(OUT / 'results.json').stat().st_size // 1024} KiB)")
    print(json.dumps(data["compute"], indent=1))
    return data


if __name__ == "__main__":
    main()
