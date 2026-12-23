"""Policy routing tasks (episode-level selection and online switching).

mode "data"     : for scenarios of one split chunk, fly a fixed probe prefix with the
                  robust fallback policy, compute observable features, then let every
                  candidate policy take over (identical prefix: same seed and scenario).
                  Produces full-information labels (success/return per candidate).
mode "fit"      : train routers on router-train data, evaluate counterfactually on the
                  disjoint router-eval data, export the deployable router to ONNX.
mode "evaluate" : real rollouts on fresh scenarios comparing fixed policies, the
                  episode-level router, the online switching router (dwell time,
                  hysteresis, confidence threshold, fallback) and the privileged oracle.
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np

T0 = 25  # probe prefix length (steps)


def _rollout_with_prefix(env, fallback, cand, eps, n_parallel=32):
    """Like run_episodes but with per-slot prefix switching and prefix capture."""
    from lunarpilot.environments.factory import make_env

    n_parallel = max(1, min(n_parallel, len(eps)))
    envs = [make_env(env) for _ in range(n_parallel)]
    queue = list(range(len(eps)))[::-1]
    slot_k = [-1] * n_parallel
    t = [0] * n_parallel
    obs = np.zeros((n_parallel, envs[0].observation_space.shape[0]), np.float32)
    first_obs = {}
    prefix = {}
    pbuf = {}
    ret = [0.0] * n_parallel
    results = {}

    def start(s):
        if not queue:
            slot_k[s] = -1
            return
        k = queue.pop()
        o, _ = envs[s].reset(seed=eps[k].seed, options={"scenario": eps[k].scenario})
        obs[s], slot_k[s], t[s], ret[s] = o, k, 0, 0.0
        first_obs[k] = o.copy()
        pbuf[s] = ([o.copy()], [])

    for s in range(n_parallel):
        start(s)
    while any(k >= 0 for k in slot_k):
        act_slots = [s for s in range(n_parallel) if slot_k[s] >= 0]
        a_fb = fallback.act(obs[act_slots])
        a_c = cand.act(obs[act_slots]) if cand is not None else a_fb
        for j, s in enumerate(act_slots):
            a = int(a_fb[j] if t[s] < T0 else a_c[j])
            o, r, term, trunc, info = envs[s].step(a)
            ret[s] += r
            if t[s] < T0:
                pbuf[s][1].append(a)
                pbuf[s][0].append(o.copy())
            t[s] += 1
            if t[s] == T0 or ((term or trunc) and t[s] < T0):
                prefix[slot_k[s]] = (np.array(pbuf[s][0]), np.array(pbuf[s][1]))
            if term or trunc:
                results[slot_k[s]] = {"success": bool(info["success"]), "return": float(ret[s]),
                                      "outcome": info["outcome"], "length": t[s]}
                start(s)
            else:
                obs[s] = o
    return results, prefix


def _data(spec):
    from lunarpilot.environments.disturbances import scenario_suite, stream_seed
    from lunarpilot.evaluation.policies import load_policy
    from lunarpilot.evaluation.runner import EpisodeSpec
    from lunarpilot.routing.features import features

    root, out = Path(spec["root"]), Path(spec["out"])
    env = spec["env"]
    n_group = max(1, int(spec["scenarios_per_chunk"]) // 5)
    suite = scenario_suite(env, spec["split"], n_group, seed=int(spec["chunk"]) + 1)
    eps = [EpisodeSpec(g, s, int(stream_seed(spec["split"], "route", spec["chunk"], i) % (2**31)))
           for i, (g, s) in enumerate(suite)]
    fallback = load_policy(root / "o" / spec["fallback"])[0]
    feats, labels_s, labels_r = None, [], []
    for cid in spec["candidates"]:
        cand = load_policy(root / "o" / cid)[0]
        res, prefix = _rollout_with_prefix(env, fallback, cand, eps)
        if feats is None:
            feats = np.stack([features(*prefix[k]) for k in range(len(eps))])
        labels_s.append([res[k]["success"] for k in range(len(eps))])
        labels_r.append([res[k]["return"] for k in range(len(eps))])
    np.savez_compressed(out / "data.npz", X=feats, S=np.array(labels_s, dtype=np.float32).T,
                        R=np.array(labels_r, dtype=np.float32).T,
                        P=np.array([[v for k, v in e.scenario.to_dict().items() if isinstance(v, (int, float)) and not isinstance(v, bool)] for e in eps], dtype=np.float32),
                        G=np.array([e.group for e in eps]))
    (out / "result.json").write_text(json.dumps({"status": "done", "n": len(eps), "k": len(spec["candidates"])}))
    return 0


def _load(root, ids):
    parts = [np.load(Path(root) / "o" / i / "data.npz", allow_pickle=False) for i in ids]
    return {k: np.concatenate([p[k] for p in parts]) for k in ("X", "S", "R", "P", "G")}


class TorchRouter:
    """Deployable router: MLP features -> per-candidate success logits (exported to ONNX)."""

    def __init__(self, n_in, k, hidden=64, seed=0):
        import torch
        import torch.nn as nn

        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, k))
        self.mu = np.zeros(n_in, np.float32)
        self.sd = np.ones(n_in, np.float32)

    def fit(self, X, S, epochs=300):
        import torch

        self.mu, self.sd = X.mean(0).astype(np.float32), (X.std(0) + 1e-6).astype(np.float32)
        x = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        y = torch.tensor(S, dtype=torch.float32)
        opt = torch.optim.Adam(self.net.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(epochs):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(self.net(x), y)
            loss.backward()
            opt.step()
        return self

    def proba(self, X):
        import torch

        with torch.no_grad():
            return torch.sigmoid(self.net(torch.tensor((X - self.mu) / self.sd, dtype=torch.float32))).numpy()


def _fit(spec):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from lunarpilot.routing.features import FEATURE_NAMES

    root, out = Path(spec["root"]), Path(spec["out"])
    data_ids = spec["data"]
    meta = [json.loads((root / "q" / "done" / f"{d}.json").read_text())["spec"]["split"] for d in data_ids]
    tr = _load(root, [d for d, s in zip(data_ids, meta) if s == "router-train"])
    ev = _load(root, [d for d, s in zip(data_ids, meta) if s == "router-eval"])
    K = tr["S"].shape[1]
    score_tr = tr["S"] + tr["R"] / 1000.0
    best_fixed = int(np.argmax(score_tr.mean(0)))
    models, choose = {}, {}

    def per_cand(make, X, Xe):
        probs = np.zeros((len(Xe), K))
        ms = []
        for j in range(K):
            y = tr["S"][:, j]
            if y.min() == y.max():
                probs[:, j] = y[0]
                ms.append(None)
                continue
            m = make().fit(X, y)
            probs[:, j] = m.predict_proba(Xe)[:, 1]
            ms.append(m)
        return probs, ms

    choose["random"] = np.random.default_rng(0).integers(0, K, len(ev["S"]))
    choose["best_fixed"] = np.full(len(ev["S"]), best_fixed)
    # hand-crafted rules on observable proxies (thresholds from router-train medians)
    fi = {n: i for i, n in enumerate(FEATURE_NAMES)}
    med = np.median(tr["X"], 0)
    keys = spec["candidate_keys"]

    def find(sub):
        return next((i for i, k in enumerate(keys) if sub in k), best_fixed)

    rules = []
    for x in ev["X"]:
        if x[fi["lag_est"]] >= 2:
            rules.append(find("dr_act"))
        elif x[fi["stale_frac"]] > 0.05 or x[fi["jitter_x"]] > 2 * med[fi["jitter_x"]]:
            rules.append(find("dr_obs"))
        elif abs(x[fi["wind_proxy"]]) > 2 * abs(med[fi["wind_proxy"]]) + 1e-4:
            rules.append(find("dr_wind"))
        elif x[fi["thrust_proxy"]] < 0.8 * med[fi["thrust_proxy"]]:
            rules.append(find("dr_engine"))
        else:
            rules.append(best_fixed)
    choose["rules"] = np.array(rules)
    timing = {}
    for name, make in (("logreg", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))),
                       ("gbt", lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15)),
                       ("mlp_sklearn", lambda: make_pipeline(StandardScaler(), MLPClassifier((64, 64), max_iter=600,
                                                                                           early_stopping=True, random_state=0)))):
        probs, ms = per_cand(make, tr["X"], ev["X"])
        choose[name] = probs.argmax(1)
        models[name] = ms
        x1 = ev["X"][:1]
        t0 = time.perf_counter()
        for _ in range(200):
            for m in ms:
                if m is not None:
                    m.predict_proba(x1)
        timing[name] = (time.perf_counter() - t0) / 200 * 1e3
    tr_router = TorchRouter(tr["X"].shape[1], K).fit(tr["X"], tr["S"])
    choose["router_mlp"] = tr_router.proba(ev["X"]).argmax(1)
    t0 = time.perf_counter()
    for _ in range(1000):
        tr_router.proba(ev["X"][:1])
    timing["router_mlp"] = (time.perf_counter() - t0) / 1000 * 1e3
    # contextual bandit (LinUCB) trained with bandit feedback only
    Xs = (tr["X"] - tr["X"].mean(0)) / (tr["X"].std(0) + 1e-6)
    Xe = (ev["X"] - tr["X"].mean(0)) / (tr["X"].std(0) + 1e-6)
    d = Xs.shape[1] + 1
    A = [np.eye(d) for _ in range(K)]
    b = [np.zeros(d) for _ in range(K)]
    for i in np.random.default_rng(1).permutation(len(Xs)):
        x = np.append(Xs[i], 1.0)
        ucb = [x @ np.linalg.solve(A[j], b[j]) + 0.5 * np.sqrt(x @ np.linalg.solve(A[j], x)) for j in range(K)]
        j = int(np.argmax(ucb))
        A[j] += np.outer(x, x)
        b[j] += x * score_tr[i, j]
    theta = [np.linalg.solve(A[j], b[j]) for j in range(K)]
    choose["linucb"] = np.array([int(np.argmax([np.append(x, 1) @ th for th in theta])) for x in Xe])
    # privileged-information oracle (true scenario parameters; NOT deployable)
    probs, _ = per_cand(lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05), tr["P"], ev["P"])
    choose["privileged_oracle"] = probs.argmax(1)
    # retrospective oracle (upper bound)
    sc_ev = ev["S"] + ev["R"] / 1000.0
    choose["retrospective_oracle"] = sc_ev.argmax(1)
    groups = sorted(set(ev["G"].tolist()))
    rng = np.random.default_rng(0)
    table = {}
    oracle_succ = ev["S"][np.arange(len(ev["S"])), choose["retrospective_oracle"]]
    base = ev["S"][np.arange(len(ev["S"])), best_fixed]
    for name, ch in choose.items():
        succ = ev["S"][np.arange(len(ch)), ch]
        ret = ev["R"][np.arange(len(ch)), ch]
        diff = succ - base
        boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
        table[name] = {
            "success": float(succ.mean()), "return": float(ret.mean()),
            "per_group": {g: float(succ[ev["G"] == g].mean()) for g in groups},
            "worst_group": float(min(succ[ev["G"] == g].mean() for g in groups)),
            "regret_vs_oracle": float((oracle_succ - succ).mean()),
            "delta_vs_best_fixed": float(diff.mean()),
            "delta_ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "utilization": np.bincount(ch, minlength=K).tolist(),
            "latency_ms": timing.get(name),
        }
    sizes = {name: len(pickle.dumps(ms)) for name, ms in models.items()}
    sizes["router_mlp"] = len(pickle.dumps(tr_router.net.state_dict()))
    with open(out / "routers.pkl", "wb") as f:
        pickle.dump({"models": models, "torch": tr_router, "best_fixed": best_fixed, "keys": keys,
                     "feature_names": FEATURE_NAMES, "theta": theta}, f)
    _export_router(tr_router, out / "router.onnx")
    res = {"status": "done", "K": K, "n_train": len(tr["S"]), "n_eval": len(ev["S"]), "best_fixed": best_fixed,
           "candidate_keys": keys, "table": table, "model_bytes": sizes,
           "per_candidate_eval_success": ev["S"].mean(0).tolist(),
           "per_candidate_train_success": tr["S"].mean(0).tolist()}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    return 0


def _export_router(r: TorchRouter, path: Path):
    import torch

    class Wrapped(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = r.net
            self.register_buffer("mu", torch.tensor(r.mu))
            self.register_buffer("sd", torch.tensor(r.sd))

        def forward(self, x):
            return torch.sigmoid(self.net((x - self.mu) / self.sd))

    torch.onnx.export(Wrapped().eval(), torch.zeros(1, len(r.mu)), str(path), input_names=["features"],
                      output_names=["p_success"], dynamic_axes={"features": {0: "batch"}}, opset_version=17)


class OnlineRouter:
    """Online switching: decide every `period` steps from a sliding window, with minimum
    dwell time, hysteresis margin, confidence threshold and a robust fallback when the
    history is too short."""

    def __init__(self, router: TorchRouter, cands, fallback, period=25, window=50, dwell=50, margin=0.05,
                 confidence=0.5, episode_level=False):
        self.r, self.cands, self.fb = router, cands, fallback
        self.period, self.window, self.dwell, self.margin, self.conf = period, window, dwell, margin, confidence
        self.episode_level = episode_level
        self.state = {}
        self.latency: list[float] = []

    def begin(self, slot, k=None):
        self.state[slot] = {"t": 0, "obs": [], "act": [], "cur": -1, "since": 0, "switches": 0, "timeline": []}

    def _decide(self, st):
        from lunarpilot.routing.features import features

        o = np.array(st["obs"][-(self.window + 1):])
        a = np.array(st["act"][-self.window:])
        t0 = time.perf_counter()
        p = self.r.proba(features(o, a)[None])[0]
        self.latency.append((time.perf_counter() - t0) * 1e3)
        j = int(np.argmax(p))
        if st["cur"] < 0:
            return j if p[j] >= self.conf else -1
        if j != st["cur"] and st["since"] >= self.dwell and p[j] - p[st["cur"]] > self.margin and p[j] >= self.conf:
            return j
        return st["cur"]

    def act(self, obs, deterministic=True):
        raise NotImplementedError("use act_slots")

    def act_slot(self, slot, o):
        st = self.state[slot]
        if not st["obs"]:
            st["obs"].append(o)
        t = st["t"]
        if t >= T0 and (st["cur"] < 0 or (not self.episode_level and t % self.period == 0)):
            if not (self.episode_level and st["cur"] >= 0):
                new = self._decide(st)
                if new != st["cur"] and st["cur"] >= 0:
                    st["switches"] += 1
                    st["since"] = 0
                st["cur"] = new
        pol = self.fb if st["cur"] < 0 else self.cands[st["cur"]]
        a = int(pol.act(o[None])[0])
        st["timeline"].append(st["cur"])
        return a

    def observe(self, slot, o, a):
        st = self.state[slot]
        st["obs"].append(o)
        st["act"].append(a)
        st["t"] += 1
        st["since"] += 1


def _evaluate(spec):
    from lunarpilot.environments.disturbances import Scenario, scenario_suite, stream_seed
    from lunarpilot.environments.factory import make_env
    from lunarpilot.evaluation.policies import load_policy

    root, out = Path(spec["root"]), Path(spec["out"])
    env = spec["env"]
    blob = pickle.loads((root / "o" / spec["fit"] / "routers.pkl").read_bytes())
    router = blob["torch"]
    cands = [load_policy(root / "o" / c)[0] for c in spec["candidates"]]
    fb = load_policy(root / "o" / spec["fallback"])[0]
    suite = scenario_suite(env, "router-eval", int(spec["n_per_group"]), seed=99)
    results = {}
    records = []
    modes = {"best_fixed": None, "fallback": None, "episode_router": True, "online_router": False}
    for mode, ep_level in modes.items():
        rows = []
        orr = OnlineRouter(router, cands, fb, episode_level=bool(ep_level)) if ep_level is not None else None
        for i, (g, s) in enumerate(suite):
            e = make_env(env)
            seed = int(stream_seed("router-online", i) % (2**31))
            o, _ = e.reset(seed=seed, options={"scenario": s})
            ret, t = 0.0, 0
            if orr:
                orr.begin(0)
            pol = cands[blob["best_fixed"]] if mode == "best_fixed" else fb
            while True:
                a = orr.act_slot(0, o) if orr else int(pol.act(o[None])[0])
                o2, r, term, trunc, info = e.step(a)
                ret += r
                t += 1
                if orr:
                    orr.observe(0, o2, a)
                o = o2
                if term or trunc:
                    break
            row = {"mode": mode, "group": g, "success": bool(info["success"]), "return": ret, "outcome": info["outcome"]}
            if orr:
                st = orr.state[0]
                row["switches"] = st["switches"]
                tl = np.array(st["timeline"])
                row["util"] = np.bincount(tl[tl >= 0], minlength=len(cands)).tolist() if (tl >= 0).any() else [0] * len(cands)
                if i < 12 and mode == "online_router":
                    records.append({"group": g, "scenario": s.to_dict(), "seed": seed, "timeline": st["timeline"],
                                    "success": row["success"], "return": ret})
            rows.append(row)
        succ = np.array([r["success"] for r in rows])
        groups = sorted(set(r["group"] for r in rows))
        results[mode] = {"success": float(succ.mean()), "return": float(np.mean([r["return"] for r in rows])),
                         "per_group": {gg: float(np.mean([r["success"] for r in rows if r["group"] == gg])) for gg in groups},
                         "switches_mean": float(np.mean([r.get("switches", 0) for r in rows])),
                         "latency_ms_p50": float(np.percentile(orr.latency, 50)) if orr and orr.latency else None,
                         "latency_ms_p99": float(np.percentile(orr.latency, 99)) if orr and orr.latency else None,
                         "n": len(rows)}
        results[mode]["worst_group"] = min(results[mode]["per_group"].values())
    (out / "online_examples.json").write_text(json.dumps(records, default=float))
    (out / "result.json").write_text(json.dumps({"status": "done", "modes": results,
                                                 "candidate_keys": spec["candidate_keys"]}, indent=1))
    _ = Scenario
    return 0


def main_task(spec: dict) -> int:
    from lunarpilot.configure import threads_from_spec

    threads_from_spec(spec)
    return {"data": _data, "fit": _fit, "evaluate": _evaluate}[spec["mode"]](spec)
