"""Batched episode evaluation over scenario suites.

A policy is any object with `act(obs: np.ndarray[B, obs_dim], deterministic=True)`
returning a batch of actions.  Stateful policies (online routers) may additionally
implement `begin(slot: int)` called at the start of each episode in a slot and
`observe(slot, obs, action, reward)`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from lunarpilot.environments.disturbances import Scenario
from lunarpilot.environments.factory import make_env


@dataclass
class EpisodeSpec:
    group: str
    scenario: Scenario
    seed: int
    tag: str = ""


def episodes_from_suite(suite: list[tuple[str, Scenario]], seed_stream_base: int, reps: int = 1) -> list[EpisodeSpec]:
    out = []
    for i, (g, s) in enumerate(suite):
        for r in range(reps):
            out.append(EpisodeSpec(g, s, int((seed_stream_base + i * 9_973 + r * 104_723) % (2**31 - 1))))
    return out


def run_episodes(env_name: str, policy, episodes: list[EpisodeSpec], n_parallel: int = 16,
                 record: bool = False, record_extra=None, max_record: int = 0) -> list[dict]:
    """Run episodes with batched inference.  Returns one record per episode.

    record=True stores full trajectories (obs, action, reward, engine flags, and
    `record_extra(obs_batch) -> dict[name, array]` such as Q-values) for the first
    `max_record` episodes (all if 0).
    """
    n_parallel = max(1, min(n_parallel, len(episodes)))
    envs = [make_env(env_name) for _ in range(n_parallel)]
    obs_dim = envs[0].observation_space.shape[0]
    queue = list(range(len(episodes)))[::-1]
    slot_ep = [-1] * n_parallel
    obs = np.zeros((n_parallel, obs_dim), np.float32)
    rets = np.zeros(n_parallel)
    traj: list[dict | None] = [None] * n_parallel
    results: list[dict | None] = [None] * len(episodes)
    t0 = time.perf_counter()
    n_steps = 0

    def start(slot):
        if not queue:
            slot_ep[slot] = -1
            return
        k = queue.pop()
        e = episodes[k]
        o, info = envs[slot].reset(seed=e.seed, options={"scenario": e.scenario})
        obs[slot] = o
        rets[slot] = 0.0
        slot_ep[slot] = k
        if hasattr(policy, "begin"):
            policy.begin(slot)
        if record and (max_record == 0 or k < max_record):
            traj[slot] = {"obs": [o.tolist()], "act": [], "rew": [], "engine": [], "extra": {}}
            if env_name.startswith("lunar"):
                traj[slot]["terrain"] = _lunar_terrain(envs[slot])
                traj[slot]["state"] = [_lunar_state(envs[slot])]
        else:
            traj[slot] = None

    for s in range(n_parallel):
        start(s)
    while any(k >= 0 for k in slot_ep):
        active = [s for s in range(n_parallel) if slot_ep[s] >= 0]
        acts = policy.act(obs[active], deterministic=True)
        extra = record_extra(obs[active]) if (record and record_extra is not None) else None
        for j, s in enumerate(active):
            a = acts[j]
            a_env = int(a) if np.ndim(a) == 0 else np.asarray(a, dtype=np.float32)
            o, r, term, trunc, info = envs[s].step(a_env)
            n_steps += 1
            rets[s] += r
            if hasattr(policy, "observe"):
                policy.observe(s, o, a_env, r)
            if traj[s] is not None:
                t = traj[s]
                t["act"].append(a_env if np.ndim(a_env) == 0 else a_env.tolist())
                t["rew"].append(float(r))
                t["engine"].append([float(info.get("engine_main", 0.0)), float(info.get("engine_side", 0.0))])
                t["obs"].append(o.tolist())
                if "state" in t:
                    t["state"].append(_lunar_state(envs[s]))
                if extra is not None:
                    for name, arr in extra.items():
                        t["extra"].setdefault(name, []).append(np.asarray(arr[j]).tolist())
                if hasattr(policy, "last_choice"):
                    t.setdefault("policy_id", []).append(policy.last_choice(s))
            if term or trunc:
                e = episodes[slot_ep[s]]
                rec = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in info.items()
                       if k not in ("scenario", "engine_main", "engine_side")}
                rec.update({"group": e.group, "seed": e.seed, "tag": e.tag, "return": float(rets[s]),
                            **{f"sc_{k}": v for k, v in e.scenario.to_dict().items()}})
                if traj[s] is not None:
                    rec["trajectory"] = traj[s]
                results[slot_ep[s]] = rec
                start(s)
            else:
                obs[s] = o
    for e in envs:
        e.close()
    dt = time.perf_counter() - t0
    for r in results:
        if r is not None:
            r["_eval_steps_per_s"] = n_steps / max(dt, 1e-9)
    return [r for r in results if r is not None]


def _lunar_state(env) -> list[float]:
    """True simulator state (world units): x, y, angle, vx, vy, left/right leg contact."""
    u = env.unwrapped
    p, v = u.lander.position, u.lander.linearVelocity
    return [round(float(p.x), 4), round(float(p.y), 4), round(float(u.lander.angle), 4), round(float(v.x), 3),
            round(float(v.y), 3), int(u.legs[0].ground_contact), int(u.legs[1].ground_contact)]


def _lunar_terrain(env) -> dict:
    u = env.unwrapped
    xs, ys = [], []
    for p in u.sky_polys:
        # each sky poly is [(x1,y1),(x2,y2),(x2,H),(x1,H)]; bottom edge is terrain
        xs.append(p[0][0])
        ys.append(p[0][1])
    xs.append(u.sky_polys[-1][1][0])
    ys.append(u.sky_polys[-1][1][1])
    return {"x": [float(v) for v in xs], "y": [float(v) for v in ys],
            "pad_x1": float(u.helipad_x1), "pad_x2": float(u.helipad_x2), "pad_y": float(u.helipad_y)}


def summarize(records: list[dict], key_groups: bool = True) -> dict:
    """Aggregate per-episode records into scalar metrics (overall and per group)."""
    import pandas as pd

    if not records:
        return {}
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "trajectory"} for r in records])

    def agg(d):
        ret = d["return"].to_numpy()
        q = np.sort(ret)
        k = max(1, int(np.ceil(0.1 * len(q))))
        lo, hi = int(0.25 * len(q)), int(np.ceil(0.75 * len(q)))
        out = {
            "n": int(len(d)),
            "return_mean": float(ret.mean()),
            "return_median": float(np.median(ret)),
            "return_iqm": float(q[lo:hi].mean()) if hi > lo else float(ret.mean()),
            "return_std": float(ret.std()),
            "cvar10": float(q[:k].mean()),
            "success": float(d["success"].mean()),
        }
        for o in ("crash", "timeout", "out_of_bounds", "landed_off_pad", "fuel_exhaustion", "fall"):
            if "outcome" in d:
                out[f"rate_{o}"] = float((d["outcome"] == o).mean())
        for col in ("landing_error", "td_speed", "td_angle", "fuel_used", "length", "distance", "energy"):
            if col in d:
                out[col] = float(np.nanmean(d[col].to_numpy(dtype=float))) if d[col].notna().any() else float("nan")
        return out

    res = {"overall": agg(df)}
    if key_groups and "group" in df:
        for g, d in df.groupby("group"):
            res[str(g)] = agg(d)
        groups = [g for g in res if g != "overall"]
        res["worst_group_success"] = float(min(res[g]["success"] for g in groups))
        ood = df[df["group"].astype(str).str.contains("ood|hardcore")]
        if len(ood):
            res["ood"] = agg(ood)
            nom = res.get("nominal", {}).get("success", float("nan"))
            res["generalization_gap"] = float(nom - res["ood"]["success"])
    return res
