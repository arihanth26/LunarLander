"""Record verified benchmark replays (Mode A) from trained policies for the website and videos.

    python scripts/export_replays.py

Uses checkpoints fetched into artifacts/policies/. Scenarios come from the
validation/router streams and the failure registry, never from the final test suite.
Contrasting pairs are selected by actually running both agents and keeping cases
where outcomes differ (labelled "curated genuine contrasts").
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from lunarpilot.environments.disturbances import NOMINAL, Scenario, rng, sample_ood, stream_seed
from lunarpilot.evaluation.policies import load_policy
from lunarpilot.evaluation.runner import EpisodeSpec, run_episodes

REPO = Path(__file__).resolve().parents[1]
POL = REPO / "artifacts" / "policies"
OUT = REPO / "website" / "public" / "data" / "replays.json"
LABELS = {"ppo_std": "PPO · standard", "ppo_dr": "PPO · domain randomisation", "ppo_cdr": "PPO · curriculum + DR",
          "ddqn_std": "Double DQN · standard", "dqn_std": "DQN · standard", "a2c_std": "A2C · standard",
          "ppo_fd": "PPO · failure-driven (cycle 1)"}


def policy(name):
    p, meta = load_policy(POL / name)
    return p, meta


def record(name, eps, n_rec=None):
    p, meta = policy(name)
    recs = run_episodes("lunar", p, eps, n_parallel=min(16, len(eps)), record=True,
                        record_extra=getattr(p, "extra", None), max_record=n_rec or 0)
    return recs


def compact(rec, agent):
    t = rec["trajectory"]
    extra = {k: np.round(np.asarray(v), 3).tolist() for k, v in t["extra"].items()}
    return {"agent": agent, "label": LABELS.get(agent, agent), "seed": rec["seed"], "group": rec["group"],
            "scenario": {k: rec[f"sc_{k}"] for k in ("gravity", "wind", "turbulence", "obs_noise", "obs_dropout",
                                                      "action_delay", "action_noise", "engine")},
            "terrain": t["terrain"], "state": t["state"], "obs": np.round(np.asarray(t["obs"]), 4).tolist(),
            "act": t["act"], "rew": np.round(np.asarray(t["rew"]), 3).tolist(), "engine": t["engine"], "extra": extra,
            "outcome": rec["outcome"], "success": bool(rec["success"]), "return": round(rec["return"], 1),
            "td_speed": rec.get("td_speed"), "landing_error": rec.get("landing_error"), "fuel": rec.get("fuel_used")}


def main():
    out = {"mode": "verified benchmark replay (Python Gymnasium LunarLander-v3, recorded)", "replays": {}, "pairs": []}
    # hero: nominal episodes where PPO lands cleanly on the pad
    eps = [EpisodeSpec("nominal", NOMINAL, int(stream_seed("replay", "hero", i) % 2**31)) for i in range(24)]
    recs = [r for r in record("ppo_std", eps) if r["success"]]
    recs.sort(key=lambda r: (r["landing_error"] + 0.1 * (r.get("td_speed") or 0)))
    out["replays"]["hero"] = [compact(r, "ppo_std") for r in recs[:4]]
    # arena: same scenario + seed, two agents, keep genuine contrasts
    g = rng("replay", "arena")
    cands = [EpisodeSpec("mild_ood", sample_ood("lunar", g, "mild", 2), int(stream_seed("replay", "arena", i) % 2**31))
             for i in range(40)]
    pairs = [("ppo_std", "ddqn_std"), ("ppo_dr", "ppo_std"), ("ppo_cdr", "dqn_std")]
    for a, b in pairs:
        ra, rb = record(a, cands), record(b, cands)
        idx = [i for i in range(len(cands)) if ra[i]["success"] != rb[i]["success"]][:2]
        idx += [i for i in range(len(cands)) if ra[i]["success"] and rb[i]["success"]][:1]
        for i in idx:
            out["pairs"].append({"a": compact(ra[i], a), "b": compact(rb[i], b),
                                 "curated": "genuine contrast" if ra[i]["success"] != rb[i]["success"] else "both land"})
    # failure lab: top confirmed failures of PPO-standard, replayed by standard vs DR vs failure-driven
    reg = json.loads((POL / "registry.json").read_text())
    fails = []
    for item in reg["failures"][:6]:
        s = Scenario.from_dict(item["scenario"])
        e = [EpisodeSpec(item["sid"], s, int(stream_seed("replay", "fail", item["sid"]) % 2**31))]
        row = {"sid": item["sid"], "scenario": item["scenario"], "p_fail": item["p_fail"], "method": item["method"],
               "failure_type": item["failure_type"], "cluster": item["cluster"], "runs": []}
        for agent in ("ppo_std", "ppo_dr", "ppo_fd"):
            row["runs"].append(compact(record(agent, e)[0], agent))
        fails.append(row)
    out["failures"] = fails
    # robustness: increasing wind, standard vs DR
    rob = []
    for w in (0.0, 8.0, 14.0, 19.0):
        s = replace(NOMINAL, wind=w, turbulence=min(2.0, w / 10))
        e = [EpisodeSpec(f"wind={w:g}", s, int(stream_seed("replay", "wind", w) % 2**31))]
        rob.append({"wind": w, "runs": [compact(record(a, e)[0], a) for a in ("ppo_std", "ppo_dr", "ddqn_std")]})
    out["robustness"] = rob
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KiB): hero={len(out['replays']['hero'])} pairs={len(out['pairs'])} "
          f"failures={len(fails)}")


if __name__ == "__main__":
    main()
