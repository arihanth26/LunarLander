"""Status reporting: status.json, wave_status.csv and LIVE_STATUS.md (IST timestamps).

Written by the controller every cycle and also callable from the login node
(`python -m lunarpilot.orchestration.status ROOT`) without touching the queue.
ETAs use measured task durations per (wave, family) from completed tasks.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from lunarpilot.orchestration.queue import Queue

IST = timezone(timedelta(hours=5, minutes=30))
WAVES = {
    1: "Foundation and profiling",
    2: "Hyperparameter optimisation",
    3: "Large-scale benchmarking",
    4: "Automatic failure discovery",
    5: "Robust retraining and adaptive routing",
    6: "Cross-environment and final validation",
    7: "Final integration",
}


def ist(t: float | None) -> str:
    if not t:
        return "-"
    return datetime.fromtimestamp(t, IST).strftime("%Y-%m-%d %H:%M IST")


def _dur(m: float) -> str:
    if m is None or m != m:
        return "-"
    h, mm = divmod(int(round(m)), 60)
    return f"{h}h{mm:02d}m" if h else f"{mm}m"


def collect(q: Queue) -> dict:
    tasks = []
    for state in ("pending", "claimed", "done", "failed"):
        for p in (q.q / state).glob("*.json"):
            t = q.read(p)
            if t and not t.get("superseded"):  # retired by a protocol amendment, not a failure
                t["_state"] = state
                tasks.append(t)
    done_ids = {t["id"] for t in tasks if t["_state"] == "done"}
    # measured minutes per family (sum over allocations of a resumable task)
    fam_minutes: dict[str, list[float]] = {}
    for t in tasks:
        if t["_state"] == "done":
            m = sum(h.get("minutes", 0) for h in t.get("history", []))
            fam_minutes.setdefault(t.get("family", "?"), []).append(m)
    waves = {}
    for w in WAVES:
        ws = [t for t in tasks if t.get("wave") == w]
        rec = {"wave": w, "description": WAVES[w], "planned": len(ws), "completed": 0, "running": 0,
               "eligible": 0, "blocked": 0, "failed": 0, "remaining_task_min": 0.0}
        for t in ws:
            s = t["_state"]
            if s == "done":
                rec["completed"] += 1
            elif s == "claimed":
                rec["running"] += 1
            elif s == "failed":
                rec["failed"] += 1
            else:
                if all(d in done_ids for d in t.get("deps", [])):
                    rec["eligible"] += 1
                else:
                    rec["blocked"] += 1
            if s in ("pending", "claimed"):
                meas = fam_minutes.get(t.get("family", "?"))
                est = statistics.median(meas) if meas else t.get("est_min", 30)
                rec["remaining_task_min"] += est * t.get("cpus", 1) if not t.get("gpu") else est
        rec["measured_families"] = sum(1 for t in ws if t.get("family") in fam_minutes)
        waves[w] = rec
    return {"tasks": len(tasks), "waves": waves, "fam_minutes": {k: statistics.median(v) for k, v in fam_minutes.items()}}


def write(root: Path, q: Queue, info: dict, added: int = 0, controller: str = "") -> None:
    now = time.time()
    c = collect(q)
    jobs = info.get("jobs", [])
    running_jobs = [j for j in jobs if j["state"] == "RUNNING"]
    queued_jobs = [j for j in jobs if j["state"] == "PENDING"]
    workers = {}
    for p in (q.q / "workers").glob("*.json"):
        w = q.read(p)
        if w and not w.get("exited") and now - w.get("t", 0) < 300:
            workers[p.stem] = w
    busy_cpus = sum(len(w.get("running", [])) for w in workers.values())
    free_cpus = sum(w.get("free_cpus", 0) for w in workers.values())
    throughput_cpu = max(1, busy_cpus + free_cpus)
    # ETA: remaining core-minutes / active cores, waves in dependency order
    t_cursor = now
    for w in sorted(c["waves"]):
        rec = c["waves"][w]
        rem = rec["remaining_task_min"]
        dur = rem / throughput_cpu if rem else 0.0
        if rec["planned"] and rec["completed"] < rec["planned"]:
            rec["eta_expected"] = t_cursor + dur * 60
            rec["eta_optimistic"] = t_cursor + 0.7 * dur * 60
            rec["eta_conservative"] = t_cursor + 1.8 * dur * 60 + 1800
            t_cursor = rec["eta_expected"] if w in (1, 2, 3, 4, 5) else t_cursor
            rec["confidence"] = "medium" if rec["measured_families"] else "low"
        else:
            rec["eta_expected"] = rec["eta_optimistic"] = rec["eta_conservative"] = None
            rec["confidence"] = "done" if rec["planned"] else "not planned yet"
    st = {"updated": now, "updated_ist": ist(now), "controller": controller, "queue": q.counts(),
          "slurm_running": [{"id": j["id"], "name": j["name"], "gres": j["gres"], "left_min": j["left_min"]}
                            for j in running_jobs],
          "slurm_queued": [{"id": j["id"], "name": j["name"], "gres": j["gres"], "reason": j["reason"]}
                           for j in queued_jobs],
          "workers": len(workers), "busy_task_slots": busy_cpus, "free_task_slots": free_cpus,
          "submitted_this_cycle": info.get("submitted", []), "planner_added": added,
          "gpu_demand": info.get("gpu_demand"), "cpu_demand": info.get("cpu_demand"),
          "gpu_budget_left_min": info.get("gpu_budget_left"),
          "waves": c["waves"], "measured_family_minutes": c["fam_minutes"]}
    sdir = root / "s"
    sdir.mkdir(exist_ok=True)
    tmp = sdir / "status.json.tmp"
    tmp.write_text(json.dumps(st, indent=1, default=str))
    tmp.replace(sdir / "status.json")
    with open(sdir / "wave_status.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["wave", "description", "planned", "running", "eligible_waiting_worker", "dependency_blocked",
                     "completed", "failed", "eta_expected_ist", "eta_conservative_ist", "confidence"])
        for w, r in sorted(c["waves"].items()):
            wr.writerow([w, r["description"], r["planned"], r["running"], r["eligible"], r["blocked"], r["completed"],
                         r["failed"], ist(r["eta_expected"]), ist(r["eta_conservative"]), r["confidence"]])
    (sdir / "LIVE_STATUS.md").write_text(markdown(st))


def markdown(st: dict) -> str:
    lines = [f"# LunarPilot live status — {st['updated_ist']}", "",
             f"Slurm jobs running: {len(st['slurm_running'])} · scheduler queued: {len(st['slurm_queued'])} · "
             f"active workers: {st['workers']} · busy task slots: {st['busy_task_slots']}", "",
             "| Wave | Description | Planned | Running | Waiting for worker | Dependency blocked | Completed | Failed | "
             "ETA expected (IST) | ETA conservative (IST) | Confidence |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for w, r in sorted(st["waves"].items(), key=lambda x: int(x[0])):
        lines.append(f"| {w} | {r['description']} | {r['planned']} | {r['running']} | {r['eligible']} | {r['blocked']} | "
                     f"{r['completed']} | {r['failed']} | {ist(r.get('eta_expected'))} | "
                     f"{ist(r.get('eta_conservative'))} | {r.get('confidence')} |")
    lines += ["", "## Slurm jobs", ""]
    for j in st["slurm_running"]:
        lines.append(f"- RUNNING {j['id']} {j['gres'] or 'cpu'} ({_dur(j['left_min'])} left)")
    for j in st["slurm_queued"]:
        lines.append(f"- QUEUED {j['id']} {j['gres'] or 'cpu'} ({j['reason']})")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    root = Path(sys.argv[1]).expanduser()
    print((root / "s" / "LIVE_STATUS.md").read_text())
