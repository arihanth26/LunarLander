"""Controller: a small, bounded Slurm job that keeps the experiment graph moving.

  python -m lunarpilot.orchestration.controller --root ROOT --end EPOCH

Every cycle (60 s) it:
  1. runs the planner (adds tasks whose inputs now exist; idempotent),
  2. returns tasks of dead workers to the queue,
  3. submits worker jobs to match eligible demand, within account limits
     (submitted-job cap, concurrent GPU-minute budget), preferring the fastest GPU
     type that has free capacity *now*,
  4. writes status files (status.json, wave_status.csv, LIVE_STATUS.md).
Before its own walltime ends it submits a successor and exits, so the pipeline
survives without any interactive session.  It stops for good when the planner
reports completion and the queue is drained.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from lunarpilot.orchestration.queue import Queue

PKG = (__package__ or "lunarpilot.orchestration").rsplit(".", 1)[0]  # top-level package (survives renaming)

# fastest first (small-network RL is latency bound; host CPU speed matters too)
GPU_RANK = ["h200", "h100", "a100", "l40s", "rtx_pro_6000_blackwell", "a40", "rtx_6000", "v100", "mi210", "r9700"]
GPU_PARTITION = {"rtx_pro_6000_blackwell": "ice-bw-gpu"}


def sh(cmd: list[str], inp: str | None = None, timeout: int = 60) -> str:
    r = subprocess.run(cmd, input=inp, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {r.stderr.strip()[:500]}")
    return r.stdout


def load_cfg(root: Path) -> dict:
    return json.loads((root / "cfg.json").read_text())


def my_jobs(prefix: str) -> list[dict]:
    """Our worker/controller jobs: id, name, state, gres, time left (min), time limit (min)."""
    out = sh(["squeue", "--me", "-h", "-o", "%i|%j|%T|%b|%L|%l|%P|%R"])
    jobs = []
    for line in out.strip().splitlines():
        jid, name, state, gres, left, limit, part, reason = (line.split("|") + [""] * 8)[:8]
        if not name.startswith(prefix):
            continue
        jobs.append({"id": jid, "name": name, "state": state, "gres": gres, "left_min": _tmin(left),
                     "limit_min": _tmin(limit), "partition": part, "reason": reason})
    return jobs


def all_my_job_count() -> int:
    return len(sh(["squeue", "--me", "-h", "-o", "%i"]).split())


def _tmin(s: str) -> float:
    s = s.strip()
    if not s or s in ("UNLIMITED", "INVALID", "NOT_SET"):
        return 0.0
    days = 0
    if "-" in s:
        d, s = s.split("-", 1)
        days = int(d)
    parts = [int(p) for p in s.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, sec = parts[-3:]
    return days * 1440 + h * 60 + m + sec / 60


def free_gpus(cpus_needed: int | dict, mem_per_cpu_gb: int) -> dict[str, int]:
    """GPUs per type that could start a 1-GPU job with our CPU/mem request right now.
    `cpus_needed` may be a per-GPU-type dict."""
    out = sh(["scontrol", "show", "node", "-o", "-d"], timeout=90)
    free: dict[str, int] = {}
    for line in out.splitlines():
        kv = dict(re.findall(r"(\w+)=(\S+)", line))
        state = kv.get("State", "")
        if any(s in state for s in ("DRAIN", "DOWN", "MAINT", "RESERVED", "FAIL", "PLANNED", "NOT_RESPONDING")):
            continue
        parts = kv.get("Partitions", "")
        if "ice-gpu" not in parts and "ice-bw-gpu" not in parts:
            continue
        m = re.match(r"gpu:([\w]+):(\d+)", kv.get("Gres", ""))
        if not m:
            continue
        typ, tot = m.group(1), int(m.group(2))
        used_m = re.match(r"gpu:[\w]+:(\d+)", kv.get("GresUsed", "gpu:x:0"))
        used = int(used_m.group(1)) if used_m else 0
        cpu_free = int(kv.get("CPUTot", 0)) - int(kv.get("CPUAlloc", 0))
        mem_free = (int(kv.get("RealMemory", 0)) - int(kv.get("AllocMem", 0))) / 1024
        need = cpus_needed.get(typ, 8) if isinstance(cpus_needed, dict) else cpus_needed
        n = min(tot - used, cpu_free // max(1, need), int(mem_free // max(1, need * mem_per_cpu_gb)))
        if n > 0:
            free[typ] = free.get(typ, 0) + n
    return free


def worker_script(root: Path, cfg: dict, name: str, partition: str, cpus: int, minutes: int,
                  gres: str | None, gpu_share: int) -> str:
    lines = ["#!/bin/bash", f"#SBATCH -J {name}", f"#SBATCH -p {partition}", f"#SBATCH -c {cpus}",
             f"#SBATCH --mem-per-cpu={cfg['mem_per_cpu_gb']}G", f"#SBATCH -t {minutes}",
             f"#SBATCH -o {root}/l/j/%j.out", "#SBATCH --signal=B:TERM@240"]
    if cfg.get("qos"):
        lines.append(f"#SBATCH -q {cfg['qos']}")
    if cfg.get("account"):
        lines.append(f"#SBATCH -A {cfg['account']}")
    if gres:
        lines.append(f"#SBATCH --gres={gres}")
    lines += [
        "module load python/3.11.9 >/dev/null 2>&1",
        f"export PYTHONPATH={root}/c",
        f"END=$(( $(date +%s) + {minutes * 60} - 60 ))",
        f"{root}/.e/bin/python -m lunarpilot.orchestration.worker --root {root} --end $END --gpu-share {gpu_share} &",
        "PID=$!",
        "trap 'kill -TERM $PID 2>/dev/null' TERM",
        "wait $PID; wait $PID",
    ]
    return "\n".join(lines) + "\n"


def controller_script(root: Path, cfg: dict, minutes: int, dependency: str | None = None) -> str:
    lines = ["#!/bin/bash", f"#SBATCH -J {cfg['prefix']}c", f"#SBATCH -p {cfg['cpu_partition']}", "#SBATCH -c 2",
             "#SBATCH --mem-per-cpu=4G", f"#SBATCH -t {minutes}", f"#SBATCH -o {root}/l/j/%j.out"]
    if cfg.get("qos"):
        lines.append(f"#SBATCH -q {cfg['qos']}")
    if dependency:
        lines.append(f"#SBATCH --dependency={dependency}")
    lines += [
        "module load python/3.11.9 >/dev/null 2>&1",
        f"export PYTHONPATH={root}/c",
        f"END=$(( $(date +%s) + {minutes * 60} - 60 ))",
        f"exec {root}/.e/bin/python -m lunarpilot.orchestration.controller --root {root} --end $END",
    ]
    return "\n".join(lines) + "\n"


def submit(script: str) -> str:
    return sh(["sbatch", "--parsable"], inp=script).strip().split(";")[0]


class Controller:
    def __init__(self, root: Path, end: float):
        self.root, self.end = root, end
        self.q = Queue(root)
        self.cfg = load_cfg(root)
        self.prefix = self.cfg["prefix"]
        self.lock = root / "q" / "controller.json"
        self.jid = os.environ.get("SLURM_JOB_ID", f"local{os.getpid()}")
        self.pending_seen: dict[str, float] = {}

    def _older_controller_running(self) -> bool | None:
        """Leader rule: the RUNNING controller job with the smallest job id leads; any newer one
        defers.  (Heartbeat files alone let a planned successor and an emergency standby start
        together at a hand-over, doubling the controllers each time.)  None = scheduler unreachable."""
        if not self.jid.isdigit():
            return False
        try:
            jobs = my_jobs(self.prefix)
        except Exception:
            return None
        return any(j["name"] == f"{self.prefix}c" and j["state"] == "RUNNING" and j["id"].isdigit()
                   and int(j["id"]) < int(self.jid) for j in jobs)

    def _other_alive(self) -> bool:
        d = self.q.read(self.lock)
        return bool(d and d.get("jid") != self.jid and not d.get("exited") and time.time() - d.get("t", 0) < 180)

    def _beat(self, exited=False, **kw):
        self.q._write(self.lock, {"jid": self.jid, "t": time.time(), "end": self.end, "exited": exited, **kw})

    def _ensure_backup(self) -> None:
        """Keep one standby controller queued with afterany:<this job>.  If this job dies
        (node failure, walltime) the standby starts; duplicates exit immediately."""
        if not self.jid.isdigit():
            return
        try:
            for j in my_jobs(self.prefix):
                if j["name"] == f"{self.prefix}c" and j["state"] == "PENDING" and "Dependency" in j["reason"]:
                    return
            jid = submit(controller_script(self.root, self.cfg, self.cfg["controller_walltime_min"],
                                           dependency=f"afterany:{self.jid}"))
            self.q.log("controller_backup", jid=jid, after=self.jid)
        except Exception as e:
            self.q.log("controller_backup_error", err=str(e)[:200])

    def scale(self) -> dict:
        cfg = self.cfg
        jobs = my_jobs(self.prefix)
        workers = [j for j in jobs if not j["name"].endswith("c")]
        gpu_jobs = [j for j in workers if "gpu" in j["gres"]]
        cpu_jobs = [j for j in workers if "gpu" not in j["gres"]]
        total_jobs = all_my_job_count()
        cap = cfg["max_submitted"] - cfg.get("reserve_submit", 4)
        submitted = []
        # --- demand
        mins_ref = 10_000
        items = self.q.build_index()
        done = self.q.done_ids()
        el_gpu = self.q.eligible(True, 10_000, 10_000, mins_ref, items=items, done=done)
        el_cpu = self.q.eligible(False, 10_000, 0, mins_ref, items=items, done=done)
        gpu_demand = sum(1 for t in el_gpu if t["gpu"])
        cpu_demand = sum(t["cpus"] for t in el_cpu)
        # --- GPU workers within the concurrent GPU-minute budget
        used = sum(j["left_min"] if j["state"] == "RUNNING" else j["limit_min"] for j in gpu_jobs)
        budget = cfg["gpu_minutes_budget"] - used
        pending_gpu = sum(1 for j in gpu_jobs if j["state"] == "PENDING")
        # real capacity: live workers report their slot counts; pending jobs use the config value
        live = {}
        for p in (self.q.q / "workers").glob("*.json"):
            w = self.q.read(p)
            if w and not w.get("exited") and time.time() - w.get("t", 0) < 300:
                live[p.stem] = w
        # capacity = slots that can take new work: free slots of live workers with > 20 min left
        # (not their total slots: busy slots do not serve the eligible backlog), full share for
        # jobs not yet reporting, nothing for workers that have exited or are about to end
        now0 = time.time()
        exited = set()
        for p in (self.q.q / "workers").glob("*.json"):
            w = self.q.read(p)
            if w and w.get("exited"):
                exited.add(p.stem)

        def spare(j: dict, field: str, full: int) -> int:
            w = live.get(j.get("id", ""))
            if w:
                return int(w.get(field, 0) or 0) if w.get("end", 0) - now0 > 20 * 60 else 0
            return 0 if j.get("id") in exited else full

        gpu_capacity = 0
        for j in gpu_jobs:
            gpu_capacity += spare(j, "gpu_free", cfg["gpu_share"])
        free: dict[str, int] | None = None
        # swap: our own GPU jobs stuck behind other users' priority for >5 min while an allowed
        # type has a slot free right now -> cancel the stuck (never-started) job; the loop below
        # resubmits on the free type.  Only our own PENDING jobs are touched.
        now = time.time()
        for j in gpu_jobs:
            if j["state"] == "PENDING":
                self.pending_seen.setdefault(j["id"], now)
        stuck = [j for j in gpu_jobs if j["state"] == "PENDING" and now - self.pending_seen.get(j["id"], now) > 300
                 and any(r in j.get("reason", "") for r in ("Priority", "Resources", "ReqNodeNotAvail"))]
        if stuck and gpu_demand > 0:
            try:
                free = free_gpus(cfg.get("gpu_cpus_by_type", cfg["gpu_cpus"]), cfg["mem_per_cpu_gb"])
            except Exception as e:
                self.q.log("free_gpus_error", err=str(e)[:200])
                free = None
            for j in stuck if free is not None else []:
                m = re.search(r"gpu:([\w]+):", j["gres"])
                if m and free.get(m.group(1), 0) > 0 and now - self.pending_seen[j["id"]] < 900:
                    continue  # its own type shows room; give it up to 15 min (higher-priority jobs may hold it)
                if not any(free.get(t, 0) > 0 for t in cfg["gpu_types"]):
                    break
                try:
                    sh(["scancel", j["id"]])
                except Exception as e:
                    self.q.log("swap_cancel_error", jid=j["id"], err=str(e)[:200])
                    continue
                self.q.log("swap_stuck_gpu_job", jid=j["id"], type=m.group(1) if m else "?")
                gpu_jobs.remove(j)
                workers.remove(j)
                pending_gpu -= 1
                gpu_capacity -= cfg["gpu_share"]
                budget += j["limit_min"]
                total_jobs -= 1
        while (gpu_demand > gpu_capacity and pending_gpu < cfg.get("max_pending_gpu", 2)
               and total_jobs < cap and len(gpu_jobs) < cfg["max_gpu_workers"]):
            minutes = int(min(cfg["gpu_walltime_min"], budget))
            if minutes < cfg.get("min_gpu_walltime_min", 45):
                break
            if free is None:
                try:
                    free = free_gpus(cfg.get("gpu_cpus_by_type", cfg["gpu_cpus"]), cfg["mem_per_cpu_gb"])
                except Exception as e:  # scheduler query failure: try next cycle
                    self.q.log("free_gpus_error", err=str(e)[:200])
                    break
            # fastest type with a free slot right now; stack on it until it is exhausted
            typ = next((t for t in GPU_RANK if free.get(t, 0) > 0 and t in cfg["gpu_types"]), None)
            if typ is None:
                # nothing free right now: queue one job on the fastest allowed type
                if pending_gpu == 0 and cfg["gpu_types"]:
                    typ = cfg["gpu_types"][0]
                else:
                    break
            else:
                free[typ] -= 1
            part = GPU_PARTITION.get(typ, cfg["gpu_partition"])
            name = f"{self.prefix}g{GPU_RANK.index(typ)}"
            ncpu = cfg.get("gpu_cpus_by_type", {}).get(typ, cfg["gpu_cpus"])
            jid = submit(worker_script(self.root, cfg, name, part, ncpu, minutes, f"gpu:{typ}:1",
                                       cfg["gpu_share"]))
            submitted.append({"jid": jid, "type": typ, "minutes": minutes})
            self.q.log("submit_gpu_worker", jid=jid, type=typ, minutes=minutes, free=free.get(typ, 0))
            gpu_jobs.append({"state": "PENDING", "limit_min": minutes, "left_min": minutes, "gres": "gpu"})
            budget -= minutes
            gpu_capacity += cfg["gpu_share"]
            pending_gpu += 1
            total_jobs += 1
        # --- CPU workers
        cpu_capacity = 0
        for j in cpu_jobs + gpu_jobs:
            if j in cpu_jobs:
                cpu_capacity += spare(j, "free_cpus", cfg["cpu_worker_cpus"] - 1)
            else:  # keep cores for the GPU worker's free GPU slots
                cpu_capacity += max(0, spare(j, "free_cpus", 8) - spare(j, "gpu_free", cfg["gpu_share"]))
        pending_cpu = sum(1 for j in cpu_jobs if j["state"] == "PENDING")
        while (cpu_demand > cpu_capacity and len(cpu_jobs) < cfg["max_cpu_workers"] and total_jobs < cap
               and pending_cpu < cfg.get("max_pending_cpu", 4)):
            name = f"{self.prefix}w"
            jid = submit(worker_script(self.root, cfg, name, cfg["cpu_partition"], cfg["cpu_worker_cpus"],
                                       cfg["cpu_walltime_min"], None, 0))
            submitted.append({"jid": jid, "type": "cpu"})
            self.q.log("submit_cpu_worker", jid=jid)
            cpu_jobs.append({"state": "PENDING"})
            cpu_capacity += cfg["cpu_worker_cpus"] - 1
            pending_cpu += 1
            total_jobs += 1
        # --- spill-over: CPU work is backed up and CPU-only workers cannot be scheduled
        # (partition full) -> GPU nodes with idle cores serve the CPU queue, within budget
        while (cpu_demand > cpu_capacity and pending_cpu >= 2 and pending_gpu < cfg.get("max_pending_gpu", 2)
               and total_jobs < cap and len(gpu_jobs) < cfg["max_gpu_workers"]):
            minutes = int(min(cfg["gpu_walltime_min"], budget))
            if minutes < cfg.get("min_gpu_walltime_min", 45):
                break
            if free is None:
                try:
                    free = free_gpus(cfg.get("gpu_cpus_by_type", cfg["gpu_cpus"]), cfg["mem_per_cpu_gb"])
                except Exception as e:
                    self.q.log("free_gpus_error", err=str(e)[:200])
                    break
            # only types that can start now; prefer more cores per GPU for CPU work
            by_cores = sorted((t for t in cfg.get("spill_types", cfg["gpu_types"]) if free.get(t, 0) > 0),
                              key=lambda t: (-cfg.get("gpu_cpus_by_type", {}).get(t, 8), GPU_RANK.index(t)))
            if not by_cores:
                break
            typ = by_cores[0]
            free[typ] -= 1
            ncpu = cfg.get("gpu_cpus_by_type", {}).get(typ, cfg["gpu_cpus"])
            jid = submit(worker_script(self.root, cfg, f"{self.prefix}g{GPU_RANK.index(typ)}",
                                       GPU_PARTITION.get(typ, cfg["gpu_partition"]), ncpu, minutes, f"gpu:{typ}:1",
                                       0 if typ in cfg.get("cpu_only_gpu_types", []) else cfg["gpu_share"]))
            submitted.append({"jid": jid, "type": typ, "minutes": minutes, "reason": "cpu-spillover"})
            self.q.log("submit_gpu_worker", jid=jid, type=typ, minutes=minutes, reason="cpu-spillover")
            gpu_jobs.append({"state": "PENDING", "limit_min": minutes, "left_min": minutes, "gres": "gpu"})
            budget -= minutes
            cpu_capacity += ncpu - 1
            pending_gpu += 1
            total_jobs += 1
        return {"jobs": jobs, "submitted": submitted, "gpu_demand": gpu_demand, "cpu_demand": cpu_demand,
                "gpu_budget_left": budget}

    def run(self) -> int:
        from lunarpilot.orchestration import planner, status

        # wait for a predecessor still running (successor submitted near its end)
        t_wait = time.time()
        while self._other_alive() and time.time() - t_wait < 600:
            time.sleep(20)
        # an older controller job still running (e.g. we are its planned successor): give it up
        # to 15 min to hand over, then defer to it for good
        t_wait = time.time()
        while self._older_controller_running() and time.time() - t_wait < 900:
            time.sleep(20)
        if self._other_alive() or self._older_controller_running():  # never run two
            self.q.log("controller_duplicate_exit", jid=self.jid)
            return 0
        if (self.root / "STOP").exists():  # paused: exit without queueing a standby (no chain)
            self.q.log("controller_stopped_exit", jid=self.jid)
            self._beat(exited=True)
            return 0
        self.q.log("controller_start", jid=self.jid)
        self._ensure_backup()
        finished = False
        import hashlib

        src = Path(__file__)

        def digest():
            return hashlib.sha1(src.read_bytes()).hexdigest()

        src_hash = digest()
        while time.time() < self.end - 10 * 60:
            if self._older_controller_running():  # a duplicate slipped through: the older one leads
                self.q.log("controller_duplicate_exit", jid=self.jid, phase="loop")
                self._beat(exited=True)
                return 0
            self._beat()
            try:  # redeployed controller code: restart in place (same Slurm allocation)
                if digest() != src_hash:
                    self.q.log("controller_reexec", jid=self.jid)
                    self._beat(exited=True, reexec=True)
                    os.execv(sys.executable, [sys.executable, "-m", "lunarpilot.orchestration.controller",
                                              "--root", str(self.root), "--end", str(self.end)])
            except FileNotFoundError:
                pass
            try:
                import importlib

                import lunarpilot.orchestration.planner as planner_mod

                planner = importlib.reload(planner_mod)  # pick up redeployed experiment graph
                try:
                    import lunarpilot.orchestration.stages as stages_mod

                    importlib.reload(stages_mod)
                except ImportError:
                    pass
                self.cfg = load_cfg(self.root)
                stop = (self.root / "STOP").exists()
                added = 0 if stop else planner.plan(self.q, self.cfg)
                self.q.reap_stale()
                info = {"jobs": [], "submitted": []} if stop else self.scale()
                finished = planner.is_complete(self.q) and not self.q.ids("pending") and not self.q.ids("claimed")
                status.write(self.root, self.q, info, added=added, controller=self.jid)
                if finished or stop:
                    break
            except Exception as e:
                self.q.log("controller_error", err=repr(e)[:400])
            time.sleep(60)
        if not finished and not (self.root / "STOP").exists():
            jid = submit(controller_script(self.root, self.cfg, self.cfg["controller_walltime_min"]))
            self.q.log("controller_successor", jid=jid)
        self._beat(exited=True, finished=finished)
        return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--end", type=float, required=True)
    a = ap.parse_args()
    return Controller(Path(a.root).expanduser(), a.end).run()


if __name__ == "__main__":
    sys.exit(main())
