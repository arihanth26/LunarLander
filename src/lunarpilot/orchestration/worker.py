"""Worker process: runs inside one Slurm allocation and executes queue tasks.

  python -m lunarpilot.orchestration.worker --root ROOT --end EPOCH [--gpu-share K]

* Packs tasks onto the allocation's cores (CPU affinity per task) and GPU slots
  (K concurrent GPU tasks share the job's GPU).
* Every task gets a deadline before the allocation ends; training tasks
  checkpoint and exit with code 75 so they resume in a later allocation.
* Bounded retries; when >= 3 tasks of one family fail within an hour the family
  is paused (q/paused/<family>) for diagnosis and unrelated families continue.
* Exits when the allocation is about to end or there has been no eligible work
  for `--idle-exit` minutes (releasing resources early).
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from lunarpilot.orchestration.queue import Queue

PKG = (__package__ or "lunarpilot.orchestration").rsplit(".", 1)[0]  # top-level package (survives renaming)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--end", type=float, required=True, help="allocation end, epoch seconds")
    ap.add_argument("--gpu-share", type=int, default=0)
    ap.add_argument("--reserve-cpus", type=int, default=1)
    ap.add_argument("--idle-exit", type=float, default=12.0)
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    q = Queue(root)
    job = os.environ.get("SLURM_JOB_ID", f"local{os.getpid()}")
    wid = f"{job}"
    try:
        cores = sorted(os.sched_getaffinity(0))
    except AttributeError:
        cores = list(range(os.cpu_count() or 1))
    usable = cores[args.reserve_cpus:] if len(cores) > args.reserve_cpus else cores
    free_cores = list(usable)
    has_gpu = args.gpu_share > 0
    gpu_name = ""
    if has_gpu:
        try:
            gpu_name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                      capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
        except Exception:
            gpu_name = "unknown"
    gpu_free = args.gpu_share
    running: dict[str, dict] = {}
    last_work = time.time()
    stopping = False

    def on_term(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, on_term)
    q.log("worker_start", worker=wid, host=socket.gethostname(), cores=len(cores), gpu=gpu_name)
    margin_claim = 6 * 60  # stop claiming 6 min before the end
    while True:
        now = time.time()
        minutes_left = (args.end - now) / 60.0
        # ------------------------------------------------ reap finished children
        for tid in list(running):
            r = running[tid]
            code = r["proc"].poll()
            if code is None:
                continue
            r["log"].close()
            minutes = (time.time() - r["start"]) / 60
            info = {"code": code, "minutes": round(minutes, 2), "host": socket.gethostname(), "job": job,
                    "gpu": gpu_name if r["task"]["gpu"] else None}
            if code == 0:
                q.finish(r["task"], ok=True, info=info)
            elif code == 75:
                q.finish(r["task"], ok=False, info=info, requeue=True)
            else:
                state = q.finish(r["task"], ok=False, info=info)
                _maybe_pause(q, r["task"])
                q.log("task_failed", id=tid, code=code, state=state)
            free_cores.extend(r["cores"])
            if r["task"]["gpu"]:
                gpu_free += 1
            del running[tid]
            last_work = time.time()
        # ------------------------------------------------ heartbeat
        q.heartbeat(wid, {"host": socket.gethostname(), "running": list(running), "free_cpus": len(free_cores),
                          "gpu": gpu_name, "gpu_free": gpu_free, "gpu_share": args.gpu_share,
                          "cpus": len(usable), "end": args.end, "exited": False})
        if stopping or minutes_left * 60 < margin_claim:
            if not running:
                break
            if minutes_left < 2.5:
                for r in running.values():
                    try:
                        r["proc"].send_signal(signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            time.sleep(5)
            continue
        # ------------------------------------------------ claim new work
        launched = False
        if free_cores:
            for t in q.eligible(has_gpu, len(free_cores), gpu_free, minutes_left - 8):
                if t["cpus"] > len(free_cores) or (t["gpu"] and gpu_free < 1):
                    continue
                ct = q.claim(t, wid)
                if ct is None:
                    continue
                cs = [free_cores.pop(0) for _ in range(ct["cpus"])]
                if ct["gpu"]:
                    gpu_free -= 1
                running[ct["id"]] = _launch(root, ct, cs, args, has_gpu and bool(ct["gpu"]))
                launched = True
                last_work = time.time()
                if not free_cores:
                    break
        if not running and not launched and (time.time() - last_work) / 60 > args.idle_exit:
            q.log("worker_idle_exit", worker=wid)
            break
        time.sleep(2 if launched else 10)
    q.heartbeat(wid, {"host": socket.gethostname(), "running": [], "exited": True, "end": args.end})
    q.log("worker_exit", worker=wid)
    return 0


def _launch(root: Path, task: dict, cores: list[int], args, use_gpu: bool) -> dict:
    out_dir = root / "l" / "t"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = open(out_dir / f"{task['id']}.log", "a")
    env = dict(os.environ)
    n = str(len(cores))
    env.update(OMP_NUM_THREADS=n, MKL_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n, PYTHONUNBUFFERED="1",
               TASK_DEADLINE=str(args.end - 150))
    if not use_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    spec_path = root / "q" / "claimed" / f"{task['id']}.json"

    def pre():
        try:
            os.sched_setaffinity(0, cores)
        except (AttributeError, OSError):
            pass

    proc = subprocess.Popen([args.python, "-m", "lunarpilot.orchestration.task", str(root), str(spec_path)],
                            stdout=log, stderr=subprocess.STDOUT, env=env, preexec_fn=pre if os.name != "nt" else None,
                            cwd=str(root))
    return {"proc": proc, "task": task, "cores": cores, "start": time.time(), "log": log}


def _maybe_pause(q: Queue, task: dict) -> None:
    fam = task.get("family")
    if not fam:
        return
    now = time.time()
    n = 0
    for state in ("pending", "failed"):
        for p in (q.q / state).glob("*.json"):
            t = q.read(p)
            if not t or t.get("family") != fam:
                continue
            for h in t.get("history", []):
                if not h.get("ok") and not h.get("requeue") and now - h.get("t", 0) < 3600:
                    n += 1
    if n >= 3:
        (q.q / "paused" / fam).write_text(f"paused at {now} after {n} failures within 1h\n")
        q.log("family_paused", family=fam, failures=n)


if __name__ == "__main__":
    sys.exit(main())
