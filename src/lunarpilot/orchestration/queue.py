"""File-based experiment queue on shared storage (works without a database daemon).

Layout under ROOT/q:
  pending/<id>.json     eligible or dependency-blocked tasks
  claimed/<id>.json     task currently held by a worker (contains worker id)
  done/<id>.json        completed tasks (with timing / result summary)
  failed/<id>.json      tasks that exhausted retries or hit a non-retryable error
  workers/<wid>.json    worker heartbeats
  events.log            append-only audit trail

Claiming uses an atomic rename, so two workers can never run the same task.
Each task record:
  id, kind, wave, family, priority, deps[], cpus, gpu (0/1), est_min,
  retries, max_retries, spec{...}, created, history[]
"""

from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path

STATES = ("pending", "claimed", "done", "failed")


class Queue:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.q = self.root / "q"
        for s in (*STATES, "workers", "paused"):
            (self.q / s).mkdir(parents=True, exist_ok=True)
        self._done_cache: set[str] = set()
        self._done_cache_t = 0.0

    # ------------------------------------------------------------ helpers
    def path(self, state: str, tid: str) -> Path:
        return self.q / state / f"{tid}.json"

    def log(self, msg: str, **kw) -> None:
        rec = {"t": time.time(), "host": socket.gethostname(), "msg": msg, **kw}
        with open(self.q / "events.log", "a") as f:
            f.write(json.dumps(rec) + "\n")

    @staticmethod
    def _write(path: Path, obj: dict) -> None:
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(obj, indent=1))
        os.replace(tmp, path)

    @staticmethod
    def read(path: Path) -> dict | None:
        try:
            return json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def state_of(self, tid: str) -> str | None:
        for s in STATES:
            if self.path(s, tid).exists():
                return s
        return None

    def ids(self, state: str) -> list[str]:
        return sorted(p.stem for p in (self.q / state).glob("*.json"))

    def done_ids(self) -> set[str]:
        if time.time() - self._done_cache_t > 20:
            self._done_cache = set(self.ids("done"))
            self._done_cache_t = time.time()
        return self._done_cache

    def paused_families(self) -> set[str]:
        return {p.stem for p in (self.q / "paused").glob("*")}

    # ------------------------------------------------------------ API
    def known_ids(self) -> set[str]:
        """All task ids in any state (one directory listing per state)."""
        out: set[str] = set()
        for s in STATES:
            out.update(n[:-5] for n in os.listdir(self.q / s) if n.endswith(".json"))
        return out

    def add(self, task: dict, known: set[str] | None = None) -> bool:
        """Add a task if no task with this id exists in any state (idempotent)."""
        tid = task["id"]
        if known is not None:
            if tid in known:
                return False
            known.add(tid)
        if self.state_of(tid) is not None:
            return False
        task = {"retries": 0, "max_retries": 2, "priority": 0, "deps": [], "cpus": 1, "gpu": 0,
                "est_min": 30, "created": time.time(), "history": [], **task}
        self._write(self.path("pending", tid), task)
        return True

    INDEX_FIELDS = ("id", "deps", "cpus", "gpu", "est_min", "resumable", "priority", "created", "family", "gpu_pref",
                    "strict_cpu", "wave", "kind")

    def build_index(self) -> list[dict]:
        """Compact summary of pending tasks (one file) so workers avoid scanning the queue."""
        items = []
        for p in (self.q / "pending").glob("*.json"):
            t = self.read(p)
            if t:
                items.append({k: t.get(k) for k in self.INDEX_FIELDS if k in t})
        self._write(self.q / "index.json", {"t": time.time(), "pending": items, "done": sorted(self.ids("done"))})
        return items

    def _pending_items(self) -> tuple[list[dict], set[str]]:
        idx = self.read(self.q / "index.json")
        if idx and time.time() - idx.get("t", 0) < 300:
            return idx["pending"], set(idx["done"]) | self.done_ids()
        return [t for t in (self.read(p) for p in (self.q / "pending").glob("*.json")) if t], self.done_ids()

    def eligible(self, worker_has_gpu: bool, free_cpus: int, free_gpu_slots: int, minutes_left: float,
                 items: list[dict] | None = None, done: set[str] | None = None) -> list[dict]:
        if items is None:
            items, done = self._pending_items()
        done = done if done is not None else self.done_ids()
        paused = self.paused_families()
        out = []
        for t in items:
            t = {"cpus": 1, "gpu": 0, "est_min": 30, "priority": 0, "created": 0, **t}
            if t.get("family") in paused:
                continue
            if any(d not in done for d in t.get("deps", [])):
                continue
            if t["cpus"] > free_cpus:
                continue
            if t["gpu"] and (not worker_has_gpu or free_gpu_slots < 1):
                continue
            if t.get("gpu_pref") == "gpu" and not worker_has_gpu:
                continue
            if t.get("gpu_pref") == "cpu" and worker_has_gpu and t["gpu"] == 0 and t.get("strict_cpu"):
                continue
            # non-resumable tasks must fit in the remaining allocation
            if not t.get("resumable", False) and t.get("est_min", 30) > minutes_left:
                continue
            out.append(t)
        # GPU workers prefer GPU tasks; then priority, then oldest
        out.sort(key=lambda t: (-(t["gpu"] if worker_has_gpu else 0), -t.get("priority", 0), t.get("created", 0)))
        return out

    def claim(self, task: dict, worker: str) -> dict | None:
        tid = task["id"]
        src, dst = self.path("pending", tid), self.path("claimed", tid)
        try:
            os.rename(src, dst)
        except (FileNotFoundError, OSError):
            return None
        t = self.read(dst) or task
        t["worker"] = worker
        t["claimed_at"] = time.time()
        self._write(dst, t)
        return t

    def finish(self, task: dict, ok: bool, info: dict | None = None, requeue: bool = False,
               count_retry: bool = True) -> str:
        tid = task["id"]
        src = self.path("claimed", tid)
        t = self.read(src) or task
        t.setdefault("history", []).append({"t": time.time(), "worker": task.get("worker"), "ok": ok,
                                            "requeue": requeue, **(info or {})})
        t.pop("worker", None)
        if ok:
            state = "done"
        elif requeue:
            state = "pending"
        else:
            if count_retry:
                t["retries"] = t.get("retries", 0) + 1
            state = "pending" if t["retries"] <= t.get("max_retries", 2) else "failed"
        self._write(self.path(state, tid), t)
        try:
            src.unlink()
        except FileNotFoundError:
            pass
        if state == "done":
            self._done_cache.add(tid)
        self.log("finish", id=tid, state=state, **{k: v for k, v in (info or {}).items() if k in ("code", "minutes")})
        return state

    # ------------------------------------------------------------ workers
    def heartbeat(self, wid: str, info: dict) -> None:
        self._write(self.q / "workers" / f"{wid}.json", {"t": time.time(), **info})

    def reap_stale(self, stale_s: float = 900) -> int:
        """Return tasks held by dead workers (no heartbeat for `stale_s`) to pending."""
        now = time.time()
        alive = {}
        for p in (self.q / "workers").glob("*.json"):
            w = self.read(p)
            if w:
                alive[p.stem] = now - w.get("t", 0) < stale_s and not w.get("exited")
        n = 0
        for p in (self.q / "claimed").glob("*.json"):
            t = self.read(p)
            if t is None:
                continue
            wid = t.get("worker")
            if wid is None or not alive.get(wid, False):
                if now - t.get("claimed_at", now) > 120:  # grace period for a just-claimed task
                    self.finish(t, ok=False, info={"reason": "worker lost"}, requeue=True, count_retry=False)
                    n += 1
        return n

    def counts(self) -> dict:
        return {s: len(list((self.q / s).glob("*.json"))) for s in STATES}


def edit_pending(q: Queue, tid: str, fn) -> bool:
    """Safely modify a pending task: hide it from workers via atomic rename, edit, restore."""
    src = q.path("pending", tid)
    tmp = src.with_name(src.name + ".edit")
    try:
        os.rename(src, tmp)
    except (FileNotFoundError, OSError):
        return False
    t = json.loads(tmp.read_text())
    fn(t)
    tmp.write_text(json.dumps(t, indent=1))
    os.rename(tmp, src)
    q.log("edit_pending", id=tid)
    return True
