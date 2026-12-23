"""Administrative commands run on the login node (light, one-shot):

  python -m lunarpilot.orchestration.admin ROOT retry-family FAMILY
  python -m lunarpilot.orchestration.admin ROOT counts
  python -m lunarpilot.orchestration.admin ROOT resume
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from lunarpilot.orchestration.queue import Queue


def retry_family(q: Queue, fam: str) -> int:
    n = 0
    for tid in q.ids("failed"):
        t = q.read(q.path("failed", tid))
        if t and t.get("family") == fam:
            t["retries"] = 0
            q._write(q.path("pending", tid), t)
            os.remove(q.path("failed", tid))
            n += 1
    p = q.q / "paused" / fam
    if p.exists():
        p.unlink()
    q.log("retry_family", family=fam, n=n)
    return n


def resume(root: Path) -> str:
    from lunarpilot.orchestration import controller as C

    q = Queue(root)
    d = q.read(q.q / "controller.json") or {}
    if d and not d.get("exited") and time.time() - d.get("t", 0) < 300:
        return f"controller alive {d.get('jid')}"
    (root / "STOP").unlink(missing_ok=True)
    cfg = json.loads((root / "cfg.json").read_text())
    return "submitted " + C.submit(C.controller_script(root, cfg, cfg["controller_walltime_min"]))


def main() -> int:
    root = Path(sys.argv[1]).expanduser()
    cmd = sys.argv[2]
    q = Queue(root)
    if cmd == "retry-family":
        print("requeued", retry_family(q, sys.argv[3]))
    elif cmd == "counts":
        print(json.dumps(q.counts()))
    elif cmd == "resume":
        print(resume(root))
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
