"""Local helper for status / control of the remote pipeline (works after reconnecting).

    python scripts/remote.py status | status-watch | jobs | eta | resume | collect | stop | events

Reads the remote state written by the controller; nothing here is required for
the pipeline to keep running.  Uses the local name map for module paths.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def remote_host() -> str:
    """SSH target for the cluster, read from $LP_REMOTE_HOST or .remote/host (git-ignored)."""
    import os

    h = os.environ.get("LP_REMOTE_HOST")
    if h:
        return h
    p = Path(__file__).resolve().parents[1] / ".remote" / "host"
    if p.exists():
        return p.read_text().strip()
    raise SystemExit("set LP_REMOTE_HOST=user@cluster-login or write it to .remote/host")


def remote_root() -> str:
    """Remote working directory (opaque name), from $LP_REMOTE_ROOT or .remote/root (git-ignored)."""
    import os

    r = os.environ.get("LP_REMOTE_ROOT")
    if r:
        return r
    p = Path(__file__).resolve().parents[1] / ".remote" / "root"
    if p.exists():
        return p.read_text().strip()
    raise SystemExit("set LP_REMOTE_ROOT or write the remote directory to .remote/root")


HOST = remote_host()
ROOT = remote_root()


def ssh(cmd: str, timeout: int = 120) -> str:
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", HOST, cmd], capture_output=True, text=True, timeout=timeout)
    return "\n".join(l for l in r.stdout.splitlines() if not l.strip().startswith("*")) + r.stderr[-500:]


def admin(args: str) -> str:
    m = mod("lunarpilot.orchestration.admin")
    return ssh(f"cd {ROOT} && module load python/3.11.9 >/dev/null 2>&1; PYTHONPATH={ROOT}/c .e/bin/python -m {m} {ROOT} {args}")


def mod(name: str) -> str:
    return json.loads((REPO / ".remote" / "map.json").read_text())[name]


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "status":
        print(ssh(f"cat {ROOT}/s/LIVE_STATUS.md; echo; tail -n 5 {ROOT}/q/events.log | cut -c1-220"))
    elif cmd == "status-watch":
        while True:
            print("\033[2J\033[H" + ssh(f"cat {ROOT}/s/LIVE_STATUS.md"))
            time.sleep(60)
    elif cmd == "jobs":
        print(ssh("squeue --me -o '%.10i %.6j %.9T %.10P %.18b %.10M %.10l %R'"))
    elif cmd == "eta":
        print(ssh(f"cat {ROOT}/s/wave_status.csv"))
    elif cmd == "events":
        print(ssh(f"tail -n 40 {ROOT}/q/events.log | cut -c1-240"))
    elif cmd == "resume":  # (re)start a controller if none is alive; safe any time
        print(admin("resume"))
    elif cmd == "retry-family":  # after a fix: requeue a paused family's failed tasks
        print(admin(f"retry-family {sys.argv[2]}"))
    elif cmd == "stop":
        print(ssh(f"touch {ROOT}/STOP; echo 'STOP flag set: controller stops planning/submitting; running tasks finish'"))
    elif cmd == "collect":
        dest = REPO / "artifacts" / "remote"
        dest.mkdir(parents=True, exist_ok=True)
        # results, metrics and small artifacts only (no checkpoints / buffers)
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", HOST,
                            f"cd {ROOT} && tar -czf - --exclude='*.pt' --exclude='*.zip' --exclude='*.pkl' "
                            f"--exclude='*.tmp' q s o 2>/dev/null"], capture_output=True, timeout=1800)
        (dest / "snapshot.tgz").write_bytes(r.stdout)
        subprocess.run(["tar", "-xzf", str(dest / "snapshot.tgz"), "-C", str(dest)])
        print(f"collected {len(r.stdout) // 1024} KiB into {dest}")
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
