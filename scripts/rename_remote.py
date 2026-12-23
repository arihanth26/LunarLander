"""Rotate the opaque cluster folder name and Slurm job prefix.

    python scripts/rename_remote.py check     # is the cluster quiet? (no jobs with the old prefix)
    python scripts/rename_remote.py apply     # rename folder, rewrite embedded paths, update .remote/

The new names are read from .remote/pending_rename.json (git-ignored) and never printed.
Preconditions for `apply`: the STOP flag is set and no job with the old prefix exists, so
nothing is writing into the folder.  Files are rewritten in place; nothing is deleted.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RD = REPO / ".remote"


def ssh(host: str, cmd: str, timeout: int = 600) -> str:
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", host, cmd], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise SystemExit(f"remote command failed: {r.stderr.strip()[:400]}")
    return r.stdout


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    host = (RD / "host").read_text().strip()
    old_root = (RD / "root").read_text().strip()
    ov_path = RD / "cluster_overrides.json"
    ov = json.loads(ov_path.read_text())
    old_prefix = ov["prefix"]
    new = json.loads((RD / "pending_rename.json").read_text())
    new_root, new_prefix = new["root"], new["prefix"]
    assert old_root.startswith("~/") and new_root.startswith("~/") and "/" not in old_root[2:] + new_root[2:]
    o, n = old_root[2:], new_root[2:]

    jobs = ssh(host, "squeue --me -h -o '%i %j %T'").split("\n")
    mine = [j for j in jobs if j.split() and j.split()[1].startswith(old_prefix)]
    stop = ssh(host, f"test -e {old_root}/STOP && echo yes || echo no").strip()
    print(f"STOP flag: {stop}; jobs with old prefix: {len(mine)}")
    for j in mine:
        print("  ", j)
    if mode == "check":
        return 0
    if mine or stop != "yes":
        raise SystemExit("not quiet: set STOP and wait until no job with the old prefix remains")
    if ssh(host, f"test -e {new_root} && echo yes || echo no").strip() == "yes":
        raise SystemExit("target folder already exists")
    # claimed tasks must be empty (all requeued or finished)
    claimed = ssh(host, f"ls {old_root}/q/claimed | wc -l").strip()
    if claimed != "0":
        raise SystemExit(f"{claimed} claimed tasks remain; wait for workers to requeue them")
    script = f"""set -e
cd ~
mv {shlex.quote(o)} {shlex.quote(n)}
cd {shlex.quote(n)}
# rewrite absolute and home-relative references to the old folder (text files only)
grep -rlI --null -e '/{o}/' -e '/{o}"' -e '~/{o}' q o cfg.json s0.sh .e/pyvenv.cfg .e/bin 2>/dev/null \\
  | xargs -0 -r sed -i -e 's#/{o}/#/{n}/#g' -e 's#/{o}"#/{n}"#g' -e 's#~/{o}#~/{n}#g'
python3 - <<'PY'
import json
p = 'cfg.json'
c = json.load(open(p)); c['prefix'] = {json.dumps(new_prefix)}
json.dump(c, open(p, 'w'), indent=1)
PY
rm -f STOP
echo left=$(grep -rlI -e '/{o}/' -e '~/{o}' q o cfg.json .e/pyvenv.cfg .e/bin 2>/dev/null | wc -l)
"""
    print(ssh(host, f"bash -c {shlex.quote(script)}", timeout=1800).strip())
    (RD / "root").write_text(new_root + "\n")
    ov["prefix"] = new_prefix
    ov_path.write_text(json.dumps(ov, indent=1) + "\n")
    (RD / "pending_rename.json").unlink()
    print("renamed; local .remote/ updated. Next: deploy_remote.py, then remote.py resume")
    return 0


if __name__ == "__main__":
    sys.exit(main())
