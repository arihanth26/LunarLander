"""Deploy the code to the cluster under opaque file and module names.

    python scripts/deploy_remote.py [--host HOST] [--root REMOTE_DIR] [--dry-run]

Locally and on GitHub every file keeps its descriptive name.  On the cluster the
package, sub-packages and modules are renamed to short random tokens and every
import is rewritten accordingly, e.g.

    lunarpilot/environments/factory.py  ->  c/pq3f/x81a/m0c2.py

The mapping is derived from a random salt stored in `.remote/salt` (git-ignored)
and written to `.remote/map.json` for local reference only; it is never uploaded.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import secrets
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "lunarpilot"
LOCAL = REPO / ".remote"


def salt() -> str:
    LOCAL.mkdir(exist_ok=True)
    p = LOCAL / "salt"
    if not p.exists():
        p.write_text(secrets.token_hex(16))
    return p.read_text().strip()


def token(s: str, prefix: str, n: int = 3) -> str:
    return prefix + hashlib.blake2b((salt() + s).encode(), digest_size=8).hexdigest()[:n]


def build_mapping() -> dict[str, str]:
    """Dotted module path -> opaque dotted path (packages and modules)."""
    mapping = {"lunarpilot": token("lunarpilot", "p")}
    for f in sorted(SRC.rglob("*.py")):
        rel = f.relative_to(SRC.parent).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        for i in range(1, len(parts) + 1):
            dotted = ".".join(parts[:i])
            if dotted not in mapping:
                parent = mapping[".".join(parts[: i - 1])]
                is_pkg = (SRC.parent / Path(*parts[:i])).is_dir()
                mapping[dotted] = parent + "." + token(dotted, "x" if is_pkg else "m")
    return mapping


_FROM_IMPORT = re.compile(r"^(\s*)from\s+(lunarpilot(?:\.\w+)*)\s+import\s+(\(?)([\w\s,]+?)(\)?)\s*$", re.M)


def _rewrite_from_imports(text: str, mapping: dict[str, str]) -> str:
    """`from lunarpilot.a import mod` imports a *module by name*; rename it to its
    token and keep the local name with `as`, e.g. `from p.x import m1 as mod`.
    Uses the AST so multi-line / parenthesised imports are handled exactly."""
    import ast

    lines = text.splitlines(keepends=True)
    edits = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "lunarpilot":
            if not any(f"{node.module}.{a.name}" in mapping for a in node.names):
                continue
            parts = []
            for a in node.names:
                full = f"{node.module}.{a.name}"
                if full in mapping:
                    parts.append(f"{mapping[full].rsplit('.', 1)[1]} as {a.asname or a.name}")
                else:
                    parts.append(a.name + (f" as {a.asname}" if a.asname else ""))
            indent = " " * node.col_offset
            edits.append((node.lineno, node.end_lineno, f"{indent}from {node.module} import {', '.join(parts)}\n"))
    for start, end, new in sorted(edits, reverse=True):
        lines[start - 1:end] = [new]
    return "".join(lines)


def rewrite(text: str, mapping: dict[str, str]) -> str:
    text = _rewrite_from_imports(text, mapping)
    keys = sorted(mapping, key=len, reverse=True)
    pat = re.compile(r"\b(" + "|".join(re.escape(k) for k in keys) + r")\b")
    return pat.sub(lambda m: mapping[m.group(1)], text)


def verify_imports(tar_bytes: bytes, top: str) -> None:
    """Fail the deployment if any import still references an unmapped name."""
    import ast

    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tar:
        names = {m.name for m in tar.getmembers()}
        mods = {n[:-3].replace("/", ".").removesuffix(".__init__") for n in names}
        for m in tar.getmembers():
            src = tar.extractfile(m).read().decode()
            if "lunarpilot" in src:
                raise SystemExit(f"unrewritten package name in {m.name}")
            for node in ast.walk(ast.parse(src)):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(top):
                    for a in node.names:
                        full = f"{node.module}.{a.name}"
                        if node.module not in mods:
                            raise SystemExit(f"{m.name}: unknown module {node.module}")
                        # a submodule-like lowercase name that is not a module is suspicious only
                        # if a same-named source file exists locally (missed rename)
                        if full not in mods and (SRC / Path(*node.module.split(".")[1:]) / f"{a.name}.py").exists():
                            raise SystemExit(f"{m.name}: module import not renamed: {full}")
                elif isinstance(node, ast.Import):
                    for a in node.names:
                        if a.name.startswith(top) and a.name not in mods:
                            raise SystemExit(f"{m.name}: unknown module {a.name}")


def build_tar(mapping: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for f in sorted(SRC.rglob("*.py")):
            rel = f.relative_to(SRC.parent).with_suffix("")
            parts = list(rel.parts)
            if parts[-1] == "__init__":
                dest = Path(*mapping[".".join(parts[:-1])].split(".")) / "__init__.py"
            else:
                dest = Path(*mapping[".".join(parts)].split(".")[:-1]) / (mapping[".".join(parts)].split(".")[-1] + ".py")
            data = rewrite(f.read_text(encoding="utf-8"), mapping).encode()
            info = tarfile.TarInfo(str(dest).replace("\\", "/"))
            info.size = len(data)
            info.mode = 0o644
            info.mtime = int(__import__("time").time())
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=None)
    ap.add_argument("--root", default=None)
    ap.add_argument("--cfg", default=str(REPO / "configs" / "cluster" / "pace_ice.json"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    a.host = a.host or remote_host()
    a.root = a.root or remote_root()
    mapping = build_mapping()
    (LOCAL / "map.json").write_text(json.dumps(mapping, indent=1))
    data = build_tar(mapping)
    verify_imports(data, mapping["lunarpilot"])
    cfg = json.loads(Path(a.cfg).read_text())
    cfg["pkg"] = mapping["lunarpilot"]
    ov = LOCAL / "cluster_overrides.json"
    if ov.exists():
        cfg.update(json.loads(ov.read_text()))
    print(f"package -> {mapping['lunarpilot']}  ({len(mapping)} names mapped, {len(data) // 1024} KiB)")
    if a.dry_run:
        return 0
    # upload into a fresh directory, then swap atomically; running tasks keep their imports
    remote = (
        f"set -e; R={a.root}; mkdir -p $R/l/j $R/l/t $R/o $R/s; rm -rf $R/c.new; mkdir -p $R/c.new; "
        f"tar -xzf - -C $R/c.new; "
        f"if [ -d $R/c ]; then rm -rf $R/c.old; mv $R/c $R/c.old; fi; mv $R/c.new $R/c; "
        f"cat > $R/cfg.json.tmp <<'EOF'\n{json.dumps(cfg, indent=1)}\nEOF\nmv $R/cfg.json.tmp $R/cfg.json; echo deployed"
    )
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", a.host, remote], input=data, capture_output=True)
    sys.stdout.write(r.stdout.decode(errors="replace")[-400:])
    if r.returncode != 0:
        sys.stderr.write(r.stderr.decode(errors="replace")[-2000:])
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
