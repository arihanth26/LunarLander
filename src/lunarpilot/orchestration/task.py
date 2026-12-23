"""Execute one queue task:  python -m lunarpilot.orchestration.task ROOT TASK.json

Dispatches on task["kind"] and validates the produced artifacts.  Exit codes:
0 success, 75 preempted (resume later), anything else = failure.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import traceback
from pathlib import Path

PKG = (__package__ or "lunarpilot.orchestration").rsplit(".", 1)[0]  # top-level package (survives renaming)

HANDLERS = {
    # full literal module paths so the deployment renamer rewrites them
    "train": ("lunarpilot.training.run", "main_task"),
    "bench": ("lunarpilot.orchestration.bench", "main_task"),
    "eval": ("lunarpilot.evaluation.jobs", "main_task"),
    "search": ("lunarpilot.failure_search.jobs", "main_task"),
    "router": ("lunarpilot.routing.jobs", "main_task"),
    "aggregate": ("lunarpilot.evaluation.aggregate", "main_task"),
    "export": ("lunarpilot.inference.jobs", "main_task"),
    "render": ("lunarpilot.visualization.trajectories", "main_task"),
}


def run(root: Path, task: dict) -> int:
    kind = task["kind"]
    mod_name, fn = HANDLERS[kind]
    mod = importlib.import_module(mod_name)
    out = root / "o" / task["id"]
    out.mkdir(parents=True, exist_ok=True)
    spec = dict(task.get("spec", {}))
    spec.setdefault("id", task["id"])
    spec["out"] = str(out)
    spec["root"] = str(root)
    spec["threads"] = task.get("cpus", 1)
    spec["device"] = "cuda" if task.get("gpu") else "cpu"
    if os.environ.get("TASK_DEADLINE"):
        spec["deadline"] = float(os.environ["TASK_DEADLINE"])
    return int(getattr(mod, fn)(spec) or 0)


def main() -> int:
    root, task_path = Path(sys.argv[1]), Path(sys.argv[2])
    task = json.loads(task_path.read_text())
    try:
        return run(root, task)
    except Exception:
        traceback.print_exc()
        return 2


if __name__ == "__main__":
    sys.exit(main())
