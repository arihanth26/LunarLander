"""Shared training utilities: run context, deadline handling, checkpoints, logging."""

from __future__ import annotations

import csv
import json
import os
import random
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

EXIT_PREEMPTED = 75  # conventional EX_TEMPFAIL: checkpoint saved, resume later


class Deadline:
    """Wall-clock budget for one allocation.  Training loops poll `expired()` and
    checkpoint + exit cleanly before the scheduler's hard limit.  SIGTERM/SIGUSR1
    (sent by Slurm before the limit) also trigger a graceful stop."""

    def __init__(self, deadline_epoch: float | None, margin_s: float = 240.0):
        self.deadline = deadline_epoch
        self.margin = margin_s
        self.signalled = False
        for sig in (signal.SIGTERM, getattr(signal, "SIGUSR1", None)):
            if sig is not None:
                try:
                    signal.signal(sig, self._handler)
                except (ValueError, OSError):
                    pass

    def _handler(self, *_):
        self.signalled = True

    def expired(self) -> bool:
        if self.signalled:
            return True
        return self.deadline is not None and time.time() > self.deadline - self.margin


class CSVLogger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._fields: list[str] | None = None
        if self.path.exists():
            with open(self.path) as f:
                header = f.readline().strip()
                self._fields = header.split(",") if header else None

    def log(self, row: dict) -> None:
        if self._fields is None:
            self._fields = list(row.keys())
            with open(self.path, "w", newline="") as f:
                csv.writer(f).writerow(self._fields)
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([row.get(k, "") for k in self._fields])


def atomic_torch_save(obj, path: Path) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json(obj, path: Path) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if hasattr(o, "to_dict"):
        return o.to_dict()
    return str(o)


def load_checkpoint(path: Path):
    """Load a checkpoint, returning None if missing or corrupted (caller restarts)."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception:  # corrupted / truncated file
        path.rename(path.with_suffix(path.suffix + ".corrupt"))
        return None


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def configure_threads(n: int) -> None:
    n = max(1, int(n))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(n)
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def pick_device(requested: str = "auto") -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class RunContext:
    run_dir: Path
    spec: dict
    deadline: Deadline
    device: torch.device
    logger: CSVLogger = field(init=False)
    t_start: float = field(default_factory=time.time)
    wall_offset: float = 0.0  # wall time accumulated in previous allocations

    def __post_init__(self):
        self.run_dir = Path(self.run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.logger = CSVLogger(self.run_dir / "metrics.csv")

    @property
    def ckpt_path(self) -> Path:
        return self.run_dir / "ckpt.pt"

    def wall(self) -> float:
        return self.wall_offset + (time.time() - self.t_start)
