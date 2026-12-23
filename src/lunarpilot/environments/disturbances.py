"""Environmental disturbance parameterisation, scenario partitions and RNG streams.

A *scenario* is a point in a bounded parameter space.  Every evaluation, training
sampler and failure-search method works with the same `Scenario` dataclass so that
results are comparable across research questions.

Physical meaning of each parameter is documented in docs/RESEARCH_PROTOCOL.md.
Native Gymnasium parameters (gravity, wind, turbulence, hardcore terrain) are used
where they exist; the rest are implemented by tested wrappers in `wrappers.py`.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, fields, replace
from typing import Iterable

import numpy as np

# --------------------------------------------------------------------------- RNG


def stream_seed(stream: str, *keys: int | str) -> int:
    """Derive an independent 63-bit seed for a named random stream.

    Streams: "train", "eval", "init", "disturbance", "search", "confirm", "test",
    "router-train", "router-eval", "hpo".  Using a hash keeps streams disjoint
    regardless of the integer keys used inside each stream.
    """
    h = hashlib.blake2b(digest_size=8)
    h.update(stream.encode())
    for k in keys:
        h.update(b"/")
        h.update(str(k).encode())
    return int.from_bytes(h.digest(), "little") & ((1 << 63) - 1)


def rng(stream: str, *keys: int | str) -> np.random.Generator:
    return np.random.default_rng(stream_seed(stream, *keys))


# ---------------------------------------------------------------------- Scenario


@dataclass(frozen=True)
class Scenario:
    """Disturbance configuration shared by LunarLander and BipedalWalker.

    Fields that do not apply to an environment are ignored by it.
    """

    # LunarLander native physics
    gravity: float = -10.0  # m/s^2 (Gymnasium accepts [-12, 0))
    wind: float = 0.0  # Gymnasium wind_power, 0 disables wind, max 20
    turbulence: float = 0.0  # Gymnasium turbulence_power, max 2
    # Shared wrapper disturbances
    obs_noise: float = 0.0  # Gaussian std, in normalised observation units
    obs_dropout: float = 0.0  # probability a step returns the previous (stale) observation
    action_delay: int = 0  # actuation latency, in control steps
    action_noise: float = 0.0  # discrete: prob. random action; continuous: Gaussian std
    engine: float = 1.0  # thrust (LunarLander) / motor torque (Walker) multiplier
    fuel: float = 0.0  # LunarLander fuel budget in throttle-steps; 0 = unlimited
    # BipedalWalker
    friction: float = 2.5  # terrain friction coefficient (Gymnasium default 2.5)
    push: float = 0.0  # std of random horizontal hull force, Newtons
    hardcore: bool = False  # Gymnasium hardcore terrain (stumps, pits, stairs)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def is_nominal(self) -> bool:
        return self == NOMINAL


NOMINAL = Scenario()

# ------------------------------------------------------------- search space
# Bounds for each continuous search dimension.  "plausible" bounds are used by the
# failure-discovery study; "stress" extends them for clearly labelled stress tests.

LUNAR_DIMS = ("gravity", "wind", "turbulence", "obs_noise", "obs_dropout",
              "action_delay", "action_noise", "engine")
LUNAR_PLAUSIBLE = {
    "gravity": (-12.0, -4.0),
    "wind": (0.0, 20.0),
    "turbulence": (0.0, 2.0),
    "obs_noise": (0.0, 0.2),
    "obs_dropout": (0.0, 0.3),
    "action_delay": (0.0, 3.0),
    "action_noise": (0.0, 0.3),
    "engine": (0.6, 1.0),
}
LUNAR_STRESS = {**LUNAR_PLAUSIBLE, "engine": (0.4, 1.0), "action_delay": (0.0, 5.0),
                "obs_noise": (0.0, 0.4)}

WALKER_DIMS = ("friction", "obs_noise", "obs_dropout", "action_delay", "action_noise",
               "engine", "push")
WALKER_PLAUSIBLE = {
    "friction": (0.6, 2.5),
    "obs_noise": (0.0, 0.2),
    "obs_dropout": (0.0, 0.3),
    "action_delay": (0.0, 3.0),
    "action_noise": (0.0, 0.3),
    "engine": (0.6, 1.0),
    "push": (0.0, 60.0),
}

INT_DIMS = {"action_delay"}


def dims_for(env: str) -> tuple[tuple[str, ...], dict]:
    return (LUNAR_DIMS, LUNAR_PLAUSIBLE) if env.startswith("lunar") else (WALKER_DIMS, WALKER_PLAUSIBLE)


def from_unit(env: str, u: Iterable[float], base: Scenario = NOMINAL, bounds: dict | None = None) -> Scenario:
    """Map a point of the unit hypercube to a Scenario (used by all search methods)."""
    names, default_bounds = dims_for(env)
    bounds = bounds or default_bounds
    vals = {}
    for name, x in zip(names, u):
        lo, hi = bounds[name]
        v = lo + float(np.clip(x, 0.0, 1.0)) * (hi - lo)
        vals[name] = int(round(v)) if name in INT_DIMS else v
    return replace(base, **vals)


def to_unit(env: str, s: Scenario, bounds: dict | None = None) -> np.ndarray:
    names, default_bounds = dims_for(env)
    bounds = bounds or default_bounds
    out = []
    for name in names:
        lo, hi = bounds[name]
        out.append((float(getattr(s, name)) - lo) / (hi - lo) if hi > lo else 0.0)
    return np.clip(np.asarray(out), 0.0, 1.0)


# ------------------------------------------------------------ partitions
# Training-time randomisation range (in-distribution).  Mild/severe OOD lie strictly
# outside it along at least one axis.  The final test set is generated from its own
# stream and is only materialised by `scripts/freeze_test_set.py`.

LUNAR_DR = {
    "gravity": (-11.0, -8.0),
    "wind": (0.0, 10.0),
    "turbulence": (0.0, 1.0),
    "obs_noise": (0.0, 0.05),
    "obs_dropout": (0.0, 0.05),
    "action_delay": (0.0, 1.0),
    "action_noise": (0.0, 0.05),
    "engine": (0.85, 1.0),
}
LUNAR_MILD = {
    "gravity": [(-12.0, -11.0), (-8.0, -6.0)],
    "wind": [(10.0, 15.0)],
    "turbulence": [(1.0, 1.5)],
    "obs_noise": [(0.05, 0.1)],
    "obs_dropout": [(0.05, 0.15)],
    "action_delay": [(2.0, 2.0)],
    "action_noise": [(0.05, 0.12)],
    "engine": [(0.75, 0.85)],
}
LUNAR_SEVERE = {
    "gravity": [(-6.0, -4.0)],
    "wind": [(15.0, 20.0)],
    "turbulence": [(1.5, 2.0)],
    "obs_noise": [(0.1, 0.2)],
    "obs_dropout": [(0.15, 0.3)],
    "action_delay": [(3.0, 3.0)],
    "action_noise": [(0.12, 0.25)],
    "engine": [(0.6, 0.75)],
}

WALKER_DR = {
    "friction": (1.5, 2.5),
    "obs_noise": (0.0, 0.05),
    "obs_dropout": (0.0, 0.05),
    "action_delay": (0.0, 1.0),
    "action_noise": (0.0, 0.05),
    "engine": (0.85, 1.0),
    "push": (0.0, 15.0),
}
WALKER_MILD = {
    "friction": [(1.0, 1.5)],
    "obs_noise": [(0.05, 0.1)],
    "obs_dropout": [(0.05, 0.15)],
    "action_delay": [(2.0, 2.0)],
    "action_noise": [(0.05, 0.12)],
    "engine": [(0.75, 0.85)],
    "push": [(15.0, 30.0)],
}
WALKER_SEVERE = {
    "friction": [(0.6, 1.0)],
    "obs_noise": [(0.1, 0.2)],
    "obs_dropout": [(0.15, 0.3)],
    "action_delay": [(3.0, 3.0)],
    "action_noise": [(0.12, 0.25)],
    "engine": [(0.6, 0.75)],
    "push": [(30.0, 60.0)],
}


def _draw(g: np.random.Generator, name: str, lo: float, hi: float):
    if name in INT_DIMS:
        return int(g.integers(int(lo), int(hi) + 1))
    return float(g.uniform(lo, hi))


def sample_dr(env: str, g: np.random.Generator, scale: float = 1.0) -> Scenario:
    """Uniform domain randomisation.  `scale` in [0,1] shrinks the range towards
    nominal (used by curricula)."""
    table = LUNAR_DR if env.startswith("lunar") else WALKER_DR
    vals = {}
    for name, (lo, hi) in table.items():
        nom = getattr(NOMINAL, name)
        lo2, hi2 = nom + scale * (lo - nom), nom + scale * (hi - nom)
        lo2, hi2 = min(lo2, hi2), max(lo2, hi2)
        if name in INT_DIMS:
            hi2 = np.floor(hi2 + 1e-9)
            lo2 = min(np.ceil(lo2 - 1e-9), hi2)
        vals[name] = _draw(g, name, lo2, hi2)
    return replace(NOMINAL, **vals)


def sample_ood(env: str, g: np.random.Generator, level: str, n_axes: int | None = None) -> Scenario:
    """Sample an OOD scenario: `n_axes` disturbance axes are pushed into the
    mild/severe band, the remainder are drawn from the training range."""
    lunar = env.startswith("lunar")
    band = (LUNAR_MILD if lunar else WALKER_MILD) if level == "mild" else (LUNAR_SEVERE if lunar else WALKER_SEVERE)
    base = sample_dr(env, g)
    names = list(band)
    k = n_axes if n_axes is not None else 1
    chosen = g.choice(names, size=k, replace=False)
    vals = {}
    for name in chosen:
        intervals = band[name]
        lo, hi = intervals[int(g.integers(len(intervals)))]
        vals[name] = _draw(g, name, lo, hi)
    return replace(base, **vals)


def scenario_suite(env: str, split: str, n_per_group: int, seed: int = 0) -> list[tuple[str, Scenario]]:
    """Grouped scenario suite for evaluation.

    split: "val" (model selection, used during development) or "test" (frozen,
    only for final reporting).  Groups: nominal, in_dist, mild_ood, severe_ood,
    combined_ood.  Different splits use disjoint random streams.
    """
    assert split in ("val", "test", "router-train", "router-eval")
    g = rng(f"suite-{split}", env, seed)
    out: list[tuple[str, Scenario]] = []
    out += [("nominal", NOMINAL)] * n_per_group
    out += [("in_dist", sample_dr(env, g)) for _ in range(n_per_group)]
    out += [("mild_ood", sample_ood(env, g, "mild", 1)) for _ in range(n_per_group)]
    out += [("severe_ood", sample_ood(env, g, "severe", 1)) for _ in range(n_per_group)]
    out += [("combined_ood", sample_ood(env, g, "mild", 3)) for _ in range(n_per_group)]
    if not env.startswith("lunar"):
        # terrain irregularity: hardcore terrain combined with in-distribution noise
        out += [("hardcore", replace(sample_dr(env, g), hardcore=True)) for _ in range(n_per_group)]
    return out


def sweep(env: str, axis: str, values: Iterable[float]) -> list[tuple[str, Scenario]]:
    """One-dimensional sensitivity sweep from nominal (figures 10-13)."""
    out = []
    for v in values:
        v = int(round(v)) if axis in INT_DIMS else float(v)
        out.append((f"{axis}={v:g}", replace(NOMINAL, **{axis: v})))
    return out
