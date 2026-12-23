"""Per-episode scenario samplers implementing every training strategy.

A sampler is called with the environment's RNG at each reset and returns a
`Scenario`.  Training loops call `update(progress, finished_infos)` so that
schedules and adaptive strategies can react to training progress and outcomes.

Strategies
----------
standard            nominal conditions only
dr                  uniform domain randomisation over the training range
curriculum          fixed schedule: difficulty d ramps 0 -> 1 along a fixed
                    disturbance profile (no randomisation)
adaptive_curriculum d moves up/down with the rolling success rate
curriculum_dr       domain randomisation whose range grows with a fixed schedule
failure_driven      mixture of nominal / DR / discovered hard scenarios
                    (default 40/30/30) with historical replay and
                    adaptive per-scenario weighting
failure_driven_div  as above with diversity-aware (cluster-balanced) sampling
"""

from __future__ import annotations

import collections
from dataclasses import replace

import numpy as np

from lunarpilot.environments.disturbances import INT_DIMS, LUNAR_DR, NOMINAL, WALKER_DR, Scenario, sample_dr


class Sampler:
    def __init__(self, env: str):
        self.env = env
        self.progress = 0.0

    def __call__(self, g: np.random.Generator) -> Scenario:
        return NOMINAL

    def update(self, progress: float, infos: list[dict]) -> None:
        self.progress = progress

    def state(self) -> dict:
        return {"progress": self.progress}

    def load_state(self, d: dict) -> None:
        self.progress = d.get("progress", 0.0)


class DRSampler(Sampler):
    """Uniform DR over all axes, or only over `axes` (single-factor DR studies)."""

    def __init__(self, env, axes: tuple[str, ...] | None = None):
        super().__init__(env)
        self.axes = axes

    def __call__(self, g):
        s = sample_dr(self.env, g)
        if self.axes is None:
            return s
        return replace(NOMINAL, **{a: getattr(s, a) for a in self.axes})


def _profile(env: str, d: float) -> Scenario:
    """Fixed hard-direction profile: each axis moves from nominal towards the
    harder edge of the training range."""
    table = LUNAR_DR if env.startswith("lunar") else WALKER_DR
    vals = {}
    for name, (lo, hi) in table.items():
        nom = getattr(NOMINAL, name)
        far = lo if abs(lo - nom) > abs(hi - nom) else hi
        v = nom + d * (far - nom)
        vals[name] = int(round(v)) if name in INT_DIMS else float(v)
    return replace(NOMINAL, **vals)


class FixedCurriculum(Sampler):
    def __init__(self, env, ramp_end: float = 0.6):
        super().__init__(env)
        self.ramp_end = ramp_end

    def difficulty(self):
        return float(min(1.0, self.progress / self.ramp_end))

    def __call__(self, g):
        return _profile(self.env, self.difficulty())


class AdaptiveCurriculum(Sampler):
    """Performance-based progression: raise difficulty by `step` when the rolling
    success rate over the last `window` episodes exceeds `up`, lower it below `down`."""

    def __init__(self, env, up=0.7, down=0.3, step=0.1, window=50):
        super().__init__(env)
        self.d = 0.0
        self.up, self.down, self.step, self.window = up, down, step, window
        self.recent: collections.deque = collections.deque(maxlen=window)
        self.history: list[tuple[float, float]] = []

    def __call__(self, g):
        # small jitter around current difficulty keeps exposure diverse
        d = float(np.clip(self.d + g.normal(0, 0.05), 0, 1))
        return _profile(self.env, d)

    def update(self, progress, infos):
        super().update(progress, infos)
        for info in infos:
            self.recent.append(float(info.get("success", False)))
        if len(self.recent) >= self.window:
            rate = float(np.mean(self.recent))
            if rate >= self.up and self.d < 1.0:
                self.d = min(1.0, self.d + self.step)
                self.recent.clear()
            elif rate <= self.down and self.d > 0.0:
                self.d = max(0.0, self.d - self.step)
                self.recent.clear()
            self.history.append((progress, self.d))

    def state(self):
        return {**super().state(), "d": self.d, "history": self.history[-200:]}

    def load_state(self, d):
        super().load_state(d)
        self.d = d.get("d", 0.0)
        self.history = d.get("history", [])


class CurriculumDR(FixedCurriculum):
    def __call__(self, g):
        return sample_dr(self.env, g, scale=max(0.05, self.difficulty()))


class FailureDrivenSampler(Sampler):
    """Mixture of nominal, randomised and discovered hard scenarios.

    hard: list of dicts {"scenario": dict, "cluster": int, "cycle": int, "p_fail": float}
    Current-cycle scenarios and historical ones (earlier cycles) are both kept;
    `replay_frac` of hard draws come from history to limit forgetting.  Each hard
    scenario carries an adaptive weight that decays when the learner starts
    succeeding on it (prioritised-level-replay style).  With `diverse=True`
    the hard draw first picks a cluster uniformly, then a member.
    """

    def __init__(self, env, hard: list[dict], mix=(0.4, 0.3, 0.3), replay_frac=0.3, diverse=False,
                 current_cycle: int | None = None):
        super().__init__(env)
        self.mix = np.asarray(mix, dtype=float) / np.sum(mix)
        self.replay_frac = replay_frac
        self.diverse = diverse
        self.hard = [dict(h) for h in hard]
        cyc = [h.get("cycle", 0) for h in self.hard]
        self.current_cycle = current_cycle if current_cycle is not None else (max(cyc) if cyc else 0)
        self.weights = np.array([max(0.05, h.get("p_fail", 1.0)) for h in self.hard], dtype=float)
        self._last_idx: list[int] = []
        self.success_ema = np.zeros(len(self.hard))
        self.counts = np.zeros(len(self.hard), dtype=np.int64)

    def _pick_hard(self, g) -> int:
        idx = np.arange(len(self.hard))
        is_cur = np.array([h.get("cycle", 0) == self.current_cycle for h in self.hard])
        if (~is_cur).any() and is_cur.any():
            pool = idx[~is_cur] if g.random() < self.replay_frac else idx[is_cur]
        else:
            pool = idx
        w = self.weights[pool] * (1.0 - 0.8 * self.success_ema[pool])
        if self.diverse:
            clusters = np.array([self.hard[i].get("cluster", i) for i in pool])
            uniq = np.unique(clusters)
            c = uniq[int(g.integers(len(uniq)))]
            sel = clusters == c
            pool, w = pool[sel], w[sel]
        w = w / w.sum()
        return int(pool[g.choice(len(pool), p=w)])

    def __call__(self, g):
        if not self.hard:
            return sample_dr(self.env, g) if g.random() < 0.5 else NOMINAL
        r = g.random()
        if r < self.mix[0]:
            self._last_idx.append(-1)
            return NOMINAL
        if r < self.mix[0] + self.mix[1]:
            self._last_idx.append(-1)
            return sample_dr(self.env, g)
        i = self._pick_hard(g)
        self._last_idx.append(i)
        self.counts[i] += 1
        return Scenario.from_dict(self.hard[i]["scenario"])

    def update(self, progress, infos):
        super().update(progress, infos)
        for info in infos:
            s = info.get("scenario")
            if s is None:
                continue
            for i, h in enumerate(self.hard):
                if Scenario.from_dict(h["scenario"]) == s:
                    self.success_ema[i] = 0.9 * self.success_ema[i] + 0.1 * float(info.get("success", False))
                    break

    def state(self):
        return {**super().state(), "success_ema": self.success_ema.tolist(), "counts": self.counts.tolist()}

    def load_state(self, d):
        super().load_state(d)
        if "success_ema" in d and len(d["success_ema"]) == len(self.hard):
            self.success_ema = np.asarray(d["success_ema"])
            self.counts = np.asarray(d["counts"])


def make_sampler(env: str, strategy: str, hard: list[dict] | None = None, **kw) -> Sampler:
    if strategy == "standard":
        return Sampler(env)
    if strategy == "dr":
        return DRSampler(env)
    if strategy.startswith("dr:"):  # e.g. "dr:wind,turbulence"
        return DRSampler(env, tuple(strategy[3:].split(",")))
    if strategy == "curriculum":
        return FixedCurriculum(env)
    if strategy == "adaptive_curriculum":
        return AdaptiveCurriculum(env)
    if strategy == "curriculum_dr":
        return CurriculumDR(env)
    if strategy in ("failure_driven", "failure_driven_div"):
        return FailureDrivenSampler(env, hard or [], diverse=strategy.endswith("div"), **kw)
    raise ValueError(f"unknown strategy {strategy}")
