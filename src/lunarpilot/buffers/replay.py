"""Replay buffers: uniform, prioritised (sum tree) and an n-step accumulator.

All storage is preallocated NumPy; sampling and priority updates are vectorised.
`done` stores *termination* only: truncated transitions keep done=0 so the target
bootstraps from the true final observation.
"""

from __future__ import annotations

import collections

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_shape=(), act_dtype=np.int64):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), np.float32)
        self.act = np.zeros((self.capacity, *act_shape), act_dtype)
        self.rew = np.zeros(self.capacity, np.float32)
        self.done = np.zeros(self.capacity, np.float32)
        self.disc = np.ones(self.capacity, np.float32)  # gamma^k for an n-step transition
        self.ptr = 0
        self.size = 0

    def add(self, o, a, r, o2, d, disc) -> int:
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i], self.next_obs[i], self.done[i], self.disc[i] = o, a, r, o2, d, disc
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return i

    def sample(self, batch: int, rng: np.random.Generator):
        idx = rng.integers(0, self.size, size=batch)
        return idx, self._get(idx), np.ones(batch, np.float32)

    def _get(self, idx):
        return (self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx], self.done[idx], self.disc[idx])

    def update_priorities(self, idx, prio) -> None:  # uniform buffer: no-op
        pass

    def state_dict(self) -> dict:
        n = self.size
        return {"obs": self.obs[:n], "next_obs": self.next_obs[:n], "act": self.act[:n], "rew": self.rew[:n],
                "done": self.done[:n], "disc": self.disc[:n], "ptr": self.ptr, "size": self.size}

    def load_state_dict(self, d: dict) -> None:
        n = int(d["size"])
        for k in ("obs", "next_obs", "act", "rew", "done", "disc"):
            getattr(self, k)[:n] = d[k]
        self.ptr, self.size = int(d["ptr"]), n


class SumTree:
    """Array-backed binary sum tree with vectorised retrieval and update."""

    def __init__(self, capacity: int):
        self.capacity = 1
        while self.capacity < capacity:
            self.capacity *= 2
        self.tree = np.zeros(2 * self.capacity, np.float64)  # 1-indexed; leaves at [cap, 2cap)

    def total(self) -> float:
        return float(self.tree[1])

    def update(self, idx: np.ndarray, values: np.ndarray) -> None:
        pos = np.asarray(idx) + self.capacity
        self.tree[pos] = values
        pos = np.unique(pos // 2)
        while pos[0] >= 1:
            self.tree[pos] = self.tree[2 * pos] + self.tree[2 * pos + 1]
            if pos[0] == 1:
                break
            pos = np.unique(pos // 2)

    def find(self, mass: np.ndarray) -> np.ndarray:
        pos = np.ones(len(mass), np.int64)
        mass = mass.astype(np.float64).copy()
        while pos[0] < self.capacity:
            left = 2 * pos
            lv = self.tree[left]
            go_right = mass > lv
            mass = np.where(go_right, mass - lv, mass)
            pos = np.where(go_right, left + 1, left)
        return pos - self.capacity


class PrioritizedReplayBuffer(ReplayBuffer):
    """Proportional PER (Schaul et al., 2016) with importance-sampling weights."""

    def __init__(self, capacity, obs_dim, act_shape=(), act_dtype=np.int64, alpha=0.5, eps=1e-6):
        super().__init__(capacity, obs_dim, act_shape, act_dtype)
        self.tree = SumTree(self.capacity)
        self.alpha, self.eps = alpha, eps
        self.max_prio = 1.0

    def add(self, *args) -> int:
        i = super().add(*args)
        self.tree.update(np.array([i]), np.array([self.max_prio ** self.alpha]))
        return i

    def sample(self, batch, rng, beta: float = 0.4):
        total = self.tree.total()
        seg = total / batch
        mass = (np.arange(batch) + rng.random(batch)) * seg
        idx = np.minimum(self.tree.find(mass), self.size - 1)
        p = self.tree.tree[idx + self.tree.capacity] / total
        p = np.maximum(p, 1e-12)
        w = (self.size * p) ** (-beta)
        w = (w / w.max()).astype(np.float32)
        return idx, self._get(idx), w

    def update_priorities(self, idx, prio) -> None:
        prio = np.abs(prio) + self.eps
        self.max_prio = max(self.max_prio, float(prio.max()))
        self.tree.update(idx, prio ** self.alpha)

    def state_dict(self) -> dict:
        d = super().state_dict()
        d["leaves"] = self.tree.tree[self.tree.capacity:self.tree.capacity + self.size].copy()
        d["max_prio"] = self.max_prio
        return d

    def load_state_dict(self, d) -> None:
        super().load_state_dict(d)
        self.tree.update(np.arange(self.size), d["leaves"])
        self.max_prio = float(d["max_prio"])


class NStepAccumulator:
    """Per-environment n-step return computation.

    push() returns a list of finished transitions (o, a, R, o_n, done, gamma^k).
    On termination remaining transitions are flushed without bootstrap; on
    truncation they are flushed with bootstrap from the true final observation.
    """

    def __init__(self, n: int, gamma: float):
        self.n, self.gamma = n, gamma
        self.q: collections.deque = collections.deque()

    def _emit(self, next_obs, done):
        R, disc = 0.0, 1.0
        for (_, _, r) in self.q:
            R += disc * r
            disc *= self.gamma
        o, a, _ = self.q[0]
        return (o, a, R, next_obs, float(done), disc)

    def push(self, o, a, r, o2, terminated: bool, truncated: bool) -> list:
        self.q.append((o, a, r))
        out = []
        if terminated or truncated:
            while self.q:
                out.append(self._emit(o2, terminated))
                self.q.popleft()
        elif len(self.q) == self.n:
            out.append(self._emit(o2, False))
            self.q.popleft()
        return out
