"""Environment construction and a lightweight same-step-autoreset vector env."""

from __future__ import annotations

from typing import Callable

import gymnasium as gym
import numpy as np

from lunarpilot.environments.disturbances import NOMINAL, Scenario
from lunarpilot.environments.wrappers import (
    ActionDisturbance,
    LunarPhysics,
    ObservationDisturbance,
    ScenarioEnv,
    WalkerPhysics,
)

ENV_IDS = {
    "lunar": ("LunarLander-v3", {"continuous": False}, 1000),
    "lunar_cont": ("LunarLander-v3", {"continuous": True}, 1000),
    "walker": ("BipedalWalker-v3", {"hardcore": False}, 1600),
}


def make_env(env: str, scenario: Scenario = NOMINAL, sampler: Callable | None = None,
             render_mode: str | None = None) -> ScenarioEnv:
    gid, kwargs, horizon = ENV_IDS[env]
    base = gym.make(gid, render_mode=render_mode, max_episode_steps=horizon, **kwargs)
    if env.startswith("lunar"):
        phys = LunarPhysics(base)
        noisy = np.arange(6)  # x, y, vx, vy, angle, angular velocity (not leg contacts)
    else:
        phys = WalkerPhysics(base)
        noisy = np.array([i for i in range(24) if i not in (8, 13)])  # all but contacts
    act = ActionDisturbance(phys)
    obs = ObservationDisturbance(act, noisy)
    return ScenarioEnv(obs, layers=[phys, act, obs], sampler=sampler, scenario=scenario)


class VecEnv:
    """Minimal synchronous vector env with same-step autoreset.

    Returns, for done sub-envs, the *reset* observation in `obs` and the true last
    observation in `final_obs[i]`, plus the episode summary in `final_info[i]`.
    Avoids gymnasium's NEXT_STEP autoreset semantics and its per-step overhead.
    """

    def __init__(self, env: str, n: int, seed: int, sampler: Callable | None = None,
                 scenario: Scenario = NOMINAL):
        self.envs = [make_env(env, scenario=scenario, sampler=sampler) for _ in range(n)]
        self.n = n
        self.single_observation_space = self.envs[0].observation_space
        self.single_action_space = self.envs[0].action_space
        self.discrete = isinstance(self.single_action_space, gym.spaces.Discrete)
        self._seed = seed
        self._episode = np.zeros(n, dtype=np.int64)
        self.ep_ret = np.zeros(n)
        self.ep_len = np.zeros(n, dtype=np.int64)

    def _seed_for(self, i: int) -> int:
        # unique, reproducible seed for (learner seed, sub-env, episode index)
        return int((self._seed * 1_000_003 + i * 10_007 + self._episode[i] * 7) % (2**31 - 1))

    def reset(self):
        obs = []
        for i, e in enumerate(self.envs):
            o, _ = e.reset(seed=self._seed_for(i))
            obs.append(o)
        self.ep_ret[:] = 0
        self.ep_len[:] = 0
        return np.stack(obs).astype(np.float32)

    def set_sampler(self, sampler):
        for e in self.envs:
            e.set_sampler(sampler)

    def step(self, actions):
        obs = np.empty((self.n,) + self.single_observation_space.shape, dtype=np.float32)
        rew = np.empty(self.n, dtype=np.float32)
        term = np.zeros(self.n, dtype=bool)
        trunc = np.zeros(self.n, dtype=bool)
        final_obs: dict[int, np.ndarray] = {}
        final_info: dict[int, dict] = {}
        for i, e in enumerate(self.envs):
            a = actions[i]
            o, r, te, tr, info = e.step(int(a) if self.discrete else a)
            self.ep_ret[i] += r
            self.ep_len[i] += 1
            rew[i] = r
            term[i] = te
            trunc[i] = tr and not te
            if te or tr:
                final_obs[i] = np.asarray(o, dtype=np.float32)
                info = dict(info)
                info["return"] = float(self.ep_ret[i])
                info["scenario"] = e.scenario
                final_info[i] = info
                self._episode[i] += 1
                o, _ = e.reset(seed=self._seed_for(i))
                self.ep_ret[i] = 0
                self.ep_len[i] = 0
            obs[i] = o
        return obs, rew, term, trunc, final_obs, final_info

    def close(self):
        for e in self.envs:
            e.close()
