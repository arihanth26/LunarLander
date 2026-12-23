"""Load trained policies (any algorithm) behind the common `act(obs)` interface."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

DQN_ALGOS = ("dqn", "double_dqn", "dueling_dqn", "rainbow")
PG_ALGOS = ("ppo", "a2c", "ppo_cont")
SB3_ALGOS = ("sac", "td3", "sb3_ppo", "sb3_dqn")


class RandomPolicy:
    def __init__(self, action_space, seed=0):
        self.space = action_space
        self.g = np.random.default_rng(seed)

    def act(self, obs, deterministic=True):
        if hasattr(self.space, "n"):
            return self.g.integers(0, self.space.n, size=len(obs))
        return self.g.uniform(self.space.low, self.space.high, size=(len(obs),) + self.space.shape).astype(np.float32)


class HeuristicLunarPolicy:
    """Gymnasium's reference PID-style heuristic for LunarLander (discrete or continuous)."""

    def __init__(self, continuous=False):
        self.continuous = continuous

    def act(self, obs, deterministic=True):
        from gymnasium.envs.box2d.lunar_lander import heuristic

        class _E:
            def __init__(self, c):
                self.continuous = c
                self.unwrapped = self

        e = _E(self.continuous)
        return np.array([heuristic(e, o) for o in obs])


class TorchPolicy:
    def __init__(self, net, kind: str, device="cpu", low=None, high=None):
        self.net, self.kind, self.device = net.eval(), kind, torch.device(device)
        self.low, self.high = low, high

    @torch.no_grad()
    def act(self, obs, deterministic=True):
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)
        out = self.net(x)
        if self.kind == "q" or (self.kind == "pg" and self.net.discrete):
            return out.argmax(-1).cpu().numpy()
        return np.clip(out.cpu().numpy(), self.low, self.high)

    @torch.no_grad()
    def extra(self, obs) -> dict:
        """Q-values / action probabilities / continuous outputs for the flight recorder."""
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)
        if self.kind == "q":
            return {"q": self.net(x).cpu().numpy()}
        if self.net.discrete:
            return {"probs": torch.softmax(self.net(x), -1).cpu().numpy()}
        return {"mean": self.net(x).cpu().numpy()}


class SB3Wrapped:
    def __init__(self, model):
        self.model = model

    def act(self, obs, deterministic=True):
        a, _ = self.model.predict(np.asarray(obs, dtype=np.float32), deterministic=True)
        return a

    def extra(self, obs):
        a, _ = self.model.predict(np.asarray(obs, dtype=np.float32), deterministic=True)
        return {"mean": a}


def load_policy(run_dir: str | Path, which: str = "best", device: str = "cpu"):
    """Return (policy, meta) for a training run directory."""
    from lunarpilot.environments.factory import make_env

    run_dir = Path(run_dir)
    spec = json.loads((run_dir / "spec.json").read_text())
    env_name, algo = spec["env"], spec["algo"]
    env = make_env(env_name)
    obs_dim = env.observation_space.shape[0]
    meta = {"env": env_name, "algo": algo, "strategy": spec.get("strategy"), "seed": spec.get("seed"),
            "run": run_dir.name}
    if algo in SB3_ALGOS:
        from stable_baselines3 import DQN, PPO, SAC, TD3

        cls = {"sac": SAC, "td3": TD3, "sb3_ppo": PPO, "sb3_dqn": DQN}[algo]
        path = run_dir / ("best_sb3.zip" if which == "best" and (run_dir / "best_sb3.zip").exists() else "final_sb3.zip")
        return SB3Wrapped(cls.load(path, device=device)), meta
    path = run_dir / f"{which}.pt"
    if not path.exists():
        path = run_dir / "final.pt"
    ck = torch.load(path, map_location=device, weights_only=False)
    if algo in DQN_ALGOS:
        from lunarpilot.agents.dqn import build_hparams
        from lunarpilot.networks.mlp import QNetwork

        hp = ck.get("hp") or build_hparams(algo, spec.get("hp"))
        net = QNetwork(obs_dim, env.action_space.n, hidden=tuple(hp["hidden"]), dueling=hp["dueling"],
                       noisy=hp["noisy"], atoms=int(hp["atoms"]), v_min=hp["v_min"], v_max=hp["v_max"])
        net.load_state_dict(ck["agent"]["q"])
        meta["params"] = sum(p.numel() for p in net.parameters())
        return TorchPolicy(net.to(device), "q", device), meta
    if algo in PG_ALGOS:
        from lunarpilot.agents.pg import build_hparams
        from lunarpilot.networks.mlp import ActorCritic

        hp = ck.get("hp") or build_hparams(algo, spec.get("hp"))
        discrete = hasattr(env.action_space, "n")
        act_dim = env.action_space.n if discrete else env.action_space.shape[0]
        net = ActorCritic(obs_dim, act_dim, discrete, hidden=tuple(hp["hidden"]), normalize_obs=hp["normalize_obs"])
        net.load_state_dict(ck["model"])
        meta["params"] = sum(p.numel() for p in net.pi.parameters())
        low = None if discrete else env.action_space.low
        high = None if discrete else env.action_space.high
        return TorchPolicy(net.to(device), "pg", device, low, high), meta
    raise ValueError(algo)
