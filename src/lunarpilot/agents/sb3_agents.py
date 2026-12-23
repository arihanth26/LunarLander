"""Stable-Baselines3 reference agents (SAC, TD3, PPO, DQN).

SAC and TD3 are used as trusted implementations for continuous control; SB3 PPO
and DQN serve as reference comparisons to validate the original implementations
in `dqn.py` and `pg.py`.  All share our environment wrappers, samplers,
evaluation, checkpointing and deadline handling.
"""

from __future__ import annotations

import time

import numpy as np

SB3_DEFAULTS = {
    "sac": dict(learning_rate=7.3e-4, buffer_size=300_000, batch_size=256, gamma=0.98, tau=0.02,
                train_freq=64, gradient_steps=64, learning_starts=10_000, ent_coef="auto",
                policy_kwargs=dict(net_arch=[400, 300]), n_envs=1),
    "td3": dict(learning_rate=1e-3, buffer_size=300_000, batch_size=256, gamma=0.98, tau=0.005,
                train_freq=1, gradient_steps=1, learning_starts=10_000, policy_delay=2,
                action_noise_sigma=0.1, policy_kwargs=dict(net_arch=[400, 300]), n_envs=1),
    "sb3_ppo": dict(n_steps=1024, batch_size=64, gae_lambda=0.98, gamma=0.999, n_epochs=4, ent_coef=0.01,
                    n_envs=16),
    "sb3_dqn": dict(learning_rate=6.3e-4, batch_size=128, buffer_size=50_000, learning_starts=0, gamma=0.99,
                    target_update_interval=250, train_freq=4, gradient_steps=-1, exploration_fraction=0.12,
                    exploration_final_eps=0.1, policy_kwargs=dict(net_arch=[256, 256]), n_envs=1),
}


class SB3Policy:
    def __init__(self, model):
        self.model = model

    def act(self, obs, deterministic=True):
        a, _ = self.model.predict(obs, deterministic=deterministic)
        return a


def train(ctx, env_name: str, algo: str, hp: dict, total_steps: int, sampler, evaluator, warm_start=None):
    import torch
    from stable_baselines3 import DQN, PPO, SAC, TD3
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.noise import NormalActionNoise
    from stable_baselines3.common.vec_env import DummyVecEnv

    from lunarpilot.environments.factory import make_env
    from lunarpilot.training.common import EXIT_PREEMPTED, atomic_torch_save

    hp = {**SB3_DEFAULTS[algo], **(hp or {})}
    n_envs = int(hp.pop("n_envs", 1))
    sigma = hp.pop("action_noise_sigma", None)
    seed = int(ctx.spec["seed"])

    def mk(i):
        def f():
            e = make_env(env_name, sampler=sampler)
            e.reset(seed=seed * 1000 + i)
            return e
        return f

    venv = DummyVecEnv([mk(i) for i in range(n_envs)])
    venv.seed(seed)
    cls = {"sac": SAC, "td3": TD3, "sb3_ppo": PPO, "sb3_dqn": DQN}[algo]
    model_path = ctx.run_dir / "sb3_model.zip"
    buf_path = ctx.run_dir / "sb3_buffer.pkl"
    meta_path = ctx.run_dir / "sb3_meta.pt"
    off_policy = algo in ("sac", "td3", "sb3_dqn")
    if sigma is not None:
        n_act = venv.action_space.shape[0]
        hp["action_noise"] = NormalActionNoise(np.zeros(n_act), sigma * np.ones(n_act))
    device = "cuda" if ctx.device.type == "cuda" else "cpu"
    meta = {"best_val": -np.inf, "episodes": 0, "wall": 0.0, "sampler": {}}
    if model_path.exists():
        model = cls.load(model_path, env=venv, device=device)
        if off_policy and buf_path.exists():
            model.load_replay_buffer(buf_path)
        if meta_path.exists():
            meta = torch.load(meta_path, weights_only=False)
            sampler.load_state(meta.get("sampler", {}))
            ctx.wall_offset = meta.get("wall", 0.0)
    else:
        model = cls("MlpPolicy", venv, seed=seed, device=device, verbose=0, **hp)
        if warm_start is not None and "sb3_params" in warm_start:
            model.set_parameters(warm_start["sb3_params"], exact_match=False, device=device)

    eval_every = int(ctx.spec.get("eval_every", max(20_000, total_steps // 25)))
    ckpt_every = int(ctx.spec.get("ckpt_every", 100_000))

    class CB(BaseCallback):
        def __init__(self):
            super().__init__()
            self.recent = []
            self.next_eval = (model.num_timesteps // eval_every + 1) * eval_every
            self.next_ckpt = model.num_timesteps + ckpt_every
            self.preempted = False
            self.t_last, self.s_last = time.time(), model.num_timesteps

        def _save(self):
            model.save(model_path)
            if off_policy:
                model.save_replay_buffer(buf_path)
            meta["sampler"] = sampler.state()
            meta["wall"] = ctx.wall()
            atomic_torch_save(meta, meta_path)

        def _on_step(self) -> bool:
            infos = [i for i, d in zip(self.locals["infos"], self.locals["dones"]) if d and "outcome" in i]
            if infos:
                meta["episodes"] += len(infos)
                self.recent.extend(infos)
                sampler.update(model.num_timesteps / total_steps, infos)
            n = model.num_timesteps
            if n >= self.next_eval:
                self.next_eval += eval_every
                val = evaluator(SB3Policy(model))
                now = time.time()
                rec = self.recent
                ctx.logger.log({"step": n, "wall": round(ctx.wall(), 1), "episodes": meta["episodes"],
                                "train_return": float(np.mean([r.get("return", np.nan) for r in rec])) if rec else float("nan"),
                                "train_success": float(np.mean([r["success"] for r in rec])) if rec else float("nan"),
                                "sps": (n - self.s_last) / max(now - self.t_last, 1e-9), **val})
                self.recent = []
                self.t_last, self.s_last = now, n
                if val.get("val_score", -np.inf) > meta["best_val"]:
                    meta["best_val"] = val["val_score"]
                    model.save(ctx.run_dir / "best_sb3.zip")
                    atomic_torch_save({"sb3": True, "algo": algo, "step": n, "val": val},
                                      ctx.run_dir / "best.pt")
            if n >= self.next_ckpt:
                self.next_ckpt += ckpt_every
                self._save()
            if ctx.deadline.expired():
                self._save()
                self.preempted = True
                return False
            return True

    cb = CB()
    remaining = total_steps - model.num_timesteps
    if remaining > 0:
        model.learn(total_timesteps=remaining, callback=cb, reset_num_timesteps=False, progress_bar=False)
    if cb.preempted:
        return EXIT_PREEMPTED
    model.save(ctx.run_dir / "final_sb3.zip")
    atomic_torch_save({"sb3": True, "algo": algo, "step": model.num_timesteps}, ctx.run_dir / "final.pt")
    cb._save()
    if buf_path.exists():
        buf_path.unlink()  # replay buffers are large; not needed after completion
    venv.close()
    return 0
