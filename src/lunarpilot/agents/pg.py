"""On-policy actor-critic: A2C and PPO (discrete and continuous). Original implementation.

* GAE(lambda) advantages (Schulman et al., 2016).
* Truncated episodes bootstrap from V(final_obs) by adding gamma*V(s_T) to the
  last reward; terminated episodes do not bootstrap.
* PPO clipped surrogate (Schulman et al., 2017), optional value clipping,
  KL-based early stopping, linear LR annealing.
* A2C = synchronous advantage actor-critic (Mnih et al., 2016): one gradient step
  per short rollout, no clipping.
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn

from lunarpilot.networks.mlp import ActorCritic

DEFAULTS = {
    "ppo": dict(lr=3e-4, gamma=0.999, gae_lambda=0.98, n_envs=16, n_steps=1024, n_epochs=4, batch_size=64,
                clip=0.2, clip_vf=None, ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5, target_kl=None,
                hidden=(64, 64), normalize_obs=False, anneal_lr=True, log_std_init=0.0, norm_adv=True),
    "a2c": dict(lr=7e-4, gamma=0.995, gae_lambda=1.0, n_envs=8, n_steps=8, n_epochs=1, batch_size=None,
                clip=None, clip_vf=None, ent_coef=1e-4, vf_coef=0.5, max_grad_norm=0.5, target_kl=None,
                hidden=(64, 64), normalize_obs=False, anneal_lr=True, log_std_init=0.0, norm_adv=False,
                optimizer="rmsprop"),
}


def build_hparams(algo: str, overrides: dict | None = None) -> dict:
    base = "ppo" if algo.startswith("ppo") else "a2c"
    hp = dict(DEFAULTS[base])
    hp.update(overrides or {})
    return hp


def gae(rew, val, next_val, done_mask, gamma, lam):
    """rew/val/done_mask: (T, N); next_val: (N,) value of obs after the rollout.
    done_mask[t]=1 when the episode ended at step t (terminated OR truncated; the
    truncation bootstrap has already been folded into rew)."""
    T = rew.shape[0]
    adv = np.zeros_like(rew)
    last = np.zeros(rew.shape[1], dtype=np.float32)
    for t in reversed(range(T)):
        nv = next_val if t == T - 1 else val[t + 1]
        nonterm = 1.0 - done_mask[t]
        delta = rew[t] + gamma * nv * nonterm - val[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + val


class PGPolicy:
    def __init__(self, model: ActorCritic, device, act_low=None, act_high=None):
        self.model, self.device = model, device
        self.low, self.high = act_low, act_high

    @torch.no_grad()
    def act(self, obs, deterministic=True):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        dist = self.model.distribution(x)
        if self.model.discrete:
            a = dist.probs.argmax(-1) if deterministic else dist.sample()
            return a.cpu().numpy()
        a = dist.mean if deterministic else dist.sample()
        return np.clip(a.cpu().numpy(), self.low, self.high)

    @torch.no_grad()
    def probs(self, obs):
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        d = self.model.distribution(x)
        return d.probs.cpu().numpy() if self.model.discrete else d.mean.cpu().numpy()


def train(ctx, venv, algo: str, hp: dict, total_steps: int, sampler, evaluator, warm_start: dict | None = None):
    from lunarpilot.training.common import EXIT_PREEMPTED, atomic_torch_save, load_checkpoint

    dev = ctx.device
    obs_dim = venv.single_observation_space.shape[0]
    discrete = venv.discrete
    act_dim = venv.single_action_space.n if discrete else venv.single_action_space.shape[0]
    low = None if discrete else venv.single_action_space.low
    high = None if discrete else venv.single_action_space.high
    model = ActorCritic(obs_dim, act_dim, discrete, hidden=tuple(hp["hidden"]),
                        normalize_obs=hp["normalize_obs"], log_std_init=hp["log_std_init"]).to(dev)
    if hp.get("optimizer") == "rmsprop":
        opt = torch.optim.RMSprop(model.parameters(), lr=hp["lr"], alpha=0.99, eps=1e-5)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], eps=1e-5)
    N, T = venv.n, int(hp["n_steps"])
    rng = np.random.default_rng(ctx.spec["seed"] + 23)
    step, episodes, best_val = 0, 0, -np.inf
    recent: list[dict] = []
    ck = load_checkpoint(ctx.ckpt_path)
    if ck is not None:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, episodes, best_val = ck["step"], ck["episodes"], ck["best_val"]
        sampler.load_state(ck.get("sampler", {}))
        ctx.wall_offset = ck.get("wall", 0.0)
        venv._episode[:] = ck.get("venv_episode", venv._episode)
        rng.bit_generator.state = ck["rng"]
    elif warm_start is not None:
        model.load_state_dict(warm_start["model"])

    def save():
        atomic_torch_save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "episodes": episodes,
                           "best_val": best_val, "sampler": sampler.state(), "wall": ctx.wall(),
                           "venv_episode": venv._episode.copy(), "rng": rng.bit_generator.state}, ctx.ckpt_path)

    policy = PGPolicy(model, dev, low, high)
    obs = venv.reset()
    buf_o = np.zeros((T, N, obs_dim), np.float32)
    buf_a = np.zeros((T, N) if discrete else (T, N, act_dim), np.int64 if discrete else np.float32)
    buf_lp = np.zeros((T, N), np.float32)
    buf_r = np.zeros((T, N), np.float32)
    buf_v = np.zeros((T, N), np.float32)
    buf_d = np.zeros((T, N), np.float32)
    eval_every = int(ctx.spec.get("eval_every", max(20_000, total_steps // 25)))
    ckpt_every = int(ctx.spec.get("ckpt_every", 100_000))
    next_eval = (step // eval_every + 1) * eval_every
    next_ckpt = step + ckpt_every
    t_last, s_last = time.time(), step
    stats = {}
    sched_total = int(ctx.spec.get("schedule_steps", total_steps))
    while step < total_steps:
        if hp["anneal_lr"]:
            for g in opt.param_groups:
                g["lr"] = hp["lr"] * max(0.0, 1.0 - step / sched_total)
        for t in range(T):
            x = torch.as_tensor(obs, device=dev)
            if model.obs_rms is not None:
                model.obs_rms.update(x)
            with torch.no_grad():
                dist = model.distribution(x)
                a = dist.sample()
                lp = dist.log_prob(a)
                if not discrete:
                    lp = lp.sum(-1)
                v = model.value(x)
            a_np = a.cpu().numpy()
            env_a = a_np if discrete else np.clip(a_np, low, high)
            obs2, rew, term, trunc, final_obs, final_info = venv.step(env_a)
            rew = rew.astype(np.float32).copy()
            if trunc.any():
                idx = np.where(trunc)[0]
                fo = torch.as_tensor(np.stack([final_obs[i] for i in idx]), device=dev)
                with torch.no_grad():
                    rew[idx] += hp["gamma"] * model.value(fo).cpu().numpy()
            buf_o[t], buf_a[t], buf_lp[t], buf_r[t] = obs, a_np, lp.cpu().numpy(), rew
            buf_v[t], buf_d[t] = v.cpu().numpy(), (term | trunc).astype(np.float32)
            if final_info:
                infos = list(final_info.values())
                episodes += len(infos)
                recent.extend(infos)
                sampler.update(step / sched_total, infos)
            obs = obs2
            step += N
        with torch.no_grad():
            next_v = model.value(torch.as_tensor(obs, device=dev)).cpu().numpy()
        adv, ret = gae(buf_r, buf_v, next_v, buf_d, hp["gamma"], hp["gae_lambda"])
        b_o = torch.as_tensor(buf_o.reshape(T * N, obs_dim), device=dev)
        b_a = torch.as_tensor(buf_a.reshape((T * N,) + buf_a.shape[2:]), device=dev)
        b_lp = torch.as_tensor(buf_lp.reshape(-1), device=dev)
        b_adv = torch.as_tensor(adv.reshape(-1), device=dev)
        b_ret = torch.as_tensor(ret.reshape(-1), device=dev)
        b_v = torch.as_tensor(buf_v.reshape(-1), device=dev)
        n = T * N
        mb = int(hp["batch_size"] or n)
        kls, clipfracs = [], []
        stop = False
        for _ in range(int(hp["n_epochs"])):
            perm = rng.permutation(n)
            for s in range(0, n, mb):
                j = torch.as_tensor(perm[s:s + mb], device=dev)
                dist = model.distribution(b_o[j])
                lp = dist.log_prob(b_a[j])
                ent = dist.entropy()
                if not discrete:
                    lp, ent = lp.sum(-1), ent.sum(-1)
                adv_j = b_adv[j]
                if hp["norm_adv"] and len(j) > 1:
                    adv_j = (adv_j - adv_j.mean()) / (adv_j.std() + 1e-8)
                v = model.value(b_o[j])
                if hp["clip"] is not None:  # PPO
                    ratio = (lp - b_lp[j]).exp()
                    pg = -torch.min(ratio * adv_j, ratio.clamp(1 - hp["clip"], 1 + hp["clip"]) * adv_j).mean()
                    with torch.no_grad():
                        kls.append(float(((ratio - 1) - (lp - b_lp[j])).mean()))
                        clipfracs.append(float(((ratio - 1).abs() > hp["clip"]).float().mean()))
                else:  # A2C
                    pg = -(lp * adv_j).mean()
                if hp["clip_vf"] is not None:
                    v_cl = b_v[j] + (v - b_v[j]).clamp(-hp["clip_vf"], hp["clip_vf"])
                    vl = 0.5 * torch.max((v - b_ret[j]) ** 2, (v_cl - b_ret[j]) ** 2).mean()
                else:
                    vl = 0.5 * ((v - b_ret[j]) ** 2).mean()
                loss = pg + hp["vf_coef"] * vl - hp["ent_coef"] * ent.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), hp["max_grad_norm"])
                opt.step()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at step {step}")
                if hp["target_kl"] is not None and kls and kls[-1] > 1.5 * hp["target_kl"]:
                    stop = True
                    break
            if stop:
                break
        stats = {"loss": float(loss.item()), "entropy": float(ent.mean().item()),
                 "approx_kl": float(np.mean(kls)) if kls else float("nan"),
                 "clipfrac": float(np.mean(clipfracs)) if clipfracs else float("nan")}
        if step >= next_eval or step >= total_steps:
            next_eval += eval_every
            val = evaluator(policy)
            now = time.time()
            row = {"step": step, "wall": round(ctx.wall(), 1), "episodes": episodes,
                   "train_return": float(np.mean([r["return"] for r in recent])) if recent else float("nan"),
                   "train_success": float(np.mean([r["success"] for r in recent])) if recent else float("nan"),
                   "sps": (step - s_last) / max(now - t_last, 1e-9), **stats, **val}
            ctx.logger.log(row)
            recent = []
            t_last, s_last = now, step
            if val.get("val_score", -np.inf) > best_val:
                best_val = val["val_score"]
                atomic_torch_save({"model": model.state_dict(), "step": step, "val": val, "hp": hp},
                                  ctx.run_dir / "best.pt")
        if step >= next_ckpt:
            next_ckpt += ckpt_every
            save()
        if ctx.deadline.expired():
            save()
            return EXIT_PREEMPTED
    atomic_torch_save({"model": model.state_dict(), "step": step, "hp": hp}, ctx.run_dir / "final.pt")
    save()
    return 0
