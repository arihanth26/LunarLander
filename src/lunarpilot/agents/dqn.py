"""DQN family: DQN, Double DQN, Dueling Double DQN and Rainbow-style DQN.

Original implementation.  Components are switched on by hyperparameters:

  double   - Double Q-learning target (van Hasselt et al., 2016)
  dueling  - dueling value/advantage head (Wang et al., 2016)
  per      - proportional prioritised replay + IS weights (Schaul et al., 2016)
  n_step   - multi-step returns (Sutton, 1988; Hessel et al., 2018)
  noisy    - factorised noisy networks for exploration (Fortunato et al., 2018)
  atoms>1  - C51 distributional RL (Bellemare et al., 2017)

"rainbow" = all six.  Variants with a subset are reported as "Rainbow-lite".
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from lunarpilot.buffers.replay import NStepAccumulator, PrioritizedReplayBuffer, ReplayBuffer
from lunarpilot.networks.mlp import QNetwork

PRESETS = {
    "dqn": dict(double=False, dueling=False, per=False, n_step=1, noisy=False, atoms=1),
    "double_dqn": dict(double=True, dueling=False, per=False, n_step=1, noisy=False, atoms=1),
    "dueling_dqn": dict(double=True, dueling=True, per=False, n_step=1, noisy=False, atoms=1),
    "rainbow": dict(double=True, dueling=True, per=True, n_step=3, noisy=True, atoms=51),
}

DEFAULTS = dict(
    lr=6.3e-4, gamma=0.99, batch_size=128, buffer_size=100_000, learning_starts=5_000,
    train_freq=4, gradient_steps=1, target_update=1_000, tau=1.0, hidden=(256, 256),
    eps_start=1.0, eps_end=0.05, eps_fraction=0.15, max_grad_norm=10.0, n_envs=4,
    per_alpha=0.5, per_beta0=0.4, v_min=-300.0, v_max=300.0, adam_eps=1.5e-4,
)


def build_hparams(algo: str, overrides: dict | None = None) -> dict:
    hp = {**DEFAULTS, **PRESETS[algo]}
    hp.update(overrides or {})
    if algo == "rainbow":
        hp.setdefault("atoms", 51)
    return hp


class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, hp: dict, device: torch.device):
        self.hp, self.device, self.n_actions = hp, device, n_actions
        kw = dict(hidden=tuple(hp["hidden"]), dueling=hp["dueling"], noisy=hp["noisy"],
                  atoms=int(hp["atoms"]), v_min=hp["v_min"], v_max=hp["v_max"])
        self.q = QNetwork(obs_dim, n_actions, **kw).to(device)
        self.q_targ = QNetwork(obs_dim, n_actions, **kw).to(device)
        self.q_targ.load_state_dict(self.q.state_dict())
        self.q_targ.eval()
        self.opt = torch.optim.Adam(self.q.parameters(), lr=hp["lr"], eps=hp["adam_eps"])
        self.n_updates = 0

    # ---------------------------------------------------------------- acting
    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = True, eps: float = 0.0,
            rng: np.random.Generator | None = None) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if deterministic:
            self.q.eval()
        else:
            self.q.train()
            if self.hp["noisy"]:
                self.q.reset_noise()
        a = self.q(x).argmax(-1).cpu().numpy()
        self.q.train()
        if not deterministic and eps > 0 and rng is not None:
            mask = rng.random(len(a)) < eps
            a[mask] = rng.integers(0, self.n_actions, size=int(mask.sum()))
        return a

    @torch.no_grad()
    def q_values(self, obs: np.ndarray) -> np.ndarray:
        self.q.eval()
        out = self.q(torch.as_tensor(obs, dtype=torch.float32, device=self.device)).cpu().numpy()
        self.q.train()
        return out

    # -------------------------------------------------------------- learning
    def compute_targets(self, r, o2, d, disc):
        """Return scalar TD targets (B,) or projected target distributions (B, atoms)."""
        hp = self.hp
        with torch.no_grad():
            if hp["noisy"]:
                self.q_targ.train()
                self.q_targ.reset_noise()
            if hp["atoms"] == 1:
                q_next_t = self.q_targ(o2)
                if hp["double"]:
                    a_star = self.q(o2).argmax(-1, keepdim=True)
                    q_next = q_next_t.gather(1, a_star).squeeze(1)
                else:
                    q_next = q_next_t.max(-1).values
                return r + disc * (1.0 - d) * q_next
            # C51 projection
            support = self.q.support
            atoms = support.numel()
            dz = (hp["v_max"] - hp["v_min"]) / (atoms - 1)
            p_next = self.q_targ.dist(o2)  # (B, A, atoms)
            q_sel = self.q(o2) if hp["double"] else (p_next * support).sum(-1)
            a_star = q_sel.argmax(-1)
            p = p_next[torch.arange(len(a_star)), a_star]  # (B, atoms)
            tz = r.unsqueeze(1) + (disc * (1.0 - d)).unsqueeze(1) * support.unsqueeze(0)
            tz = tz.clamp(hp["v_min"], hp["v_max"])
            b = (tz - hp["v_min"]) / dz
            lo, hi = b.floor().long(), b.ceil().long()
            # when b is an exact integer lo == hi: give full mass to that atom
            lo[(hi > 0) & (lo == hi)] -= 1
            hi[(lo < atoms - 1) & (lo == hi)] += 1
            m = torch.zeros_like(p)
            m.scatter_add_(1, lo, p * (hi.float() - b))
            m.scatter_add_(1, hi, p * (b - lo.float()))
            return m

    def update(self, batch, weights: np.ndarray) -> tuple[float, np.ndarray]:
        o, a, r, o2, d, disc = batch
        dev = self.device
        o = torch.as_tensor(o, device=dev)
        a = torch.as_tensor(a, device=dev, dtype=torch.long)
        r = torch.as_tensor(r, device=dev)
        o2 = torch.as_tensor(o2, device=dev)
        d = torch.as_tensor(d, device=dev)
        disc = torch.as_tensor(disc, device=dev)
        w = torch.as_tensor(weights, device=dev)
        if self.hp["noisy"]:
            self.q.reset_noise()
        target = self.compute_targets(r, o2, d, disc)
        if self.hp["atoms"] == 1:
            q = self.q(o).gather(1, a.unsqueeze(1)).squeeze(1)
            td = target - q
            elementwise = F.smooth_l1_loss(q, target, reduction="none")
            prio = td.detach().abs()
        else:
            logp = self.q.dist(o, log=True)[torch.arange(len(a)), a]
            elementwise = -(target * logp).sum(-1)
            prio = elementwise.detach()
        loss = (w * elementwise).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), self.hp["max_grad_norm"])
        self.opt.step()
        self.n_updates += 1
        if self.hp["tau"] < 1.0:
            with torch.no_grad():
                for p, pt in zip(self.q.parameters(), self.q_targ.parameters()):
                    pt.mul_(1 - self.hp["tau"]).add_(self.hp["tau"] * p)
        elif self.n_updates % max(1, self.hp["target_update"] // max(1, self.hp["train_freq"])) == 0:
            self.q_targ.load_state_dict(self.q.state_dict())
        return float(loss.item()), prio.cpu().numpy()

    def state_dict(self):
        return {"q": self.q.state_dict(), "q_targ": self.q_targ.state_dict(), "opt": self.opt.state_dict(),
                "n_updates": self.n_updates}

    def load_state_dict(self, d):
        self.q.load_state_dict(d["q"])
        self.q_targ.load_state_dict(d["q_targ"])
        if "opt" in d:
            self.opt.load_state_dict(d["opt"])
        self.n_updates = d.get("n_updates", 0)


class GreedyPolicy:
    """Evaluation wrapper exposing the common `act` interface."""

    def __init__(self, agent: DQNAgent):
        self.agent = agent

    def act(self, obs, deterministic=True):
        return self.agent.act(obs, deterministic=True)


def train(ctx, venv, hp: dict, total_steps: int, sampler, evaluator, warm_start: dict | None = None):
    """Off-policy training loop with periodic validation, checkpoint/resume and deadline."""
    from lunarpilot.training.common import EXIT_PREEMPTED, atomic_torch_save, load_checkpoint

    dev = ctx.device
    obs_dim = venv.single_observation_space.shape[0]
    n_act = venv.single_action_space.n
    agent = DQNAgent(obs_dim, n_act, hp, dev)
    buf_cls = PrioritizedReplayBuffer if hp["per"] else ReplayBuffer
    buf_kw = {"alpha": hp["per_alpha"]} if hp["per"] else {}
    buf = buf_cls(hp["buffer_size"], obs_dim, **buf_kw)
    nstep = [NStepAccumulator(int(hp["n_step"]), hp["gamma"]) for _ in range(venv.n)]
    rng = np.random.default_rng(ctx.spec["seed"] + 17)
    step, episodes, best_val = 0, 0, -np.inf
    recent: list[dict] = []

    ck = load_checkpoint(ctx.ckpt_path)
    if ck is not None:
        agent.load_state_dict(ck["agent"])
        buf.load_state_dict(ck["buffer"])
        step, episodes, best_val = ck["step"], ck["episodes"], ck["best_val"]
        rng.bit_generator.state = ck["rng"]
        sampler.load_state(ck.get("sampler", {}))
        ctx.wall_offset = ck.get("wall", 0.0)
        venv._episode[:] = ck.get("venv_episode", venv._episode)
    elif warm_start is not None:
        # fine-tuning from a trained policy: online and target nets start equal, exploration
        # restarts from a low epsilon and the buffer is refilled by the warm-started policy
        agent.q.load_state_dict(warm_start["q"])
        agent.q_targ.load_state_dict(warm_start["q"])
        hp = {**hp, "eps_start": max(hp["eps_end"], 0.1), "learning_starts": min(hp["learning_starts"], 2_000)}

    def save(final=False):
        atomic_torch_save({"agent": agent.state_dict(), "buffer": buf.state_dict(), "step": step,
                           "episodes": episodes, "best_val": best_val, "rng": rng.bit_generator.state,
                           "sampler": sampler.state(), "wall": ctx.wall(), "venv_episode": venv._episode.copy()},
                          ctx.ckpt_path)

    obs = venv.reset()
    sched_total = int(ctx.spec.get("schedule_steps", total_steps))
    eps_steps = max(1, int(hp["eps_fraction"] * sched_total))
    eval_every = int(ctx.spec.get("eval_every", max(10_000, total_steps // 25)))
    ckpt_every = int(ctx.spec.get("ckpt_every", 50_000))
    next_eval = (step // eval_every + 1) * eval_every
    next_ckpt = step + ckpt_every
    t_last, s_last = time.time(), step
    loss_v = float("nan")
    while step < total_steps:
        frac = min(1.0, step / eps_steps)
        eps = 0.0 if hp["noisy"] else hp["eps_start"] + frac * (hp["eps_end"] - hp["eps_start"])
        if step < hp["learning_starts"] and ck is None and warm_start is None:
            act = rng.integers(0, n_act, size=venv.n)
        else:
            act = agent.act(obs, deterministic=False, eps=eps, rng=rng)
        obs2, rew, term, trunc, final_obs, final_info = venv.step(act)
        for i in range(venv.n):
            o2 = final_obs.get(i, obs2[i])
            for tr in nstep[i].push(obs[i], act[i], float(rew[i]), o2, bool(term[i]), bool(trunc[i])):
                buf.add(*tr)
        if final_info:
            infos = list(final_info.values())
            episodes += len(infos)
            recent.extend(infos)
            sampler.update(step / sched_total, infos)
        obs = obs2
        step += venv.n
        if step >= hp["learning_starts"] and buf.size >= hp["batch_size"] and (step // venv.n) % max(1, hp["train_freq"] // venv.n) == 0:
            beta = hp["per_beta0"] + (1.0 - hp["per_beta0"]) * min(1.0, step / sched_total)
            for _ in range(int(hp["gradient_steps"])):
                if hp["per"]:
                    idx, batch, w = buf.sample(hp["batch_size"], rng, beta=beta)
                else:
                    idx, batch, w = buf.sample(hp["batch_size"], rng)
                loss_v, prio = agent.update(batch, w)
                buf.update_priorities(idx, prio)
                if not np.isfinite(loss_v):
                    raise FloatingPointError(f"non-finite loss at step {step}")
        if step >= next_eval or step >= total_steps:
            next_eval += eval_every
            val = evaluator(GreedyPolicy(agent))
            now = time.time()
            row = {"step": step, "wall": round(ctx.wall(), 1), "episodes": episodes,
                   "train_return": float(np.mean([r["return"] for r in recent])) if recent else float("nan"),
                   "train_success": float(np.mean([r["success"] for r in recent])) if recent else float("nan"),
                   "loss": loss_v, "eps": eps, "sps": (step - s_last) / max(now - t_last, 1e-9), **val}
            ctx.logger.log(row)
            recent = []
            t_last, s_last = now, step
            score = val.get("val_score", -np.inf)
            if score > best_val:
                best_val = score
                atomic_torch_save({"agent": {"q": agent.q.state_dict()}, "step": step, "val": val, "hp": hp},
                                  ctx.run_dir / "best.pt")
        if step >= next_ckpt:
            next_ckpt += ckpt_every
            save()
        if ctx.deadline.expired():
            save()
            return EXIT_PREEMPTED
    atomic_torch_save({"agent": {"q": agent.q.state_dict()}, "step": step, "hp": hp}, ctx.run_dir / "final.pt")
    save(final=True)
    return 0
