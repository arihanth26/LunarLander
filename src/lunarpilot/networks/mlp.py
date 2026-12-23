"""Neural network building blocks (original implementations)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class NoisyLinear(nn.Module):
    """Factorised Gaussian noisy layer (Fortunato et al., 2018).

    In eval mode the layer is deterministic (mean weights only)."""

    def __init__(self, in_f: int, out_f: int, sigma0: float = 0.5):
        super().__init__()
        self.in_f, self.out_f = in_f, out_f
        self.w_mu = nn.Parameter(torch.empty(out_f, in_f))
        self.w_sigma = nn.Parameter(torch.empty(out_f, in_f))
        self.b_mu = nn.Parameter(torch.empty(out_f))
        self.b_sigma = nn.Parameter(torch.empty(out_f))
        self.register_buffer("eps_in", torch.zeros(in_f))
        self.register_buffer("eps_out", torch.zeros(out_f))
        bound = 1 / math.sqrt(in_f)
        nn.init.uniform_(self.w_mu, -bound, bound)
        nn.init.uniform_(self.b_mu, -bound, bound)
        nn.init.constant_(self.w_sigma, sigma0 / math.sqrt(in_f))
        nn.init.constant_(self.b_sigma, sigma0 / math.sqrt(in_f))
        self.reset_noise()

    @staticmethod
    def _f(x: torch.Tensor) -> torch.Tensor:
        return x.sign() * x.abs().sqrt()

    def reset_noise(self) -> None:
        self.eps_in.copy_(self._f(torch.randn(self.in_f, device=self.eps_in.device)))
        self.eps_out.copy_(self._f(torch.randn(self.out_f, device=self.eps_out.device)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            w = self.w_mu + self.w_sigma * torch.outer(self.eps_out, self.eps_in)
            b = self.b_mu + self.b_sigma * self.eps_out
            return F.linear(x, w, b)
        return F.linear(x, self.w_mu, self.b_mu)


def mlp(sizes: list[int], act=nn.ReLU, out_act=None) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
        elif out_act is not None:
            layers.append(out_act())
    return nn.Sequential(*layers)


class QNetwork(nn.Module):
    """Q-network supporting dueling heads, noisy layers and C51 distributional output.

    forward(x) returns Q-values (B, A).  For C51, `dist(x)` returns probabilities
    (B, A, atoms) and forward returns their expectation.
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden=(256, 256), dueling=False, noisy=False,
                 atoms: int = 1, v_min: float = -10.0, v_max: float = 10.0):
        super().__init__()
        self.n_actions, self.atoms, self.dueling, self.noisy = n_actions, atoms, dueling, noisy
        lin = (lambda i, o: NoisyLinear(i, o)) if noisy else nn.Linear
        feat: list[nn.Module] = []
        last = obs_dim
        for h in hidden[:-1]:
            feat += [nn.Linear(last, h), nn.ReLU()]
            last = h
        self.features = nn.Sequential(*feat)
        h = hidden[-1]
        if dueling:
            self.v = nn.Sequential(lin(last, h), nn.ReLU(), lin(h, atoms))
            self.a = nn.Sequential(lin(last, h), nn.ReLU(), lin(h, n_actions * atoms))
        else:
            self.q = nn.Sequential(lin(last, h), nn.ReLU(), lin(h, n_actions * atoms))
        if atoms > 1:
            self.register_buffer("support", torch.linspace(v_min, v_max, atoms))

    def _logits(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x)
        if self.dueling:
            v = self.v(z).view(-1, 1, self.atoms)
            a = self.a(z).view(-1, self.n_actions, self.atoms)
            return v + a - a.mean(dim=1, keepdim=True)
        return self.q(z).view(-1, self.n_actions, self.atoms)

    def dist(self, x: torch.Tensor, log: bool = False) -> torch.Tensor:
        logits = self._logits(x)
        return F.log_softmax(logits, dim=-1) if log else F.softmax(logits, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.atoms == 1:
            return self._logits(x).squeeze(-1)
        return (self.dist(x) * self.support).sum(-1)

    def reset_noise(self) -> None:
        if self.noisy:
            for m in self.modules():
                if isinstance(m, NoisyLinear):
                    m.reset_noise()


class RunningMeanStd(nn.Module):
    """Observation normaliser stored as buffers so it is exported with the policy."""

    def __init__(self, shape, clip: float = 10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("var", torch.ones(shape))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        b_mean, b_var, b_n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_n
        self.mean += delta * b_n / tot
        m2 = self.var * self.count + b_var * b_n + delta.pow(2) * self.count * b_n / tot
        self.var.copy_(m2 / tot)
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -self.clip, self.clip)


class ActorCritic(nn.Module):
    """Separate actor and critic MLPs; categorical or diagonal Gaussian policy."""

    def __init__(self, obs_dim: int, act_dim: int, discrete: bool, hidden=(64, 64), act=nn.Tanh,
                 normalize_obs: bool = False, log_std_init: float = 0.0):
        super().__init__()
        self.discrete = discrete
        self.obs_rms = RunningMeanStd(obs_dim) if normalize_obs else None
        self.pi = mlp([obs_dim, *hidden, act_dim], act)
        self.vf = mlp([obs_dim, *hidden, 1], act)
        if not discrete:
            self.log_std = nn.Parameter(torch.full((act_dim,), log_std_init))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, math.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.pi[-1].weight, 0.01)
        nn.init.orthogonal_(self.vf[-1].weight, 1.0)

    def norm(self, x):
        return self.obs_rms(x) if self.obs_rms is not None else x

    def distribution(self, x):
        x = self.norm(x)
        out = self.pi(x)
        if self.discrete:
            return torch.distributions.Categorical(logits=out)
        return torch.distributions.Normal(out, self.log_std.exp().expand_as(out))

    def value(self, x):
        return self.vf(self.norm(x)).squeeze(-1)

    def forward(self, x):
        """Deterministic action output used for export: logits or mean action."""
        return self.pi(self.norm(x))
