"""Observable context features for policy routing (no hidden simulator variables).

Computed from a window of observations and the *commanded* discrete actions:
  * state statistics       mean/std of x, y, vx, vy, angle, angular velocity
  * sensor quality         high-frequency jitter (2nd differences) -> obs-noise proxy;
                           fraction of exactly repeated observations -> dropout proxy
  * dynamics residuals     mean dvx with side engines off (lateral wind proxy),
                           dvy with main engine off (gravity proxy),
                           dvy(main on) - dvy(main off) (thrust-efficiency proxy),
                           angular-acceleration variance (turbulence proxy)
  * actuation latency      lag (0-4) maximising correlation of main-engine command
                           with the vertical-velocity response (delay proxy)
  * control-response noise residual variance of dvy given the command
"""

from __future__ import annotations

import numpy as np

FEATURE_NAMES = (
    [f"mean_{n}" for n in ("x", "y", "vx", "vy", "ang", "angv")]
    + [f"std_{n}" for n in ("x", "y", "vx", "vy", "ang", "angv")]
    + ["jitter_x", "jitter_y", "jitter_ang", "stale_frac", "wind_proxy", "gravity_proxy", "thrust_proxy",
       "turb_proxy", "lag_est", "resp_noise", "contact_frac", "steps"]
)
N_FEATURES = len(FEATURE_NAMES)


def features(obs: np.ndarray, act: np.ndarray) -> np.ndarray:
    """obs: (T+1, 8) observations; act: (T,) discrete commanded actions."""
    obs = np.asarray(obs, dtype=np.float64)
    act = np.asarray(act)
    T = len(act)
    if T < 5:
        return np.zeros(N_FEATURES)
    s = obs[:, :6]
    f = list(s.mean(0)) + list(s.std(0))
    d2 = np.diff(s, n=2, axis=0)
    f += [d2[:, 0].std(), d2[:, 1].std(), d2[:, 4].std()]
    stale = np.mean(np.all(np.abs(np.diff(obs, axis=0)) < 1e-12, axis=1))
    f.append(stale)
    dv = np.diff(obs[:, 2:4], axis=0)  # (T, 2) velocity changes after each command
    side_off = (act != 1) & (act != 3)
    main_on, main_off = act == 2, act != 2
    f.append(dv[side_off, 0].mean() if side_off.any() else 0.0)
    g = dv[main_off, 1].mean() if main_off.any() else 0.0
    f.append(g)
    f.append((dv[main_on, 1].mean() - g) if main_on.any() and main_off.any() else 0.0)
    f.append(np.diff(obs[:, 5]).var())
    best_lag, best_c = 0, -np.inf
    m = main_on.astype(float)
    for lag in range(5):
        if T - lag < 4 or m[: T - lag].std() == 0:
            continue
        c = np.corrcoef(m[: T - lag], dv[lag:, 1])[0, 1]
        if np.isfinite(c) and c > best_c:
            best_lag, best_c = lag, c
    f.append(best_lag)
    if main_on.any() and main_off.any():
        pred = np.where(main_on, dv[main_on, 1].mean(), g)
        f.append(np.std(dv[:, 1] - pred))
    else:
        f.append(dv[:, 1].std())
    f.append(np.mean(obs[:, 6] + obs[:, 7]) / 2)
    f.append(T)
    return np.nan_to_num(np.asarray(f, dtype=np.float64))
