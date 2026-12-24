"""Deterministic correctness tests for core RL components and environment wrappers."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
import torch

from lunarpilot.agents.dqn import DQNAgent, build_hparams
from lunarpilot.agents.pg import gae
from lunarpilot.buffers.replay import NStepAccumulator, PrioritizedReplayBuffer, ReplayBuffer, SumTree
from lunarpilot.environments.disturbances import NOMINAL, Scenario, from_unit, sample_dr, scenario_suite, to_unit
from lunarpilot.environments.factory import VecEnv, make_env

DEV = torch.device("cpu")


def _batch(n=8, obs_dim=8, seed=0):
    g = np.random.default_rng(seed)
    return (torch.tensor(g.normal(size=n), dtype=torch.float32),
            torch.tensor(g.normal(size=(n, obs_dim)), dtype=torch.float32),
            torch.tensor((g.random(n) < 0.3).astype(np.float32)),
            torch.full((n,), 0.99))


# ------------------------------------------------------------------ DQN targets

def test_bellman_target_dqn():
    torch.manual_seed(0)
    ag = DQNAgent(8, 4, build_hparams("dqn"), DEV)
    r, o2, d, disc = _batch()
    y = ag.compute_targets(r, o2, d, disc)
    expected = r + disc * (1 - d) * ag.q_targ(o2).max(-1).values
    assert torch.allclose(y, expected)
    # terminal transitions do not bootstrap
    assert torch.allclose(y[d == 1], r[d == 1])


def test_double_dqn_uses_online_argmax_and_target_value():
    torch.manual_seed(0)
    ag = DQNAgent(8, 4, build_hparams("double_dqn"), DEV)
    # make target differ from online
    with torch.no_grad():
        for p in ag.q_targ.parameters():
            p.add_(0.5 * torch.randn_like(p))
    r, o2, d, disc = _batch()
    y = ag.compute_targets(r, o2, d, disc)
    a_star = ag.q(o2).argmax(-1, keepdim=True)
    expected = r + disc * (1 - d) * ag.q_targ(o2).gather(1, a_star).squeeze(1)
    assert torch.allclose(y, expected)


def test_target_network_hard_update_period():
    hp = build_hparams("dqn", {"target_update": 8, "train_freq": 4})
    ag = DQNAgent(8, 4, hp, DEV)
    g = np.random.default_rng(0)
    batch = (g.normal(size=(16, 8)).astype(np.float32), g.integers(0, 4, 16), g.normal(size=16).astype(np.float32),
             g.normal(size=(16, 8)).astype(np.float32), np.zeros(16, np.float32), np.full(16, 0.99, np.float32))
    ag.update(batch, np.ones(16, np.float32))  # update 1: no sync (period = 8/4 = 2 updates)
    same = all(torch.equal(a, b) for a, b in zip(ag.q.parameters(), ag.q_targ.parameters()))
    assert not same
    ag.update(batch, np.ones(16, np.float32))  # update 2: sync
    assert all(torch.equal(a, b) for a, b in zip(ag.q.parameters(), ag.q_targ.parameters()))


def test_c51_projection_preserves_mass_and_mean():
    torch.manual_seed(0)
    hp = build_hparams("rainbow", {"noisy": False, "v_min": -10.0, "v_max": 10.0, "atoms": 51})
    ag = DQNAgent(8, 4, hp, DEV)
    r, o2, d, disc = _batch(n=32)
    m = ag.compute_targets(r, o2, d, disc)
    assert torch.allclose(m.sum(-1), torch.ones(32), atol=1e-5)
    # expected value of projected distribution equals clipped Bellman backup of the mean
    support = ag.q.support
    p_next = ag.q_targ.dist(o2)
    a_star = ag.q(o2).argmax(-1)
    p = p_next[torch.arange(32), a_star]
    tz = (r.unsqueeze(1) + (disc * (1 - d)).unsqueeze(1) * support).clamp(-10, 10)
    assert torch.allclose((m * support).sum(-1), (p * tz).sum(-1), atol=1e-4)


# ------------------------------------------------------------------ replay

def test_sum_tree_sampling_proportional():
    t = SumTree(4)
    t.update(np.arange(4), np.array([1.0, 0.0, 3.0, 0.0]))
    assert t.total() == pytest.approx(4.0)
    idx = t.find(np.array([0.5, 1.5, 3.9]))
    assert list(idx) == [0, 2, 2]


def test_per_priorities_and_is_weights():
    b = PrioritizedReplayBuffer(8, 2, alpha=1.0)
    for i in range(8):
        b.add(np.zeros(2), 0, 0.0, np.zeros(2), 0.0, 0.99)
    b.update_priorities(np.arange(8), np.array([1, 1, 1, 1, 1, 1, 1, 9.0]))
    g = np.random.default_rng(0)
    counts = np.zeros(8)
    for _ in range(400):
        idx, _, w = b.sample(8, g, beta=1.0)
        counts += np.bincount(idx, minlength=8)
        assert w.max() == pytest.approx(1.0)
    # the high-priority item is drawn ~9/16 of the time
    assert counts[7] / counts.sum() == pytest.approx(9 / 16, abs=0.05)


def test_nstep_termination_vs_truncation():
    acc = NStepAccumulator(3, 0.5)
    o = [np.array([float(i)]) for i in range(6)]
    assert acc.push(o[0], 0, 1.0, o[1], False, False) == []
    assert acc.push(o[1], 0, 1.0, o[2], False, False) == []
    out = acc.push(o[2], 0, 1.0, o[3], False, False)
    (s, a, R, s_n, d, disc), = out
    assert R == pytest.approx(1 + 0.5 + 0.25) and disc == pytest.approx(0.125) and d == 0.0 and s_n[0] == 3
    # termination flushes the window without bootstrap
    out = acc.push(o[3], 0, 2.0, o[4], True, False)
    assert len(out) == 3 and all(t[4] == 1.0 for t in out)
    assert out[-1][2] == pytest.approx(2.0)
    # truncation flushes with bootstrap from the true final observation
    acc.push(o[0], 0, 1.0, o[1], False, False)
    out = acc.push(o[1], 0, 1.0, o[5], False, True)
    assert all(t[4] == 0.0 for t in out) and all(t[3][0] == 5 for t in out)
    assert out[0][5] == pytest.approx(0.25)


def test_replay_buffer_roundtrip():
    b = ReplayBuffer(5, 3)
    for i in range(7):
        b.add(np.full(3, i), i % 2, float(i), np.full(3, i + 1), 0.0, 0.99)
    sd = b.state_dict()
    b2 = ReplayBuffer(5, 3)
    b2.load_state_dict(sd)
    assert b2.size == 5 and b2.ptr == b.ptr and np.array_equal(b2.obs[:5], b.obs[:5])


# ------------------------------------------------------------------ GAE

def test_gae_matches_reference_and_handles_done():
    rew = np.array([[1.0], [1.0], [1.0]], np.float32)
    val = np.array([[0.5], [0.5], [0.5]], np.float32)
    done = np.array([[0.0], [1.0], [0.0]], np.float32)
    adv, ret = gae(rew, val, np.array([2.0], np.float32), done, gamma=0.9, lam=0.8)
    d2 = 1.0 + 0.9 * 2.0 - 0.5
    d1 = 1.0 - 0.5  # episode ended at t=1: no bootstrap, no propagation from t=2
    d0 = 1.0 + 0.9 * 0.5 - 0.5
    a1 = d1
    a0 = d0 + 0.9 * 0.8 * a1
    assert adv[2, 0] == pytest.approx(d2) and adv[1, 0] == pytest.approx(a1) and adv[0, 0] == pytest.approx(a0)
    assert np.allclose(ret, adv + val)


def test_ppo_clipped_objective():
    adv = torch.tensor([1.0, -1.0])
    ratio = torch.tensor([1.5, 0.5])
    clip = 0.2
    obj = torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    assert torch.allclose(obj, torch.tensor([1.2, -0.8]))


# ------------------------------------------------------------------ environments

def test_zero_disturbance_matches_gymnasium():
    for env_name, gid, kw in (("lunar", "LunarLander-v3", {}), ("walker", "BipedalWalker-v3", {})):
        ref = gym.make(gid, max_episode_steps=200, **kw)
        ours = make_env(env_name)
        o1, _ = ref.reset(seed=123)
        o2, _ = ours.reset(seed=123, options={"scenario": NOMINAL})
        assert np.allclose(o1, o2)
        g = np.random.default_rng(0)
        for _ in range(150):
            a = ref.action_space.sample() if env_name == "walker" else int(g.integers(4))
            if env_name == "walker":
                a = g.uniform(-1, 1, 4).astype(np.float32)
            r1 = ref.step(a)
            r2 = ours.step(a)
            assert np.allclose(r1[0], r2[0]) and r1[1] == pytest.approx(r2[1])
            if r1[2] or r1[3]:
                break


def test_gravity_and_engine_change_dynamics():
    def fall(s):
        e = make_env("lunar")
        e.reset(seed=5, options={"scenario": s})
        for _ in range(30):
            o, *_ = e.step(0)
        return o[3]  # vertical velocity

    assert fall(Scenario(gravity=-11.0)) < fall(Scenario(gravity=-5.0))

    def thrust(eff):
        e = make_env("lunar")
        e.reset(seed=5, options={"scenario": Scenario(engine=eff)})
        for _ in range(20):
            o, *_ = e.step(2)
        return o[3]

    assert thrust(1.0) > thrust(0.5)


def test_action_delay_shifts_actions():
    e = make_env("lunar")
    e.reset(seed=1, options={"scenario": Scenario(action_delay=2)})
    ref = make_env("lunar")
    ref.reset(seed=1, options={"scenario": NOMINAL})
    seq = [2, 2, 1, 3, 0, 2]
    o_delay = [e.step(a)[0] for a in seq]
    o_ref = [ref.step(a)[0] for a in [0, 0] + seq[:-2]]
    assert np.allclose(o_delay[-1], o_ref[-1])


def test_outcome_classification_and_truncation():
    v = VecEnv("lunar", 2, seed=0)
    v.reset()
    outcomes = []
    for _ in range(3000):
        _, _, term, trunc, fo, fi = v.step(np.zeros(2, dtype=int))  # engines off: must crash
        for i, info in fi.items():
            outcomes.append(info["outcome"])
            assert i in fo
        if len(outcomes) >= 4:
            break
    assert outcomes and all(o in ("crash", "landed_off_pad", "success", "out_of_bounds") for o in outcomes)
    assert "crash" in outcomes or "landed_off_pad" in outcomes


def test_scenario_partitions_disjoint_streams():
    a = scenario_suite("lunar", "val", 5)
    b = scenario_suite("lunar", "test", 5)
    assert [s for _, s in a if _ != "nominal"] != [s for _, s in b if _ != "nominal"]
    u = to_unit("lunar", from_unit("lunar", [0.5] * 8))
    assert np.allclose(u[[0, 1, 2, 3, 4, 6, 7]], 0.5, atol=1e-6)
    g = np.random.default_rng(0)
    s = sample_dr("lunar", g)
    assert -11 <= s.gravity <= -8 and 0 <= s.wind <= 10


def test_regret_search_counts_reference_sims_and_uses_difference():
    """Amendment A1: reference episodes are charged to the budget and the objective is
    f(target) - f(reference) on the same scenarios and seeds."""
    from lunarpilot.evaluation.policies import RandomPolicy
    from lunarpilot.failure_search import search as fs

    space = make_env("lunar").action_space
    plain = fs.Evaluator("lunar", RandomPolicy(space, 0), 1, stream="t")
    regret = fs.Evaluator("lunar", RandomPolicy(space, 0), 1, stream="t", ref=RandomPolicy(space, 0))
    fs.run_search("random", plain, 8, fs.dims("lunar"), 0, batch=4)
    fs.run_search("random", regret, 8, fs.dims("lunar"), 0, batch=4)
    assert len(plain.trace) == 8 and plain.sims == 8
    assert len(regret.trace) == 4 and regret.sims == 8  # half the candidates: ref sims counted
    for c in regret.trace:  # identical policies and seeds -> zero regret
        assert abs(c["f"]) < 1e-9 and c["f_target"] >= 0 and "ref_success" in c


def test_continuation_seeds_once_and_keeps_newer_own_checkpoint(tmp_path):
    import os

    from lunarpilot.training.run import seed_from_parent

    parent, run = tmp_path / "parent", tmp_path / "run"
    parent.mkdir()
    run.mkdir()
    (parent / "sb3_model.zip").write_text("rung0")
    (parent / "metrics.csv").write_text("step\n192000\n")
    os.utime(parent / "sb3_model.zip", (1_000, 1_000))
    seed_from_parent(parent, run)
    assert (run / "sb3_model.zip").read_text() == "rung0"
    # the run re-saves its own model (newer), then is resumed: progress must survive,
    # also when the .seeded marker is missing (runs seeded by older code)
    (run / "sb3_model.zip").write_text("own-530k")
    (run / ".seeded").unlink()
    seed_from_parent(parent, run)
    assert (run / "sb3_model.zip").read_text() == "own-530k"
    (run / "sb3_model.zip").write_text("own-600k")
    os.utime(run / "sb3_model.zip", (500, 500))  # even if older, the marker stops a second seeding
    seed_from_parent(parent, run)
    assert (run / "sb3_model.zip").read_text() == "own-600k"
