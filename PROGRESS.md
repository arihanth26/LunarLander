# Progress

Timestamps are IST (Asia/Kolkata). Cluster events are taken from `the remote event log`.

## 2026-12-23

- ~10:15 — Infrastructure: SysML rejected this laptop's SSH key, so the user chose PACE ICE.
  Account limits were inspected live (see DECISIONS.md, item 3).
- ~10:25 — Environments built: PACE (torch 2.7.1+cu126, Gymnasium 1.1.1) and local.
- 10:25–10:50 — Core code:
  - disturbances and wrappers;
  - DQN family up to Rainbow, A2C/PPO, SB3 SAC/TD3;
  - evaluation;
  - queue, worker, controller, planner;
  - obfuscating deploy.
- 10:54 — Queue seeded: 142 Wave 1/2 tasks.
- 11:01 — The first working controller submitted GPU workers (A100, L40S, A40) and CPU workers
  from a compute node.
- 11:05 — Wave 1 benchmark: CPU is 3–4× faster per learner for small MLPs (DECISIONS.md, item 5).
- 11:05–11:20 — Waves 3–7 graph deployed. Unit tests (15) and the end-to-end pipeline test pass;
  deadline checkpoint/resume verified; standby backup controller running.
- 11:22 — Status report: 145 tasks done, 91 running, 0 failed (one paused family fixed and requeued).
- ~11:35 — Code pushed to GitHub (`main`, 1644e49). Concurrency raised to the QOS limit
  (1,860 of 1,920 concurrent GPU-minutes, up to 20 GPU workers, 28 CPU workers).
