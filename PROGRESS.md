# Progress

Timestamps are IST (Asia/Kolkata).

## 2026-12-23

- 10:20 — Infrastructure: SysML rejected this laptop's SSH key, so the user chose PACE ICE.
  Account limits were inspected live (see DECISIONS.md, item 3).
- 10:35 — Environments: PACE (`~/r7k2/.e`, torch 2.7.1+cu126, Gymnasium 1.1.1) and local
  (CPU torch, prebuilt Box2D wheel).
- 10:40–11:00 — Core code:
  - disturbance model and wrappers;
  - DQN family up to Rainbow, A2C/PPO, SB3 SAC/TD3;
  - evaluation engine;
  - file-based queue, worker, controller, planner;
  - obfuscating deploy.
- 10:55 — First controller ran, workers started on A100, L40S and A40 GPUs.
  sbatch from compute nodes was verified to work.
- 11:05 — Wave 1 throughput benchmark: CPU is 3–4× faster per learner than GPU for small MLPs
  (DECISIONS.md, item 5).
- 11:10–11:40 — Waves 3–7 graph added:
  - benchmarking and strategies;
  - failure discovery (5 methods at equal budget);
  - failure-driven retraining with matched controls;
  - routing;
  - ablations, model-size study, replication, walker.
- 11:40 — Tests:
  - 15 unit tests pass;
  - the tiny end-to-end pipeline test passes (search → registry → failure-driven retraining →
    router → online switching);
  - deadline checkpoint/resume is verified.
