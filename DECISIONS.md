# Decisions

Each entry gives the date (IST), the decision, and the evidence behind it.

1. **2026-12-23 — PACE ICE as the only infrastructure.** The user first chose "whichever SysML
   node is free". Both nodes rejected this laptop's SSH key, so the user switched to PACE ICE.
   SysML is not used.
2. **Opaque names on the cluster.** At the user's request, every file, module, directory and job
   name on the cluster is a random token. `scripts/deploy_remote.py` rewrites imports (via the
   AST) and refuses to deploy if any import is left unresolved. The local mapping lives in
   `.remote/` (git-ignored, never uploaded). File *contents* are unchanged apart from module
   paths, and Gymnasium environment ids stay visible.
3. **Account limits measured, not assumed.** QOS `coc-ice` allows 1,920 concurrent GPU-minutes
   (the sum of GPUs × remaining walltime), 960 GPU-minutes and 30,720 CPU-minutes per job, and
   50 submitted jobs. We budget 1,500 GPU-minutes and leave headroom for the user's other work.
4. **Fastest free GPU first.** Ranking: H200 > H100 > A100 > L40S > A40. RTX 6000, V100 and the
   AMD GPUs are excluded. RTX PRO 6000 Blackwell is excluded because PyTorch 2.7.1 cu126 has no
   sm_120 kernels.
5. **CPU for small-network learners (benchmark, Wave 1).** Per-learner throughput, CPU vs GPU:
   DQN 1,341 vs 429 steps/s (L40S); Rainbow 412 vs 128 (A100); PPO 3,583 vs 950 (A40). GPU
   learners scale linearly when shared (4 per GPU), but each one stays slower. DQN-family, PPO
   and A2C therefore run on CPU cores; SAC/TD3 use the GPU slot.
6. **CPU cores on GPU nodes.** The CPU-only nodes were fully allocated, and the idle Granite
   Rapids nodes were in maintenance. GPU jobs therefore request large CPU allocations
   (A100: 28 cores, A40: 24, L40S/H100/H200: 16) and run CPU learners alongside the GPU tasks.
   This stays within QOS, since the GPU-minute limit counts GPUs, not CPUs.
7. **90-minute GPU walltime with checkpoint/resume.** Shorter allocations fit more concurrent
   workers inside the GPU-minute limit. Tasks checkpoint at the deadline and resume elsewhere
   (exit code 75).
8. **Successive halving resumes the same run.** Rung-0 trials follow the full-budget schedule
   (`schedule_steps`), and promoted trials continue from the rung-0 checkpoint (buffer, RNG,
   step counter), so promotion gives no extra-training advantage.
9. **Representative algorithms are chosen on validation data only.** The best rung-1
   validation score within the value-based family and within the policy-gradient family
   decides which algorithms get the expensive robustness, failure-discovery and retraining
   studies.
10. **Router uses observable proxies only.** Wind, gravity, thrust, delay, noise and dropout are
    estimated from observations and commanded actions. True parameters appear only in the
    labelled privileged oracle.
