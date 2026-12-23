# Experiment ledger

The authoritative machine-readable state lives on the cluster: queue files under
the remote queue directories, and results under per-task output directories.
`make collect` pulls a checkpoint-free snapshot into `artifacts/remote/`. This ledger summarises
the snapshots. Counts below come from collected data only.

| Snapshot (IST) | Done | Running | Pending | Failed | Notes |
|---|---|---|---|---|---|
| 2026-12-23 11:45 | 122 | 91 | 29 | 0 | Wave 1 benchmarks complete; HPO rung 0 in progress |
