# Experiment ledger

The authoritative machine-readable state lives on the cluster: queue files under
`~/r7k2/q/{pending,claimed,done,failed}`, and results under `~/r7k2/o/<task id>`.
`make collect` pulls a checkpoint-free snapshot into `artifacts/remote/`. This ledger summarises
the snapshots. Counts below come from collected data only.

| Snapshot (IST) | Done | Running | Pending | Failed | Notes |
|---|---|---|---|---|---|
| 2026-12-23 11:45 | 122 | 91 | 29 | 0 | Wave 1 benchmarks complete; HPO rung 0 in progress |
